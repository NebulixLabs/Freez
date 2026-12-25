"""Exp6 Freeze v3 gate training + leak-free evaluation.

Gate: 2-layer MLP over label-free query + candidate features -> softmax over
{none, top-4 retrieved slices}. Trained on calib_mem + calib_gen; early stop on a
held-out 20% of calibration windows; test_mem and test_gen are never used for fitting.

Controls (all label-free at inference):
  base, global, global+gate, top1, uniform-top4, entropy-router, matched-random,
  wrong-cluster, shuffled-key, oracle-top4 (upper bound).

Usage:
  python exp6_gate.py --data ./data --freeze ./freeze --out ./results/freeze_eval \
      --seq 512 --eval-windows 256 --calib-windows 256 --steps 400
"""
import argparse
import json
import math
import os
import time
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp6_freeze import load_model


# --------------------------------------------------------------------------- core helpers
def gather_deltas(h, idx, W_in, W_out):
    """h: (N,d); idx: (N,k); W_in: (K,r,d); W_out: (K,d,r) -> delta (N,k,d)."""
    win = W_in[idx]
    wout = W_out[idx]
    a = F.gelu(torch.einsum("nd,nkrd->nkr", h, win))
    return torch.einsum("nkr,nkdr->nkd", a, wout)


def global_delta(h, gwin, gwout):
    a = F.gelu(F.linear(h, gwin))
    return F.linear(a, gwout)


def load_freeze_bundle(out_dir):
    cent = torch.load(os.path.join(out_dir, "centroids.pt"), map_location="cpu", weights_only=False)
    exp = torch.load(os.path.join(out_dir, "experts.pt"), map_location="cpu", weights_only=False)
    c1 = cent["c1"].float()
    c2 = cent["c2"].float()
    K = c1.size(0)
    rank = exp["global"]["win"].size(0)
    d = c1.size(1)
    W_in = torch.zeros(K, rank, d)
    W_out = torch.zeros(K, d, rank)
    has = torch.zeros(K, dtype=torch.bool)
    for c in range(K):
        e = exp.get(str(c))
        if e is not None:
            W_in[c] = e["win"].float()
            W_out[c] = e["wout"].float()
            has[c] = True
    gwin = exp["global"]["win"].float()
    gwout = exp["global"]["wout"].float()
    return {"c1": c1, "c2": c2, "W_in": W_in, "W_out": W_out, "has": has,
            "gwin": gwin, "gwout": gwout, "K": K, "rank": rank, "d": d}


@torch.no_grad()
def collect_hidden(model, tokens, split, seq, n_windows, batch_windows, device, tag=0):
    """Evenly spaced windows from a split. Returns H (N,d) fp16, Y (N,) int64, window ids."""
    start, n = split["start"], split["tokens"]
    max_w = max(1, (n - 1) // seq)
    n_windows = int(min(n_windows, max_w))
    offs = np.unique(np.linspace(0, max_w - 1, n_windows).astype(np.int64))
    n_windows = len(offs)
    d = model.cfg["d_model"]
    H = np.empty((n_windows, seq, d), dtype=np.float16)
    Y = np.empty((n_windows, seq), dtype=np.int64)
    for i in range(0, n_windows, batch_windows):
        ws = offs[i:i + batch_windows]
        wb = len(ws)
        idx = np.stack([tokens[start + int(w) * seq:start + int(w) * seq + seq] for w in ws]).astype(np.int64)
        y = np.stack([tokens[start + int(w) * seq + 1:start + int(w) * seq + seq + 1] for w in ws]).astype(np.int64)
        x = torch.from_numpy(idx).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            h = model.forward_hidden(x)
        H[i:i + wb] = h.float().cpu().numpy().astype(np.float16)
        Y[i:i + wb] = y
    return {"H": H.reshape(-1, d), "Y": Y.reshape(-1), "n_windows": n_windows, "seq": seq}


@torch.no_grad()
def info_from_hidden(h, y, fr, E, device, k=4, diag=True):
    """Label-free features + candidate deltas (+ diagnostic NLLs if diag=True).

    h: (N,d) float tensor; y: (N,) long; fr: freeze bundle; E: (V,d) lm_head weight on device.
    When diag=False only what the gate needs at inference is computed (no global/oracle/CE).
    """
    c1 = fr["c1"].to(device)
    W_in = fr["W_in"].to(device)
    W_out = fr["W_out"].to(device)
    q = F.normalize(h, dim=-1, eps=1e-8)
    sims = q @ c1.T
    topv, topi = sims.topk(k, dim=-1)
    dh = gather_deltas(h, topi, W_in, W_out)
    lb = h @ E.T
    pb = F.softmax(lb, dim=-1)
    t2 = pb.topk(2, dim=-1)
    p1b = t2.values[:, 0]
    marginb = t2.values[:, 0] - t2.values[:, 1]
    entb = -(pb * pb.clamp_min(1e-12).log()).sum(-1)
    top1b = t2.indices[:, 0]
    nllb = F.cross_entropy(lb, y, reduction="none") if diag else None
    nllc = []
    cand_feats = []
    for i in range(k):
        hc = h + dh[:, i]
        lc = hc @ E.T
        if diag:
            nllc.append(F.cross_entropy(lc, y, reduction="none"))
        pc = F.softmax(lc, dim=-1)
        t2c = pc.topk(2, dim=-1)
        p1c = t2c.values[:, 0]
        marginc = t2c.values[:, 0] - t2c.values[:, 1]
        entc = -(pc * pc.clamp_min(1e-12).log()).sum(-1)
        same = (t2c.indices[:, 0] == top1b).float()
        kl = (pb * (pb.clamp_min(1e-12).log() - pc.clamp_min(1e-12).log())).sum(-1).clamp_min(0.0)
        cos = F.cosine_similarity(hc, h, dim=-1)
        cand_feats.extend([entc - entb, p1c - p1b, marginc - marginb, same, kl, cos])
    nllc_t = torch.stack(nllc, dim=1) if diag else None
    if diag:
        gwin = fr["gwin"].to(device)
        gwout = fr["gwout"].to(device)
        dg = global_delta(h, gwin, gwout)
        nllg = F.cross_entropy((h + dg) @ E.T, y, reduction="none")
        nll_gu = F.cross_entropy((h + dg + dh[:, 0]) @ E.T, y, reduction="none")
        nll_unif = F.cross_entropy((h + dh.mean(dim=1)) @ E.T, y, reduction="none")
        oracle = torch.minimum(nllb, nllc_t.min(dim=1).values)
    else:
        nllg = nll_gu = nll_unif = oracle = None
    gaps = [topv[:, 0] - topv[:, 1], topv[:, 1] - topv[:, 2], topv[:, 2] - topv[:, 3]]
    hnorm = h.norm(dim=-1)
    qf = [entb, p1b, marginb, (entb + 1e-6).log(), topv[:, 0], topv[:, 1], topv[:, 2], topv[:, 3],
          gaps[0], gaps[1], gaps[2], hnorm] + cand_feats
    feats = torch.stack(qf, dim=1)
    return {"feats": feats, "dh": dh, "idx": topi, "topv": topv, "nll_base": nllb,
            "nll_c": nllc_t, "nll_global": nllg, "nll_uniform": nll_unif,
            "nll_global_top1": nll_gu, "nll_oracle": oracle, "ent": entb, "p1": p1b,
            "margin": marginb}


@torch.no_grad()
def gate_nll_from_hidden(h, y, fr, E, gate, mean, std, device, k=4, diag=False):
    """Apply the trained gate to a batch of hidden states; returns gate NLL + base/candidate NLL."""
    E = E.to(device)
    info = info_from_hidden(h, y, fr, E, device, k=k, diag=diag)
    w = gate_weights(gate, info["feats"], mean, std, device)
    hg = h + torch.einsum("nk,nkd->nd", w[:, 1:], info["dh"])
    info["nll_gate"] = F.cross_entropy(hg @ E.T, y, reduction="none")
    info["weights"] = w
    return info


@torch.no_grad()
def compute_info(model, tokens, split, seq, n_windows, fr, E, device, batch_windows=8, k=4, seed=0):
    """Compute label-free features + candidate deltas + variant NLLs for a split."""
    E = E.to(device)
    col = collect_hidden(model, tokens, split, seq, n_windows, batch_windows, device)
    H = col["H"]
    Y = col["Y"]
    N = H.shape[0]
    d = H.shape[1]
    out = {
        "h": H, "y": Y,
        "dh": np.empty((N, k, d), dtype=np.float16),
        "idx": np.empty((N, k), dtype=np.int16),
        "topv": np.empty((N, k), dtype=np.float32),
        "feats": np.empty((N, 36), dtype=np.float32),
        "nll_base": np.empty(N, dtype=np.float32),
        "nll_c": np.empty((N, k), dtype=np.float32),
        "nll_global": np.empty(N, dtype=np.float32),
        "nll_top1": np.empty(N, dtype=np.float32),
        "nll_uniform": np.empty(N, dtype=np.float32),
        "nll_global_top1": np.empty(N, dtype=np.float32),
        "nll_oracle": np.empty(N, dtype=np.float32),
        "ent": np.empty(N, dtype=np.float32),
        "p1": np.empty(N, dtype=np.float32),
        "margin": np.empty(N, dtype=np.float32),
        "n_windows": col["n_windows"], "seq": seq,
    }
    bs = 1024
    t0 = time.time()
    for s in range(0, N, bs):
        sl = slice(s, min(s + bs, N))
        h = torch.from_numpy(H[sl].astype(np.float32)).to(device)
        y = torch.from_numpy(Y[sl]).to(device)
        r = info_from_hidden(h, y, fr, E, device, k=k)
        out["dh"][sl] = r["dh"].cpu().numpy().astype(np.float16)
        out["idx"][sl] = r["idx"].cpu().numpy().astype(np.int16)
        out["topv"][sl] = r["topv"].cpu().numpy().astype(np.float32)
        out["feats"][sl] = r["feats"].cpu().numpy().astype(np.float32)
        out["nll_base"][sl] = r["nll_base"].cpu().numpy()
        out["nll_c"][sl] = r["nll_c"].cpu().numpy()
        out["nll_global"][sl] = r["nll_global"].cpu().numpy()
        out["nll_top1"][sl] = r["nll_c"][:, 0].cpu().numpy()
        out["nll_uniform"][sl] = r["nll_uniform"].cpu().numpy()
        out["nll_global_top1"][sl] = r["nll_global_top1"].cpu().numpy()
        out["nll_oracle"][sl] = r["nll_oracle"].cpu().numpy()
        out["ent"][sl] = r["ent"].cpu().numpy()
        out["p1"][sl] = r["p1"].cpu().numpy()
        out["margin"][sl] = r["margin"].cpu().numpy()
        if s % (bs * 16) == 0 and s > 0:
            el = time.time() - t0
            print(f"[info] {s:,}/{N:,} {s/el:,.0f} pos/s elapsed {el:.0f}s", flush=True)
    return out


# --------------------------------------------------------------------------- gate MLP
class GateMLP(nn.Module):
    """Softmax over {none, k slice candidates}. Bias starts near 'none' so the
    untrained gate mostly leaves the frozen base unchanged."""
    def __init__(self, n_feat=36, hidden=64, n_out=5, none_bias=2.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_feat, hidden), nn.GELU(), nn.Linear(hidden, n_out))
        nn.init.zeros_(self.net[2].weight)
        with torch.no_grad():
            self.net[2].bias.zero_()
            self.net[2].bias[0] = float(none_bias)

    def forward(self, x):
        return self.net(x)


def gate_weights(gate, feats, mean, std, device):
    x = (feats - mean) / std
    x = x.clamp(-10.0, 10.0)
    logits = gate(x.to(device))
    return F.softmax(logits, dim=-1)


def train_gate(gate, info, mean, std, train_rows_by_win, val_rows_by_win, E, args, device):
    """Train MLP on cached (features, h, dh, y); early stop on held-out calibration windows."""
    E = E.to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps),
                                                        eta_min=args.lr * 0.05)
    rng = np.random.default_rng(args.seed + 99)
    tr_rows = np.concatenate(train_rows_by_win)
    va_rows = np.concatenate(val_rows_by_win)
    H = info["h"]
    DH = info["dh"]
    Y = info["y"]
    Fmat = torch.from_numpy(info["feats"])
    best = (float("inf"), None, 0)
    hist = []
    t0 = time.time()

    def eval_rows(rows, max_rows=65536):
        if len(rows) > max_rows:
            rows = rows[:max_rows]
        gate.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(rows), 2048):
                r = rows[s:s + 2048]
                h = torch.from_numpy(H[r].astype(np.float32)).to(device)
                dh = torch.from_numpy(DH[r].astype(np.float32)).to(device)
                y = torch.from_numpy(Y[r]).to(device)
                w = gate_weights(gate, Fmat[r], mean, std, device)
                ho = h + torch.einsum("nk,nkd->nd", w[:, 1:], dh)
                loss = F.cross_entropy(ho @ E.T, y, reduction="sum")
                tot += float(loss.item())
                n += len(r)
        return tot / max(1, n)

    for step in range(1, args.steps + 1):
        gate.train()
        b = rng.choice(tr_rows, size=min(args.batch, len(tr_rows)), replace=len(tr_rows) < args.batch)
        h = torch.from_numpy(H[b].astype(np.float32)).to(device)
        dh = torch.from_numpy(DH[b].astype(np.float32)).to(device)
        y = torch.from_numpy(Y[b]).to(device)
        w = gate_weights(gate, Fmat[b], mean, std, device)
        ho = h + torch.einsum("nk,nkd->nd", w[:, 1:], dh)
        loss = F.cross_entropy(ho @ E.T, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == 1 or step == args.steps:
            v = eval_rows(va_rows)
            t = eval_rows(tr_rows, max_rows=16384)
            hist.append({"step": step, "train_nll": t, "val_nll": v,
                         "tempish_w": float(F.softmax(gate(torch.zeros(1, Fmat.shape[1], device=device)), -1).max().item())})
            if v < best[0] - 1e-6:
                best = (v, {k: vv.detach().clone() for k, vv in gate.state_dict().items()}, step)
            if step % (args.eval_every * 4) == 0:
                print(f"[gate] step {step} train {t:.4f} val {v:.4f} best {best[0]:.4f}@{best[2]} "
                      f"elapsed {time.time()-t0:.0f}s", flush=True)
    if best[1] is not None:
        gate.load_state_dict(best[1])
    return {"best_step": best[2], "best_val_nll": best[0], "history": hist,
            "elapsed_s": round(time.time() - t0, 1)}


def compute_variants(info, gate, mean, std, fr, E, device, seed=0, tau=None, k=4,
                     include_alt=True, batch=1024):
    """Compute per-position NLL for gate + controls using cached label-free info."""
    N = info["nll_base"].shape[0]
    E = E.to(device)
    W_in = fr["W_in"].to(device)
    W_out = fr["W_out"].to(device)
    gwin = fr["gwin"].to(device)
    gwout = fr["gwout"].to(device)
    K = fr["K"]
    rng = np.random.default_rng(seed + 777)
    perm = torch.from_numpy(rng.permutation(K).astype(np.int64)).to(device)
    Fmat = torch.from_numpy(info["feats"])
    H = info["h"]
    DH = info["dh"]
    Y = info["y"]
    idx_all = info["idx"].astype(np.int64)
    names = ["base", "global", "global_gate", "top1", "uniform", "gate", "entropy"]
    if include_alt:
        names += ["random", "wrong", "shuffled"]
    nll = {n: np.empty(N, dtype=np.float32) for n in names}
    nll["oracle"] = info["nll_oracle"].copy()
    nll["best_cand"] = info["nll_c"].min(axis=1).astype(np.float32)
    wsum = np.zeros(5, dtype=np.float64)
    wcnt = 0
    gate.eval()
    with torch.no_grad():
        for s in range(0, N, batch):
            sl = slice(s, min(s + batch, N))
            nb = sl.stop - sl.start
            h = torch.from_numpy(H[sl].astype(np.float32)).to(device)
            dh = torch.from_numpy(DH[sl].astype(np.float32)).to(device)
            y = torch.from_numpy(Y[sl]).to(device)
            w = gate_weights(gate, Fmat[sl], mean, std, device)
            wsum += w.sum(dim=0).cpu().numpy()
            wcnt += nb
            dg = global_delta(h, gwin, gwout)
            hg = h + torch.einsum("nk,nkd->nd", w[:, 1:], dh)
            nll["gate"][sl] = F.cross_entropy(hg @ E.T, y, reduction="none").cpu().numpy()
            nll["global_gate"][sl] = F.cross_entropy((hg + dg) @ E.T, y, reduction="none").cpu().numpy()
            nll["base"][sl] = info["nll_base"][sl]
            nll["global"][sl] = info["nll_global"][sl]
            nll["top1"][sl] = info["nll_c"][sl, 0]
            nll["uniform"][sl] = info["nll_uniform"][sl]
            ent = torch.from_numpy(info["ent"][sl]).to(device)
            mask = (ent > tau).float().unsqueeze(-1) if tau is not None else torch.zeros(nb, 1, device=device)
            ho = h + mask * dh[:, 0]
            nll["entropy"][sl] = F.cross_entropy(ho @ E.T, y, reduction="none").cpu().numpy()
            if include_alt:
                wi = torch.from_numpy(idx_all[sl]).to(device)
                rand_idx = torch.from_numpy(rng.integers(0, K, size=(nb, k))).to(device)
                wrong_idx = (wi + 1) % K
                shuf_idx = perm[wi]
                for nm, alt in [("random", rand_idx), ("wrong", wrong_idx), ("shuffled", shuf_idx)]:
                    dha = gather_deltas(h, alt, W_in, W_out)
                    ha = h + torch.einsum("nk,nkd->nd", w[:, 1:], dha)
                    nll[nm][sl] = F.cross_entropy(ha @ E.T, y, reduction="none").cpu().numpy()
    return nll, (wsum / max(1, wcnt)).tolist()


def paired_boot(nll_base, nll_var, seq, seed, n_boot=1000):
    """Block bootstrap over windows for mean gain (base - var; positive = var better)."""
    n = len(nll_base)
    nwin = n // seq
    a = np.asarray(nll_base[:nwin * seq], dtype=np.float64).reshape(nwin, seq).sum(axis=1)
    b = np.asarray(nll_var[:nwin * seq], dtype=np.float64).reshape(nwin, seq).sum(axis=1)
    g = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nwin, size=(n_boot, nwin))
    means = g[idx].sum(axis=1) / (nwin * seq)
    mean = float(g.sum() / (nwin * seq))
    return {"mean_gain": mean, "ci95": [float(np.percentile(means, 2.5)),
                                        float(np.percentile(means, 97.5))],
            "n_windows": int(nwin), "n_boot": int(n_boot)}


def summarize_split(name, nll, seq, seed, tau):
    base = nll["base"].astype(np.float64)
    mean_base = float(base.mean())
    out = {"split": name, "n": int(len(base)), "base_nll": mean_base,
           "base_ppl": math.exp(min(20.0, mean_base)), "base_bpt": mean_base / math.log(2),
           "variants": {}}
    for k, v in nll.items():
        if k == "base":
            continue
        m = float(np.mean(v))
        boot = paired_boot(base, v, seq, seed + zlib.crc32(k.encode()) % 100000)
        rel = (m - mean_base) / max(1e-9, mean_base)
        out["variants"][k] = {"nll": m, "ppl": math.exp(min(20.0, m)), "bpt": m / math.log(2),
                              "rel_vs_base": rel, "gain": boot["mean_gain"],
                              "gain_ci95": boot["ci95"], "n_windows": boot["n_windows"]}
    out["entropy_tau"] = float(tau)
    return out


def verify_index(model, tokens, meta, out_dir, c1, c2, n=50000, seq=512,
                 batch_windows=8, device="cpu"):
    """Re-encode corpus-aligned windows overlapping test_mem and compare codes.

    encode_codes() encodes the whole freeze corpus from its start in seq-length
    windows; verification uses the same anchoring so each position sees the same
    causal context, then counts only positions inside test_mem.
    """
    splits = meta["splits"]
    tm = splits["test_mem"]
    fs = splits["freeze_fit"]["start"]
    tm_off = tm["start"] - fs
    tm_end = tm_off + tm["tokens"]
    c1d = c1.to(device)
    c2d = c2.to(device)
    codes1 = np.load(os.path.join(out_dir, "codes1.npy"), mmap_mode="r")
    codes2 = np.load(os.path.join(out_dir, "codes2.npy"), mmap_mode="r")
    total_corpus = codes1.shape[0]
    w_first = tm_off // seq
    w_last = min((tm_end + seq - 1) // seq, (total_corpus + seq - 1) // seq)
    max_windows = max(1, n // seq)
    nw = min(w_last - w_first, max_windows)
    ok1 = ok2 = tot = 0
    from exp6_freeze import _fill_windows
    for w0 in range(0, nw, batch_windows):
        wb = min(batch_windows, nw - w0)
        idx = _fill_windows(tokens, fs, total_corpus, w_first + w0, wb, seq)
        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                h = model.forward_hidden(torch.from_numpy(idx).to(device))
            q = F.normalize(h.float(), dim=-1, eps=1e-8)
            a1 = (q @ c1d.T).argmax(dim=-1)
            r = F.normalize(q - c1d[a1], dim=-1, eps=1e-8)
            a2 = (r @ c2d.T).argmax(dim=-1)
        off = (w_first + w0) * seq
        raw1 = codes1[off:off + wb * seq].reshape(wb, seq)
        raw2 = codes2[off:off + wb * seq].reshape(wb, seq)
        gpos = np.arange(off, off + wb * seq).reshape(wb, seq)
        valid = (gpos >= tm_off) & (gpos < tm_end)
        ok1 += int(((a1.cpu().numpy() == raw1) & valid).sum())
        ok2 += int(((a2.cpu().numpy() == raw2) & valid).sum())
        tot += int(valid.sum())
    return {"n": int(tot), "stage1_match": ok1 / max(1, tot), "stage2_match": ok2 / max(1, tot)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=None)
    ap.add_argument("--eval-windows", type=int, default=256)
    ap.add_argument("--calib-windows", type=int, default=256)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify-index", action="store_true")
    ap.add_argument("--verify-n", type=int, default=50000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(args.data, "splits.json"), encoding="utf-8") as f:
        meta = json.load(f)
    tokens = np.memmap(os.path.join(args.data, "tokens.bin"), dtype=np.uint16, mode="r")
    model, cfg, ck = load_model(args.ckpt, device)
    seq = min(cfg["seq_len"], args.seq or cfg["seq_len"])
    fr = load_freeze_bundle(args.freeze)
    d = cfg["d_model"]
    K = fr["K"]
    rank = fr["rank"]
    print(f"[gate] model={args.ckpt} d={d} seq={seq} K={K} rank={rank} device={device}", flush=True)
    E = model.tok_emb.weight.detach().float().cpu()
    # move freeze tensors to device lazily inside compute_info (CPU tensors are fine)

    # ---- calibration info (calib_mem + calib_gen)
    t0 = time.time()
    cal_mem = compute_info(model, tokens, meta["splits"]["calib_mem"], seq, args.calib_windows,
                           fr, E, device, seed=args.seed)
    cal_gen = compute_info(model, tokens, meta["splits"]["calib_gen"], seq, args.calib_windows,
                           fr, E, device, seed=args.seed + 1)
    cat = {}
    for key in ["h", "y", "dh", "idx", "topv", "feats", "nll_base", "nll_c", "nll_global",
                "nll_top1", "nll_uniform", "nll_global_top1", "nll_oracle", "ent", "p1", "margin"]:
        cat[key] = np.concatenate([cal_mem[key], cal_gen[key]], axis=0)
    Wmem, Wgen = cal_mem["n_windows"], cal_gen["n_windows"]
    W = Wmem + Wgen
    rng = np.random.default_rng(args.seed + 5)
    wperm = rng.permutation(W)
    n_val = max(1, int(0.2 * W))
    val_w = np.sort(wperm[:n_val])
    tr_w = np.sort(wperm[n_val:])
    rows_of = lambda ws: [np.arange(w * seq, (w + 1) * seq) for w in ws]
    tr_rows = rows_of(tr_w)
    va_rows = rows_of(val_w)
    feats_train = cat["feats"][np.concatenate(tr_rows)]
    mean = torch.from_numpy(feats_train.mean(axis=0).astype(np.float32))
    std = torch.from_numpy((feats_train.std(axis=0) + 1e-4).astype(np.float32))
    print(f"[gate] calib windows mem={Wmem} gen={Wgen} train={len(tr_w)} val={len(val_w)} "
          f"rows train={sum(len(r) for r in tr_rows):,} val={sum(len(r) for r in va_rows):,} "
          f"info time {time.time()-t0:.0f}s", flush=True)

    # ---- train gate
    torch.manual_seed(args.seed)
    gate = GateMLP(n_feat=cat["feats"].shape[1], hidden=args.hidden, n_out=5).to(device)
    hist = train_gate(gate, cat, mean, std, tr_rows, va_rows, E, args, device)
    print(f"[gate] trained: best_step={hist['best_step']} best_val_nll={hist['best_val_nll']:.4f}", flush=True)

    # ---- entropy threshold from calibration val rows
    va = np.concatenate(va_rows)
    eb = cat["nll_base"][va]
    e1 = cat["nll_c"][va, 0]
    ent = cat["ent"][va]
    best_tau, best_nll = None, float("inf")
    base_nll = float(eb.mean())
    for q in np.linspace(0.50, 0.99, 50):
        tau = float(np.quantile(ent, q))
        nll_v = np.where(ent > tau, e1, eb)
        m = float(nll_v.mean())
        if m < best_nll - 1e-9:
            best_nll, best_tau = m, tau
    # also try always-off (tau=+inf) and always-on (tau=-inf)
    for tau in [float("inf"), float("-inf")]:
        m = float(np.where(ent > tau, e1, eb).mean())
        if m < best_nll - 1e-9:
            best_nll, best_tau = m, tau
    print(f"[gate] calib val base {base_nll:.4f} entropy-router {best_nll:.4f} tau {best_tau:.4f}", flush=True)

    # ---- evaluate test splits
    split_names = ["test_mem", "test_gen"]
    # allow smoke tests with subsets
    results = {"config": {"seq": seq, "K": K, "rank": rank, "d": d, "k": 4,
                          "freeze": args.freeze, "ckpt": args.ckpt},
               "gate": {"best_step": hist["best_step"], "best_val_nll": hist["best_val_nll"],
                        "elapsed_s": hist["elapsed_s"], "history": hist["history"][-8:],
                        "weight_mean": None},
               "calib": {"base_nll_val": base_nll, "entropy_router_nll_val": best_nll,
                         "entropy_tau": best_tau},
               "splits": {}}
    state = {"gate": gate.state_dict(), "mean": mean, "std": std, "args": vars(args)}
    torch.save(state, os.path.join(args.out, "gate.pt"))
    for si, sp in enumerate(split_names):
        t1 = time.time()
        info = compute_info(model, tokens, meta["splits"][sp], seq, args.eval_windows,
                            fr, E, device, seed=args.seed + 10 + si)
        nll, wmean = compute_variants(info, gate, mean, std, fr, E, device,
                                      seed=args.seed + 20 + si, tau=best_tau)
        if results["gate"]["weight_mean"] is None:
            results["gate"]["weight_mean"] = wmean
        summ = summarize_split(sp, nll, seq, args.seed + 30 + si, best_tau)
        summ["elapsed_s"] = round(time.time() - t1, 1)
        results["splits"][sp] = summ
        if sp == "test_mem":
            gvs = {}
            for c in ["global", "top1", "random", "entropy"]:
                b = paired_boot(nll[c], nll["gate"], seq,
                                args.seed + 70 + zlib.crc32(c.encode()) % 1000)
                b["gate_minus_control"] = float(np.mean(nll["gate"]) - np.mean(nll[c]))
                gvs[c] = b
            results["gate_vs_controls_test_mem"] = gvs
        np.savez_compressed(os.path.join(args.out, f"nll_{sp}.npz"),
                            **{k: v.astype(np.float16) for k, v in nll.items()})
        print(f"[eval] {sp}: base_nll {summ['base_nll']:.4f} bpt {summ['base_bpt']:.4f}", flush=True)
        for nm, v in summ["variants"].items():
            print(f"[eval]   {nm:12s} nll {v['nll']:.4f} rel {100*v['rel_vs_base']:+.2f}% "
                  f"gain {v['gain']:+.5f} CI [{v['gain_ci95'][0]:+.5f}, {v['gain_ci95'][1]:+.5f}]",
                  flush=True)

    if args.verify_index:
        t2 = time.time()
        ver = verify_index(model, tokens, meta, args.freeze, fr["c1"], fr["c2"],
                           n=args.verify_n, seq=seq, device=device)
        ver["elapsed_s"] = round(time.time() - t2, 1)
        results["index_integrity"] = ver
        print(f"[verify] {ver}", flush=True)

    # ---- criteria
    def crit(name, ok, detail):
        return {"name": name, "pass": bool(ok), "detail": detail}

    mem = results["splits"]["test_mem"]
    gen = results["splits"]["test_gen"]
    gate_v = mem["variants"]["gate"]
    g_v = gen["variants"]["gate"]
    crits = []
    crits.append(crit("C4_mem_gain>=1%_CI>0",
                      gate_v["rel_vs_base"] <= -0.01 and gate_v["gain_ci95"][0] > 0,
                      {"rel": gate_v["rel_vs_base"], "ci95": gate_v["gain_ci95"]}))
    # criterion 5: gate beats always-on, single-best, matched-random, entropy on test_mem
    # with paired bootstrap CI > 0 (in gain = control - gate convention).
    beats = {}
    req = ["global", "top1", "random", "entropy"]
    gvs = results.get("gate_vs_controls_test_mem", {})
    for c in req:
        gv = mem["variants"][c]
        ci = gvs.get(c, {}).get("ci95", [None, None])
        beats[c] = {"gate_minus_control": gate_v["nll"] - gv["nll"],
                    "control_minus_gate": gv["nll"] - gate_v["nll"],
                    "ci95": ci, "control_nll": gv["nll"]}
    crits.append(crit("C5_gate_beats_controls_test_mem",
                      all(gate_v["nll"] < mem["variants"][c]["nll"]
                          and gvs.get(c, {}).get("ci95", [-1, -1])[0] > 0 for c in req),
                      beats))
    crits.append(crit("C5b_test_gen_harm<=1%", g_v["rel_vs_base"] <= 0.01,
                      {"rel": g_v["rel_vs_base"], "ci95": g_v["gain_ci95"]}))
    ctrl_ok = all(mem["variants"][c]["nll"] > gate_v["nll"] for c in ["wrong", "shuffled", "random"])
    crits.append(crit("C6_controls_worse", ctrl_ok,
                      {c: mem["variants"][c]["nll"] - gate_v["nll"] for c in ["wrong", "shuffled", "random"]}))
    if args.verify_index:
        iv = results["index_integrity"]
        crits.append(crit("C7_index_integrity>=0.999",
                          iv["stage1_match"] >= 0.999 and iv["stage2_match"] >= 0.999, iv))
    results["criteria"] = crits
    with open(os.path.join(args.out, "freeze_eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print("[criteria] " + json.dumps([{ "name": c["name"], "pass": c["pass"]} for c in crits]), flush=True)
    print(f"[gate] done in {time.time()-t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
