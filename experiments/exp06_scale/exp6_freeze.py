"""Exp6 Freeze v3: residual-VQ codes + rank-8 slices (index stage).

Pipeline:
  1. Forward-encode `freeze_fit` (frozen base), sample positions -> cached h/target.
  2. Stage-1 spherical k-means (K1) on L2-normalized queries.
  3. Stage-2 spherical k-means (K2) on normalized residuals -> 2-byte codes (14 bits).
  4. Fit a shared global rank-8 slice, then one rank-8 slice per stage-1 cluster.
  5. Forward-encode the full Freeze corpus and store codes1/codes2 as uint8 arrays.

This module only builds the index + slices. Gate training and evaluation live in
exp6_gate.py / exp6_eval.py.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp6_core import adapter_apply, build_model


def spherical_kmeans(X, K, iters, seed, device, chunk=131072, verbose=True):
    """X: (N, D) float16/float32 (CPU or GPU). Returns centroids (K, D) float32, assign."""
    N = X.size(0)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(N, generator=g)[:K]
    C = X[idx].float().to(device)
    C = F.normalize(C, dim=-1)
    assign = torch.empty(N, dtype=torch.long)
    for it in range(iters):
        for i in range(0, N, chunk):
            xb = X[i:i + chunk].to(device).float()
            assign[i:i + xb.size(0)] = (xb @ C.T).argmax(dim=1).cpu()
        newC = torch.zeros_like(C)
        newC.index_add_(0, assign.to(device), X.to(device).float())
        counts = torch.bincount(assign, minlength=K)
        newC = F.normalize(newC, dim=-1)
        empty = counts == 0
        if empty.any():
            eidx = torch.nonzero(empty, as_tuple=False).squeeze(1).to(device)
            ridx = torch.randint(0, N, (int(empty.sum()),), generator=g)
            newC[eidx] = F.normalize(X[ridx].float(), dim=-1)
        shift = (newC - C).norm(dim=-1).max().item()
        C = newC
        if verbose:
            print(f"[kmeans] iter {it+1}/{iters} shift {shift:.5f} "
                  f"sizes min {int(counts.min())} max {int(counts.max())}", flush=True)
        if shift < 1e-4:
            break
    for i in range(0, N, chunk):
        xb = X[i:i + chunk].to(device).float()
        assign[i:i + xb.size(0)] = (xb @ C.T).argmax(dim=1).cpu()
    return C.cpu(), assign


@torch.no_grad()
def adapter_val_nll(Hva, Yva, win, wout, E, bs=4096):
    tot = 0.0
    for i in range(0, Hva.size(0), bs):
        h2 = adapter_apply(Hva[i:i + bs], win, wout)
        tot += float(F.cross_entropy(h2 @ E.T, Yva[i:i + bs], reduction="sum").item())
    return tot / max(1, Hva.size(0))


@torch.no_grad()
def eval_adapter_batched(H, Y, win, wout, E, bs=4096):
    N = H.size(0)
    b_loss = a_loss = 0.0
    b_corr = a_corr = 0
    for i in range(0, N, bs):
        h = H[i:i + bs]
        y = Y[i:i + bs]
        logits_b = h @ E.T
        b_loss += float(F.cross_entropy(logits_b, y, reduction="sum").item())
        b_corr += int((logits_b.argmax(-1) == y).sum().item())
        h2 = adapter_apply(h, win, wout)
        logits_a = h2 @ E.T
        a_loss += float(F.cross_entropy(logits_a, y, reduction="sum").item())
        a_corr += int((logits_a.argmax(-1) == y).sum().item())
    return {"base_nll": b_loss / N, "adapt_nll": a_loss / N,
            "base_acc": b_corr / N, "adapt_acc": a_corr / N}


def fit_adapter(H, Y, E, rank, steps, batch, lr, wd, seed, val_frac=0.1,
                eval_every=50, log=None, device="cpu"):
    """Fit a residual MLP slice on (H, Y); selects best val-NLL checkpoint."""
    H = H.to(device)
    Y = Y.to(device)
    E = E.to(device)
    N, d = H.shape
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=g)
    n_val = max(1, int(N * val_frac)) if N >= 50 else 0
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    Htr, Ytr = H[tr_idx], Y[tr_idx]
    Hva, Yva = (H[va_idx], Y[va_idx]) if n_val > 0 else (H, Y)
    torch.manual_seed(seed)
    win = nn.Parameter(torch.empty(rank, d, device=device))
    nn.init.xavier_uniform_(win)
    wout = nn.Parameter(torch.zeros(d, rank, device=device))
    opt = torch.optim.AdamW([win, wout], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps),
                                                       eta_min=lr * 0.1)
    n_tr = Htr.size(0)
    best_val = adapter_val_nll(Hva, Yva, win.detach(), wout.detach(), E)
    best_step = 0
    best = (win.detach().clone(), wout.detach().clone())
    for step in range(1, steps + 1):
        b = torch.randint(0, n_tr, (min(batch, n_tr),), generator=g).to(device)
        h2 = adapter_apply(Htr[b], win, wout)
        loss = F.cross_entropy(h2 @ E.T, Ytr[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == steps:
            v = adapter_val_nll(Hva, Yva, win.detach(), wout.detach(), E)
            if v < best_val - 1e-7:
                best_val = v
                best_step = step
                best = (win.detach().clone(), wout.detach().clone())
    win_b, wout_b = best
    with torch.no_grad():
        tr = eval_adapter_batched(Htr, Ytr, win_b, wout_b, E)
        va = eval_adapter_batched(Hva, Yva, win_b, wout_b, E)
    stats = {"n_train": int(n_tr), "n_val": int(n_val), "best_step": int(best_step),
             "train_base_nll": tr["base_nll"], "train_adapt_nll": tr["adapt_nll"],
             "train_base_acc": tr["base_acc"], "train_adapt_acc": tr["adapt_acc"],
             "val_base_nll": va["base_nll"], "val_adapt_nll": va["adapt_nll"],
             "val_base_acc": va["base_acc"], "val_adapt_acc": va["adapt_acc"]}
    if log is not None:
        log.append({"seed": seed, **{k: (float(v) if isinstance(v, float) else int(v))
                                     for k, v in stats.items()}})
    return win_b.cpu(), wout_b.cpu(), stats


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model_from_cfg(cfg)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg, ck


def build_model_from_cfg(cfg):
    cfg2 = {k: v for k, v in cfg.items() if k != "arch"}
    arch = cfg.get("arch", "v3")
    if arch == "v4_mole":
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from exp7_core import AnthraciteV4
        return AnthraciteV4(**cfg2)
    if "n_layers" in cfg2:
        try:
            from exp7_core import StandardTransformer
        except ImportError:
            from exp6_core import StandardTransformer
        return StandardTransformer(**cfg2)
    try:
        from exp7_core import GrowableAnthraciteV3
    except ImportError:
        from exp6_core import GrowableAnthraciteV3
    return GrowableAnthraciteV3(**cfg2)


def _fill_windows(tokens, start, n_tokens, w0, wb, seq):
    idx = np.zeros((wb, seq), dtype=np.int64)
    for j in range(wb):
        off = start + (w0 + j) * seq
        n_take = max(0, min(seq, n_tokens - (w0 + j) * seq))
        if n_take > 0:
            idx[j, :n_take] = tokens[off:off + n_take]
    return idx


@torch.no_grad()
def encode_sample(model, tokens, split, seq, n_samples, out_dir, seed=0,
                  sample_prob=0.25, batch_windows=16, device="cuda", log_every=200):
    """Sample positions from a split; cache hidden states (fp16) and targets."""
    d = model.cfg["d_model"]
    chunk = 64
    n_chunks = split["tokens"] // chunk
    rng = np.random.default_rng(seed + 7)
    mask = rng.random(n_chunks) < sample_prob
    pos = rng.integers(0, chunk, size=n_chunks)
    # cap the number of sampled positions
    idxs = np.nonzero(mask)[0]
    if len(idxs) > n_samples:
        keep = rng.choice(len(idxs), size=n_samples, replace=False)
        idxs = np.sort(idxs[keep])
    n_sel = len(idxs)
    h_path = os.path.join(out_dir, "sample_h.npy")
    H = np.lib.format.open_memmap(h_path, mode="w+", dtype=np.float16, shape=(n_sel, d))
    Y = np.zeros(n_sel, dtype=np.uint16)
    sel = set(idxs.tolist())
    n_done = 0
    n_windows = math.ceil(split["tokens"] / seq)
    t0 = time.time()
    for w0 in range(0, n_windows, batch_windows):
        wb = min(batch_windows, n_windows - w0)
        idx = _fill_windows(tokens, split["start"], split["tokens"], w0, wb, seq)
        x = torch.from_numpy(idx).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            h = model.forward_hidden(x)
        cps = seq // chunk
        for j in range(wb):
            c0 = (w0 + j) * cps
            for cc in range(cps):
                gc = c0 + cc
                if gc in sel:
                    H[n_done] = h[j, cc * chunk + int(pos[gc])].float().cpu().numpy()
                    gpos = split["start"] + gc * chunk + int(pos[gc])
                    Y[n_done] = np.asarray(tokens[gpos + 1], dtype=np.uint16)
                    n_done += 1
        if log_every and (w0 // batch_windows) % log_every == 0 and w0 > 0:
            el = time.time() - t0
            done_tok = (w0 + wb) * seq
            print(f"[sample] {done_tok:,}/{split['tokens']:,} tok "
                  f"{done_tok/el:,.0f} tok/s samples {n_done:,}/{n_sel:,} "
                  f"elapsed {el:.0f}s", flush=True)
    H.flush()
    np.save(os.path.join(out_dir, "sample_y.npy"), Y)
    print(f"[sample] done {n_done:,} samples in {time.time()-t0:.1f}s", flush=True)
    return h_path, os.path.join(out_dir, "sample_y.npy"), n_done


@torch.no_grad()
def encode_codes(model, tokens, split, seq, c1, c2, out_dir, batch_windows=16,
                 device="cuda", log_every=200):
    """Encode every position in a split into stage-1/stage-2 codes."""
    n = split["tokens"]
    codes1 = np.lib.format.open_memmap(os.path.join(out_dir, "codes1.npy"), mode="w+",
                                       dtype=np.uint8, shape=(n,))
    codes2 = np.lib.format.open_memmap(os.path.join(out_dir, "codes2.npy"), mode="w+",
                                       dtype=np.uint8, shape=(n,))
    c1 = c1.to(device).float()
    c2 = c2.to(device).float()
    n_windows = math.ceil(n / seq)
    t0 = time.time()
    for w0 in range(0, n_windows, batch_windows):
        wb = min(batch_windows, n_windows - w0)
        idx = _fill_windows(tokens, split["start"], n, w0, wb, seq)
        x = torch.from_numpy(idx).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            h = model.forward_hidden(x)
        q = F.normalize(h.float(), dim=-1)
        a1 = (q @ c1.T).argmax(dim=-1)
        r = F.normalize(q - c1[a1], dim=-1)
        a2 = (r @ c2.T).argmax(dim=-1)
        flat1 = a1.reshape(-1).cpu().numpy().astype(np.uint8)
        flat2 = a2.reshape(-1).cpu().numpy().astype(np.uint8)
        valid = min(wb * seq, n - w0 * seq)
        codes1[w0 * seq:w0 * seq + valid] = flat1[:valid]
        codes2[w0 * seq:w0 * seq + valid] = flat2[:valid]
        if log_every and (w0 // batch_windows) % log_every == 0 and w0 > 0:
            el = time.time() - t0
            done = min(n, (w0 + wb) * seq)
            print(f"[codes] {done:,}/{n:,} tok {done/el:,.0f} tok/s "
                  f"elapsed {el:.0f}s", flush=True)
    codes1.flush()
    codes2.flush()
    print(f"[codes] done {n:,} positions in {time.time()-t0:.1f}s", flush=True)
    return os.path.join(out_dir, "codes1.npy"), os.path.join(out_dir, "codes2.npy")


def stage_index(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.data, "splits.json"), encoding="utf-8") as f:
        meta = json.load(f)
    tokens = np.memmap(os.path.join(args.data, "tokens.bin"), dtype=np.uint16, mode="r")
    model, cfg, ck = load_model(args.ckpt, device)
    seq = min(cfg["seq_len"], args.seq or cfg["seq_len"])
    d = cfg["d_model"]
    print(f"[index] model={args.ckpt} d={d} seq={seq} device={device}", flush=True)

    t0 = time.time()
    h_path, y_path, n_samples = encode_sample(
        model, tokens, meta["splits"]["freeze_fit"], seq, args.samples, args.out,
        seed=args.seed, sample_prob=args.sample_prob, batch_windows=args.batch_windows,
        device=device)
    H = np.load(h_path, mmap_mode="r")
    Y = np.load(y_path)
    H_t = torch.from_numpy(np.array(H, dtype=np.float32))
    H_t = F.normalize(H_t, dim=-1)
    print(f"[index] sample-encode {time.time()-t0:.1f}s n={n_samples:,}", flush=True)

    t1 = time.time()
    C1, a1 = spherical_kmeans(H_t.to(device), args.k1, args.kmeans_iters, args.seed, device)
    print(f"[index] stage1 kmeans {time.time()-t1:.1f}s", flush=True)

    # residuals for stage 2
    R = H_t - C1[a1]
    R = F.normalize(R, dim=-1)
    t2 = time.time()
    C2, a2 = spherical_kmeans(R.to(device), args.k2, args.kmeans_iters, args.seed + 1, device)
    print(f"[index] stage2 kmeans {time.time()-t2:.1f}s", flush=True)
    torch.save({"c1": C1, "c2": C2, "k1": args.k1, "k2": args.k2},
               os.path.join(args.out, "centroids.pt"))

    # fit shared global slice and per-cluster slices on the *raw* frozen hidden
    # states, so each slice's delta is directly comparable and gating can sum
    # them independently; the global slice is a separate control (global_gate).
    E = model.tok_emb.weight.detach().cpu()
    logs = []
    t3 = time.time()
    Hraw = torch.from_numpy(np.array(H, dtype=np.float32))
    Yraw = torch.from_numpy(Y.astype(np.int64))
    gwin, gwout, gstats = fit_adapter(
        Hraw, Yraw, E,
        args.rank, args.slice_steps, args.slice_batch, args.slice_lr, args.slice_wd,
        args.seed + 11, eval_every=args.slice_eval_every, log=logs, device=device)
    print(f"[index] global slice: {gstats}", flush=True)
    experts = {"global": {"win": gwin, "wout": gwout, "stats": gstats}}
    for c in range(args.k1):
        idx = np.nonzero(a1.numpy() == c)[0]
        if len(idx) < args.min_slice_samples:
            continue
        if len(idx) > args.max_slice_samples:
            idx = np.random.default_rng(args.seed + c).choice(
                idx, args.max_slice_samples, replace=False)
        win, wout, st = fit_adapter(
            Hraw[idx], Yraw[idx], E,
            args.rank, args.slice_steps, args.slice_batch, args.slice_lr,
            args.slice_wd, args.seed + 100 + c, eval_every=args.slice_eval_every,
            log=logs, device=device)
        experts[str(c)] = {"win": win, "wout": wout, "stats": st}
        if c % 10 == 0:
            print(f"[index] cluster {c}/{args.k1} n={len(idx)} "
                  f"val_base {st['val_base_nll']:.4f} val_adapt {st['val_adapt_nll']:.4f}",
                  flush=True)
    torch.save(experts, os.path.join(args.out, "experts.pt"))
    print(f"[index] slices done in {time.time()-t3:.1f}s "
          f"trained={sum(1 for k in experts if k != 'global')}/{args.k1}", flush=True)

    # encode full freeze corpus (freeze_fit + calib_mem + test_mem)
    corpus_start = meta["splits"]["freeze_fit"]["start"]
    corpus_tokens = (meta["splits"]["test_mem"]["start"] + meta["splits"]["test_mem"]["tokens"]
                     - corpus_start)
    corpus = {"start": corpus_start, "tokens": corpus_tokens}
    t4 = time.time()
    encode_codes(model, tokens, corpus, seq, C1, C2, args.out,
                 batch_windows=args.batch_windows, device=device)
    print(f"[index] full corpus codes {time.time()-t4:.1f}s", flush=True)

    freeze_meta = {
        "checkpoint": args.ckpt, "d_model": d, "seq_len": seq,
        "n_samples": int(n_samples), "k1": args.k1, "k2": args.k2,
        "rank": args.rank, "slice_steps": args.slice_steps,
        "corpus_start": int(corpus_start), "corpus_tokens": int(corpus_tokens),
        "bits_per_token": 14, "bytes_per_token": 2,
        "trained_slices": int(sum(1 for k in experts if k != "global")),
        "elapsed_s": round(time.time() - t0, 1),
        "slices": logs,
    }
    with open(os.path.join(args.out, "freeze_meta.json"), "w", encoding="utf-8") as f:
        json.dump(freeze_meta, f, indent=1)
    print(f"[index] done in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=None)
    ap.add_argument("--samples", type=int, default=1_000_000)
    ap.add_argument("--sample-prob", type=float, default=0.25)
    ap.add_argument("--k1", type=int, default=128)
    ap.add_argument("--k2", type=int, default=128)
    ap.add_argument("--kmeans-iters", type=int, default=15)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--slice-steps", type=int, default=300)
    ap.add_argument("--slice-batch", type=int, default=512)
    ap.add_argument("--slice-lr", type=float, default=1e-2)
    ap.add_argument("--slice-wd", type=float, default=1e-4)
    ap.add_argument("--slice-eval-every", type=int, default=50)
    ap.add_argument("--min-slice-samples", type=int, default=200)
    ap.add_argument("--max-slice-samples", type=int, default=20_000)
    ap.add_argument("--batch-windows", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    stage_index(args)


if __name__ == "__main__":
    main()
