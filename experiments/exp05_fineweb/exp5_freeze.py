"""Exp5 freeze stage: vector-quantized Freeze memory over 100M tokens.

Pipeline (all on the trained frozen base; no base updates):
  1. Forward-encode freeze_fit (90M tokens, no grad). Sample one position per 64-token chunk
     with p=0.8 -> cached hidden states h and next-token targets.
  2. Spherical k-means on the sampled L2-normalized position queries -> K codebook centroids.
  3. Fit one rank-r residual expert slice per centroid on that centroid's sampled positions
     (freeze_fit only; calib_mem/test_mem are never used to fit slices).
  4. Forward-encode the full 100M-token Freeze corpus (no grad) and store every position's
     nearest-centroid code as one uint8 (100,000,000 bytes = 100 MB) + the 64-entry codebook.
     This code array IS the compressed Freeze memory of 100M token positions.
"""
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp5_core import adapter_apply


def spherical_kmeans(X, K, iters, seed, device):
    """X: (N, D) float32 normalized on device. Returns centroids (K, D), assign (N,) long."""
    N = X.size(0)
    g = torch.Generator().manual_seed(seed)  # CPU generator (used for CPU RNG only)
    idx = torch.randperm(N, generator=g)[:K].to(device)
    C = X[idx].clone()
    assign = torch.empty(N, dtype=torch.long, device=device)
    chunk = 131072
    for it in range(iters):
        for i in range(0, N, chunk):
            xb = X[i:i + chunk]
            assign[i:i + xb.size(0)] = (xb @ C.T).argmax(dim=1)
        newC = torch.zeros_like(C)
        newC.index_add_(0, assign, X)
        counts = torch.bincount(assign, minlength=K)
        newC = newC / newC.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        empty = counts == 0
        if empty.any():
            ridx = torch.randint(0, N, (int(empty.sum()),), generator=g).to(device)
            newC[empty] = X[ridx]
        shift = (newC - C).norm(dim=-1).max().item()
        C = newC
        print(f"[kmeans] iter {it+1}/{iters} shift {shift:.5f} sizes min {int(counts.min())} max {int(counts.max())}", flush=True)
        if shift < 1e-4:
            break
    for i in range(0, N, chunk):
        xb = X[i:i + chunk]
        assign[i:i + xb.size(0)] = (xb @ C.T).argmax(dim=1)
    return C, assign


@torch.no_grad()
def eval_adapter_batched(H, Y, win, wout, E, bs=4096):
    """Return dict: base_nll, adapt_nll, base_acc, adapt_acc on all rows of H/Y."""
    N = H.size(0)
    b_loss, a_loss, b_corr, a_corr = 0.0, 0.0, 0, 0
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


@torch.no_grad()
def adapter_val_nll(Hva, Yva, win, wout, E, bs=4096):
    tot = 0.0
    for i in range(0, Hva.size(0), bs):
        h2 = adapter_apply(Hva[i:i + bs], win, wout)
        tot += float(F.cross_entropy(h2 @ E.T, Yva[i:i + bs], reduction="sum").item())
    return tot / Hva.size(0)


def fit_adapter(H, Y, E, rank, steps, batch, lr, wd, seed, val_frac=0.1, eval_every=50, log=None):
    """Fit a residual MLP slice on (H, Y). Selects the best validation-NLL checkpoint."""
    device = H.device
    N, d = H.shape
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=g).to(device)
    n_val = max(1, int(N * val_frac)) if N >= 50 else 0
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    Htr, Ytr = H[tr_idx], Y[tr_idx]
    Hva, Yva = (H[va_idx], Y[va_idx]) if n_val > 0 else (H, Y)
    torch.manual_seed(seed)
    win = nn.Parameter(torch.empty(rank, d, device=device))
    nn.init.xavier_uniform_(win)
    wout = nn.Parameter(torch.zeros(d, rank, device=device))
    opt = torch.optim.AdamW([win, wout], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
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
        log.append({"seed": seed, **{k: (float(v) if isinstance(v, float) else int(v)) for k, v in stats.items()}})
    return win_b.cpu(), wout_b.cpu(), stats


@torch.no_grad()
def _fill_window_batch(tokens, start, total, w0, wb, seq):
    idx = np.zeros((wb, seq), dtype=np.int64)
    for j in range(wb):
        off = start + (w0 + j) * seq
        n_take = max(0, min(seq, total - (w0 + j) * seq))
        if n_take > 0:
            idx[j, :n_take] = tokens[off:off + n_take]
    return idx


def stage_freeze(paths, cfg, profile):
    from exp5_run import load_base_model, seed_all
    seed_all(cfg["seed"])
    device = "cuda"
    t_start = time.time()
    with open(os.path.join(paths["data"], "splits.json"), encoding="utf-8") as f:
        meta = json.load(f)
    splits = meta["splits"]
    tokens = np.memmap(os.path.join(paths["data"], "tokens.bin"), dtype=np.uint16, mode="r")
    model, _ = load_base_model(paths, cfg, device)
    model.eval()
    seq = cfg["seq_len"]
    chunk = cfg["chunk"]
    d = model.cfg["d_model"]
    cps = seq // chunk
    assert seq % chunk == 0
    fs = splits["freeze_fit"]["start"]
    fit_n = splits["freeze_fit"]["tokens"]
    fe = splits["test_mem"]["end"]  # Freeze corpus = freeze_fit + calib_mem + test_mem
    freeze_total = fe - fs
    n_chunks_fit = fit_n // chunk
    assert splits["freeze_fit"]["start"] == splits["train"]["end"]
    assert splits["test_mem"]["end"] == splits["calib_gen"]["start"]
    assert fit_n % chunk == 0 and freeze_total % chunk == 0, (fit_n, freeze_total)
    n_positions = freeze_total
    print(f"[freeze] corpus {fs:,}..{fe:,} ({freeze_total:,} tokens/positions); fit={fit_n:,}; "
          f"key_dim={d}; K={cfg['n_experts']}; rank={cfg['expert_rank']}; sample_prob={cfg['sample_prob']}", flush=True)

    art = paths["artifacts"]
    smp_h_path = os.path.join(art, "sample_h.npy")
    smp_h = np.lib.format.open_memmap(smp_h_path, mode="w+", dtype=np.float16, shape=(n_chunks_fit, d))
    smp_y = np.zeros(n_chunks_fit, dtype=np.uint16)

    rng = np.random.default_rng(cfg["seed"] + 7)
    sample_mask = rng.random(n_chunks_fit) < cfg["sample_prob"]
    sample_pos = rng.integers(0, chunk, size=n_chunks_fit)
    n_samples = 0
    B = cfg["frz_batch_windows"]

    # ---------------- 1) forward-encode freeze_fit and keep sampled positions
    t_enc1 = time.time()
    n_fit_windows = math.ceil(fit_n / seq)
    with torch.no_grad():
        for w0 in range(0, n_fit_windows, B):
            wb = min(B, n_fit_windows - w0)
            idx = _fill_window_batch(tokens, fs, fit_n, w0, wb, seq)
            idx_t = torch.from_numpy(idx).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                h = model.forward_hidden(idx_t)  # (wb, seq, d) fp16
            sel_chunks = []
            for j in range(wb):
                c0 = (w0 + j) * cps
                for cc in range(cps):
                    gc = c0 + cc
                    if gc < n_chunks_fit and sample_mask[gc]:
                        sel_chunks.append(gc)
            if sel_chunks:
                gc_arr = np.asarray(sel_chunks, dtype=np.int64)
                rel = gc_arr - w0 * cps
                b_idx = torch.from_numpy(rel // cps).to(device)
                t_idx = torch.from_numpy((rel % cps) * chunk + sample_pos[gc_arr]).to(device)
                nsel = len(sel_chunks)
                smp_h[n_samples:n_samples + nsel] = h[b_idx, t_idx].cpu().numpy()
                gpos = fs + gc_arr * chunk + sample_pos[gc_arr]
                smp_y[n_samples:n_samples + nsel] = np.asarray(tokens[gpos + 1], dtype=np.uint16)
                n_samples += nsel
            if (w0 // B) % 4000 == 0 and w0 > 0:
                el = time.time() - t_enc1
                done = w0 + wb
                print(f"[freeze] sample-encode window {done:,}/{n_fit_windows:,} ({100*done/n_fit_windows:.1f}%) "
                      f"samples {n_samples:,} tok/s {done*seq/el:,.0f} elapsed {el:.0f}s", flush=True)
    smp_h.flush()
    t_enc1 = time.time() - t_enc1
    print(f"[freeze] sample-encode done in {t_enc1:.1f}s; n_samples={n_samples:,} of {n_chunks_fit:,} fit chunks", flush=True)

    # ---------------- 2) k-means on sampled position queries
    t_km = time.time()
    X = torch.from_numpy(np.asarray(smp_h[:n_samples]).astype(np.float32)).to(device)
    X = F.normalize(X, dim=-1, eps=1e-8)
    C, assign = spherical_kmeans(X, cfg["n_experts"], cfg["kmeans_iters"], cfg["seed"] + 11, device)
    del X
    K = cfg["n_experts"]
    assign_np = assign.cpu().numpy()
    sample_counts = np.bincount(assign_np, minlength=K)
    centroids = C.cpu().float()
    torch.save({"centroids": centroids, "n_experts": K, "key_dim": d, "sample_counts": sample_counts.tolist(),
                "corpus_start": fs, "corpus_end": fe, "fit_tokens": fit_n},
               os.path.join(art, "centroids.pt"))
    t_km = time.time() - t_km
    print(f"[freeze] kmeans on {n_samples:,} position queries done in {t_km:.1f}s; "
          f"sizes min {sample_counts.min()} max {sample_counts.max()} median {int(np.median(sample_counts))}", flush=True)

    # ---------------- 3) fit expert slices on sampled positions of each centroid (freeze_fit only)
    t_fit = time.time()
    smp_y_use = smp_y[:n_samples].astype(np.int64)
    E = model.tok_emb.weight.detach().float().to(device)
    rank = cfg["expert_rank"]
    W_in = torch.zeros(K, rank, d)
    W_out = torch.zeros(K, d, rank)
    trained = torch.zeros(K, dtype=torch.bool)
    fit_stats = []
    fit_logs = []
    rg = np.random.default_rng(cfg["seed"] + 21)
    for c in range(K):
        idx = np.where(assign_np == c)[0]
        stats = {"cluster": c, "n_avail": int(len(idx))}
        if len(idx) >= 100:
            if len(idx) > cfg["max_expert_samples"]:
                idx = rg.choice(idx, cfg["max_expert_samples"], replace=False)
            H = torch.from_numpy(np.asarray(smp_h[idx]).astype(np.float32)).to(device)
            Y = torch.from_numpy(smp_y_use[idx]).to(device)
            Win, Wout, st = fit_adapter(H, Y, E, rank, cfg["expert_steps"], cfg["expert_batch"],
                                        cfg["expert_lr"], cfg["expert_wd"], cfg["seed"] + 100 + c,
                                        eval_every=cfg["expert_eval_every"], log=fit_logs)
            W_in[c] = Win
            W_out[c] = Wout
            is_trained = bool(st["best_step"] > 0)
            trained[c] = is_trained
            stats.update(st)
            stats["trained"] = is_trained
            del H, Y
        fit_stats.append(stats)
        if c % 8 == 0 or c == K - 1:
            ok = [s for s in fit_stats if s.get("n_train")]
            mb = float(np.mean([s["val_base_nll"] for s in ok])) if ok else float("nan")
            ma = float(np.mean([s["val_adapt_nll"] for s in ok])) if ok else float("nan")
            print(f"[freeze] fit expert {c+1}/{K} (trained {int(trained.sum())}) n={stats.get('n_train','-')} "
                  f"val_nll mean base {mb:.3f} -> adapt {ma:.3f} elapsed {time.time()-t_fit:.0f}s", flush=True)

    # global adapter baseline (single slice for all positions)
    n_g = min(cfg["global_samples"], n_samples)
    gidx = rg.choice(n_samples, n_g, replace=False)
    Hg = torch.from_numpy(np.asarray(smp_h[gidx]).astype(np.float32)).to(device)
    Yg = torch.from_numpy(smp_y_use[gidx]).to(device)
    gWin, gWout, gstats = fit_adapter(Hg, Yg, E, rank, cfg["global_steps"], cfg["expert_batch"],
                                      cfg["expert_lr"], cfg["expert_wd"], cfg["seed"] + 999,
                                      eval_every=cfg["expert_eval_every"], log=fit_logs)
    print(f"[freeze] global adapter: train base_nll {gstats['train_base_nll']:.3f} -> adapt {gstats['train_adapt_nll']:.3f}; "
          f"val base {gstats['val_base_nll']:.3f} -> adapt {gstats['val_adapt_nll']:.3f} (best step {gstats['best_step']})", flush=True)
    t_fit = time.time() - t_fit
    torch.save({"W_in": W_in, "W_out": W_out, "trained": trained, "rank": rank, "n_experts": K,
                "global_W_in": gWin, "global_W_out": gWout, "global_stats": gstats,
                "fit_stats": fit_stats}, os.path.join(art, "experts.pt"))

    # ---------------- 4) encode ALL 100M Freeze positions -> 1-byte codeword indices
    t_codes = time.time()
    codes_path = os.path.join(art, "codes.npy")
    codes = np.lib.format.open_memmap(codes_path, mode="w+", dtype=np.uint8, shape=(n_positions,))
    code_counts = np.zeros(K, dtype=np.int64)
    n_all_windows = math.ceil(n_positions / seq)
    Bc = cfg["frz_batch_windows"]
    Cg = centroids.to(device)
    with torch.no_grad():
        for w0 in range(0, n_all_windows, Bc):
            wb = min(Bc, n_all_windows - w0)
            idx = _fill_window_batch(tokens, fs, freeze_total, w0, wb, seq)
            idx_t = torch.from_numpy(idx).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                h = model.forward_hidden(idx_t)
            q = model.query(h).reshape(-1, d)
            pos0 = w0 * seq
            cnt = min(wb * seq, n_positions - pos0)
            step = 32768
            for s in range(0, cnt, step):
                qc = q[s:min(s + step, cnt)]
                cc = (qc @ Cg.T).argmax(dim=-1).to(torch.uint8).cpu().numpy()
                codes[pos0 + s:pos0 + s + len(cc)] = cc
                code_counts += np.bincount(cc, minlength=K)
            if (w0 // Bc) % 2000 == 0 and w0 > 0:
                el = time.time() - t_codes
                done = w0 + wb
                print(f"[freeze] code-encode window {done:,}/{n_all_windows:,} ({100*done/n_all_windows:.1f}%) "
                      f"tok/s {done*seq/el:,.0f} elapsed {el:.0f}s eta {(n_all_windows-done)*el/done:.0f}s", flush=True)
    codes.flush()
    assert int(code_counts.sum()) == n_positions, (code_counts.sum(), n_positions)
    t_codes = time.time() - t_codes
    print(f"[freeze] wrote {n_positions:,} uint8 codes ({n_positions/1e6:.1f} MB) in {t_codes:.1f}s; "
          f"code sizes min {int(code_counts.min())} max {int(code_counts.max())} median {int(np.median(code_counts))}", flush=True)

    fm = {
        "profile": profile, "n_positions_total": int(n_positions), "n_fit_tokens": int(fit_n),
        "n_samples": int(n_samples), "sample_prob": cfg["sample_prob"], "sample_chunk": chunk,
        "key_dim": d, "code_dtype": "uint8", "code_store_bytes": int(n_positions),
        "codebook_bytes": int(K * d * 4), "total_index_bytes": int(n_positions + K * d * 4),
        "bits_per_token": round(8.0 * (n_positions + K * d * 4) / n_positions, 3),
        "expert_rank": rank, "slice_params": 2 * rank * d, "n_experts": K,
        "trained_experts": int(trained.sum()), "cluster_sizes": code_counts.tolist(),
        "sample_cluster_sizes": sample_counts.tolist(),
        "fit_stats": fit_stats, "global_stats": gstats,
        "times_s": {"encode_sample": round(t_enc1, 1), "kmeans": round(t_km, 1),
                    "fit": round(t_fit, 1), "encode_codes": round(t_codes, 1)},
        "elapsed_s": round(time.time() - t_start, 1),
    }
    with open(os.path.join(art, "freeze_meta.json"), "w", encoding="utf-8") as f:
        json.dump(fm, f, indent=1)
    with open(os.path.join(art, "fit_logs.json"), "w", encoding="utf-8") as f:
        json.dump(fit_logs, f, indent=1)
    print(f"[freeze] done in {fm['elapsed_s']}s; trained {int(trained.sum())}/{K} experts; saved artifacts", flush=True)
