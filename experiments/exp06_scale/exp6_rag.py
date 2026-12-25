"""Leak-free RAG prompt baseline vs Freeze v3 gate on identical test windows.

RAG: TF-IDF (unigram, token-id) sparse index over freeze_fit chunks (chunk=44 tokens).
For each test query window (ctx=256 tokens + target=64 tokens) retrieve top-4 chunks
from the disjoint freeze_fit-only index, prepend them (+EOS each) to the context, and
score the target tokens. Freeze gate uses the same context/target and applies learned
slices at the target positions.

Reports paired NLL gains with bootstrap CIs, index sizes, and batched CPU latency.

Usage:
  python exp6_rag.py --data ./data_cpu --ckpt ./runs/nano/final.pt --freeze ./freeze_nano \
      --gate ./results/freeze_eval_nano/gate.pt --out ./results/rag_vs_freeze --queries 128
"""
import argparse
import json
import math
import os
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse

from exp6_freeze import load_model
from exp6_gate import load_freeze_bundle, GateMLP, gate_nll_from_hidden

EOS_ID = 1


def build_tfidf_index(tokens, split, V, chunk=44):
    n = split["tokens"]
    M = n // chunk
    mat = np.asarray(tokens[split["start"]:split["start"] + M * chunk], dtype=np.int64).reshape(M, chunk)
    rows = np.repeat(np.arange(M, dtype=np.int64), chunk)
    cols = mat.reshape(-1)
    X = sparse.csr_matrix((np.ones(M * chunk, dtype=np.float32), (rows, cols)), shape=(M, V))
    df = np.asarray((X > 0).sum(axis=0)).ravel().astype(np.float32)
    idf = (np.log((M + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)
    X.data = X.data * idf[X.indices]
    sq = np.asarray(X.multiply(X).sum(axis=1)).ravel()
    inv = 1.0 / np.maximum(np.sqrt(sq), 1e-9)
    X = (sparse.diags(inv.astype(np.float32)) @ X).tocsr()
    chunk_ids = mat.astype(np.uint16)
    size_bytes = int(X.data.nbytes + X.indices.nbytes + X.indptr.nbytes + chunk_ids.nbytes + idf.nbytes)
    return {"X": X, "chunk_ids": chunk_ids, "idf": idf, "M": M, "chunk": chunk, "size_bytes": size_bytes}


def query_matrix(ctxs, idf, V):
    """ctxs: (B, L) int array -> L2-normalized TF-IDF rows (B, V)."""
    B, L = ctxs.shape
    Q = np.zeros((B, V), dtype=np.float32)
    rows = np.repeat(np.arange(B), L)
    np.add.at(Q, (rows, ctxs.reshape(-1)), 1.0)
    Q *= idf
    n = np.linalg.norm(Q, axis=1, keepdims=True)
    return Q / np.maximum(n, 1e-9)


def boot_ci(a, b, seed, n_boot=1000):
    """Paired bootstrap over queries of mean(a - b). Positive => b better (lower NLL)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    return {"mean_gain": float(d.mean()), "ci95": [float(np.percentile(means, 2.5)),
                                                   float(np.percentile(means, 97.5))],
            "n": int(n), "n_boot": int(n_boot)}


@torch.no_grad()
def eval_split(name, model, gate_info, meta, tokens, idx, fr, E, device, args, seq):
    split = meta["splits"][name]
    V = model.cfg["vocab_size"]
    ctx = args.ctx
    tgt = args.target
    k = args.topk
    chunk = args.chunk
    max_ctx = min(ctx, seq - k * (chunk + 1) - tgt)
    assert max_ctx >= 16, (max_ctx, seq)
    ctx_use = max_ctx
    max_start = split["tokens"] - (ctx_use + tgt)
    if max_start < 1:
        raise RuntimeError(f"split {name} too small")
    nq = min(args.queries, max_start)
    starts = np.unique(np.linspace(0, max_start - 1, nq).astype(np.int64))
    nq = len(starts)
    ctx_arr = np.stack([np.asarray(tokens[split["start"] + s:split["start"] + s + ctx_use]) for s in starts]).astype(np.int64)
    tgt_arr = np.stack([np.asarray(tokens[split["start"] + s + ctx_use:split["start"] + s + ctx_use + tgt]) for s in starts]).astype(np.int64)
    E = E.to(device)
    gate, mean, std = gate_info
    nll_base = np.empty((nq, tgt), dtype=np.float32)
    nll_gate = np.empty((nq, tgt), dtype=np.float32)
    nll_rag = np.empty((nq, tgt), dtype=np.float32)
    t_base = t_gate = t_ret = t_rag = 0.0
    B = args.batch
    for q0 in range(0, nq, B):
        qb = min(B, nq - q0)
        c = torch.from_numpy(ctx_arr[q0:q0 + qb]).to(device)
        t = torch.from_numpy(tgt_arr[q0:q0 + qb]).to(device)
        ids = torch.cat([c, t], dim=1)
        x = ids[:, :-1]
        y = ids[:, 1:]
        t0 = time.perf_counter()
        h_all = model.forward_hidden(x)
        logits = h_all @ E.T
        nb = F.cross_entropy(logits[:, ctx_use - 1:ctx_use - 1 + tgt].reshape(-1, V),
                             y[:, ctx_use - 1:ctx_use - 1 + tgt].reshape(-1), reduction="none").reshape(qb, tgt)
        t1 = time.perf_counter()
        # Freeze gate on target positions
        ht = h_all[:, ctx_use - 1:ctx_use - 1 + tgt].reshape(-1, h_all.size(-1))
        yt = y[:, ctx_use - 1:ctx_use - 1 + tgt].reshape(-1)
        gi = gate_nll_from_hidden(ht, yt, fr, E, gate, mean, std, device, k=4, diag=False)
        t2 = time.perf_counter()
        ng = gi["nll_gate"].reshape(qb, tgt)
        # RAG retrieval + prompt build (batched sparse matmul, fair latency)
        t_ret0 = time.perf_counter()
        Q = query_matrix(ctx_arr[q0:q0 + qb], idx["idf"], idx["idf"].shape[0])
        S = idx["X"] @ Q.T  # (M, qb) dense
        if k < idx["M"]:
            top = np.argpartition(-S, kth=k - 1, axis=0)[:k]  # (k, qb)
        else:
            top = np.argsort(-S, axis=0)[:k]
        order = np.argsort(-np.take_along_axis(S, top, axis=0), axis=0)
        top = np.take_along_axis(top, order, axis=0)
        prompts = []
        for i in range(qb):
            parts = []
            for ci in top[:, i]:
                parts.extend(idx["chunk_ids"][ci].tolist())
                parts.append(EOS_ID)
            parts.extend(ctx_arr[q0 + i].tolist())
            prompts.append(parts)
        P = len(prompts[0])
        pr = torch.tensor(prompts, dtype=torch.long, device=device)
        # pr already contains k*chunk retrieved tokens + EOS + ctx_use context tokens.
        # Do NOT re-append c (context) - that caused a doubled-context / seq-len overflow.
        # P = k*(chunk+1) + ctx_use  →  logit for t[0] is at index P-1.
        rin = torch.cat([pr, t[:, :-1]], dim=1)
        t3 = time.perf_counter()
        lr_ = model(rin).float()
        nr = F.cross_entropy(lr_[:, P - 1:P - 1 + tgt].reshape(-1, V), t.reshape(-1),
                             reduction="none").reshape(qb, tgt)
        t4 = time.perf_counter()
        nll_base[q0:q0 + qb] = nb.cpu().numpy()
        nll_gate[q0:q0 + qb] = ng.cpu().numpy()
        nll_rag[q0:q0 + qb] = nr.cpu().numpy()
        t_base += t1 - t0
        t_gate += t2 - t1
        t_ret += t3 - t_ret0
        t_rag += t4 - t3
    mb = nll_base.mean(axis=1).astype(np.float64)
    mg = nll_gate.mean(axis=1).astype(np.float64)
    mr = nll_rag.mean(axis=1).astype(np.float64)
    res = {
        "split": name, "n_queries": int(nq), "ctx": int(ctx_use), "target": int(tgt),
        "topk": int(k), "chunk": int(chunk),
        "nll_base": float(mb.mean()), "nll_rag": float(mr.mean()),
        "nll_freeze_gate": float(mg.mean()),
        "rag_gain_vs_base": boot_ci(mb, mr, 11),
        "freeze_gain_vs_base": boot_ci(mb, mg, 12),
        "freeze_minus_rag": boot_ci(mr, mg, 13),
        "ms_per_query": {"base_forward": 1000 * t_base / nq,
                         "freeze_gate": 1000 * t_gate / nq,
                         "rag_retrieval": 1000 * t_ret / nq,
                         "rag_forward": 1000 * t_rag / nq,
                         "rag_total": 1000 * (t_ret + t_rag) / nq,
                         "freeze_total": 1000 * (t_base + t_gate) / nq},
    }
    return res, {"base": nll_base, "gate": nll_gate, "rag": nll_rag}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="test_mem,test_gen")
    ap.add_argument("--queries", type=int, default=128)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--target", type=int, default=64)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=44)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(args.data, "splits.json"), encoding="utf-8") as f:
        meta = json.load(f)
    tokens = np.memmap(os.path.join(args.data, "tokens.bin"), dtype=np.uint16, mode="r")
    model, cfg, _ = load_model(args.ckpt, device)
    seq = cfg["seq_len"]
    fr = load_freeze_bundle(args.freeze)
    st = torch.load(args.gate, map_location="cpu", weights_only=False)
    hidden = st["gate"]["net.0.weight"].shape[0]
    n_feat = st["mean"].numel()
    gate = GateMLP(n_feat=n_feat, hidden=hidden, n_out=5).to(device)
    gate.load_state_dict(st["gate"])
    gate.eval()
    mean, std = st["mean"].to(device), st["std"].to(device)
    E = model.tok_emb.weight.detach().float()
    V = meta["vocab_size"]
    t0 = time.time()
    idx = build_tfidf_index(tokens, meta["splits"]["freeze_fit"], V, chunk=args.chunk)
    print(f"[rag] index built in {time.time()-t0:.1f}s M={idx['M']:,} size={idx['size_bytes']/1e6:.1f}MB", flush=True)
    fmeta_p = os.path.join(args.freeze, "freeze_meta.json")
    fm = json.load(open(fmeta_p, encoding="utf-8")) if os.path.exists(fmeta_p) else {}
    corpus_tokens = fm.get("corpus_tokens", 0)
    freeze_bytes = int(2 * corpus_tokens + fr["c1"].numel() * 4 + fr["c2"].numel() * 4
                       + fr["W_in"].numel() * 4 + fr["W_out"].numel() * 4
                       + fr["gwin"].numel() * 4 + fr["gwout"].numel() * 4
                       + os.path.getsize(args.gate))
    results = {"args": vars(args), "index_size_bytes": idx["size_bytes"],
               "freeze_size_bytes": freeze_bytes,
               "freeze_corpus_tokens": corpus_tokens,
               "n_index_chunks": idx["M"], "splits": {}, "notes": {
                   "rag": "TF-IDF unigram over token ids; index only freeze_fit (disjoint from test_mem/test_gen); top-4 chunks prepended",
                   "latency": "batched CPU wall-clock per query, batch=%d" % args.batch,
                   "size": "Freeze counts 2 code bytes per corpus token + centroids + slices + gate.pt; RAG counts sparse index + chunk ids + idf",
               }}
    for sp in [s.strip() for s in args.splits.split(",") if s.strip()]:
        res, nlls = eval_split(sp, model, (gate, mean, std), meta, tokens, idx, fr, E, device, args, seq)
        results["splits"][sp] = res
        np.savez_compressed(os.path.join(args.out, f"rag_nll_{sp}.npz"), **nlls)
        print(f"[rag] {sp}: base {res['nll_base']:.4f} rag {res['nll_rag']:.4f} "
              f"freeze_gate {res['nll_freeze_gate']:.4f} free_minus_rag {res['freeze_minus_rag']['mean_gain']:+.5f} "
              f"CI {res['freeze_minus_rag']['ci95']}", flush=True)
        print(f"[rag]   ms/query {json.dumps({k: round(v, 2) for k, v in res['ms_per_query'].items()})}", flush=True)
    # criterion 8 (test_gen)
    gen = results["splits"].get("test_gen")
    if gen:
        c8 = (gen["freeze_minus_rag"]["mean_gain"] > 0 and gen["freeze_minus_rag"]["ci95"][0] > 0
              and gen["ms_per_query"]["freeze_total"] < gen["ms_per_query"]["rag_total"]
              and freeze_bytes < idx["size_bytes"])
        results["criterion_8"] = {
            "pass": bool(c8),
            "nll_freeze_beats_rag_ci": bool(gen["freeze_minus_rag"]["mean_gain"] > 0 and gen["freeze_minus_rag"]["ci95"][0] > 0),
            "faster": bool(gen["ms_per_query"]["freeze_total"] < gen["ms_per_query"]["rag_total"]),
            "smaller": bool(freeze_bytes < idx["size_bytes"]),
        }
        print(f"[rag] criterion 8: {results['criterion_8']}", flush=True)
    with open(os.path.join(args.out, "rag_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print(f"[rag] saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
