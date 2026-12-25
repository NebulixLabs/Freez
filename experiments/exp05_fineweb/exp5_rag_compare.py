"""Exp5 RAG vs Freeze benchmark: speed + accuracy on identical queries.

Basic RAG baseline (no Freeze): TF-IDF lexical retriever over every 64-token chunk of the
same 100M-token corpus, using the SAME frozen base model:
  - rag_prompt_top4 (PRIMARY basic RAG): retrieve top-4 chunks, prepend them to the query
    chunk as context, run the base LM, predict the next token.
  - rag_prompt_top1: classic retrieve-then-read with top-1 chunk.
  - rag_blend_top4 / rag_blend_top1: 50/50 mixture of the base-LM next-token distribution
    with similarity-weighted continuation tokens of the top retrieved chunks.
  - rag_copy_top1: pure retrieval copy of the top-1 chunk's continuation token (accuracy only).
Freeze baseline: base model + nearest-centroid VQ lookup + rank-8 residual slice, both
always-on and with the Exp5 calibrated router (best router from router_models.pkl).

Queries are aligned 64-token chunks: `test_mem` queries come from inside the Freeze corpus
(memory queries), `test_gen` queries come from outside it (generalization queries). Every
method sees exactly the same contexts and target tokens. Latency/throughput is measured
end-to-end with CUDA synchronization, plus component breakdowns. Pre-registered checks
validate the benchmark; outcomes report which method is faster / more accurate per split.
"""
import contextlib
import hashlib
import json
import math
import os
import pickle
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from exp5_eval import (ACCEPT_FEATURE_NAMES, ROUTER_NAMES, apply_rule, accept_stats_from_logits,
                       _pos_proba, FEATURE_NAMES)
from exp5_core import adapter_apply

PPOCR = 20.0
N_BOOT_RAG = 1000


def _cuda_autocast(device):
    if str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _is_cuda(device):
    return str(device).startswith("cuda")


def _sync(device):
    if _is_cuda(device):
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------- queries
def build_queries(tokens, sp, fs, n, chunk, seed):
    """Sample aligned chunk queries: context [s, s+chunk), target tokens[s+chunk]."""
    k0 = (sp["start"] - fs + chunk - 1) // chunk
    k1 = (sp["end"] - chunk - 1 - fs) // chunk
    starts_all = fs + np.arange(k0, k1 + 1, dtype=np.int64) * chunk
    assert len(starts_all) >= n, (len(starts_all), n)
    rng = np.random.default_rng(seed)
    if n >= len(starts_all):
        starts = starts_all.copy()
    else:
        starts = np.sort(rng.choice(starts_all, size=n, replace=False)).astype(np.int64)
    contexts = np.empty((len(starts), chunk), dtype=np.int64)
    targets = np.empty(len(starts), dtype=np.int64)
    for i, s in enumerate(starts):
        contexts[i] = tokens[s:s + chunk]
        targets[i] = tokens[s + chunk]
    return {"starts": starts, "contexts": contexts, "targets": targets,
            "aligns_corpus_chunk": bool(((starts - fs) % chunk == 0).all())}


# ----------------------------------------------------------------------------- RAG index
def build_rag_index(tokens, fs, fe, chunk, V, batch=100000, log=print):
    """Sublinear TF-IDF (L2-normalized) over every aligned 64-token chunk of the Freeze corpus.
    Stored as CSC (vocab x n_chunks) so querying touches only postings of query tokens."""
    from scipy import sparse
    t0 = time.time()
    N = (fe - fs) // chunk
    assert fs + N * chunk == fe
    tokmat = tokens[fs:fe].reshape(N, chunk)
    df = np.zeros(V, dtype=np.int64)
    mats = []
    for i0 in range(0, N, batch):
        b = min(batch, N - i0)
        tok_b = np.asarray(tokmat[i0:i0 + b], dtype=np.int32)
        rows = np.repeat(np.arange(b, dtype=np.int32), chunk)
        cols = tok_b.reshape(-1)
        mat = sparse.csr_matrix((np.ones(b * chunk, dtype=np.float32), (rows, cols)), shape=(b, V))
        mat.sum_duplicates()
        mat.data = np.log1p(mat.data).astype(np.float32)
        df += np.bincount(mat.indices, minlength=V)
        mats.append(mat)
        if (i0 // batch) % 3 == 0 or i0 + b >= N:
            print(f"[rag-index] scanned {i0 + b:,}/{N:,} chunks elapsed {time.time()-t0:.1f}s", flush=True)
    idf = (np.log((1.0 + N) / (1.0 + df)) + 1.0).astype(np.float32)
    for mat in mats:
        mat.data *= idf[mat.indices]
        sq = mat.data.astype(np.float64) ** 2
        row_norms = np.sqrt(np.add.reduceat(sq, mat.indptr[:-1]))
        reps = np.diff(mat.indptr)
        mat.data /= np.maximum(np.repeat(row_norms, reps), 1e-12).astype(np.float32)
        del sq
    index = sparse.vstack(mats, format="csr")
    del mats
    nnz = int(index.nnz)
    csr_bytes = int(index.data.nbytes + index.indices.nbytes + index.indptr.nbytes)
    csc = index.tocsc()
    del index
    csc_bytes = int(csc.data.nbytes + csc.indices.nbytes + csc.indptr.nbytes)
    idf_sha = hashlib.sha256(np.ascontiguousarray(idf).tobytes()).hexdigest()
    raw_corpus_bytes = int((fe - fs) * 2)  # uint16 tokens.bin slice
    meta = {"n_chunks": int(N), "chunk_tokens": int(chunk), "vocab": int(V), "nnz": nnz,
            "csr_bytes": csr_bytes, "csc_index_bytes": csc_bytes, "idf_bytes": int(idf.nbytes),
            "raw_corpus_tokens": int(fe - fs), "raw_corpus_bytes": raw_corpus_bytes,
            "total_store_bytes": int(csc_bytes + idf.nbytes + raw_corpus_bytes),
            "bytes_per_corpus_token": float((csc_bytes + idf.nbytes + raw_corpus_bytes) / (fe - fs)),
            "idf_sha256": idf_sha, "build_time_s": round(time.time() - t0, 1)}
    log(f"[rag-index] built N={N:,} chunks nnz={nnz:,} csc={csc_bytes/1e6:.1f} MB raw={raw_corpus_bytes/1e6:.1f} MB "
        f"total={meta['total_store_bytes']/1e6:.1f} MB in {meta['build_time_s']}s")
    return csc, idf, meta


def query_sparse(ctx, idf, V):
    cnt = np.bincount(np.asarray(ctx, dtype=np.int64), minlength=V).astype(np.float32)
    nz = np.flatnonzero(cnt)
    vals = np.log1p(cnt[nz]) * idf[nz]
    norm = float(np.linalg.norm(vals))
    if norm > 0:
        vals = vals / norm
    return nz.astype(np.int64), vals.astype(np.float32)


def retrieve_topk(csc, qcols, qvals, k):
    # csc = index.tocsc(): shape (n_chunks, V), indptr indexed by token id, indices = chunk ids
    N = csc.shape[0]
    scores = np.zeros(N, dtype=np.float32)
    indptr, indices, data = csc.indptr, csc.indices, csc.data
    for t, w in zip(qcols.tolist(), qvals.tolist()):
        p0 = int(indptr[t])
        p1 = int(indptr[t + 1])
        if p1 > p0:
            scores[indices[p0:p1]] += w * data[p0:p1]
    if k < N:
        part = np.argpartition(-scores, k - 1)[:k]
        order = part[np.argsort(-scores[part], kind="stable")]
    else:
        order = np.argsort(-scores, kind="stable")
    return order.astype(np.int64), scores[order].astype(np.float32)


def retrieve_many(contexts, csc, idf, V, k, log=None):
    Q = len(contexts)
    top_idx = np.empty((Q, k), dtype=np.int64)
    top_sim = np.empty((Q, k), dtype=np.float32)
    t0 = time.time()
    for i in range(Q):
        cols, vals = query_sparse(contexts[i], idf, V)
        top_idx[i], top_sim[i] = retrieve_topk(csc, cols, vals, k)
        if log is not None and Q >= 100 and ((i + 1) % 512 == 0 or i + 1 == Q):
            el = time.time() - t0
            log(f"[rag-retrieve] {i+1}/{Q} queries elapsed {el:.1f}s ({1000*el/(i+1):.1f} ms/query)")
    return top_idx, top_sim, time.time() - t0


def gather_chunks(tokens, fs, idx_mat, chunk):
    idx_mat = np.asarray(idx_mat, dtype=np.int64)
    base = fs + idx_mat * chunk
    pos = base[:, :, None] + np.arange(chunk, dtype=np.int64)[None, None, :]
    return np.asarray(tokens[pos], dtype=np.int64)


# ----------------------------------------------------------------------------- model passes
def forward_last_hidden(model, idx_t, device):
    with torch.no_grad(), _cuda_autocast(device):
        h = model.forward_hidden(idx_t)
    return h[:, -1].float()


def batch_base(model, contexts, E, device, bs=64):
    hs, ls = [], []
    with torch.no_grad():
        for i in range(0, len(contexts), bs):
            idx = torch.from_numpy(contexts[i:i + bs]).to(device)
            h = forward_last_hidden(model, idx, device)
            hs.append(h)
            ls.append(h @ E.T)
    return torch.cat(hs, 0), torch.cat(ls, 0)


def logits_metrics(logits, targets_t):
    nll = F.cross_entropy(logits, targets_t, reduction="none")
    pred = logits.argmax(-1)
    return nll, (pred == targets_t), pred


def prompt_nll_acc(model, prompts, targets, E, device, bs=32):
    Q = len(targets)
    nll = np.empty(Q, dtype=np.float64)
    corr = np.zeros(Q, dtype=bool)
    with torch.no_grad():
        for i in range(0, Q, bs):
            idx = torch.from_numpy(np.ascontiguousarray(prompts[i:i + bs])).to(device)
            h = forward_last_hidden(model, idx, device)
            logits = h @ E.T
            y = torch.from_numpy(targets[i:i + bs]).to(device)
            nll[i:i + len(y)] = F.cross_entropy(logits, y, reduction="none").cpu().numpy()
            corr[i:i + len(y)] = (logits.argmax(-1) == y).cpu().numpy()
    return nll, corr


def _best_router_route(info, dec, sim1, sim2, hnorm, ret):
    """Route using ONLY the selected best router (single feature transfer; latency path)."""
    name = info["best"]
    with torch.no_grad():
        ent = dec["entropy"].detach().float().reshape(-1)
        s1 = sim1.detach().float().reshape(-1)
        if name == "entropy":
            score = ent.cpu().numpy()
        elif name == "sim":
            score = s1.cpu().numpy()
        else:
            p1 = dec["p1"].detach().float().reshape(-1)
            margin = dec["margin"].detach().float().reshape(-1)
            s2 = sim2.detach().float().reshape(-1)
            hn = hnorm.detach().float().reshape(-1)
            cols = [ent, p1, margin, s1, s2, s1 - s2, hn, torch.log(ent + 0.01), ent * s1,
                    dec["p1_ret"].detach().float().reshape(-1),
                    dec["margin_ret"].detach().float().reshape(-1),
                    dec["ent_ret"].detach().float().reshape(-1),
                    dec["delta_p1"].detach().float().reshape(-1),
                    dec["delta_margin"].detach().float().reshape(-1),
                    dec["delta_ent"].detach().float().reshape(-1),
                    dec["delta_norm"].detach().float().reshape(-1),
                    dec["cos_hd"].detach().float().reshape(-1),
                    dec["top1_same"].detach().float().reshape(-1),
                    dec["kl_br"].detach().float().reshape(-1)]
            X = torch.stack(cols, dim=1).cpu().numpy().astype(np.float32)
            if name == "lr":
                score = _pos_proba(info["lr"], info["scaler_lr"].transform(X[:, :9]))
            elif name == "lr_acc":
                K = int(info["K"])
                r = ret.detach().cpu().numpy().astype(np.int64).reshape(-1)
                oh = np.zeros((len(r), K), dtype=np.float32)
                oh[np.arange(len(r)), r] = 1.0
                score = _pos_proba(info["lr_acc"], info["scaler_lracc"].transform(np.concatenate([X, oh], axis=1)))
            elif name in ("hgb", "hgb_reg"):
                r = ret.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
                Xh = np.concatenate([X, r], axis=1)
                score = (_pos_proba(info["hgb"], Xh) if name == "hgb"
                         else info["hgb_reg"].predict(Xh).astype(np.float32))
            else:
                raise ValueError(f"unknown router {name}")
    return apply_rule(score, info["specs"][name])


def freeze_router_eval(model, h_last, logits_base, E, C, W_in, W_out, info, targets_t):
    """Apply nearest-centroid slice to frozen hidden states and run the Exp5 router."""
    with torch.no_grad():
        q = model.query(h_last)
        sims = q @ C.T
        t2 = sims.topk(2, dim=-1)
        ret = t2.indices[:, 0]
        sim1 = t2.values[:, 0]
        sim2 = t2.values[:, 1]
        win = W_in[ret]
        wout = W_out[ret]
        a = F.gelu(torch.einsum("qd,qrd->qr", h_last, win))
        h2 = h_last + torch.einsum("qr,qdr->qd", a, wout)
        logits_r = h2 @ E.T
        nll_b, corr_b, pred_b = logits_metrics(logits_base, targets_t)
        nll_r, corr_r, pred_r = logits_metrics(logits_r, targets_t)
        dec = accept_stats_from_logits(logits_base, logits_r, h_last, h2)
        route = _best_router_route(info, dec, sim1, sim2, h_last.norm(dim=-1), ret)
    nll_b_np = nll_b.cpu().numpy()
    nll_r_np = nll_r.cpu().numpy()
    corr_b_np = corr_b.cpu().numpy()
    corr_r_np = corr_r.cpu().numpy()
    return {"nll_base": nll_b_np, "corr_base": corr_b_np, "nll_ret": nll_r_np, "corr_ret": corr_r_np,
            "nll_best": np.where(route, nll_r_np, nll_b_np),
            "corr_best": np.where(route, corr_r_np, corr_b_np),
            "route": route, "ret": ret.cpu().numpy().astype(np.int64),
            "sim1": sim1.cpu().numpy(), "sim2": sim2.cpu().numpy(),
            "pred_base": pred_b.cpu().numpy(), "pred_ret": pred_r.cpu().numpy()}


# ----------------------------------------------------------------------------- stats helpers
def paired_boot(a, b, seed, n_boot=N_BOOT_RAG):
    """Paired query bootstrap of mean(a - b)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    return {"mean_diff_a_minus_b": float(d.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "n": int(n), "n_boot": int(n_boot)}


def nll_boot(a, b, seed):
    r = paired_boot(a, b, seed)
    r["nll_gain_a_minus_b"] = r.pop("mean_diff_a_minus_b")
    return r


def acc_boot(a, b, seed):
    return paired_boot(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), seed)


def blend_from_weights(weights, yret, probs_base, targets, lam):
    Q = len(targets)
    wsum = weights.sum(axis=1).astype(np.float32)
    pm = probs_base * (1.0 - lam * wsum)[:, None]
    for j in range(weights.shape[1]):
        w = weights[:, j]
        m = w > 0
        if m.any():
            rows = np.nonzero(m)[0]
            np.add.at(pm, (rows, yret[rows, j]), lam * w[rows])
    nll = -np.log(np.clip(pm[np.arange(Q), targets], 1e-30, None))
    corr = pm.argmax(axis=1) == targets
    return nll, corr


def summarize(nll, corr, extra=None):
    out = {"n": int(len(corr)), "acc": float(np.mean(corr))}
    if nll is not None:
        m = float(np.mean(nll))
        out.update({"nll": m, "ppl": math.exp(min(m, PPOCR))})
    else:
        out.update({"nll": None, "ppl": None})
    if extra:
        out.update(extra)
    return out


# ----------------------------------------------------------------------------- eval one split
def evaluate_split(name, queries, model, E, device, C, W_in, W_out, info, trained_mask,
                   csc, idf, V, tokens, fs, chunk, N_chunks, cfg, slice_params, base_params, log):
    t0 = time.time()
    contexts = queries["contexts"]
    targets = queries["targets"]
    Q = len(targets)
    targets_t = torch.from_numpy(targets).to(device)
    h_last, logits_base = batch_base(model, contexts, E, device, bs=cfg["rag_eval_batch"])
    with torch.no_grad():
        nll_b, corr_b, pred_b = logits_metrics(logits_base, targets_t)
    nll_b = nll_b.cpu().numpy()
    corr_b = corr_b.cpu().numpy()
    pred_b = pred_b.cpu().numpy()
    fr = freeze_router_eval(model, h_last, logits_base, E, C, W_in, W_out, info, targets_t)
    nll_ret, corr_ret = fr["nll_ret"], fr["corr_ret"]
    nll_best, corr_best = fr["nll_best"], fr["corr_best"]
    route = fr["route"]
    ret = fr["ret"]
    n_def = int(np.unique(ret[route & trained_mask[ret]]).size) if route.any() else 0

    # RAG retrieval
    k = int(cfg["rag_topk"])
    top_idx, top_sim, t_ret = retrieve_many(contexts, csc, idf, V, k, log=log)
    chunk_tok = gather_chunks(tokens, fs, top_idx, chunk)  # (Q, k, chunk)
    valid = top_idx < (N_chunks - 1)
    y_ret = np.full((Q, k), -1, dtype=np.int64)
    cont_pos = fs + (top_idx + 1) * chunk
    y_ret[valid] = np.asarray(tokens[cont_pos[valid]], dtype=np.int64)
    exact_chunk_rate = float(np.mean(top_idx[:, 0] == (queries["starts"] - fs) // chunk)) if name == "test_mem" else None

    # classic retrieve-then-read prompts
    p1_prompt = np.concatenate([chunk_tok[:, 0, :], contexts], axis=1)
    nll_p1, corr_p1 = prompt_nll_acc(model, p1_prompt, targets, E, device, bs=cfg["rag_eval_batch"])
    pk_prompt = np.concatenate([chunk_tok[:, j, :] for j in range(k)] + [contexts], axis=1)
    nll_pk, corr_pk = prompt_nll_acc(model, pk_prompt, targets, E, device, bs=cfg["rag_eval_batch"])

    # continuation blends (base + retrieved continuations) and pure copy
    with torch.no_grad():
        probs_base = F.softmax(logits_base, dim=-1).cpu().numpy()
    lam = float(cfg["rag_blend_lambda"])
    w1 = valid[:, :1].astype(np.float32)
    nll_b1, corr_b1 = blend_from_weights(w1, y_ret[:, :1], probs_base, targets, lam)
    wsim = np.where(valid, np.clip(top_sim, 0.0, None), 0.0).astype(np.float32)
    wsum = wsim.sum(axis=1, keepdims=True)
    wk = np.where(wsum > 1e-9, wsim / np.maximum(wsum, 1e-9), 0.0).astype(np.float32)
    nll_bk, corr_bk = blend_from_weights(wk, y_ret, probs_base, targets, lam)
    pred_copy = np.where(valid[:, 0], y_ret[:, 0], pred_b)
    corr_copy = pred_copy == targets
    del probs_base

    methods = {
        "base": summarize(nll_b, corr_b),
        "freeze_always": summarize(nll_ret, corr_ret),
        "freeze_router": summarize(nll_best, corr_best, {
            "best_router": info["best"], "route_rate": float(route.mean()),
            "n_defrozen": n_def, "active_params": int(base_params + n_def * slice_params),
            "params_if_all_slices": int(base_params + len(trained_mask) * slice_params)}),
        "rag_prompt_top1": summarize(nll_p1, corr_p1),
        "rag_prompt_top4": summarize(nll_pk, corr_pk),
        "rag_blend_top1": summarize(nll_b1, corr_b1),
        "rag_blend_top4": summarize(nll_bk, corr_bk),
        "rag_copy_top1": summarize(None, corr_copy, {"text": "pure retrieval copy, accuracy only"}),
    }
    retr_stats = {"n_queries": Q, "topk": k, "retrieval_time_s": round(t_ret, 2),
                  "retrieval_ms_per_query": round(1000.0 * t_ret / Q, 2),
                  "mean_top1_sim": float(np.mean(top_sim[:, 0])),
                  "median_top1_sim": float(np.median(top_sim[:, 0])),
                  "exact_chunk_top1_rate": exact_chunk_rate,
                  "exact_sim_top1_rate": float(np.mean(top_sim[:, 0] >= 0.999))}
    # bootstrap contrasts
    seed = cfg["seed"] + zlib.crc32((name + "ragboot").encode()) % 100000
    contrasts = {}
    corr_map = {"base": corr_b, "freeze_always": corr_ret, "freeze_router": corr_best,
                "rag_prompt_top4": corr_pk, "rag_prompt_top1": corr_p1,
                "rag_blend_top4": corr_bk, "rag_blend_top1": corr_b1, "rag_copy_top1": corr_copy}
    nll_map = {"base": nll_b, "freeze_always": nll_ret, "freeze_router": nll_best,
               "rag_prompt_top4": nll_pk, "rag_prompt_top1": nll_p1,
               "rag_blend_top4": nll_bk, "rag_blend_top1": nll_b1}
    contrast_pairs = [
        ("freeze_always_vs_base", "base", "freeze_always"),
        ("freeze_router_vs_base", "base", "freeze_router"),
        ("rag_prompt_top4_vs_base", "base", "rag_prompt_top4"),
        ("rag_prompt_top1_vs_base", "base", "rag_prompt_top1"),
        ("rag_blend_top4_vs_base", "base", "rag_blend_top4"),
        ("rag_blend_top1_vs_base", "base", "rag_blend_top1"),
        ("freeze_router_vs_rag_prompt_top4", "rag_prompt_top4", "freeze_router"),
        ("freeze_router_vs_rag_prompt_top1", "rag_prompt_top1", "freeze_router"),
        ("freeze_router_vs_rag_blend_top4", "rag_blend_top4", "freeze_router"),
        ("freeze_router_vs_rag_blend_top1", "rag_blend_top1", "freeze_router"),
    ]
    for i, (cname, ak, bk) in enumerate(contrast_pairs):
        contrasts[cname] = {"a": ak, "b": bk,
                            "nll_gain_a_minus_b": nll_boot(nll_map[ak], nll_map[bk], seed + 11 * i + 1),
                            "acc_diff_a_minus_b": acc_boot(corr_map[ak], corr_map[bk], seed + 11 * i + 2)}
    for j, (cname, ak, bk) in enumerate([("rag_copy_top1_vs_base", "rag_copy_top1", "base"),
                                         ("rag_copy_top1_vs_freeze_router", "rag_copy_top1", "freeze_router"),
                                         ("rag_copy_top1_vs_rag_prompt_top4", "rag_copy_top1", "rag_prompt_top4")]):
        contrasts[cname] = {"a": ak, "b": bk, "nll_gain_a_minus_b": None,
                            "acc_diff_a_minus_b": acc_boot(corr_map[ak], corr_map[bk], seed + 500 + 11 * j)}
    # per-query npz for reproducibility / later re-analysis
    evdir = os.path.join(cfg["_art"], "rag_eval")
    os.makedirs(evdir, exist_ok=True)
    np.savez_compressed(os.path.join(evdir, f"rag_eval_{name}.npz"),
                        starts=queries["starts"], targets=targets,
                        top_idx=top_idx, top_sim=top_sim, y_ret=y_ret, valid=valid,
                        route=route, ret=ret,
                        nll_base=nll_b, nll_ret=nll_ret, nll_best=nll_best,
                        nll_prompt_top1=nll_p1, nll_prompt_top4=nll_pk,
                        nll_blend_top1=nll_b1, nll_blend_top4=nll_bk,
                        corr_base=corr_b, corr_ret=corr_ret, corr_best=corr_best,
                        corr_prompt_top1=corr_p1, corr_prompt_top4=corr_pk,
                        corr_blend_top1=corr_b1, corr_blend_top4=corr_bk, corr_copy=corr_copy)
    log(f"[rag-eval] {name}: Q={Q} base PPL {methods['base']['ppl']:.2f} acc {methods['base']['acc']:.4f} | "
        f"freeze_router PPL {methods['freeze_router']['ppl']:.2f} acc {methods['freeze_router']['acc']:.4f} route {route.mean():.3f} | "
        f"rag_prompt_top4 PPL {methods['rag_prompt_top4']['ppl']:.2f} acc {methods['rag_prompt_top4']['acc']:.4f} | "
        f"rag_copy acc {methods['rag_copy_top1']['acc']:.4f} | exact_top1 {retr_stats['exact_sim_top1_rate']:.4f} "
        f"| {time.time()-t0:.1f}s")
    stats = {"queries": Q, "aligns_corpus_chunk": bool(queries["aligns_corpus_chunk"]),
             "methods": methods, "retrieval": retr_stats, "bootstrap": contrasts,
             "time_s": round(time.time() - t0, 1)}
    return stats, {"corr_map": corr_map, "nll_map": nll_map, "queries": queries, "top_idx": top_idx,
                   "top_sim": top_sim, "route": route, "ret": ret}


# ----------------------------------------------------------------------------- latency bench
def _bench_single(fn, n_q, repeats, device):
    for i in range(min(3, n_q)):
        fn(i)
    _sync(device)
    per = []
    for _ in range(repeats):
        for i in range(n_q):
            t0 = time.perf_counter()
            fn(i)
            _sync(device)
            per.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(per)
    return {"n_queries": int(n_q), "repeats": int(repeats), "n_measurements": int(len(arr)),
            "median_ms": float(np.median(arr)), "mean_ms": float(np.mean(arr)),
            "p95_ms": float(np.percentile(arr, 95))}


def _bench_batch(fn, B, repeats, device):
    fn()
    _sync(device)
    qps, ms = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        dt = time.perf_counter() - t0
        ms.append(dt * 1000.0)
        qps.append(B / dt)
    return {"batch": int(B), "repeats": int(repeats), "median_ms_per_batch": float(np.median(ms)),
            "median_qps": float(np.median(qps))}


def latency_bench(model, E, device, C, W_in, W_out, info, trained_mask, tokens, fs, fe, chunk,
                  csc, idf, V, N_chunks, queries, lam, cfg, log):
    Q = min(int(cfg["rag_latency_queries"]), len(queries["contexts"]))
    contexts = np.ascontiguousarray(queries["contexts"][:Q])
    B = min(int(cfg["rag_batch_size"]), Q)
    reps = int(cfg["rag_latency_repeats"])
    k = int(cfg["rag_topk"])
    lat = {"single_query": {}, "batch": {}, "components": {},
           "protocol": {"n_queries": Q, "repeats": reps, "batch": B, "context_len": int(chunk),
                        "warmup_calls": 3, "sync": "torch.cuda.synchronize after each timed call",
                        "timed_split": "test_mem"}}

    @torch.no_grad()
    def base_predict(ctx_np):
        idx = torch.from_numpy(np.ascontiguousarray(ctx_np)).to(device)
        h = forward_last_hidden(model, idx, device)
        logits = h @ E.T
        return logits.argmax(-1)

    @torch.no_grad()
    def freeze_predict(ctx_np, use_router):
        idx = torch.from_numpy(np.ascontiguousarray(ctx_np)).to(device)
        h = forward_last_hidden(model, idx, device)
        logits_b = h @ E.T
        q = model.query(h)
        sims = q @ C.T
        t2 = sims.topk(2, dim=-1)
        ret = t2.indices[:, 0]
        sim1 = t2.values[:, 0]
        sim2 = t2.values[:, 1]
        win = W_in[ret]
        wout = W_out[ret]
        a = F.gelu(torch.einsum("qd,qrd->qr", h, win))
        h2 = h + torch.einsum("qr,qdr->qd", a, wout)
        logits_r = h2 @ E.T
        if not use_router:
            return logits_r.argmax(-1)
        dec = accept_stats_from_logits(logits_b, logits_r, h, h2)
        route_np = _best_router_route(info, dec, sim1, sim2, h.norm(dim=-1), ret)
        route = torch.from_numpy(np.ascontiguousarray(route_np)).to(device)
        logits = torch.where(route[:, None], logits_r, logits_b)
        return logits.argmax(-1)

    def rag_retrieve_batch(ctxs):
        idxs = np.empty((len(ctxs), k), dtype=np.int64)
        sims = np.empty((len(ctxs), k), dtype=np.float32)
        for j in range(len(ctxs)):
            cols, vals = query_sparse(ctxs[j], idf, V)
            idxs[j], sims[j] = retrieve_topk(csc, cols, vals, k)
        return idxs, sims

    def rag_prompt_predict(ctx_np, kk):
        idxs, _ = rag_retrieve_batch(ctx_np)
        ct = gather_chunks(tokens, fs, idxs[:, :kk], chunk)
        prompt = np.concatenate([ct[:, j, :] for j in range(kk)] + [ctx_np], axis=1)
        idx = torch.from_numpy(prompt).to(device)
        h = forward_last_hidden(model, idx, device)
        return (h @ E.T).argmax(-1)

    def rag_blend_predict(ctx_np):
        idxs, sims = rag_retrieve_batch(ctx_np)
        ct_valid = idxs < (N_chunks - 1)
        y_ret = np.full((len(ctx_np), k), -1, dtype=np.int64)
        cont_pos = fs + (idxs + 1) * chunk
        y_ret[ct_valid] = np.asarray(tokens[cont_pos[ct_valid]], dtype=np.int64)
        idx = torch.from_numpy(ctx_np).to(device)
        h = forward_last_hidden(model, idx, device)
        probs = F.softmax(h @ E.T, dim=-1).cpu().numpy()
        wsim = np.where(ct_valid, np.clip(sims, 0.0, None), 0.0).astype(np.float32)
        wsum = wsim.sum(axis=1, keepdims=True)
        wk = np.where(wsum > 1e-9, wsim / np.maximum(wsum, 1e-9), 0.0).astype(np.float32)
        wsum2 = wk.sum(axis=1).astype(np.float32)
        pm = probs * (1.0 - lam * wsum2)[:, None]
        for j in range(k):
            w = wk[:, j]
            m = w > 0
            if m.any():
                rows = np.nonzero(m)[0]
                np.add.at(pm, (rows, y_ret[rows, j]), lam * w[rows])
        return pm.argmax(axis=1)

    def rag_copy_predict(ctx_np):
        idxs = np.empty((len(ctx_np), 1), dtype=np.int64)
        for j in range(len(ctx_np)):
            cols, vals = query_sparse(ctx_np[j], idf, V)
            idxs[j, 0] = retrieve_topk(csc, cols, vals, 1)[0][0]
        valid = idxs[:, 0] < (N_chunks - 1)
        y = np.full(len(ctx_np), -1, dtype=np.int64)
        y[valid] = np.asarray(tokens[fs + (idxs[valid, 0] + 1) * chunk], dtype=np.int64)
        return torch.from_numpy(y).to(device)

    # single-query methods
    single_fns = {
        "base": lambda i: base_predict(contexts[i:i + 1]),
        "freeze_always": lambda i: freeze_predict(contexts[i:i + 1], False),
        "freeze_router": lambda i: freeze_predict(contexts[i:i + 1], True),
        "rag_prompt_top1": lambda i: rag_prompt_predict(contexts[i:i + 1], 1),
        "rag_prompt_top4": lambda i: rag_prompt_predict(contexts[i:i + 1], k),
        "rag_blend_top4": lambda i: rag_blend_predict(contexts[i:i + 1]),
        "rag_copy_top1": lambda i: rag_copy_predict(contexts[i:i + 1]),
    }
    for name, fn in single_fns.items():
        lat["single_query"][name] = _bench_single(fn, Q, reps, device)
        log(f"[latency-single] {name:18s} median {lat['single_query'][name]['median_ms']:.3f} ms "
            f"p95 {lat['single_query'][name]['p95_ms']:.3f} ms")

    # batched throughput
    bctx = contexts[:B]
    batch_fns = {
        "base": lambda: base_predict(bctx),
        "freeze_always": lambda: freeze_predict(bctx, False),
        "freeze_router": lambda: freeze_predict(bctx, True),
        "rag_prompt_top1": lambda: rag_prompt_predict(bctx, 1),
        "rag_prompt_top4": lambda: rag_prompt_predict(bctx, k),
        "rag_blend_top4": lambda: rag_blend_predict(bctx),
        "rag_copy_top1": lambda: rag_copy_predict(bctx),
    }
    for name, fn in batch_fns.items():
        lat["batch"][name] = _bench_batch(fn, B, reps, device)
        log(f"[latency-batch]  {name:18s} {lat['batch'][name]['median_qps']:.1f} q/s "
            f"({lat['batch'][name]['median_ms_per_batch']:.1f} ms / {B} queries)")

    # component breakdown (single query)
    comp = {}
    comp["base_forward_64tok_single"] = _bench_single(lambda i: base_predict(contexts[i:i + 1]), Q, reps, device)
    comp["rag_retrieve_top1_single"] = _bench_single(lambda i: retrieve_topk(csc, *query_sparse(contexts[i], idf, V), 1), Q, reps, device)
    comp["rag_retrieve_top4_single"] = _bench_single(lambda i: retrieve_topk(csc, *query_sparse(contexts[i], idf, V), k), Q, reps, device)
    # RAG prompt forward only, on prepared prompt tensors (per query, length (k+1)*64)
    prep = []
    for i in range(Q):
        cols, vals = query_sparse(contexts[i], idf, V)
        idxs, _ = retrieve_topk(csc, cols, vals, k)
        ct = gather_chunks(tokens, fs, idxs.reshape(1, k), chunk)
        prep.append(np.concatenate([ct[0, j, :] for j in range(k)] + [contexts[i]], axis=0))
    prep_t = [torch.from_numpy(p).unsqueeze(0).to(device) for p in prep]

    def prompt_forward_only(i):
        with torch.no_grad():
            h = forward_last_hidden(model, prep_t[i], device)
            return (h @ E.T).argmax(-1)
    comp["rag_prompt_top4_forward_single"] = _bench_single(prompt_forward_only, Q, reps, device)
    # freeze lookup + slice + logits given precomputed h
    hs = []
    with torch.no_grad():
        for i in range(Q):
            idx = torch.from_numpy(contexts[i:i + 1]).to(device)
            hs.append(forward_last_hidden(model, idx, device))

    def freeze_head_only(i):
        h = hs[i]
        q = model.query(h)
        sims = q @ C.T
        ret = sims.argmax(-1)
        win = W_in[ret]
        wout = W_out[ret]
        a = F.gelu(torch.einsum("qd,qrd->qr", h, win))
        h2 = h + torch.einsum("qr,qdr->qd", a, wout)
        return (h2 @ E.T).argmax(-1)
    comp["freeze_lookup_slice_logits_single"] = _bench_single(freeze_head_only, Q, reps, device)

    # freeze_router overhead breakdown (single query): accept features vs best-router scoring
    lb_list, lr_list, h2_list, sim1_list, sim2_list, ret_list = [], [], [], [], [], []
    with torch.no_grad():
        for i in range(Q):
            h = hs[i]
            lb = h @ E.T
            q = model.query(h)
            sims = q @ C.T
            t2 = sims.topk(2, dim=-1)
            ret = t2.indices[:, 0]
            s1, s2 = t2.values[:, 0], t2.values[:, 1]
            win = W_in[ret]
            wout = W_out[ret]
            a = F.gelu(torch.einsum("qd,qrd->qr", h, win))
            h2 = h + torch.einsum("qr,qdr->qd", a, wout)
            lr_ = h2 @ E.T
            lb_list.append(lb); lr_list.append(lr_); h2_list.append(h2)
            sim1_list.append(s1); sim2_list.append(s2); ret_list.append(ret)

    def accept_only(i):
        with torch.no_grad():
            return accept_stats_from_logits(lb_list[i], lr_list[i], hs[i], h2_list[i])
    comp["freeze_accept_stats_single"] = _bench_single(accept_only, Q, reps, device)

    decs = []
    with torch.no_grad():
        for i in range(Q):
            decs.append(accept_stats_from_logits(lb_list[i], lr_list[i], hs[i], h2_list[i]))

    def score_best_only(i):
        with torch.no_grad():
            return _best_router_route(info, decs[i], sim1_list[i], sim2_list[i],
                                      hs[i].norm(dim=-1), ret_list[i])
    comp["freeze_router_score_best_single"] = _bench_single(score_best_only, Q, reps, device)
    lat["components"] = comp
    for cname, cval in comp.items():
        log(f"[latency-comp]   {cname:34s} median {cval['median_ms']:.3f} ms")
    return lat


# ----------------------------------------------------------------------------- stage
def stage_rag_compare(paths, cfg, profile):
    from exp5_run import load_base_model, seed_all
    seed_all(cfg["seed"])
    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    art = paths["artifacts"]
    cfg = dict(cfg)
    cfg["_art"] = art
    log = print
    with open(os.path.join(paths["data"], "splits.json"), encoding="utf-8") as f:
        sm = json.load(f)
    splits = sm["splits"]
    V = int(sm["vocab_size"])
    tokens = np.memmap(os.path.join(paths["data"], "tokens.bin"), dtype=np.uint16, mode="r")
    model, ck = load_base_model(paths, cfg, device)
    E = model.tok_emb.weight.detach().float().to(device)
    cinfo = torch.load(os.path.join(art, "centroids.pt"), map_location="cpu", weights_only=False)
    C = cinfo["centroids"].float().to(device)
    K = int(cinfo["n_experts"])
    experts = torch.load(os.path.join(art, "experts.pt"), map_location="cpu", weights_only=False)
    W_in = experts["W_in"].float().to(device)
    W_out = experts["W_out"].float().to(device)
    trained_mask = experts["trained"].cpu().numpy().astype(bool)
    with open(os.path.join(art, "router_models.pkl"), "rb") as f:
        info = pickle.load(f)
    with open(os.path.join(art, "freeze_meta.json"), encoding="utf-8") as f:
        fmeta = json.load(f)
    rank = int(experts["rank"])
    d = model.cfg["d_model"]
    slice_params = 2 * rank * d
    base_params = model.num_params()
    chunk = int(cfg["rag_context_len"])
    assert chunk == int(fmeta["sample_chunk"]) == 64, (chunk, fmeta["sample_chunk"])
    fs, fe = splits["freeze_fit"]["start"], splits["test_mem"]["end"]
    N_chunks = (fe - fs) // chunk
    log(f"[rag-compare] profile={profile} corpus {fs:,}..{fe:,} ({fe-fs:,} tokens, {N_chunks:,} chunks) "
        f"K={K} best_router={info['best']} trained_slices={int(trained_mask.sum())}")

    # 1) RAG index over the same 100M-token corpus
    csc, idf, rag_idx_meta = build_rag_index(tokens, fs, fe, chunk, V, log=log)
    with open(os.path.join(art, "rag_index_meta.json"), "w", encoding="utf-8") as f:
        json.dump(rag_idx_meta, f, indent=1)

    # 2) accuracy on identical queries per split
    qspec = {"test_mem": cfg["rag_n_queries_mem"], "test_gen": cfg["rag_n_queries_gen"]}
    results = {
        "experiment": "exp5_rag_vs_freeze",
        "profile": profile,
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "base_model": {"model_config": model.cfg, "base_params": base_params, "slice_params": slice_params,
                       "router_best": info["best"], "router_features": FEATURE_NAMES,
                       "trained_slices": int(trained_mask.sum()), "K": K},
        "index": {},
        "splits": {},
        "latency": {},
    }
    all_vec = {}
    for name in ["test_mem", "test_gen"]:
        sp = splits[name]
        q = build_queries(tokens, sp, fs, qspec[name], chunk, cfg["seed"] + 900 + zlib.crc32(name.encode()) % 100000)
        log(f"[rag-compare] {name}: {len(q['targets'])} queries; starts {q['starts'][0]:,}..{q['starts'][-1]:,}; "
            f"aligns_corpus_chunk={q['aligns_corpus_chunk']}")
        stats, vec = evaluate_split(name, q, model, E, device, C, W_in, W_out, info, trained_mask,
                                    csc, idf, V, tokens, fs, chunk, N_chunks, cfg, slice_params, base_params, log)
        results["splits"][name] = stats
        all_vec[name] = vec

    # 3) latency / throughput benchmark
    results["latency"] = latency_bench(model, E, device, C, W_in, W_out, info, trained_mask,
                                       tokens, fs, fe, chunk, csc, idf, V, N_chunks,
                                       all_vec["test_mem"]["queries"], cfg["rag_blend_lambda"], cfg, log)

    # 4) storage accounting
    router_bytes = os.path.getsize(os.path.join(art, "router_models.pkl"))
    freeze_store = {
        "n_positions": int(fmeta["n_positions_total"]),
        "code_store_bytes": int(fmeta["code_store_bytes"]),
        "codebook_bytes": int(fmeta["codebook_bytes"]),
        "total_index_bytes": int(fmeta["total_index_bytes"]),
        "bits_per_token_index": float(fmeta["bits_per_token"]),
        "slices_bytes": int(K * slice_params * 4),
        "router_file_bytes": int(router_bytes),
        "total_with_readout_bytes": int(fmeta["total_index_bytes"] + K * slice_params * 4 + router_bytes),
        "bytes_per_corpus_token_total": float((fmeta["total_index_bytes"] + K * slice_params * 4 + router_bytes) / (fe - fs)),
    }
    rag_store = dict(rag_idx_meta)
    rag_store["total_bytes"] = int(rag_idx_meta["total_store_bytes"])
    rag_store["bytes_per_corpus_token"] = float(rag_idx_meta["bytes_per_corpus_token"])
    results["index"] = {"rag": rag_store, "freeze": freeze_store,
                        "storage_ratio_rag_over_freeze_total": float(rag_store["total_bytes"] / freeze_store["total_index_bytes"]),
                        "storage_ratio_rag_over_freeze_with_readout": float(rag_store["total_bytes"] / freeze_store["total_with_readout_bytes"])}

    # 5) pre-registered benchmark checks
    checks = {}
    try:
        checks["queries_identical_across_methods"] = bool(all(results["splits"][s]["queries"] == qspec[s] for s in qspec))
        checks["split_counts_ok"] = bool(results["splits"]["test_mem"]["queries"] == qspec["test_mem"] and
                                         results["splits"]["test_gen"]["queries"] == qspec["test_gen"])
        checks["queries_grid_aligned"] = bool(all(results["splits"][s]["aligns_corpus_chunk"] for s in qspec))
        checks["index_sizes_recorded"] = bool(rag_store["total_bytes"] > 0 and freeze_store["total_index_bytes"] > 0 and
                                              results["index"]["storage_ratio_rag_over_freeze_total"] > 0)
        need_lat = ["base", "freeze_always", "freeze_router", "rag_prompt_top1", "rag_prompt_top4",
                    "rag_blend_top4", "rag_copy_top1"]
        checks["latency_measured"] = bool(all(m in results["latency"]["single_query"] and
                                              np.isfinite(results["latency"]["single_query"][m]["median_ms"]) and
                                              results["latency"]["single_query"][m]["median_ms"] > 0 and
                                              m in results["latency"]["batch"] and
                                              results["latency"]["batch"][m]["median_qps"] > 0 for m in need_lat) and
                                          all(np.isfinite(v["median_ms"]) and v["median_ms"] > 0
                                              for v in results["latency"]["components"].values()))
        need_boot = ["freeze_router_vs_base", "rag_prompt_top4_vs_base", "freeze_router_vs_rag_prompt_top4",
                     "freeze_router_vs_rag_blend_top4", "rag_copy_top1_vs_freeze_router", "rag_copy_top1_vs_base"]
        def _finite_boot(b):
            if not isinstance(b, dict) or len(b) == 0:
                return False
            ok = True
            for kk, v in b.items():
                if kk in ("a", "b") or v is None:
                    continue
                if not (np.isfinite(v["ci95"][0]) and np.isfinite(v["ci95"][1])):
                    ok = False
            return ok
        checks["bootstrap_done"] = bool(all(all(k in results["splits"][s]["bootstrap"] and
                                                _finite_boot(results["splits"][s]["bootstrap"][k]) for k in need_boot)
                                            for s in qspec))

        def _method_ok(mname, m):
            if not (np.isfinite(m["acc"]) and 0.0 <= m["acc"] <= 1.0):
                return False
            if mname != "rag_copy_top1":
                return bool(m["nll"] is not None and np.isfinite(m["nll"]) and
                            m["ppl"] is not None and np.isfinite(m["ppl"]))
            return True
        checks["all_methods_ran"] = bool(all(_method_ok(mn, m) for s in qspec
                                             for mn, m in results["splits"][s]["methods"].items()))
        checks["exact_memory_retrieval_sanity"] = bool(results["splits"]["test_mem"]["retrieval"]["exact_sim_top1_rate"] >= 0.95)
    except Exception as e:
        import traceback
        traceback.print_exc()
        checks["error"] = repr(e)
        for k in ["queries_identical_across_methods", "split_counts_ok", "queries_grid_aligned", "index_sizes_recorded",
                  "latency_measured", "bootstrap_done", "all_methods_ran", "exact_memory_retrieval_sanity"]:
            checks.setdefault(k, False)
    results["checks"] = checks
    results["verdict"] = "PASS" if all(v is True for v in checks.values()) else "FAIL"
    results["failed_checks"] = [k for k, v in checks.items() if v is not True]

    # 6) descriptive outcomes (who is faster / more accurate, with CIs)
    try:
        sq = results["latency"]["single_query"]
        bt = results["latency"]["batch"]
        rag_p4_ms = sq["rag_prompt_top4"]["median_ms"]
        rag_b4_ms = sq["rag_blend_top4"]["median_ms"]
        rag_copy_ms = sq["rag_copy_top1"]["median_ms"]
        outcomes = {
            "single_query_median_ms": {m: sq[m]["median_ms"] for m in sq},
            "batch_qps": {m: bt[m]["median_qps"] for m in bt},
            "speed_vs_rag_prompt_top4": {
                m: {"speedup_x": float(rag_p4_ms / sq[m]["median_ms"]),
                    "freeze_or_method_faster": bool(sq[m]["median_ms"] < rag_p4_ms)}
                for m in ["base", "freeze_always", "freeze_router", "rag_blend_top4", "rag_copy_top1"]
            },
            "accuracy": {},
            "storage_bytes": {"rag_total": rag_store["total_bytes"], "freeze_index": freeze_store["total_index_bytes"],
                              "rag_bytes_per_token": rag_store["bytes_per_corpus_token"],
                              "freeze_bits_per_token": freeze_store["bits_per_token_index"],
                              "rag_over_freeze_ratio": results["index"]["storage_ratio_rag_over_freeze_total"]},
        }
        for s in qspec:
            met = results["splits"][s]["methods"]
            acc_rank = sorted([m for m in met if m != "rag_copy_top1"], key=lambda m: -met[m]["acc"])
            ppl_rank = sorted([m for m in met if met[m]["ppl"] is not None], key=lambda m: met[m]["ppl"])
            outcomes["accuracy"][s] = {
                "acc_ranking": [(m, met[m]["acc"]) for m in acc_rank],
                "acc_ranking_incl_copy": [(m, met[m]["acc"]) for m in sorted(met, key=lambda m: -met[m]["acc"])],
                "ppl_ranking": [(m, met[m]["ppl"]) for m in ppl_rank],
                "freeze_router_vs_rag_prompt_top4": results["splits"][s]["bootstrap"]["freeze_router_vs_rag_prompt_top4"],
                "freeze_router_vs_rag_blend_top4": results["splits"][s]["bootstrap"]["freeze_router_vs_rag_blend_top4"],
                "rag_copy_top1_vs_freeze_router": results["splits"][s]["bootstrap"]["rag_copy_top1_vs_freeze_router"],
                "rag_copy_top1_vs_base": results["splits"][s]["bootstrap"]["rag_copy_top1_vs_base"],
            }
        results["outcomes"] = outcomes
    except Exception as e:
        import traceback
        traceback.print_exc()
        results["outcomes"] = {"error": repr(e)}

    results["times_s"] = {"total": round(time.time() - t_start, 1)}
    with open(os.path.join(art, "rag_compare_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    log(f"[rag-compare] checks={checks}")
    log(f"[rag-compare] VERDICT: {results['verdict']} (failed: {results['failed_checks']})")
    log(f"[rag-compare] saved rag_compare_results.json; elapsed {results['times_s']['total']}s")
    try:
        import exp5_rag_plots
        exp5_rag_plots.make_plots(os.path.join(art, "rag_compare_results.json"),
                                  os.path.join(art, "plots_rag_compare.png"))
        log("[rag-compare] plots saved")
    except Exception as e:
        import traceback
        traceback.print_exc()
        log("[rag-compare] PLOT ERROR", repr(e))
    return results
