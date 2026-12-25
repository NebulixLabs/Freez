"""Exp5 eval stage: evaluate base + retrieved-cluster slices on train/freeze/held-out splits,
calibrate routers (entropy, sim, query-only LR, acceptance-feature LR, HGB classifier,
HGB gain regressor), run controls, generation demo, write results.json (incl. bootstrap
CIs and pre-registered criteria).
Final tests (test_mem, test_gen) are untouched during router calibration.
"""
import json
import math
import os
import pickle
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from exp5_core import adapter_apply

QUERY_FEATURE_NAMES = ["entropy", "top1_prob", "margin", "sim1", "sim2", "sim_gap",
                       "h_norm", "log_entropy", "ent_x_sim1"]
ACCEPT_FEATURE_NAMES = ["p1_ret", "margin_ret", "ent_ret", "delta_p1", "delta_margin", "delta_ent",
                        "delta_norm", "cos_hd", "top1_same", "kl_base_ret"]
ACCEPT_KEYS = ["p1_ret", "margin_ret", "ent_ret", "delta_p1", "delta_margin", "delta_ent",
               "delta_norm", "cos_hd", "top1_same", "kl_br"]
FEATURE_NAMES = QUERY_FEATURE_NAMES + ACCEPT_FEATURE_NAMES  # 19 router features
ROUTER_NAMES = ["entropy", "sim", "lr", "lr_acc", "hgb", "hgb_reg"]
BOOT_N_BOOT = 1000
PPOCR = 20.0  # PPL is reported as exp(20) when mean NLL > 20 (cap), like Exp4
GAIN_EPS = 0.01
N_BOOT = 500


# ----------------------------------------------------------------------------- helpers
def build_query_features(d):
    ent = d["entropy"].astype(np.float32)
    s1 = d["sim1"].astype(np.float32)
    return np.stack([ent, d["p1"], d["margin"], s1, d["sim2"], s1 - d["sim2"], d["hnorm"],
                     np.log(ent + 0.01), ent * s1], axis=1).astype(np.float32)


def build_acc_features(d):
    return np.stack([d["p1_ret"], d["margin_ret"], d["ent_ret"], d["delta_p1"], d["delta_margin"],
                     d["delta_ent"], d["delta_norm"], d["cos_hd"], d["top1_same"], d["kl_br"]],
                    axis=1).astype(np.float32)


def build_features(d):
    """All 19 router features: 9 query-side + 10 candidate-slice acceptance features."""
    return np.concatenate([build_query_features(d), build_acc_features(d)], axis=1).astype(np.float32)


def query_feature_row(ent, p1, margin, sim1, sim2, gap, hnorm):
    return np.array([[ent, p1, margin, sim1, sim2, gap, hnorm,
                      math.log(max(ent, 0.0) + 0.01), ent * sim1]], dtype=np.float32)


def ppl_of(nll_mean):
    return math.exp(min(float(nll_mean), PPOCR))


def best_topk(score, nll_b, nll_r):
    """Route the top-k positions by `score` (higher = route). k chosen to minimize total NLL."""
    N = len(score)
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(-score, kind="stable")
    sb = nll_b[order].astype(np.float64)
    sr = nll_r[order].astype(np.float64)
    deltas = np.empty(N + 1, dtype=np.float64)
    deltas[0] = 0.0
    np.cumsum(sr - sb, out=deltas[1:])
    k = int(np.argmin(deltas))
    total_base = float(sb.sum())
    best_total = total_base + float(deltas[k])
    if k == 0:
        thr = float("inf")
    elif k == N:
        thr = float(np.min(score)) - 1e-12
    else:
        thr = float(score[order[k - 1]] - 1e-12)
    return {"k": k, "route_rate": k / N, "threshold": thr, "direction": 1,
            "total_nll": best_total, "base_total_nll": total_base,
            "gain": -float(deltas[k]), "n": N}


def apply_rule(score, spec):
    s = np.asarray(score, dtype=np.float64)
    if spec["direction"] == -1:
        s = -s
    return s >= spec["threshold"]


def boot_gain_ci(nll_a, nll_b, seq, seed, n_boot=N_BOOT):
    """Paired window bootstrap for mean NLL gain (nll_a - nll_b; positive = b is better)."""
    n = len(nll_a)
    assert n % seq == 0, (n, seq)
    nwin = n // seq
    win_gain = (np.asarray(nll_a, dtype=np.float64) - np.asarray(nll_b, dtype=np.float64)).reshape(nwin, seq).sum(axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nwin, size=(n_boot, nwin))
    means = win_gain[idx].sum(axis=1) / (nwin * seq)
    mean = float(win_gain.sum() / (nwin * seq))
    return {"mean_nll_gain": mean, "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "ppl_ratio_a_over_b": math.exp(min(PPOCR, max(-PPOCR, -mean))), "n_windows": int(nwin), "n_boot": int(n_boot)}


def metrics(nll, corr, routed, ret_used, trained_mask, base_params, slice_params,
            use_slices=True, gain=None, label=None):
    n = len(nll)
    mean_nll = float(np.mean(nll))
    routed = np.asarray(routed, dtype=bool)
    k = int(routed.sum())
    if use_slices and k > 0:
        r = ret_used[routed]
        ndef = int(np.unique(r[trained_mask[r]]).size)
    else:
        ndef = 0
    out = {"n": int(n), "nll": mean_nll, "ppl": ppl_of(mean_nll), "ppl_capped": bool(mean_nll > PPOCR),
           "acc": float(np.mean(corr)), "routed": k, "route_rate": k / n if n else 0.0,
           "n_defrozen": ndef, "active_params": int(base_params + ndef * slice_params)}
    if gain is not None and k > 0:
        g = gain[routed]
        out["mean_gain_routed"] = float(np.mean(g))
        if label is not None:
            lab = label[routed]
            pos = int(lab.sum())
            out["precision"] = pos / k
            out["routed_gain_pos"] = pos
    if label is not None and label.sum() > 0:
        out["base_rate_gain_pos"] = float(label.mean())
    return out


def accept_stats_from_logits(logits_b, logits_r, h, h2, ret=None):
    """Cheap candidate-acceptance features computed after applying the retrieved slice."""
    del ret
    probs = F.softmax(logits_b, dim=-1)
    t2 = probs.topk(2, dim=-1)
    p1 = t2.values[:, 0]
    margin = t2.values[:, 0] - t2.values[:, 1]
    ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
    probs_r = F.softmax(logits_r, dim=-1)
    t2r = probs_r.topk(2, dim=-1)
    p1_r = t2r.values[:, 0]
    margin_r = t2r.values[:, 0] - t2r.values[:, 1]
    ent_r = -(probs_r * probs_r.clamp_min(1e-12).log()).sum(-1)
    dnorm = (h2.float() - h.float()).norm(dim=-1)
    cos = F.cosine_similarity(h2.float(), h.float(), dim=-1)
    same = (logits_r.argmax(-1) == logits_b.argmax(-1)).float()
    kl = (probs * (probs.clamp_min(1e-12).log() - probs_r.clamp_min(1e-12).log())).sum(-1).clamp_min(0.0)
    return {"p1": p1, "margin": margin, "entropy": ent,
            "p1_ret": p1_r, "margin_ret": margin_r, "ent_ret": ent_r,
            "delta_p1": p1_r - p1, "delta_margin": margin_r - margin, "delta_ent": ent_r - ent,
            "delta_norm": dnorm, "cos_hd": cos, "top1_same": same, "kl_br": kl}


# ----------------------------------------------------------------------------- eval pass
def adapted_nll_acc(H, Y, cid, W_in, W_out, E):
    N = H.size(0)
    nll = torch.empty(N, device=H.device)
    corr = torch.zeros(N, dtype=torch.bool, device=H.device)
    order = torch.argsort(cid)
    cid_s = cid[order]
    uniq, counts = torch.unique_consecutive(cid_s, return_counts=True)
    s = 0
    for c, cnt in zip(uniq.tolist(), counts.tolist()):
        rows = order[s:s + cnt]
        s += cnt
        h2 = adapter_apply(H[rows], W_in[c], W_out[c])
        logits = h2 @ E.T
        nll[rows] = F.cross_entropy(logits, Y[rows], reduction="none")
        corr[rows] = logits.argmax(-1) == Y[rows]
    return nll, corr


def global_nll_acc(H, Y, Win, Wout, E, bs=2048):
    N = H.size(0)
    nll = torch.empty(N, device=H.device)
    corr = torch.zeros(N, dtype=torch.bool, device=H.device)
    for i in range(0, N, bs):
        h = H[i:i + bs]
        y = Y[i:i + bs]
        logits = adapter_apply(h, Win, Wout) @ E.T
        nll[i:i + bs] = F.cross_entropy(logits, y, reduction="none")
        corr[i:i + bs] = logits.argmax(-1) == y
    return nll, corr


def retrieved_slice_batched(hf_flat, ret, W_in, W_out):
    """Apply each position's retrieved rank-r slice in one vectorized pass."""
    win = W_in[ret]
    wout = W_out[ret]
    a = F.gelu(torch.einsum("nd,nrd->nr", hf_flat, win))
    delta = torch.einsum("nr,ndr->nd", a, wout)
    return hf_flat + delta


@torch.no_grad()
def eval_split(name, start, end, n_tokens, model, centroids, W_in, W_out, gWin, gWout,
               codes, perm_map, tokens, cfg, device, freeze_corpus):
    t0 = time.time()
    seq = cfg["seq_len"]
    batch_w = cfg["eval_batch_windows"]
    n_windows = max(1, n_tokens // seq)
    stride = max(seq, (end - start - seq - 1) // n_windows)
    rng = np.random.default_rng(cfg["seed"] + zlib.crc32(name.encode()) % 100000)
    offs = np.arange(n_windows, dtype=np.int64) * stride
    if stride > seq:
        offs += rng.integers(0, stride - seq + 1, size=n_windows)
    starts = start + offs
    rng_ret = np.random.default_rng(cfg["seed"] + zlib.crc32((name + "_rand").encode()) % 100000)
    E = model.tok_emb.weight.detach().float().to(device)
    C = centroids.float().to(device)
    K = C.size(0)
    perm_map_t = torch.from_numpy(np.asarray(perm_map, dtype=np.int64)).to(device)
    acc_names = ["p1_ret", "margin_ret", "ent_ret", "delta_p1", "delta_margin", "delta_ent",
                 "delta_norm", "cos_hd", "top1_same", "kl_br"]
    float_names = ["nll_base", "nll_ret", "nll_wrong", "nll_shuf", "nll_rand", "nll_global",
                   "entropy", "p1", "margin", "sim1", "sim2", "gap", "hnorm"] + acc_names
    bnames = ["corr_base", "corr_ret", "corr_wrong", "corr_shuf", "corr_rand", "corr_global"]
    out = {k: [] for k in float_names + bnames}
    out["ret"] = []
    out["ret_wrong"] = []
    out["ret_shuf"] = []
    out["ret_rand"] = []
    for bi in range(0, n_windows, batch_w):
        st = starts[bi:bi + batch_w]
        b = len(st)
        idx_np = np.empty((b, seq), dtype=np.int64)
        y_np = np.empty((b, seq), dtype=np.int64)
        for i, s in enumerate(st):
            idx_np[i] = tokens[s:s + seq]
            y_np[i] = tokens[s + 1:s + seq + 1]
        idx = torch.from_numpy(idx_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            h = model.forward_hidden(idx)
        hf = h.float()
        q = model.query(hf)
        N = b * seq
        hf_flat = hf.view(N, -1)
        yf = y.view(N)
        q_flat = q.view(N, -1)
        logits_b = hf_flat @ E.T
        nll_b = F.cross_entropy(logits_b, yf, reduction="none")
        pred_b = logits_b.argmax(-1)
        corr_b = pred_b == yf
        probs_b = F.softmax(logits_b, dim=-1)
        del logits_b
        t2b = probs_b.topk(2, dim=-1)
        p1 = t2b.values[:, 0]
        margin = t2b.values[:, 0] - t2b.values[:, 1]
        ent = -(probs_b * probs_b.clamp_min(1e-12).log()).sum(-1)
        del t2b
        sims = q_flat @ C.T
        t2 = sims.topk(2, dim=-1)
        ret = t2.indices[:, 0]
        sim1 = t2.values[:, 0]
        sim2 = t2.values[:, 1]
        gap = sim1 - sim2
        hnorm = hf_flat.norm(dim=-1)
        ret_wrong = (ret + 7) % K
        ret_shuf = perm_map_t[ret]
        ret_rand = torch.from_numpy(rng_ret.integers(0, K, size=N).astype(np.int64)).to(device)
        # retrieved slice + candidate-acceptance stats (vectorized)
        h2_ret = retrieved_slice_batched(hf_flat, ret, W_in, W_out)
        logits_r = h2_ret @ E.T
        nll_ret = F.cross_entropy(logits_r, yf, reduction="none")
        pred_r = logits_r.argmax(-1)
        corr_ret = pred_r == yf
        probs_r = F.softmax(logits_r, dim=-1)
        t2r = probs_r.topk(2, dim=-1)
        p1_ret = t2r.values[:, 0]
        margin_ret = t2r.values[:, 0] - t2r.values[:, 1]
        ent_ret = -(probs_r * probs_r.clamp_min(1e-12).log()).sum(-1)
        del t2r, logits_r
        delta = h2_ret - hf_flat
        delta_p1 = p1_ret - p1
        delta_margin = margin_ret - margin
        delta_ent = ent_ret - ent
        delta_norm = delta.norm(dim=-1)
        cos_hd = F.cosine_similarity(h2_ret, hf_flat, dim=-1)
        top1_same = (pred_r == pred_b).float()
        kl_br = (probs_b * (probs_b.clamp_min(1e-12).log() - probs_r.clamp_min(1e-12).log())).sum(-1).clamp_min(0.0)
        del delta, probs_b, probs_r, h2_ret
        nll_wrong, corr_wrong = adapted_nll_acc(hf_flat, yf, ret_wrong, W_in, W_out, E)
        nll_shuf, corr_shuf = adapted_nll_acc(hf_flat, yf, ret_shuf, W_in, W_out, E)
        nll_rand, corr_rand = adapted_nll_acc(hf_flat, yf, ret_rand, W_in, W_out, E)
        nll_glob, corr_glob = global_nll_acc(hf_flat, yf, gWin, gWout, E)
        vals = [("nll_base", nll_b), ("nll_ret", nll_ret), ("nll_wrong", nll_wrong), ("nll_shuf", nll_shuf),
                ("nll_rand", nll_rand), ("nll_global", nll_glob), ("entropy", ent), ("p1", p1),
                ("margin", margin), ("sim1", sim1), ("sim2", sim2), ("gap", gap), ("hnorm", hnorm),
                ("p1_ret", p1_ret), ("margin_ret", margin_ret), ("ent_ret", ent_ret),
                ("delta_p1", delta_p1), ("delta_margin", delta_margin), ("delta_ent", delta_ent),
                ("delta_norm", delta_norm), ("cos_hd", cos_hd), ("top1_same", top1_same), ("kl_br", kl_br)]
        for k_, v_ in vals:
            out[k_].append(v_.float().cpu().numpy())
        for k_, v_ in [("corr_base", corr_b), ("corr_ret", corr_ret), ("corr_wrong", corr_wrong),
                       ("corr_shuf", corr_shuf), ("corr_rand", corr_rand), ("corr_global", corr_glob)]:
            out[k_].append(v_.cpu().numpy())
        out["ret"].append(ret.cpu().numpy().astype(np.int16))
        out["ret_wrong"].append(ret_wrong.cpu().numpy().astype(np.int16))
        out["ret_shuf"].append(ret_shuf.cpu().numpy().astype(np.int16))
        out["ret_rand"].append(ret_rand.cpu().numpy().astype(np.int16))
    res = {k: np.concatenate(v, axis=0) for k, v in out.items()}
    evdir = cfg["_eval_dir"]
    os.makedirs(evdir, exist_ok=True)
    np.savez(os.path.join(evdir, f"eval_{name}.npz"), **res)
    base_ppl = ppl_of(res["nll_base"].mean())
    ret_ppl = ppl_of(res["nll_ret"].mean())
    msg = (f"[eval] {name}: n={len(res['nll_base']):,} base PPL {base_ppl:.2f} | retrieved-adapter PPL {ret_ppl:.2f} | "
           f"time {time.time()-t0:.1f}s")
    print(msg, flush=True)
    return res


# ----------------------------------------------------------------------------- routers
def _pos_proba(clf, X):
    p = clf.predict_proba(X)
    return p[:, 1].astype(np.float32) if p.shape[1] > 1 else np.zeros(len(X), dtype=np.float32)


def onehot_ret(ret, K):
    ret = np.asarray(ret, dtype=np.int64)
    oh = np.zeros((len(ret), K), dtype=np.float32)
    oh[np.arange(len(ret)), ret] = 1.0
    return oh


def lr_acc_matrix(info, d):
    K = int(info["K"])
    return np.concatenate([build_features(d), onehot_ret(d["ret"], K)], axis=1).astype(np.float32)


def hgb_matrix(d):
    Xa = build_features(d)
    ret = np.asarray(d["ret"], dtype=np.float32).reshape(-1, 1)
    return np.concatenate([Xa, ret], axis=1).astype(np.float32)


def fit_routers(d_mem, d_gen, cfg, K):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score

    Xq = np.concatenate([build_query_features(d_mem), build_query_features(d_gen)], axis=0)
    Xa = np.concatenate([build_features(d_mem), build_features(d_gen)], axis=0)
    ret_all = np.concatenate([d_mem["ret"], d_gen["ret"]]).astype(np.int64)
    nb = np.concatenate([d_mem["nll_base"], d_gen["nll_base"]]).astype(np.float32)
    nr = np.concatenate([d_mem["nll_ret"], d_gen["nll_ret"]]).astype(np.float32)
    ent = np.concatenate([d_mem["entropy"], d_gen["entropy"]]).astype(np.float32)
    s1 = np.concatenate([d_mem["sim1"], d_gen["sim1"]]).astype(np.float32)
    N = len(nb)
    gain = nb - nr
    label = gain > GAIN_EPS
    rng = np.random.default_rng(cfg["seed"] + 77)
    perm = rng.permutation(N)
    n_val = int(0.25 * N)
    val_idx = perm[:n_val]
    tr_pool = perm[n_val:]
    n_lr = min(len(tr_pool), cfg["router_lr_samples"])
    n_lracc = min(len(tr_pool), cfg["router_lracc_samples"])
    n_hgb = min(len(tr_pool), cfg["router_hgb_samples"])
    lr_idx = tr_pool[:n_lr]
    lracc_idx = tr_pool[:n_lracc]
    hgb_idx = tr_pool[:n_hgb]
    print(f"[router] calib n={N:,} (mem {len(d_mem['nll_base']):,} + gen {len(d_gen['nll_base']):,}); "
          f"gain>{GAIN_EPS} rate={label.mean():.3f}; train lr={n_lr:,} lr_acc={n_lracc:,} hgb={n_hgb:,} "
          f"val={n_val:,}", flush=True)
    val = {"nb": nb[val_idx], "nr": nr[val_idx]}

    specs = {}
    specs["entropy"] = best_topk(ent[val_idx], val["nb"], val["nr"])
    hi = best_topk(s1[val_idx], val["nb"], val["nr"])
    lo = best_topk(-s1[val_idx], val["nb"], val["nr"])
    lo["direction"] = -1
    specs["sim"] = hi if hi["total_nll"] <= lo["total_nll"] else lo

    t_lr = time.time()
    scaler_lr = StandardScaler().fit(Xq[lr_idx])
    lr = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    lr.fit(scaler_lr.transform(Xq[lr_idx]), label[lr_idx].astype(np.int64))
    p_lr_val = _pos_proba(lr, scaler_lr.transform(Xq[val_idx]))
    specs["lr"] = best_topk(p_lr_val, val["nb"], val["nr"])
    auc_lr = float(roc_auc_score(label[val_idx], p_lr_val))
    print(f"[router] lr fitted in {time.time()-t_lr:.1f}s: val AUC {auc_lr:.4f} gain {specs['lr']['gain']:.1f}", flush=True)

    t_lr = time.time()
    Xla_tr = np.concatenate([Xa[lracc_idx], onehot_ret(ret_all[lracc_idx], K)], axis=1).astype(np.float32)
    scaler_lracc = StandardScaler().fit(Xla_tr)
    lr_acc = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    lr_acc.fit(scaler_lracc.transform(Xla_tr), label[lracc_idx].astype(np.int64))
    del Xla_tr
    Xla_val = np.concatenate([Xa[val_idx], onehot_ret(ret_all[val_idx], K)], axis=1).astype(np.float32)
    p_lracc_val = _pos_proba(lr_acc, scaler_lracc.transform(Xla_val))
    del Xla_val
    specs["lr_acc"] = best_topk(p_lracc_val, val["nb"], val["nr"])
    auc_lracc = float(roc_auc_score(label[val_idx], p_lracc_val))
    print(f"[router] lr_acc fitted in {time.time()-t_lr:.1f}s: val AUC {auc_lracc:.4f} gain {specs['lr_acc']['gain']:.1f}", flush=True)

    Xh = np.concatenate([Xa, ret_all.reshape(-1, 1).astype(np.float32)], axis=1).astype(np.float32)
    cat_idx = [Xa.shape[1]]
    t_hgb = time.time()
    hgb = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.08,
                                         categorical_features=cat_idx, random_state=cfg["seed"])
    hgb.fit(Xh[hgb_idx], label[hgb_idx].astype(np.int64))
    p_hgb_val = _pos_proba(hgb, Xh[val_idx])
    specs["hgb"] = best_topk(p_hgb_val, val["nb"], val["nr"])
    auc_hgb = float(roc_auc_score(label[val_idx], p_hgb_val))
    print(f"[router] hgb fitted in {time.time()-t_hgb:.1f}s: val AUC {auc_hgb:.4f} gain {specs['hgb']['gain']:.1f}", flush=True)

    t_hgb = time.time()
    y_gain = np.clip(gain, -3.0, 3.0).astype(np.float32)
    hgb_reg = HistGradientBoostingRegressor(max_iter=200, max_depth=6, learning_rate=0.08,
                                            categorical_features=cat_idx, random_state=cfg["seed"])
    hgb_reg.fit(Xh[hgb_idx], y_gain[hgb_idx])
    s_hgbreg_val = hgb_reg.predict(Xh[val_idx]).astype(np.float32)
    specs["hgb_reg"] = best_topk(s_hgbreg_val, val["nb"], val["nr"])
    auc_hgbreg = float(roc_auc_score(label[val_idx], s_hgbreg_val))
    print(f"[router] hgb_reg fitted in {time.time()-t_hgb:.1f}s: val AUC {auc_hgbreg:.4f} gain {specs['hgb_reg']['gain']:.1f}", flush=True)
    del Xh, Xq, Xa

    for name in ROUTER_NAMES:
        sp = specs[name]
        print(f"[router] val {name:8s}: route_rate {sp['route_rate']:.4f} total_nll {sp['total_nll']:.1f} "
              f"gain {sp['gain']:.1f} (base {sp['base_total_nll']:.1f})", flush=True)
    best = min(ROUTER_NAMES, key=lambda k: specs[k]["total_nll"])
    auc_ent = float(roc_auc_score(label[val_idx], -ent[val_idx]))
    print(f"[router] best on val = {best}; AUC(val) entropy {auc_ent:.4f} lr {auc_lr:.4f} "
          f"lr_acc {auc_lracc:.4f} hgb {auc_hgb:.4f} hgb_reg {auc_hgbreg:.4f}", flush=True)
    info = {"K": int(K), "scaler_lr": scaler_lr, "lr": lr, "scaler_lracc": scaler_lracc,
            "lr_acc": lr_acc, "hgb": hgb, "hgb_reg": hgb_reg, "specs": specs, "best": best,
            "query_feature_names": QUERY_FEATURE_NAMES, "accept_feature_names": ACCEPT_FEATURE_NAMES,
            "feature_names": FEATURE_NAMES, "hgb_categorical_features": cat_idx,
            "calib": {"n": int(N), "n_train_lr": int(n_lr), "n_train_lr_acc": int(n_lracc),
                      "n_train_hgb": int(n_hgb), "n_val": int(n_val),
                      "gain_pos_rate": float(label.mean()), "gain_eps": GAIN_EPS,
                      "auc_val_entropy": auc_ent, "auc_val_lr": auc_lr, "auc_val_lr_acc": auc_lracc,
                      "auc_val_hgb": auc_hgb, "auc_val_hgb_reg": auc_hgbreg,
                      "val_base_total_nll": float(val["nb"].sum()),
                      "val_gain_by_router": {k: v["gain"] for k, v in specs.items()}}}
    return info


def router_scores(info, d):
    out = {"entropy": d["entropy"].astype(np.float32), "sim": d["sim1"].astype(np.float32)}
    Xq = build_query_features(d)
    out["lr"] = _pos_proba(info["lr"], info["scaler_lr"].transform(Xq))
    Xla = lr_acc_matrix(info, d)
    out["lr_acc"] = _pos_proba(info["lr_acc"], info["scaler_lracc"].transform(Xla))
    Xh = hgb_matrix(d)
    out["hgb"] = _pos_proba(info["hgb"], Xh)
    out["hgb_reg"] = info["hgb_reg"].predict(Xh).astype(np.float32)
    return out


def eval_with_routers(d, info, cfg, split_name, base_params, slice_params, trained_mask):
    if hasattr(trained_mask, "detach"):
        trained_mask = trained_mask.detach().cpu().numpy().astype(bool)
    trained_mask = np.asarray(trained_mask, dtype=bool)
    nb = d["nll_base"].astype(np.float64)
    nr = d["nll_ret"].astype(np.float64)
    seq = cfg["seq_len"]
    K = int(info["K"])
    n = len(nb)
    gain = nb - nr
    label = gain > GAIN_EPS
    cb = d["corr_base"].astype(bool)
    cr = d["corr_ret"].astype(bool)
    ret = d["ret"].astype(np.int64)
    scores = router_scores(info, d)
    best = info["best"]
    rnames = [k for k in info["specs"].keys()]
    masks = {}
    for name in rnames:
        sp = info["specs"][name]
        masks[name] = apply_rule(scores[name], sp)
    masks["oracle"] = gain > 0
    rng = np.random.default_rng(cfg["seed"] + zlib.crc32((split_name + "rand").encode()) % 100000)
    m_rand = np.zeros(n, dtype=bool)
    kbest = int(masks[best].sum())
    if kbest > 0:
        m_rand[rng.choice(n, kbest, replace=False)] = True
    masks["random_matched"] = m_rand

    def mix(mask, nll_alt, corr_alt):
        nll = np.where(mask, nll_alt, nb)
        cor = np.where(mask, corr_alt, cb)
        return nll, cor

    res = {"positions": int(n), "gain_pos_rate": float(label.mean()), "mean_gain_all": float(gain.mean()),
           "n_windows": int(n // seq)}
    r = {}
    r["base"] = metrics(nb, cb, np.zeros(n, dtype=bool), ret, trained_mask, base_params, slice_params, gain=gain, label=label)
    r["always"] = metrics(nr, cr, np.ones(n, dtype=bool), ret, trained_mask, base_params, slice_params, gain=gain, label=label)
    m = masks["oracle"]
    nl, co = mix(m, nr, cr)
    r["oracle"] = metrics(nl, co, m, ret, trained_mask, base_params, slice_params, gain=gain, label=label)
    for name in rnames:
        m = masks[name]
        nl, co = mix(m, nr, cr)
        r[name] = metrics(nl, co, m, ret, trained_mask, base_params, slice_params, gain=gain, label=label)
    m = m_rand
    nl, co = mix(m, nr, cr)
    r["random_matched"] = metrics(nl, co, m, ret, trained_mask, base_params, slice_params, gain=gain, label=label)
    r["best"] = dict(r[best])
    res["routers"] = r
    res["best_router"] = best

    # AUC of each router score for the "slice helps" label
    try:
        from sklearn.metrics import roc_auc_score
        aucs = {}
        for k in rnames:
            s = scores[k].astype(np.float64)
            if info["specs"][k]["direction"] == -1:
                s = -s
            aucs[k] = float(roc_auc_score(label, s))
        res["auc_gain"] = aucs
    except Exception as e:
        res["auc_gain"] = {"error": str(e)}

    # controls: apply the best router mask but use wrong / shuffled / random-cluster / global adapters
    mb = masks[best]
    c = {}
    for cname, nlk, cok, rk in [("wrong_cluster", "nll_wrong", "corr_wrong", "ret_wrong"),
                                ("shuffled_keys", "nll_shuf", "corr_shuf", "ret_shuf"),
                                ("random_cluster", "nll_rand", "corr_rand", "ret_rand")]:
        nl_k = d[nlk].astype(np.float64)
        co_k = d[cok].astype(bool)
        g_k = nb - nl_k
        nl, co = mix(mb, nl_k, co_k)
        ret_k = d[rk].astype(np.int64)
        c[cname] = metrics(nl, co, mb, ret_k, trained_mask, base_params, slice_params,
                           gain=g_k, label=(g_k > GAIN_EPS))
    ng = d["nll_global"].astype(np.float64)
    cg = d["corr_global"].astype(bool)
    nl, co = mix(mb, ng, cg)
    c["global_adapter_routed"] = metrics(nl, co, mb, ret, trained_mask, base_params, slice_params,
                                         use_slices=False, gain=nb - ng, label=((nb - ng) > GAIN_EPS))
    c["global_adapter_always"] = metrics(ng, cg, np.ones(n, dtype=bool), ret, trained_mask, base_params, slice_params,
                                         use_slices=False, gain=nb - ng, label=((nb - ng) > GAIN_EPS))
    res["controls"] = c

    # retrieval stats: nearest-centroid codebook usage and similarity
    counts = np.bincount(ret, minlength=K)
    res["retrieval"] = {"n_clusters_used": int((counts > 0).sum()),
                        "top1_cluster_share": float(counts.max() / n), "cluster_counts": counts.tolist(),
                        "sim1_mean": float(d["sim1"].mean()), "sim1_std": float(d["sim1"].std())}

    # window-level paired bootstrap CIs on NLL gains (first - second; positive = second better)
    seed = cfg["seed"] + zlib.crc32((split_name + "boot").encode()) % 100000
    nl_best = np.where(mb, nr, nb)
    nl_ent = np.where(masks["entropy"], nr, nb)
    nl_orc = np.where(masks["oracle"], nr, nb)
    nl_glob = np.where(mb, ng, nb)
    res["bootstrap"] = {
        "best_vs_base": boot_gain_ci(nb, nl_best, seq, seed + 1),
        "always_vs_base": boot_gain_ci(nb, nr, seq, seed + 2),
        "entropy_vs_base": boot_gain_ci(nb, nl_ent, seq, seed + 3),
        "oracle_vs_base": boot_gain_ci(nb, nl_orc, seq, seed + 4),
        "best_vs_entropy": boot_gain_ci(nl_ent, nl_best, seq, seed + 5),
        "best_vs_random": boot_gain_ci(np.where(m_rand, nr, nb), nl_best, seq, seed + 6),
        "best_vs_global": boot_gain_ci(nl_glob, nl_best, seq, seed + 7),
        "best_vs_always": boot_gain_ci(nr, nl_best, seq, seed + 8),
    }
    return res


# ----------------------------------------------------------------------------- generation
@torch.no_grad()
def generate_one(model, tokens, start_pos, prompt_len, new_tokens, cfg, device, centroids, experts,
                 info, mode, tokenizer, base_params, slice_params, trained_mask_np):
    seq = cfg["seq_len"]
    ids = [int(x) for x in tokens[start_pos:start_pos + prompt_len]]
    truth = [int(x) for x in tokens[start_pos + prompt_len:start_pos + prompt_len + new_tokens]]
    E = model.tok_emb.weight.detach().float().to(device)
    C = centroids.float().to(device)
    W_in, W_out = experts["W_in"].to(device), experts["W_out"].to(device)
    best = info["best"] if info is not None else None
    used = set()
    routes = 0
    gen = []
    for _ in range(new_tokens):
        idx = torch.tensor([ids[-seq:]], device=device, dtype=torch.long)
        h = model.forward_hidden(idx)[:, -1].float()
        logits = h @ E.T
        if mode == "router":
            q = model.query(h)
            sims = q @ C.T
            t2 = sims.topk(2, dim=-1)
            ret_id = int(t2.indices[0, 0].item())
            sim1 = float(t2.values[0, 0].item())
            sim2 = float(t2.values[0, 1].item())
            h2 = adapter_apply(h, W_in[ret_id], W_out[ret_id])
            logits_r = h2 @ E.T
            dec = accept_stats_from_logits(logits, logits_r, h, h2,
                                           torch.tensor([ret_id], device=device))

            def _f(x):
                return np.array([float(x.reshape(-1)[0].item())], dtype=np.float32)

            d1 = {"entropy": _f(dec["entropy"]), "p1": _f(dec["p1"]), "margin": _f(dec["margin"]),
                  "sim1": np.array([sim1], dtype=np.float32), "sim2": np.array([sim2], dtype=np.float32),
                  "hnorm": _f(h.norm(dim=-1)), "ret": np.array([ret_id], dtype=np.int64)}
            for k in ACCEPT_KEYS:
                d1[k] = _f(dec[k])
            sc = router_scores(info, d1)
            sp = info["specs"][best]
            route = bool(apply_rule(sc[best], sp)[0])
            if route:
                routes += 1
                logits = logits_r
                if trained_mask_np[ret_id]:
                    used.add(ret_id)
        nt = int(logits.argmax(-1).item())
        ids.append(nt)
        gen.append(nt)
    matches = sum(int(a == b) for a, b in zip(gen, truth))
    n_def = len(used)
    return {"start_pos": int(start_pos), "matches": int(matches), "n_new": int(new_tokens),
            "match_rate": matches / new_tokens, "routes": int(routes), "gen_text": tokenizer.decode(gen),
            "truth_text": tokenizer.decode(truth), "n_defrozen": n_def,
            "active_params": int(base_params + n_def * slice_params)}


@torch.no_grad()
def index_integrity_check(model, tokens, codes, splits, fs, fe, seq, cfg, device, centroids, n_per_split=24):
    """Recompute codes for aligned Freeze-corpus windows exactly as during Freeze encoding and compare
    with the stored uint8 bytes. Windows are sampled from freeze_fit, calib_mem and test_mem."""
    C = centroids.float().to(device)
    d = model.cfg["d_model"]
    out_splits = {}
    tot_m = tot_n = 0
    for name in ["freeze_fit", "calib_mem", "test_mem"]:
        sp = splits[name]
        k0 = (sp["start"] - fs + seq - 1) // seq
        k1 = (sp["end"] - fs) // seq  # exclusive
        total = k1 - k0
        nw = min(n_per_split, total)
        if nw <= 1:
            ks = [int(k0)]
        else:
            ks = sorted(set(int(k0 + round(i * (total - 1) / (nw - 1))) for i in range(nw)))
        m = n = 0
        for w0 in range(0, len(ks), 8):
            kb = ks[w0:w0 + 8]
            idx = np.stack([np.asarray(tokens[fs + k * seq: fs + (k + 1) * seq], dtype=np.int64) for k in kb])
            idx_t = torch.from_numpy(idx).to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                h = model.forward_hidden(idx_t)
            q = model.query(h).reshape(-1, d)
            c = (q @ C.T).argmax(dim=-1).to(torch.uint8).cpu().numpy().reshape(len(kb), seq)
            for j, k in enumerate(kb):
                stored = np.asarray(codes[k * seq:(k + 1) * seq])
                m += int((c[j] == stored).sum())
                n += int(seq)
        out_splits[name] = {"checked_positions": n, "matches": m, "match_rate": m / max(1, n),
                            "match_all": bool(m == n)}
        tot_m += m
        tot_n += n
    return {"checked_positions": tot_n, "matches": tot_m, "match_rate": tot_m / max(1, tot_n),
            "match_all": bool(tot_m == tot_n), "by_split": out_splits}


# ----------------------------------------------------------------------------- criteria
def compute_criteria(results, info, K, cfg):
    tm = results["splits"]["test_mem"]
    tg = results["splits"]["test_gen"]
    tr = results["splits"]["train"]
    rb = tm["routers"]["base"]; rbest = tm["routers"]["best"]; rent = tm["routers"]["entropy"]
    rrand = tm["routers"]["random_matched"]; rorc = tm["routers"]["oracle"]
    ralways = tm["routers"]["always"]
    gb = tg["routers"]["base"]; gbest = tg["routers"]["best"]
    tb = tr["routers"]["base"]; tbest = tr["routers"]["best"]
    crit = {
        "base_trained_sanity": bool(tb["ppl"] < gb["ppl"] and tb["ppl"] < rb["ppl"]),
        "base_ppl_reasonable": bool(1.0 < gb["ppl"] < 500.0),
        "router_improves_memory": bool(rbest["ppl"] <= rb["ppl"] * (1.0 - cfg["crit_min_rel_gain"])),
        "router_beats_entropy_test_mem": bool(rbest["ppl"] < rent["ppl"]),
        "router_beats_always_test_mem": bool(rbest["ppl"] < ralways["ppl"]),
        "router_beats_random_test_mem": bool(rbest["ppl"] < rrand["ppl"]),
        "router_beats_global_adapter": bool(rbest["ppl"] < tm["controls"]["global_adapter_routed"]["ppl"]),
        "router_no_harm_general": bool(gbest["ppl"] <= gb["ppl"] * 1.01),
        "oracle_upper_bound": bool(rorc["ppl"] <= rbest["ppl"] + 1e-6 * rbest["ppl"]),
        "controls_worse_than_router": bool(all(tm["controls"][c]["ppl"] > rbest["ppl"] for c in
                                                ["wrong_cluster", "shuffled_keys", "random_cluster"])),
        "index_integrity": bool(results.get("index_integrity", {}).get("match_rate", 0.0)
                                >= cfg.get("crit_min_index_integrity", 0.999)),
        "active_params_grow": bool(rbest["n_defrozen"] >= max(2, K // 4)),
        "train_not_harmed": bool(tbest["ppl"] <= tb["ppl"] * 1.01),
        "best_is_calibrated_on_val": bool(best_chosen_by_val(info)),
    }
    return crit


def best_chosen_by_val(info):
    best = info["best"]
    return all(info["specs"][best]["total_nll"] <= sp["total_nll"] + 1e-6 for sp in info["specs"].values())


# ----------------------------------------------------------------------------- stage
def stage_eval(paths, cfg, profile):
    from exp5_run import load_base_model, seed_all
    from tokenizers import Tokenizer
    seed_all(cfg["seed"])
    t0 = time.time()
    art = paths["artifacts"]
    evdir = os.path.join(art, "eval")
    os.makedirs(evdir, exist_ok=True)
    cfg = dict(cfg)
    cfg["_eval_dir"] = evdir
    device = "cuda"
    with open(os.path.join(paths["data"], "splits.json"), encoding="utf-8") as f:
        sm = json.load(f)
    splits = sm["splits"]
    tokens = np.memmap(os.path.join(paths["data"], "tokens.bin"), dtype=np.uint16, mode="r")
    model, ck = load_base_model(paths, cfg, device)
    E = model.tok_emb.weight.detach().float().to(device)
    cinfo = torch.load(os.path.join(art, "centroids.pt"), map_location="cpu", weights_only=False)
    centroids = cinfo["centroids"].float()
    codes = np.load(os.path.join(art, "codes.npy"), mmap_mode="r")
    experts = torch.load(os.path.join(art, "experts.pt"), map_location="cpu", weights_only=False)
    W_in = experts["W_in"].float().to(device)
    W_out = experts["W_out"].float().to(device)
    gWin = experts["global_W_in"].float().to(device)
    gWout = experts["global_W_out"].float().to(device)
    trained_mask_np = experts["trained"].cpu().numpy().astype(bool)
    trained_mask = torch.from_numpy(trained_mask_np).to(device)
    K = int(cinfo["n_experts"])
    rank = int(experts["rank"])
    d = model.cfg["d_model"]
    base_params = model.num_params()
    slice_params = 2 * rank * d
    perm_map = np.random.default_rng(cfg["seed"] + 555).permutation(K)
    fs, fe = splits["freeze_fit"]["start"], splits["test_mem"]["end"]
    freeze_corpus = (fs, fe)
    print(f"[eval] base_params={base_params:,} slice_params={slice_params:,} K={K} pool={K*slice_params:,} "
          f"total={base_params + K*slice_params:,} trained_slices={int(trained_mask_np.sum())}", flush=True)

    with open(os.path.join(art, "freeze_meta.json"), encoding="utf-8") as f:
        freeze_meta = json.load(f)
    t_ii = time.time()
    index_integrity = index_integrity_check(model, tokens, codes, splits, fs, fe, cfg["seq_len"], cfg, device, centroids)
    index_integrity["check_time_s"] = round(time.time() - t_ii, 2)
    print(f"[eval] index integrity: {index_integrity['matches']:,}/{index_integrity['checked_positions']:,} "
          f"aligned positions match stored codes ({index_integrity['match_rate']:.6f})", flush=True)
    t_eval = time.time()
    ev = {}
    for name in ["train", "freeze_fit", "calib_mem", "calib_gen", "test_mem", "test_gen"]:
        sp = splits[name]
        ev[name] = eval_split(name, sp["start"], sp["end"], cfg["eval_tokens"][name], model, centroids,
                              W_in, W_out, gWin, gWout, codes, perm_map, tokens, cfg, device, freeze_corpus)
    t_eval = time.time() - t_eval

    t_rt = time.time()
    info = fit_routers(ev["calib_mem"], ev["calib_gen"], cfg, K)
    cfg["_router_fit_time_s"] = round(time.time() - t_rt, 1)
    with open(os.path.join(art, "router_models.pkl"), "wb") as f:
        pickle.dump(info, f)

    with open(os.path.join(paths["artifacts"], "train_log.json"), encoding="utf-8") as f:
        train_log = json.load(f)

    results = {
        "experiment": "exp5_fineweb",
        "profile": profile,
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "model_config": model.cfg,
        "data": {k: v for k, v in sm.items() if k != "preview"},
        "train": {k: train_log[k] for k in ["steps", "tokens_seen", "params", "elapsed_s", "final_val"] if k in train_log},
        "freeze": {k: v for k, v in freeze_meta.items() if k != "fit_stats"},
        "base_params": base_params, "slice_params": slice_params, "n_experts": K,
        "trained_experts": int(trained_mask_np.sum()),
        "trained_experts_list": [int(i) for i in np.where(trained_mask_np)[0]],
        "pool_params": K * slice_params, "total_params": base_params + K * slice_params,
        "base_share_without_defreeze": base_params / (base_params + K * slice_params),
        "index_integrity": index_integrity,
        "router": {"best": info["best"],
                   "query_feature_names": QUERY_FEATURE_NAMES,
                   "accept_feature_names": ACCEPT_FEATURE_NAMES,
                   "features": FEATURE_NAMES,
                   "hgb_categorical_features": info["hgb_categorical_features"],
                   "specs": {k: {kk: (None if isinstance(vv, float) and not math.isfinite(vv) else vv)
                                 for kk, vv in v.items()} for k, v in info["specs"].items()},
                   "calib": info["calib"]},
        "splits": {},
        "times_s": {"eval_pass": round(t_eval, 1), "router_fit": cfg["_router_fit_time_s"]},
    }
    for name in ["train", "freeze_fit", "calib_mem", "calib_gen", "test_mem", "test_gen"]:
        results["splits"][name] = eval_with_routers(ev[name], info, cfg, name, base_params, slice_params, trained_mask)
        rr = results["splits"][name]["routers"]
        print(f"[eval] {name:10s} base PPL {rr['base']['ppl']:.2f} | best({info['best']}) PPL {rr['best']['ppl']:.2f} "
              f"route {rr['best']['route_rate']:.3f} defrozen {rr['best']['n_defrozen']} | entropy PPL {rr['entropy']['ppl']:.2f} | "
              f"always PPL {rr['always']['ppl']:.2f} | oracle PPL {rr['oracle']['ppl']:.2f}", flush=True)
        auc = results["splits"][name].get("auc_gain", {})
        print(f"[eval] {name:10s} AUC: " + " ".join(f"{k}={auc.get(k, float('nan')):.4f}" for k in ROUTER_NAMES), flush=True)

    # criteria (pre-registered in config / config.json)
    crit = compute_criteria(results, info, K, cfg)
    results["criteria"] = crit
    results["verdict"] = "PASS" if all(crit.values()) else "FAIL"
    results["failed_criteria"] = [k for k, v in crit.items() if not v]
    print(f"[eval] CRITERIA {crit}", flush=True)
    print(f"[eval] VERDICT: {results['verdict']} (failed: {results['failed_criteria']})", flush=True)
    with open(os.path.join(art, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print(f"[eval] saved partial results.json (generation pending); elapsed {time.time()-t0:.1f}s", flush=True)

    # generation demo (base vs best router)
    try:
        tokenizer = Tokenizer.from_file(os.path.join(paths["data"], "tokenizer.json"))
        gen = {}
        pl, ng = cfg["gen_prompt_len"], cfg["gen_new_tokens"]
        for name in ["test_mem", "test_gen"]:
            sp = splits[name]
            rows = []
            for i in range(cfg["gen_prompts"]):
                frac = 0.05 + 0.75 * (i / max(1, cfg["gen_prompts"] - 1)) if cfg["gen_prompts"] > 1 else 0.1
                start = sp["start"] + int(frac * (sp["tokens"] - pl - ng - 2))
                b = generate_one(model, tokens, start, pl, ng, cfg, device, centroids, experts, None, "base",
                                 tokenizer, base_params, slice_params, trained_mask_np)
                r = generate_one(model, tokens, start, pl, ng, cfg, device, centroids, experts, info, "router",
                                 tokenizer, base_params, slice_params, trained_mask_np)
                rows.append({"start": int(start), "base": b, "router": r})
            gen[name] = rows
            bm = sum(x["base"]["matches"] for x in rows)
            rm = sum(x["router"]["matches"] for x in rows)
            tot = sum(x["base"]["n_new"] for x in rows)
            print(f"[gen] {name}: base {bm}/{tot} exact, router+Freeze {rm}/{tot} exact", flush=True)
        results["generation"] = gen
    except Exception as e:
        import traceback
        traceback.print_exc()
        results["generation"] = {"error": repr(e)}
        print("[gen] ERROR", repr(e), flush=True)

    results["times_s"]["total"] = round(time.time() - t0, 1)
    with open(os.path.join(art, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print(f"[eval] saved results.json; elapsed {time.time()-t0:.1f}s", flush=True)

    try:
        import exp5_plots
        exp5_plots.make_plots(os.path.join(art, "results.json"), os.path.join(art, "train_log.json"),
                              os.path.join(art, "plots_exp5.png"))
        print("[eval] plots saved", flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("[eval] PLOT ERROR", repr(e), flush=True)
