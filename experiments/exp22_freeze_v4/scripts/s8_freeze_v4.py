"""Freeze v4 (matched-context residual-slice memory) + dense RAG head-to-head on SmolLM2-360M (T4).

Freeze v4 vs Freeze v2 (s1/s2):
  - memory slices trained on hidden states at positions with 64..127 tokens of context
    (128-token corpus windows, last 64 positions) == same context range as Protocol B eval;
  - 4x more training vectors (all positions of those windows, 499,968 vs 125,000);
  - spherical k-means (K=256) on L2-normalised hidden states; rank-16 LoRA slices;
  - zero-parameter router: cosine nearest centroid on the base LM's hidden state
    (replaces the 10-feature MLP gate);
  - vectorised gathered adapter application (no per-cluster Python loop).

Protocol B (same as s2): 1563 examples of 64-token context C -> 64-token continuation T.
Methods: base, freeze_v4, random-route control, shuffled-route control, dense RAG top1/top4,
RAG equal-budget top1, random-chunk top4 control.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def get_base_and_head(model):
    base = model.model
    out_emb = model.get_output_embeddings()
    return base, out_emb.weight


def windows_b(flat, n_examples, ctx_len=64, cont_len=64):
    stride = ctx_len + cont_len
    need = n_examples * stride
    w = np.ascontiguousarray(flat[:need]).reshape(n_examples, stride)
    return w[:, :ctx_len], w[:, ctx_len:]


def quantile(a, q):
    return float(np.percentile(a, q))


def windows_ci(sums_base, sums_method, ntok_per_window, n_boot=5000, seed=12345):
    base = np.asarray(sums_base, dtype=np.float64)
    arr = np.asarray(sums_method, dtype=np.float64)
    W = len(base); nt = W * ntok_per_window
    gain_vec = base - arr
    gain = gain_vec.sum() / nt
    rng = np.random.default_rng(seed)
    idxs = rng.integers(0, W, size=(n_boot, W))
    boots = gain_vec[idxs].sum(1) / (W * ntok_per_window)
    d = gain_vec / ntok_per_window
    se_d = float(d.std(ddof=1) / np.sqrt(W)) if W > 1 else float('nan')
    return {
        'nll': round(float(arr.sum() / nt), 6),
        'gain_vs_base': round(float(gain), 6),
        'gain_ci95': [round(float(np.percentile(boots, 2.5)), 6), round(float(np.percentile(boots, 97.5)), 6)],
        'boot_se': round(float(boots.std(ddof=1)), 6),
        'boot_p_le_0': round(float((boots <= 0).mean()), 5),
        'window_mean_gain': round(float(d.mean()), 6),
        'window_se': round(se_d, 6),
        'window_t_stat': round(float(d.mean() / se_d), 3) if se_d > 0 else None,
        'frac_windows_better': round(float((d > 0).mean()), 4),
        'n_windows': int(W), 'n_tokens': int(nt), 'n_boot': int(n_boot),
    }


def pair_contrast(a_sums, b_sums, ntok_per_window, n_boot=5000, seed=12345, label='A_minus_B'):
    a = np.asarray(a_sums, float); b = np.asarray(b_sums, float)
    W = len(a); nt = W * ntok_per_window
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, W, (n_boot, W))
    boots = diff[idx].sum(1) / (W * ntok_per_window)
    d = diff / ntok_per_window
    se = float(d.std(ddof=1) / np.sqrt(W))
    return {
        'label': label,
        'gain_a_over_b': round(float(diff.sum() / nt), 6),
        'ci95': [round(float(np.percentile(boots, 2.5)), 6), round(float(np.percentile(boots, 97.5)), 6)],
        'p_le_0': round(float((boots <= 0).mean()), 5),
        'window_t_stat': round(float(d.mean() / se), 3) if se > 0 else None,
        'frac_windows_a_better': round(float((d > 0).mean()), 4),
        'n_windows': int(W), 'n_tokens': int(nt),
    }


def ngram_set(tok, n=8):
    if len(tok) < n:
        return set()
    return {tuple(int(x) for x in tok[i:i + n]) for i in range(len(tok) - n + 1)}


# ------------------- Freeze v4 memory -------------------
@torch.no_grad()
def spherical_kmeans(X, K, fit_n=100000, iters=25, seed=0, device='cuda', chunk=20000):
    """X: (N,D) fp16/float tensor (cpu or gpu). Returns normalised centroids (K,D) fp32 cpu, assign (N,) long."""
    N, D = X.shape
    rng = np.random.default_rng(seed)
    idx = torch.from_numpy(rng.choice(N, min(fit_n, N), replace=False)).long()
    Xg = X.to(device) if X.device.type != 'cuda' else X
    samp = F.normalize(Xg[idx].float(), dim=1)
    torch.manual_seed(seed)
    cent = samp[torch.randperm(len(idx), device=device)[:K]].clone()
    cent = F.normalize(cent, dim=1)
    t0 = time.time()
    for it in range(iters):
        assign = torch.empty(len(idx), dtype=torch.long, device=device)
        for i in range(0, len(idx), chunk):
            assign[i:i + chunk] = (samp[i:i + chunk] @ cent.T).argmax(1)
        newc = torch.zeros_like(cent)
        newc.index_add_(0, assign, samp)
        cnt = torch.bincount(assign, minlength=K).clamp_min(1).float()
        cent = F.normalize(newc / cnt.unsqueeze(1) + 1e-8, dim=1)
    # assign all
    assignment = torch.empty(N, dtype=torch.long, device=device)
    for i in range(0, N, 32768):
        xb = F.normalize(Xg[i:i + 32768].float(), dim=1)
        assignment[i:i + 32768] = (xb @ cent.T).argmax(1)
    print(f'[v4] spherical kmeans K={K} fit_n={len(idx)} iters={iters} elapsed={time.time()-t0:.1f}s', flush=True)
    return cent.cpu(), assignment.cpu()


def train_freeze_v4(X, Y, assignment, W_head, K, rank, epochs, lr, batch, seed=0, device='cuda', log_every=32):
    """Train per-cluster rank-r LoRA slices: h' = h + B_k(A_k h). Params stored as A (K,r,D), B (K,D,r)."""
    N, D = X.shape
    g = torch.Generator(device='cpu'); g.manual_seed(seed)
    A0 = torch.randn(K, rank, D, generator=g) * 0.01
    B0 = torch.zeros(K, D, rank)
    A = A0.clone(); B = B0.clone()
    assign_np = assignment.numpy()
    t0 = time.time()
    trained = 0
    for k in range(K):
        idx = np.nonzero(assign_np == k)[0]
        n_k = len(idx)
        if n_k < 20:
            continue
        h_k = X[idx].float().to(device)
        y_k = Y[idx].long().to(device)
        ak = nn.Parameter(A0[k].to(device))
        bk = nn.Parameter(B0[k].to(device))
        opt = torch.optim.AdamW([ak, bk], lr=lr, weight_decay=0.01)
        bs = min(batch, n_k)
        for ep in range(epochs):
            perm = torch.randperm(n_k, device=device)
            for i in range(0, n_k, bs):
                j = perm[i:i + bs]
                hb = h_k[j]; yb = y_k[j]
                u = F.linear(hb, ak)
                h2 = hb + F.linear(u, bk)
                logits = F.linear(h2, W_head)
                loss = F.cross_entropy(logits, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        A[k] = ak.detach().float().cpu()
        B[k] = bk.detach().float().cpu()
        trained += 1
        if trained % log_every == 0 or trained == K:
            print(f'  [v4-train] {trained}/{K} slices ({time.time()-t0:.1f}s)', flush=True)
    print(f'[v4] adapters trained={trained}/{K} elapsed={time.time()-t0:.1f}s', flush=True)
    return A, B


@torch.no_grad()
def apply_v4(hf, route, A, B):
    """hf: (N,D) fp32; route: (N,) long; A: (K,r,D); B: (K,D,r) on device. Returns h' (N,D) fp32."""
    N, D = hf.shape
    K, r, _ = A.shape
    ar = torch.arange(r, device=hf.device).unsqueeze(0)
    idx = route.unsqueeze(1) * r + ar  # (N, r)
    flat = idx.reshape(-1)
    Ar = A.reshape(K * r, D).index_select(0, flat).view(N, r, D)
    BrT = B.transpose(1, 2).contiguous().reshape(K * r, D).index_select(0, flat).view(N, r, D)
    u = torch.einsum('nd,nrd->nr', hf, Ar)
    delta = torch.einsum('nr,nrd->nd', u, BrT)
    return hf + delta


@torch.no_grad()
def eval_protocol_b_v4(base, W, C, T, A, B, cent, K, batch=8, device='cuda', controls=True, seed=123):
    """Returns per-window sum losses: [base, freeze, random_route, shuffled_route, ntok]; usage counters."""
    N, Tlen = T.shape
    A_d = A.to(device); B_d = B.to(device); cent_d = cent.to(device).float()
    rng = np.random.default_rng(seed)
    perm = torch.from_numpy(rng.permutation(K)).to(device)
    recs = []
    usage = torch.zeros(K, dtype=torch.long)
    t0 = time.time()
    for i in range(0, N, batch):
        b = min(batch, N - i)
        inp = np.concatenate([C[i:i + b], T[i:i + b, :-1]], axis=1)
        x = torch.as_tensor(inp, dtype=torch.long, device=device)
        y = torch.as_tensor(T[i:i + b], dtype=torch.long, device=device)
        h = base(x, use_cache=False).last_hidden_state[:, 63:63 + Tlen, :].float()  # (b,Tl,D)
        hf = h.reshape(-1, h.size(-1))
        yf = y.reshape(-1)
        logits_b = hf @ W.T
        base_win = F.cross_entropy(logits_b, yf, reduction='none').view(b, Tlen).sum(1)
        hn = F.normalize(hf, dim=1)
        route = (hn @ cent_d.T).argmax(1)
        usage += torch.bincount(route.cpu(), minlength=K)
        h_ad = apply_v4(hf, route, A_d, B_d)
        logits_f = h_ad @ W.T
        freeze_win = F.cross_entropy(logits_f, yf, reduction='none').view(b, Tlen).sum(1)
        rand_win = torch.zeros(b, device=device); shuf_win = torch.zeros(b, device=device)
        if controls:
            r_route = torch.randint(0, K, (b * Tlen,), device=device)
            h_r = apply_v4(hf, r_route, A_d, B_d)
            rand_win = F.cross_entropy(h_r @ W.T, yf, reduction='none').view(b, Tlen).sum(1)
            h_s = apply_v4(hf, perm[route], A_d, B_d)
            shuf_win = F.cross_entropy(h_s @ W.T, yf, reduction='none').view(b, Tlen).sum(1)
        for j in range(b):
            recs.append([float(base_win[j]), float(freeze_win[j]), float(rand_win[j]), float(shuf_win[j]), int(Tlen)])
        if (i // batch + 1) % 50 == 0 or i + b >= N:
            arr = np.asarray(recs); nt = arr[:, 4].sum()
            print(f'  [eval-v4] {i+b}/{N} base={arr[:,0].sum()/nt:.5f} freeze={arr[:,1].sum()/nt:.5f} '
                  f'rand={arr[:,2].sum()/nt:.5f} shuf={arr[:,3].sum()/nt:.5f} ({time.time()-t0:.1f}s)', flush=True)
    return np.asarray(recs, dtype=np.float64), usage


# ------------------- dense RAG baseline -------------------
def build_prompt(indices, chunks_tok, C, T, sep_ids):
    B, k = indices.shape
    pref = chunks_tok[indices]
    if sep_ids.size:
        sep = np.broadcast_to(sep_ids.reshape(1, 1, -1), (B, k, sep_ids.size))
        pref = np.concatenate([pref, sep], axis=2)
    pref = pref.reshape(B, -1)
    inp = np.concatenate([pref, C, T[:, :-1]], axis=1)
    return inp, pref.shape[1]


@torch.no_grad()
def eval_rag_losses(base, W, chunks_tok, indices, C, T, sep_ids, batch=8, device='cuda', log_every=50):
    N = len(C); B0, k = indices.shape
    pref_len = k * (chunks_tok.shape[1] + sep_ids.size)
    pred_start = pref_len + C.shape[1] - 1
    Tlen = T.shape[1]
    losses = np.zeros(N, dtype=np.float64)
    t0 = time.time()
    for i in range(0, N, batch):
        b = min(batch, N - i)
        inp, pl = build_prompt(indices[i:i + b], chunks_tok, C[i:i + b], T[i:i + b], sep_ids)
        x = torch.as_tensor(inp, dtype=torch.long, device=device)
        y = torch.as_tensor(T[i:i + b], dtype=torch.long, device=device)
        h = base(x, use_cache=False).last_hidden_state[:, pred_start:pred_start + Tlen, :].float()
        logits = h.reshape(-1, h.size(-1)) @ W.T
        loss = F.cross_entropy(logits, y.reshape(-1), reduction='none').view(b, Tlen).sum(1)
        losses[i:i + b] = loss.double().cpu().numpy()
        if log_every and ((i // batch + 1) % log_every == 0 or i + b >= N):
            print(f'    [rag-eval k={k}] {i+b}/{N} nll={losses[:i+b].sum()/((i+b)*Tlen):.5f} ({time.time()-t0:.1f}s)', flush=True)
    return losses


@torch.no_grad()
def eval_rag_equal_losses(base, W, chunks_tok, indices1, T, batch=8, device='cuda'):
    N = len(T); pred_start = chunks_tok.shape[1] - 1; Tlen = T.shape[1]
    losses = np.zeros(N, dtype=np.float64)
    for i in range(0, N, batch):
        b = min(batch, N - i)
        chunk = chunks_tok[indices1[i:i + b, 0]]
        inp = np.concatenate([chunk, T[i:i + b, :-1]], axis=1)
        x = torch.as_tensor(inp, dtype=torch.long, device=device)
        y = torch.as_tensor(T[i:i + b], dtype=torch.long, device=device)
        h = base(x, use_cache=False).last_hidden_state[:, pred_start:pred_start + Tlen, :].float()
        logits = h.reshape(-1, h.size(-1)) @ W.T
        loss = F.cross_entropy(logits, y.reshape(-1), reduction='none').view(b, Tlen).sum(1)
        losses[i:i + b] = loss.double().cpu().numpy()
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='HuggingFaceTB/SmolLM2-360M')
    ap.add_argument('--data', default='/content/freeze_v3/data/tokens_smol.npz')
    ap.add_argument('--mem-cache', default='/content/freeze_v3/runs/ds_1000000_p63.pt')
    ap.add_argument('--corpus-tokens', type=int, default=1_000_000)
    ap.add_argument('--K', type=int, default=256)
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--train-batch', type=int, default=2048)
    ap.add_argument('--n-examples', type=int, default=1563)
    ap.add_argument('--eval-batch', type=int, default=8)
    ap.add_argument('--embed-model', default='sentence-transformers/all-MiniLM-L6-v2')
    ap.add_argument('--skip-rag', action='store_true')
    ap.add_argument('--out-dir', default='/content/freeze_v3/results')
    ap.add_argument('--run-dir', default='/content/freeze_v3/runs')
    ap.add_argument('--tag', default='v4_K256_r16_e3')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    device = torch.device('cuda')
    t_all = time.time()
    os.makedirs(args.out_dir, exist_ok=True); os.makedirs(args.run_dir, exist_ok=True)
    print('[s8] args', json.dumps(vars(args)), flush=True)

    z = np.load(args.data)
    corpus = z['corpus'].astype(np.int64); eval2m = z['eval2m'].astype(np.int64)
    C, T = windows_b(eval2m, args.n_examples)
    Tlen = T.shape[1]

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base, head = get_base_and_head(model)
    W = head.detach().float()
    tok = AutoTokenizer.from_pretrained(args.model)
    V, D = W.shape
    print(f'[s8] model loaded V={V} D={D} ({time.time()-t0:.1f}s)', flush=True)

    # ---- memory vectors (cached: corpus 128-token windows, positions 63..126) ----
    t0 = time.time()
    zz = torch.load(args.mem_cache, map_location='cpu', weights_only=False)
    H = zz['H']; Y = zz['Y'].long()
    print(f'[s8] memory vectors H={tuple(H.shape)} Y={tuple(Y.shape)} loaded ({time.time()-t0:.1f}s)', flush=True)
    Nk = H.size(0)

    # ---- spherical kmeans ----
    t_k = time.time()
    cent, assignment = spherical_kmeans(H, args.K, fit_n=min(100000, Nk), iters=25, seed=args.seed, device=device)
    kmeans_s = time.time() - t_k
    counts = torch.bincount(assignment, minlength=args.K)
    print(f'[s8] cluster sizes min/med/max={int(counts.min())}/{int(counts.median())}/{int(counts.max())} empty={int((counts==0).sum())}', flush=True)

    # ---- train slices ----
    t0 = time.time()
    A, B = train_freeze_v4(H, Y, assignment, W, args.K, args.rank, args.epochs, args.lr,
                           args.train_batch, seed=args.seed, device=device)
    train_s = time.time() - t0
    print(f'[s8] freeze v4 built in {train_s:.1f}s (kmeans {kmeans_s:.1f}s)', flush=True)

    # ---- eval Protocol B: base / freeze / controls ----
    t0 = time.time()
    recs, usage = eval_protocol_b_v4(base, W, C, T, A, B, cent, args.K, batch=args.eval_batch,
                                     device=device, controls=True, seed=args.seed + 11)
    ntok = Tlen
    summaries = {
        'freeze_v4': windows_ci(recs[:, 0], recs[:, 1], ntok),
        'random_route': windows_ci(recs[:, 0], recs[:, 2], ntok),
        'shuffled_route': windows_ci(recs[:, 0], recs[:, 3], ntok),
    }
    summaries['freeze_v4']['adapters_used'] = int((usage > 0).sum())
    print('[s8] Protocol B base NLL =', round(float(recs[:, 0].sum() / (len(recs) * ntok)), 6), flush=True)
    for kname, v in summaries.items():
        print(f'[s8] {kname:15s} nll={v["nll"]:.6f} ppl={math.exp(v["nll"]):.4f} gain={v["gain_vs_base"]:+.6f} ci={v["gain_ci95"]} p_le_0={v["boot_p_le_0"]}', flush=True)
    print(f'[s8] Protocol B freeze eval elapsed={time.time()-t0:.1f}s', flush=True)

    # ---- dense RAG baseline on same GPU ----
    rag_out = {'contrasts': {}, 'storage': {}, 'retrieval': {}}
    if not args.skip_rag:
        t0 = time.time()
        st = SentenceTransformer(args.embed_model, device=device)
        st.max_seq_length = 256
        embedder_params = sum(p.numel() for p in st.parameters())
        embedder_bytes = int(sum(p.numel() * p.element_size() for p in st.parameters()))
        Nchunks = args.corpus_tokens // 64
        chunks_tok = np.ascontiguousarray(corpus[:Nchunks * 64].reshape(Nchunks, 64), dtype=np.int64)
        corpus_texts = tok.batch_decode(chunks_tok.tolist(), skip_special_tokens=True)
        t_e = time.time()
        E = st.encode(corpus_texts, batch_size=256, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        emb_build_s = time.time() - t_e
        E_t = F.normalize(torch.from_numpy(E).to(device).float(), dim=1)
        qtexts = tok.batch_decode(C.tolist(), skip_special_tokens=True)
        t_q = time.time()
        Q = st.encode(qtexts, batch_size=256, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        q_enc_s = time.time() - t_q
        Q_t = F.normalize(torch.from_numpy(Q).to(device).float(), dim=1)
        N = len(C); maxk = 4
        all_idx = np.zeros((N, maxk), dtype=np.int64); all_sims = np.zeros((N, maxk), dtype=np.float32)
        t_r = time.time()
        for i in range(0, N, 256):
            sc = Q_t[i:i + 256] @ E_t.T
            v, ii = torch.topk(sc, maxk, dim=1)
            all_sims[i:i + 256] = v.cpu().numpy(); all_idx[i:i + 256] = ii.cpu().numpy()
        ret_s = time.time() - t_r
        sep_ids = np.asarray(tok.encode('\n\n', add_special_tokens=False), dtype=np.int64)
        if sep_ids.size == 0:
            sep_ids = np.asarray([tok.eos_token_id if tok.eos_token_id is not None else 0], dtype=np.int64)
        t0r = time.time()
        rag_top1 = eval_rag_losses(base, W, chunks_tok, all_idx[:, :1], C, T, sep_ids, batch=args.eval_batch, device=device)
        rag_top4 = eval_rag_losses(base, W, chunks_tok, all_idx[:, :4], C, T, sep_ids, batch=args.eval_batch, device=device)
        rag_eq = eval_rag_equal_losses(base, W, chunks_tok, all_idx[:, :1], T, batch=args.eval_batch, device=device)
        rng = np.random.default_rng(args.seed + 99)
        rand_idx4 = np.stack([rng.integers(0, Nchunks, size=4) for _ in range(N)], 0)
        rag_rand4 = eval_rag_losses(base, W, chunks_tok, rand_idx4, C, T, sep_ids, batch=args.eval_batch, device=device, log_every=0)
        rag_eval_s = time.time() - t0r
        rag_out['quality'] = {
            'rag_top1': windows_ci(recs[:, 0], rag_top1, ntok),
            'rag_top4': windows_ci(recs[:, 0], rag_top4, ntok),
            'rag_equal_budget_top1': windows_ci(recs[:, 0], rag_eq, ntok),
            'rag_random_top4': windows_ci(recs[:, 0], rag_rand4, ntok),
        }
        for kname, v in rag_out['quality'].items():
            print(f'[s8] {kname:24s} nll={v["nll"]:.6f} ppl={math.exp(v["nll"]):.4f} gain={v["gain_vs_base"]:+.6f} ci={v["gain_ci95"]}', flush=True)
        rag_out['contrasts'] = {
            'freeze_v4_vs_rag_top1': pair_contrast(recs[:, 1], rag_top1, ntok, label='freeze_v4 - rag_top1'),
            'freeze_v4_vs_rag_top4': pair_contrast(recs[:, 1], rag_top4, ntok, label='freeze_v4 - rag_top4'),
            'freeze_v4_vs_rag_eq_top1': pair_contrast(recs[:, 1], rag_eq, ntok, label='freeze_v4 - rag_eq_top1'),
            'rag_top1_vs_base': pair_contrast(recs[:, 0], rag_top1, ntok, label='base - rag_top1'),
            'rag_top4_vs_base': pair_contrast(recs[:, 0], rag_top4, ntok, label='base - rag_top4'),
            'rag_rand4_vs_base': pair_contrast(recs[:, 0], rag_rand4, ntok, label='base - rag_rand4'),
        }
        for kname, v in rag_out['contrasts'].items():
            print(f'[s8] contrast {kname}: {v["gain_a_over_b"]:+.6f} ci={v["ci95"]} p_le_0={v["p_le_0"]}', flush=True)
        # overlap diagnostics
        top1_C = top1_T = top4_C = top4_T = 0
        for i in range(N):
            cset = ngram_set(C[i]); tset = ngram_set(T[i])
            s1 = ngram_set(chunks_tok[all_idx[i, 0]])
            top1_C += bool(s1 & cset); top1_T += bool(s1 & tset)
            fc = ft = False
            for kk in range(4):
                sk = ngram_set(chunks_tok[all_idx[i, kk]])
                fc = fc or bool(sk & cset); ft = ft or bool(sk & tset)
            top4_C += fc; top4_T += ft
        rag_out['overlap_diagnostics'] = {
            'ngram': 8, 'n_examples': int(N),
            'top1_shared_with_context_frac': round(top1_C / N, 4), 'top1_shared_with_continuation_frac': round(top1_T / N, 4),
            'top4_shared_with_context_frac': round(top4_C / N, 4), 'top4_shared_with_continuation_frac': round(top4_T / N, 4)}
        rag_out['retrieval'] = {
            'embed_model': args.embed_model, 'embed_dim': int(E.shape[1]), 'n_chunks': int(Nchunks), 'chunk_tokens': 64,
            'corpus_tokens': int(Nchunks * 64), 'embedding_matrix_bytes_fp32': int(E.nbytes),
            'embedding_matrix_bytes_fp16': int(E.size * 2), 'corpus_chunk_tokens_bytes_uint16': int(chunks_tok.size * 2),
            'embedder_params': int(embedder_params), 'embedder_bytes_fp32': int(embedder_bytes),
            'build_s': round(emb_build_s, 2), 'query_encode_s': round(q_enc_s, 2), 'retrieval_s': round(ret_s, 2),
            'top1_cosine_mean': round(float(all_sims[:, 0].mean()), 4), 'top4_cosine_mean': round(float(all_sims[:, :4].mean()), 4),
            'rag_eval_s': round(rag_eval_s, 1)}
        rag_out['storage'] = {
            'embedding_matrix_bytes_fp32': int(E.nbytes), 'embedding_matrix_bytes_fp16': int(E.size * 2),
            'corpus_chunks_uint16': int(chunks_tok.size * 2), 'index_only_bytes_fp32': int(E.nbytes + chunks_tok.size * 2),
            'index_only_mb_fp32': round((E.nbytes + chunks_tok.size * 2) / 1e6, 2),
            'index_only_mb_fp16': round((E.size * 2 + chunks_tok.size * 2) / 1e6, 2),
            'embedder_bytes_fp32': int(embedder_bytes),
            'full_system_mb_fp32': round((E.nbytes + chunks_tok.size * 2 + embedder_bytes) / 1e6, 2)}
        rag_out['records'] = {'rag_top1': rag_top1, 'rag_top4': rag_top4, 'rag_eq': rag_eq, 'rag_rand4': rag_rand4}

    # ---- storage accounting ----
    freeze_v4_storage = {
        'adapter_params': int(A.numel() + B.numel()),
        'centroid_floats': int(cent.numel()),
        'adapters_mb_fp32': round((A.numel() + B.numel()) * 4 / 1e6, 3),
        'adapters_mb_fp16': round((A.numel() + B.numel()) * 2 / 1e6, 3),
        'centroids_mb_fp32': round(cent.numel() * 4 / 1e6, 3),
        'centroids_mb_fp16': round(cent.numel() * 2 / 1e6, 3),
        'total_mb_fp32': round(((A.numel() + B.numel()) * 4 + cent.numel() * 4) / 1e6, 3),
        'total_mb_fp16': round(((A.numel() + B.numel()) * 2 + cent.numel() * 2) / 1e6, 3),
        'kmeans_s': round(kmeans_s, 2), 'adapter_train_s': round(train_s, 2),
    }
    print('[s8] freeze_v4 storage', json.dumps(freeze_v4_storage), flush=True)

    # ---- save ----
    ckpt = {'args': vars(args), 'K': args.K, 'rank': args.rank, 'A': A.half(), 'B': B.half(),
            'cent': cent.half(), 'cluster_counts': counts}
    torch.save(ckpt, os.path.join(args.run_dir, f'freeze_{args.tag}.pt'))
    out = {'args': vars(args), 'model': args.model, 'model_params': int(sum(p.numel() for p in model.parameters())),
           'd_model': int(D), 'vocab_size': int(V), 'n_memory_vectors': int(Nk),
           'cluster_counts': {'min': int(counts.min()), 'median': int(counts.median()), 'max': int(counts.max()),
                              'empty': int((counts == 0).sum())},
           'protocol_b': summaries, 'freeze_storage': freeze_v4_storage, 'rag': {k: v for k, v in rag_out.items() if k != 'records'},
           'total_elapsed_s': round(time.time() - t_all, 1)}
    json.dump(out, open(os.path.join(args.out_dir, f's8_freeze_v4_{args.tag}.json'), 'w'), indent=1)
    save_npz = {'recs': recs, 'usage': usage.numpy()}
    if 'records' in rag_out:
        for kk, vv in rag_out['records'].items():
            save_npz[kk] = vv
    np.savez_compressed(os.path.join(args.out_dir, f's8_freeze_v4_{args.tag}_records.npz'), **save_npz)
    print(f'[s8] SAVED tag={args.tag} total_elapsed={time.time()-t_all:.1f}s', flush=True)


if __name__ == '__main__':
    main()
