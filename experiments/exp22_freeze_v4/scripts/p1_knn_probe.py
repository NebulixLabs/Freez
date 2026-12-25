"""Probe: Freeze-v4 candidate readouts on SmolLM2-360M (T4, fp16 LM forward).

Stage 1: kNN-LM datastore from frozen LM hidden states:
  keys = projected hidden states at corpus positions (context >= 64 tokens), values = next token.
  Queries = projected hidden states of eval positions. Cosine top-k -> softmax -> interpolate with LM.
Stage 2: VQ logit-bias memory (cluster prototypes + sparse next-token log-odds bias, zero training).

Dev slice = eval5m first --dev-examples; test slice = eval2m --test-examples.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


def get_base_and_head(model):
    base = model.model
    out_emb = model.get_output_embeddings()
    return base, out_emb.weight


def windows_b(flat, n_examples, ctx_len=64, cont_len=64):
    stride = ctx_len + cont_len
    need = n_examples * stride
    w = np.ascontiguousarray(flat[:need]).reshape(n_examples, stride)
    return w[:, :ctx_len], w[:, ctx_len:]


@torch.no_grad()
def eval_states(base, W, C, T, batch=8, device='cuda', log_every=0):
    """Return h (N,64,D) fp16 hidden at prediction positions, base logprobs (N,64) fp32 of T."""
    N = len(C)
    Tlen = T.shape[1]
    hs = []
    logps = np.zeros((N, Tlen), dtype=np.float32)
    t0 = time.time()
    for i in range(0, N, batch):
        b = min(batch, N - i)
        inp = np.concatenate([C[i:i + b], T[i:i + b, :-1]], axis=1)
        x = torch.as_tensor(inp, dtype=torch.long, device=device)
        y = torch.as_tensor(T[i:i + b], dtype=torch.long, device=device)
        h = base(x, use_cache=False).last_hidden_state[:, 63:63 + Tlen, :]  # (b,64,D) fp16
        hs.append(h.to(torch.float16).cpu())
        logits = h.reshape(-1, h.size(-1)).float() @ W.T  # fp32 (b*64, V)
        lp = F.log_softmax(logits, dim=-1)
        logps[i:i + b] = lp.gather(1, y.reshape(-1, 1)).view(b, Tlen).cpu().numpy()
        if log_every and ((i // batch + 1) % log_every == 0 or i + b >= N):
            print(f'    [states] {i+b}/{N} base_nll={-logps[:i+b].mean():.5f} ({time.time()-t0:.1f}s)', flush=True)
    H = torch.cat(hs, 0)  # (N,64,D) fp16 cpu
    return H, logps


@torch.no_grad()
def build_datastore(base, corpus, n_tokens, pos_start, device='cuda', batch=32, log_every=20):
    """Non-overlapping 128-token windows; keys at positions pos_start..126 (input len 127)."""
    n_win = n_tokens // 128
    wins = np.ascontiguousarray(corpus[:n_win * 128]).reshape(n_win, 128)
    pos = np.arange(pos_start, 127)
    D = None
    hs = []
    ys = []
    t0 = time.time()
    for i in range(0, n_win, batch):
        b = min(batch, n_win - i)
        x = torch.as_tensor(wins[i:i + b, :127], dtype=torch.long, device=device)
        h = base(x, use_cache=False).last_hidden_state[:, pos, :].to(torch.float16).cpu()
        if D is None:
            D = h.size(-1)
        hs.append(h.reshape(-1, D))
        yy = wins[i:i + b, 1:][:, pos]
        ys.append(torch.from_numpy(np.ascontiguousarray(yy)).reshape(-1))
        if log_every and ((i // batch + 1) % log_every == 0 or i + b >= n_win):
            print(f'  [datastore] {i+b}/{n_win} windows keys={sum(a.size(0) for a in hs):,} ({time.time()-t0:.1f}s)', flush=True)
    H = torch.cat(hs, 0)  # (N,D) fp16
    Y = torch.cat(ys, 0).long()
    return H, Y


def fit_pca(sample, q):
    """sample: (n,D) fp16/float tensor on gpu. Returns mean (D,), V (D,q) float32."""
    X = sample.float()
    mean = X.mean(0, keepdim=True)
    Xc = X - mean
    U, S, V = torch.pca_lowrank(Xc, q=q, center=False, niter=2)
    return mean.squeeze(0).cpu().numpy(), V.cpu().numpy()


@torch.no_grad()
def project_quantize(H, mean, P, device='cuda', chunk=200000):
    """Per-row L2-normalised projection, per-row symmetric int8 quantisation.
    Returns int8 (N,d), row_scale fp16 (N,)."""
    N, D = H.shape
    d = P.shape[1]
    keys_q = np.zeros((N, d), dtype=np.int8)
    scales = np.zeros((N,), dtype=np.float16)
    mean_t = torch.from_numpy(mean).to(device)
    P_t = torch.from_numpy(P).to(device)
    for i in range(0, N, chunk):
        x = H[i:i + chunk].to(device).float()
        z = (x - mean_t) @ P_t
        z = F.normalize(z, dim=1)
        s = z.abs().amax(dim=1).clamp_min(1e-8) / 127.0
        q = torch.round(z / s.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        keys_q[i:i + chunk] = q.cpu().numpy()
        scales[i:i + chunk] = s.half().cpu().numpy()
    return keys_q, scales


@torch.no_grad()
def project_query(H, mean, P, device='cuda', chunk=200000):
    """Normalised fp32/fp16 projected queries (N,d) fp16 tensor on cpu."""
    N, D = H.shape
    d = P.shape[1]
    out = np.zeros((N, d), dtype=np.float16)
    mean_t = torch.from_numpy(mean).to(device)
    P_t = torch.from_numpy(P).to(device)
    for i in range(0, N, chunk):
        x = H[i:i + chunk].to(device).float()
        z = F.normalize((x - mean_t) @ P_t, dim=1)
        out[i:i + chunk] = z.half().cpu().numpy()
    return torch.from_numpy(out)


@torch.no_grad()
def knn_search(Q, keys_q, scales, targets, k=16, qchunk=128, device='cuda'):
    """Q (Nq,d) fp16 cpu; keys_q (Nk,d) int8 cpu; scales (Nk,) fp16 cpu; targets (Nk,) long cpu.
    Returns topk_sims (Nq,k) fp16 cpu, topk_targets (Nq,k) int16 cpu."""
    Nq, d = Q.shape
    Kt = (torch.as_tensor(keys_q).to(device).half() * torch.as_tensor(scales).to(device).half().unsqueeze(1))  # (K,d) fp16
    tgt = torch.as_tensor(targets).to(device).long()
    sims_out = np.zeros((Nq, k), dtype=np.float16)
    tgt_out = np.zeros((Nq, k), dtype=np.int16)
    t0 = time.time()
    for i in range(0, Nq, qchunk):
        q = Q[i:i + qchunk].to(device).half()
        s = q @ Kt.T  # fp16 tensor-core matmul (fp32 accum), (qc, K)
        v, idx = torch.topk(s, k, dim=1)
        sims_out[i:i + qchunk] = v.float().cpu().numpy().astype(np.float16)
        tgt_out[i:i + qchunk] = tgt[idx].cpu().numpy().astype(np.int16)
        if (i // qchunk) % 50 == 0 and i > 0:
            print(f'    [knn] {i}/{Nq} ({time.time()-t0:.1f}s)', flush=True)
    return torch.from_numpy(sims_out), torch.from_numpy(tgt_out).long()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='HuggingFaceTB/SmolLM2-360M')
    ap.add_argument('--data', default='/content/freeze_v3/data/tokens_smol.npz')
    ap.add_argument('--corpus-tokens', type=int, default=1_000_000)
    ap.add_argument('--pos-start', type=int, default=63)
    ap.add_argument('--dims', default='32,64')
    ap.add_argument('--dev-examples', type=int, default=400)
    ap.add_argument('--test-examples', type=int, default=0)
    ap.add_argument('--k', default='8,32')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--dbatch', type=int, default=32)
    ap.add_argument('--run-vq', action='store_true')
    ap.add_argument('--out', default='/content/freeze_v3/results/p1_knn_probe.json')
    args = ap.parse_args()

    device = torch.device('cuda')
    t_all = time.time()
    print('[p1] args', json.dumps(vars(args)), flush=True)
    z = np.load(args.data)
    corpus = z['corpus'].astype(np.int64)
    eval2m = z['eval2m'].astype(np.int64)
    eval5m = z['eval5m'].astype(np.int64)

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base, head = get_base_and_head(model)
    W = head.detach().float()
    D = W.shape[1]; V = W.shape[0]
    print(f'[p1] model loaded fp16 D={D} V={V} ({time.time()-t0:.1f}s)', flush=True)

    # ---- eval states: dev (eval5m) and test (eval2m) ----
    Cdev, Tdev = windows_b(eval5m, args.dev_examples)
    t0 = time.time()
    Hdev, lp_dev = eval_states(base, W, Cdev, Tdev, batch=args.batch, device=device, log_every=20)
    dev_base_nll = float(-lp_dev.mean())
    print(f'[p1] dev states {tuple(Hdev.shape)} base_nll={dev_base_nll:.6f} ({time.time()-t0:.1f}s)', flush=True)
    Htest = lp_test = None
    if args.test_examples > 0:
        Ctest, Ttest = windows_b(eval2m, args.test_examples)
        t0 = time.time()
        Htest, lp_test = eval_states(base, W, Ctest, Ttest, batch=args.batch, device=device, log_every=40)
        print(f'[p1] test states {tuple(Htest.shape)} base_nll={-lp_test.mean():.6f} ({time.time()-t0:.1f}s)', flush=True)

    # ---- datastore ----
    cache = f'/content/freeze_v3/runs/ds_{args.corpus_tokens}_p{args.pos_start}.pt'
    t0 = time.time()
    if os.path.exists(cache):
        zz = torch.load(cache, map_location='cpu', weights_only=False)
        Hds, Yds = zz['H'], zz['Y']
        print(f'[p1] datastore loaded from cache H={tuple(Hds.shape)}', flush=True)
    else:
        Hds, Yds = build_datastore(base, corpus, args.corpus_tokens, args.pos_start, device=device, batch=args.dbatch)
        torch.save({'H': Hds, 'Y': Yds}, cache)
    Nk = Hds.size(0)
    print(f'[p1] datastore H={tuple(Hds.shape)} Nk={Nk:,} build={time.time()-t0:.1f}s', flush=True)

    dims = [int(x) for x in args.dims.split(',')]
    rng = np.random.default_rng(0)
    sidx = rng.choice(Nk, size=min(50000, Nk), replace=False)
    sample = Hds[sidx].to(device)
    t0 = time.time()
    mean, Pmax = fit_pca(sample, max(dims))
    mean_t = torch.from_numpy(mean).to(device)
    Pmax_t = torch.from_numpy(Pmax).to(device)
    print(f'[p1] PCA fit {time.time()-t0:.1f}s', flush=True)
    del sample

    # precompute projected full-d queries for dev/test once (then slice dims)
    t0 = time.time()
    Qdev_full = project_query(Hdev.reshape(-1, D), mean, Pmax, device=device).float()  # (N, maxd) cpu
    Qtest_full = project_query(Htest.reshape(-1, D), mean, Pmax, device=device).float() if Htest is not None else None
    print(f'[p1] queries projected ({time.time()-t0:.1f}s)', flush=True)

    Tdev_flat = Tdev.reshape(-1); lp_dev_flat = lp_dev.reshape(-1)
    if Htest is not None:
        Ttest_flat = Ttest.reshape(-1); lp_test_flat = lp_test.reshape(-1)

    ks = [int(x) for x in args.k.split(',')]
    results = {'args': vars(args), 'Nk': int(Nk), 'dev_base_nll': dev_base_nll,
               'dev_base_nll_fp32ref': 2.714337, 'variants': {}}

    for d in dims:
        P = Pmax[:, :d].copy()
        # keys projected once for max dims? redo per d (cheap enough)
        t0 = time.time()
        kq, ks_scale = project_quantize(Hds, mean, P, device=device)
        # dequantisation error diagnostics
        t_proj = time.time() - t0
        print(f'[p1] dim={d} keys int8 {kq.shape} {kq.nbytes/1e6:.1f}MB + scales {ks_scale.nbytes/1e6:.2f}MB ({t_proj:.1f}s)', flush=True)
        # sanity: self-retrieval of 200 random keys
        s_idx = rng.choice(Nk, 200, replace=False)
        Qs = torch.from_numpy(kq[s_idx].astype(np.float16)) * torch.from_numpy(ks_scale[s_idx]).float().unsqueeze(1)
        Kt_s = (torch.from_numpy(kq).to(device).half().float() * torch.from_numpy(ks_scale).to(device).half().float().unsqueeze(1))
        sc = Qs.to(device) @ Kt_s.T
        self_ok = float((sc.argmax(1).cpu().numpy() == s_idx).mean())
        del Kt_s, sc
        print(f'[p1] dim={d} self_retrieval={self_ok:.3f}', flush=True)

        t0 = time.time()
        sims_max, tgt_max = knn_search(Qdev_full[:, :d], kq, ks_scale, Yds, k=max(ks), device=device)
        t_search = time.time() - t0
        tgtdev_long = torch.from_numpy(Tdev_flat).long().unsqueeze(1)
        for k in ks:
            sims_d = sims_max[:, :k]
            tgt_d = tgt_max[:, :k]
            best = None
            for Tt in (0.02, 0.05, 0.1, 0.2):
                w = torch.softmax(sims_d.float() / Tt, dim=1)
                match = (tgt_d == tgtdev_long)
                p_knn = (w * match.float()).sum(1).numpy().astype(np.float64)
                for lam in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
                    p = (1 - lam) * np.exp(lp_dev_flat.astype(np.float64)) + lam * p_knn
                    nll = float(-np.log(np.maximum(p, 1e-30)).mean())
                    if best is None or nll < best[0]:
                        best = (nll, Tt, lam)
            key = f'd{d}_k{k}'
            results['variants'][key] = {
                'dim': d, 'k': k, 'self_retrieval': self_ok,
                'dev_best_nll': round(best[0], 6), 'dev_gain_vs_base': round(dev_base_nll - best[0], 6),
                'T': best[1], 'lam': best[2], 'search_s_dev': round(t_search, 2),
                'keys_bytes': int(kq.nbytes + ks_scale.nbytes + Yds.numel() * 2),
                'keys_mb': round((kq.nbytes + ks_scale.nbytes + Yds.numel() * 2) / 1e6, 2),
            }
            print(f'[p1] {key}: dev nll={best[0]:.6f} gain={dev_base_nll-best[0]:+.6f} T={best[1]} lam={best[2]} self={self_ok:.3f} search={t_search:.1f}s', flush=True)
            if Qtest_full is not None:
                sims_t0, tgt_t0 = knn_search(Qtest_full[:, :d], kq, ks_scale, Yds, k=k, device=device)
                w = torch.softmax(sims_t0.float() / best[1], dim=1)
                match = (tgt_t0 == torch.from_numpy(Ttest_flat).long().unsqueeze(1))
                p_knn = (w * match.float()).sum(1).numpy().astype(np.float64)
                p = (1 - best[2]) * np.exp(lp_test_flat.astype(np.float64)) + best[2] * p_knn
                nll_t = float(-np.log(np.maximum(p, 1e-30)).mean())
                base_t = float(-lp_test_flat.mean())
                results['variants'][key]['test_nll'] = round(nll_t, 6)
                results['variants'][key]['test_gain_vs_base'] = round(base_t - nll_t, 6)
                results['variants'][key]['test_base_nll'] = round(base_t, 6)
                print(f'[p1] {key}: TEST nll={nll_t:.6f} gain={base_t-nll_t:+.6f} base={base_t:.6f}', flush=True)
        del sims_max, tgt_max, kq, ks_scale

    results['elapsed_s'] = round(time.time() - t_all, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, 'w'), indent=1)
    print('[p1] SAVED', args.out, 'elapsed', results['elapsed_s'], flush=True)


if __name__ == '__main__':
    main()
