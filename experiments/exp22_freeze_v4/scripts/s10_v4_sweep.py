"""Sweep Freeze v4 adapter training hyperparameters on dev slice (eval5m 400 examples).

Diagnose why s8 (autocast fp16, batch 512, epochs 3, rank 16) degraded: train loss vs eval.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s8_freeze_v4 import get_base_and_head, windows_b, spherical_kmeans, apply_v4


@torch.no_grad()
def eval_dev(base, W, C, T, A, B, cent, batch=8, device='cuda'):
    N, Tlen = T.shape
    A_d = A.to(device).float(); B_d = B.to(device).float(); cent_d = cent.to(device).float()
    W_d = W.to(device).float()
    K = A.shape[0]
    base_sum = 0.0; frz_sum = 0.0; orc_sum = 0.0
    # oracle nearest centroid using training-corpus assignment? we use nearest centroid same as route,
    # so 'oracle' here is best-adapter per token (cheap approximate via top-1 cluster only -> same)
    for i in range(0, N, batch):
        b = min(batch, N - i)
        inp = np.concatenate([C[i:i + b], T[i:i + b, :-1]], axis=1)
        x = torch.as_tensor(inp, dtype=torch.long, device=device)
        y = torch.as_tensor(T[i:i + b], dtype=torch.long, device=device)
        h = base(x, use_cache=False).last_hidden_state[:, 63:63 + Tlen, :].float()
        hf = h.reshape(-1, h.size(-1)); yf = y.reshape(-1)
        base_sum += float(F.cross_entropy(hf @ W_d.T, yf, reduction='sum').item())
        hn = F.normalize(hf, dim=1)
        route = (hn @ cent_d.T).argmax(1)
        h_ad = apply_v4(hf, route, A_d, B_d)
        frz_sum += float(F.cross_entropy(h_ad @ W_d.T, yf, reduction='sum').item())
    nt = N * Tlen
    return base_sum / nt, frz_sum / nt


def train_one(X, Y, assign_np, W, K, rank, epochs, lr, batch, seed=0, device='cuda',
              train_mode='fp32', wd=0.01, init_scale=0.01):
    N, D = X.shape
    g = torch.Generator(device='cpu'); g.manual_seed(seed)
    A = torch.randn(K, rank, D, generator=g) * init_scale
    B = torch.zeros(K, D, rank)
    rng = np.random.default_rng(seed)
    W_d = W.to(device).float()
    t0 = time.time()
    losses = []
    for k in range(K):
        idx = np.nonzero(assign_np == k)[0]
        n_k = len(idx)
        if n_k < 20:
            continue
        rng.shuffle(idx)
        h_k = X[idx].float().to(device)
        y_k = Y[idx].long().to(device)
        ak = nn.Parameter(A[k].to(device).clone())
        bk = nn.Parameter(B[k].to(device).clone())
        opt = torch.optim.AdamW([ak, bk], lr=lr, weight_decay=wd)
        bs = min(batch, n_k)
        for ep in range(epochs):
            perm = torch.randperm(n_k, device=device)
            ep_loss = 0.0; ep_n = 0
            for i in range(0, n_k, bs):
                j = perm[i:i + bs]
                hb = h_k[j]; yb = y_k[j]
                if train_mode == 'fp16':
                    with torch.autocast('cuda', dtype=torch.float16):
                        u = F.linear(hb, ak)
                        h2 = hb + F.linear(u, bk)
                        logits = F.linear(h2, W_d.half())
                    logits = logits.float()
                else:
                    u = F.linear(hb, ak)
                    h2 = hb + F.linear(u, bk)
                    logits = F.linear(h2, W_d)
                loss = F.cross_entropy(logits, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                ep_loss += float(loss.item()) * len(j); ep_n += len(j)
            losses.append(ep_loss / max(1, ep_n))
        A[k] = ak.detach().float().cpu()
        B[k] = bk.detach().float().cpu()
    return A, B, losses, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='HuggingFaceTB/SmolLM2-360M')
    ap.add_argument('--data', default='/content/freeze_v3/data/tokens_smol.npz')
    ap.add_argument('--mem-cache', default='/content/freeze_v3/runs/ds_1000000_p63.pt')
    ap.add_argument('--dev-examples', type=int, default=400)
    ap.add_argument('--K', default='64,256')
    ap.add_argument('--out', default='/content/freeze_v3/results/s10_sweep.json')
    args = ap.parse_args()
    device = torch.device('cuda')
    z = np.load(args.data)
    eval5m = z['eval5m'].astype(np.int64)
    C, T = windows_b(eval5m, args.dev_examples)
    zz = torch.load(args.mem_cache, map_location='cpu', weights_only=False)
    H = zz['H']; Y = zz['Y'].long()
    Nk, D = H.shape
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to(device).eval()
    for p in model.parameters(): p.requires_grad_(False)
    base, head = get_base_and_head(model)
    W = head.detach().float()
    print(f'[s10] H={tuple(H.shape)} dev={len(C)}', flush=True)

    configs = [
        # name, K, rank, epochs, lr, batch, train_mode, wd
        ('K256_r16_e3_b512_fp16', 256, 16, 3, 1e-3, 512, 'fp16', 0.01),
        ('K256_r16_e3_b512_fp32', 256, 16, 3, 1e-3, 512, 'fp32', 0.01),
        ('K256_r8_e2_b2048_fp32', 256, 8, 2, 1e-3, 2048, 'fp32', 0.01),
        ('K256_r8_e1_b2048_fp32', 256, 8, 1, 1e-3, 2048, 'fp32', 0.01),
        ('K64_r8_e2_b2048_fp32', 64, 8, 2, 1e-3, 2048, 'fp32', 0.01),
        ('K64_r8_e1_b2048_fp32', 64, 8, 1, 1e-3, 2048, 'fp32', 0.01),
        ('K64_r8_e2_b512_fp32', 64, 8, 2, 1e-3, 512, 'fp32', 0.01),
        ('K64_r8_e3_b2048_lr3e-4', 64, 8, 3, 3e-4, 2048, 'fp32', 0.01),
        ('K64_r4_e2_b2048_fp32', 64, 4, 2, 1e-3, 2048, 'fp32', 0.01),
        ('K64_r8_e2_b2048_wd0.1', 64, 8, 2, 1e-3, 2048, 'fp32', 0.1),
    ]
    results = {'dev_base_nll': None, 'runs': {}}
    kmeans_cache = {}
    for (name, K, rank, epochs, lr, batch, tmode, wd) in configs:
        t0 = time.time()
        if K not in kmeans_cache:
            kmeans_cache[K] = spherical_kmeans(H, K, fit_n=min(100000, Nk), iters=25, seed=0, device=device)
        cent, assign = kmeans_cache[K]
        A, B, losses, tr_s = train_one(H, Y, assign.numpy(), W, K, rank, epochs, lr, batch,
                                       seed=0, device=device, train_mode=tmode, wd=wd)
        b, f = eval_dev(base, W, C, T, A, B, cent, batch=8, device=device)
        results['runs'][name] = {'K': K, 'rank': rank, 'epochs': epochs, 'lr': lr, 'batch': batch,
                                 'train_mode': tmode, 'wd': wd,
                                 'train_loss_last': round(losses[-1], 4) if losses else None,
                                 'train_loss_first': round(losses[0], 4) if losses else None,
                                 'train_s': round(tr_s, 1), 'dev_base_nll': round(b, 6),
                                 'dev_freeze_nll': round(f, 6), 'dev_gain': round(b - f, 6),
                                 'elapsed_s': round(time.time() - t0, 1)}
        if results['dev_base_nll'] is None:
            results['dev_base_nll'] = round(b, 6)
        print(f'[s10] {name:28s} gain={b-f:+.6f} base={b:.6f} frz={f:.6f} train_loss={results["runs"][name]["train_loss_last"]} ({tr_s:.1f}s)', flush=True)
        json.dump(results, open(args.out, 'w'), indent=1)
    print('[s10] DONE', flush=True)


if __name__ == '__main__':
    main()
