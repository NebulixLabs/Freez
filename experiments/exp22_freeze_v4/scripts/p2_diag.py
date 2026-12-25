"""Diagnostics: full-D kNN-LM (cosine / raw L2) + VQ logit-bias memory on SmolLM2-360M dev slice."""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p1_knn_probe import get_base_and_head, windows_b, eval_states


@torch.no_grad()
def knn_fullD(Q, Kt, kn2, targets, k=32, qchunk=64, device='cuda', raw_l2=False):
    """Q,L keys: fp16 tensors on device; Q (Nq,D). Returns sims (Nq,k) fp32 cpu, tgt (Nq,k) long cpu."""
    Nq = Q.size(0)
    sims_out = np.zeros((Nq, k), dtype=np.float32)
    tgt_out = np.zeros((Nq, k), dtype=np.int32)
    t0 = time.time()
    for i in range(0, Nq, qchunk):
        q = Q[i:i + qchunk]
        s = (q @ Kt.T).float()
        if raw_l2:
            s = s - 0.5 * kn2.unsqueeze(0)
        v, idx = torch.topk(s, k, dim=1)
        sims_out[i:i + qchunk] = v.cpu().numpy()
        tgt_out[i:i + qchunk] = targets[idx].cpu().numpy()
        if (i // qchunk) % 100 == 0 and i > 0:
            print(f'      [knn-fullD] {i}/{Nq} ({time.time()-t0:.1f}s)', flush=True)
    return torch.from_numpy(sims_out), torch.from_numpy(tgt_out).long()


def tune_knn(lp, sims, tgt, tgty, T_grid, lam_grid):
    """lp (Nq,) base logprob of true target; sims/tgt (Nq,k) retrieved; tgty (Nq,) true target ids."""
    best = None
    rows = []
    match = (tgt == torch.as_tensor(tgty).long().unsqueeze(1))
    p_lm = np.exp(lp.astype(np.float64))
    for Tt in T_grid:
        w = torch.softmax(sims / Tt, dim=1)
        pk = (w * match.float()).sum(1).numpy().astype(np.float64)
        pk_nll = float(-np.log(np.maximum(pk, 1e-30)).mean())
        for lam in lam_grid:
            p = (1 - lam) * p_lm + lam * pk
            nll = float(-np.log(np.maximum(p, 1e-30)).mean())
            rows.append((Tt, lam, nll))
            if best is None or nll < best[0]:
                best = (nll, Tt, lam)
    return best, rows, float((pk > np.exp(lp)).mean()), pk_nll


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='HuggingFaceTB/SmolLM2-360M')
    ap.add_argument('--data', default='/content/freeze_v3/data/tokens_smol.npz')
    ap.add_argument('--cache', default='/content/freeze_v3/runs/ds_1000000_p63.pt')
    ap.add_argument('--dev-examples', type=int, default=400)
    ap.add_argument('--test-examples', type=int, default=200)
    ap.add_argument('--vq-K', default='256')
    ap.add_argument('--stage', default='both')
    ap.add_argument('--out', default='/content/freeze_v3/results/p2_diag.json')
    args = ap.parse_args()
    device = torch.device('cuda')
    t_all = time.time()
    z = np.load(args.data)
    eval2m = z['eval2m'].astype(np.int64)
    eval5m = z['eval5m'].astype(np.int64)
    corpus = z['corpus'].astype(np.int64)
    zz = torch.load(args.cache, map_location='cpu', weights_only=False)
    Hds = zz['H']; Yds = zz['Y'].long()
    Nk, D = Hds.shape
    print(f'[p2] datastore {tuple(Hds.shape)} targets {tuple(Yds.shape)}', flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base, head = get_base_and_head(model)
    W = head.detach().float()
    V = W.shape[0]
    print(f'[p2] model loaded V={V}', flush=True)

    Cdev, Tdev = windows_b(eval5m, args.dev_examples)
    Hdev, lp_dev = eval_states(base, W, Cdev, Tdev, batch=8, device=device)
    Tdev_flat = Tdev.reshape(-1); lp_dev_flat = lp_dev.reshape(-1)
    print(f'[p2] dev base_nll={-lp_dev_flat.mean():.6f}', flush=True)
    Htest = lp_test = Ttest = Ttest_flat = lp_test_flat = None
    if args.test_examples > 0:
        Ctest, Ttest = windows_b(eval2m, args.test_examples)
        Htest, lp_test = eval_states(base, W, Ctest, Ttest, batch=8, device=device)
        Ttest_flat = Ttest.reshape(-1); lp_test_flat = lp_test.reshape(-1)
        print(f'[p2] test base_nll={-lp_test_flat.mean():.6f}', flush=True)

    res = {'args': vars(args), 'dev_base_nll': float(-lp_dev_flat.mean()), 'knn': {}, 'vq': {}}

    # ================= Stage A: full-D kNN =================
    Hds_gpu = Hds.to(device) if args.stage in ('both', 'knn') else None  # (Nk, D) fp16
    Yds_gpu = Yds.to(device) if args.stage in ('both', 'knn') else None
    for mode in (('cosine', 'raw_l2') if args.stage in ('both', 'knn') else ()):
        t0 = time.time()
        if mode == 'cosine':
            Kt = F.normalize(Hds_gpu.float(), dim=1).half()
            Qdev = F.normalize(Hdev.reshape(-1, D).to(device).float(), dim=1).half()
            kn2 = None
        else:
            Kt = Hds_gpu
            Qdev = Hdev.reshape(-1, D).to(device).half()
            kn2 = (Hds_gpu.float() ** 2).sum(1)
        print(f'[p2] knn-fullD mode={mode} keys ready ({time.time()-t0:.1f}s)', flush=True)
        for k in (8, 32):
            t0 = time.time()
            sims, tgt = knn_fullD(Qdev, Kt, kn2, Yds_gpu, k=k, qchunk=64, device=device, raw_l2=(mode == 'raw_l2'))
            ts = time.time() - t0
            if mode == 'cosine':
                Tg = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
            else:
                Tg = (0.5, 2.0, 5.0, 20.0, 50.0, 100.0)
            best, rows, pk_top1, pk_nll = tune_knn(lp_dev_flat, sims, tgt, Tdev_flat, Tg, (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0))
            key = f'{mode}_k{k}'
            res['knn'][key] = {'dev_base_nll': round(float(-lp_dev_flat.mean()), 6),
                               'best_nll': round(best[0], 6), 'gain': round(float(-lp_dev_flat.mean()) - best[0], 6),
                               'T': best[1], 'lam': best[2], 'p_knn_alone_nll': round(pk_nll, 6),
                               'top1_true_match_rate': round(float((tgt[:, 0] == torch.as_tensor(Tdev_flat)).float().mean()), 4),
                               'top1_prob_target': round(float(pk_top1), 4), 'search_s': round(ts, 2)}
            print(f'[p2] {key}: best_nll={best[0]:.6f} gain={res["knn"][key]["gain"]:+.6f} T={best[1]} lam={best[2]} '
                  f'p_knn_nll={pk_nll:.4f} top1match={res["knn"][key]["top1_true_match_rate"]:.4f} search={ts:.1f}s', flush=True)
            if Htest is not None:
                Qtest = (F.normalize(Htest.reshape(-1, D).to(device).float(), dim=1).half() if mode == 'cosine'
                         else Htest.reshape(-1, D).to(device).half())
                sims_t, tgt_t = knn_fullD(Qtest, Kt, kn2, Yds_gpu, k=k, qchunk=64, device=device, raw_l2=(mode == 'raw_l2'))
                match = (tgt_t == torch.as_tensor(Ttest_flat).long().unsqueeze(1))
                w = torch.softmax(sims_t / best[1], dim=1)
                pk = (w * match.float()).sum(1).numpy().astype(np.float64)
                p = (1 - best[2]) * np.exp(lp_test_flat.astype(np.float64)) + best[2] * pk
                nll_t = float(-np.log(np.maximum(p, 1e-30)).mean())
                base_t = float(-lp_test_flat.mean())
                res['knn'][key].update({'test_base_nll': round(base_t, 6), 'test_nll': round(nll_t, 6),
                                        'test_gain': round(base_t - nll_t, 6)})
                print(f'[p2] {key} TEST: gain={base_t-nll_t:+.6f} nll={nll_t:.6f} base={base_t:.6f}', flush=True)
                del sims_t, tgt_t
            del sims, tgt
        del Kt, Qdev, kn2
    del Hds_gpu, Yds_gpu
    torch.cuda.empty_cache()

    # ================= Stage B: VQ logit-bias memory =================
    if args.stage not in ('both', 'vq'):
        res['elapsed_s'] = round(time.time() - t_all, 1)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(res, open(args.out, 'w'), indent=1)
        print('[p2] SAVED', args.out, 'elapsed', res['elapsed_s'], flush=True)
        return
    Hds_n = Hds.to(device).float()
    t0 = time.time()
    rng = np.random.default_rng(0)
    sidx = torch.from_numpy(rng.choice(Nk, 100000, replace=False)).long()
    samp = Hds_n[sidx]
    # spherical kmeans
    for K in [int(x) for x in args.vq_K.split(',')]:
        torch.manual_seed(0)
        samp_n = F.normalize(samp, dim=1)
        cent = samp_n[torch.randperm(100000)[:K]].clone()
        cent = F.normalize(cent, dim=1)
        for it in range(25):
            assign = torch.empty(100000, dtype=torch.long, device=device)
            for i in range(0, 100000, 20000):
                assign[i:i + 20000] = (samp_n[i:i + 20000] @ cent.T).argmax(1)
            newc = torch.zeros_like(cent)
            newc.index_add_(0, assign, samp_n)
            cnt = torch.bincount(assign, minlength=K).clamp_min(1).float()
            cent = F.normalize(newc / cnt.unsqueeze(1) + 1e-8, dim=1)
        print(f'[p2] vq K={K} kmeans done ({time.time()-t0:.1f}s)', flush=True)
        # assign all keys
        assign_all = torch.empty(Nk, dtype=torch.long, device=device)
        for i in range(0, Nk, 32768):
            xb = F.normalize(Hds_n[i:i + 32768], dim=1)
            assign_all[i:i + 32768] = (xb @ cent.T).argmax(1)
        assign_all = assign_all.cpu().numpy()
        Ynp = Yds.numpy()
        counts = np.zeros((K, V), dtype=np.int64)
        for kk in range(K):
            m = assign_all == kk
            counts[kk] = np.bincount(Ynp[m], minlength=V)
        prior_counts = np.bincount(corpus[:1_000_000], minlength=V).astype(np.float64)
        prior = (prior_counts + 1.0) / (prior_counts.sum() + V)
        cent_f = cent.float().cpu().numpy()
        print(f'[p2] vq K={K} counts done cluster sizes min/med/max={counts.sum(1).min()}/{int(np.median(counts.sum(1)))}/{counts.sum(1).max()}', flush=True)
        # evaluate NLL on dev in chunks (needs base logits per row)
        Hdev_flat = Hdev.reshape(-1, D)
        Wt = W.to(device)
        for alpha in (20.0, 100.0, 500.0):
            # bias log-odds bonus: log((n + a*pi)/(a*pi)); dense table fp32 gpu
            bias = np.log((counts + alpha * prior[None, :]) / (alpha * prior[None, :]))
            bias_t = torch.from_numpy(bias.astype(np.float32)).to(device)  # (K,V)
            betas = (0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2)
            tot_nll = {b: 0.0 for b in betas}
            route_hist = np.zeros(K, dtype=np.int64)
            chunk = 512
            for i in range(0, len(Hdev_flat), chunk):
                hb = Hdev_flat[i:i + chunk].to(device).float()
                yb = torch.from_numpy(Tdev_flat[i:i + chunk]).long().to(device)
                logits = hb @ Wt.T
                base_lp = F.log_softmax(logits, dim=-1)
                hn = F.normalize(hb, dim=1)
                rt = (hn @ cent.T).argmax(1)
                route_hist += torch.bincount(rt.cpu(), minlength=K).numpy()
                bl = bias_t[rt]
                for b in betas:
                    lp = F.log_softmax(logits + b * bl, dim=-1)
                    tot_nll[b] += float(-lp.gather(1, yb.unsqueeze(1)).sum().item())
            nq = len(Hdev_flat)
            base_nll_chunk = float(-lp_dev_flat.mean())
            for b in betas:
                nll = tot_nll[b] / nq
                res['vq'].setdefault(f'K{K}_a{int(alpha)}', {})[f'beta{b}'] = {
                    'dev_nll': round(nll, 6), 'dev_gain': round(base_nll_chunk - nll, 6)}
            best_b = min(betas, key=lambda b: tot_nll[b])
            print(f'[p2] vq K={K} alpha={alpha}: best beta={best_b} nll={tot_nll[best_b]/nq:.6f} '
                  f'gain={base_nll_chunk - tot_nll[best_b]/nq:+.6f} route_used={(route_hist>0).sum()}/{K}', flush=True)
            del bias_t
        del counts, cent
    res['elapsed_s'] = round(time.time() - t_all, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, 'w'), indent=1)
    print('[p2] SAVED', args.out, 'elapsed', res['elapsed_s'], flush=True)


if __name__ == '__main__':
    main()
