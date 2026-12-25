"""Real same-GPU speed benchmark: base vs Freeze v4 vs dense RAG (MiniLM, GPU) on SmolLM2-360M / T4.

All components on CUDA: LM forward (fp16), Freeze v4 readout (hidden -> nearest centroid ->
gathered rank-r slice), RAG (MiniLM query encoder on CUDA + exact cosine retrieval on CUDA +
LM forward over retrieved chunks + context + continuation).

Measures:
  - single-query latency (batch=1) for scoring a 64-token continuation given 64-token context
    (nq x repeats, randomized method order, CUDA-synchronised, warmup first);
  - batch throughput (queries/sec);
  - RAG component breakdown (embed / retrieve / forward);
  - build times and storage (from checkpoints/index, counted on disk).
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s8_freeze_v4 import get_base_and_head, windows_b


def quantile(a, q):
    return float(np.percentile(a, q))


def stats(a):
    a = np.asarray(a, dtype=np.float64)
    return {'mean': round(float(a.mean()), 3), 'median': round(float(np.median(a)), 3),
            'p95': round(quantile(a, 95), 3), 'min': round(float(a.min()), 3),
            'max': round(float(a.max()), 3), 'n': int(len(a))}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='HuggingFaceTB/SmolLM2-360M')
    ap.add_argument('--data', default='/content/freeze_v3/data/tokens_smol.npz')
    ap.add_argument('--ckpt', default='/content/freeze_v3/runs/freeze_v4_K256_r16_e3.pt')
    ap.add_argument('--embed-model', default='sentence-transformers/all-MiniLM-L6-v2')
    ap.add_argument('--corpus-tokens', type=int, default=1_000_000)
    ap.add_argument('--n-examples', type=int, default=1563)
    ap.add_argument('--speed-queries', type=int, default=64)
    ap.add_argument('--speed-repeats', type=int, default=3)
    ap.add_argument('--throughput-queries', type=int, default=128)
    ap.add_argument('--throughput-batches', default='8,32')
    ap.add_argument('--throughput-repeats', type=int, default=3)
    ap.add_argument('--skip-rag', action='store_true')
    ap.add_argument('--out', default='/content/freeze_v3/results/s9_speed.json')
    args = ap.parse_args()
    device = torch.device('cuda')
    assert torch.cuda.is_available()
    t_all = time.time()
    print('[s9] args', json.dumps(vars(args)), flush=True)
    print('[s9] gpu', torch.cuda.get_device_name(0), 'torch', torch.__version__, flush=True)

    def sync():
        torch.cuda.synchronize()

    z = np.load(args.data)
    corpus = z['corpus'].astype(np.int64)
    eval2m = z['eval2m'].astype(np.int64)
    C, T = windows_b(eval2m, args.n_examples)
    nq_all = len(C)

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base, head = get_base_and_head(model)
    W_half = head.detach().half().contiguous()
    tok = AutoTokenizer.from_pretrained(args.model)
    D = W_half.shape[1]
    print(f'[s9] base model loaded ({time.time()-t0:.1f}s)', flush=True)

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    K = int(ck['K']); rank = int(ck['rank'])
    A_d = ck['A'].to(device).half().contiguous()   # (K, r, D)
    B_d = ck['B'].to(device).half().contiguous()   # (K, D, r)
    cent_d = ck['cent'].to(device).half().contiguous()  # (K, D)
    A_flat = A_d.reshape(K * rank, D)
    BT_flat = B_d.transpose(1, 2).contiguous().reshape(K * rank, D)
    ar = torch.arange(rank, device=device).unsqueeze(0)
    print(f'[s9] freeze v4 loaded K={K} rank={rank} A={tuple(A_d.shape)} B={tuple(B_d.shape)}', flush=True)

    # ---------------- RAG index on GPU ----------------
    st = E_t = chunks_tok = sep_ids = None
    qtexts = None
    rag_build = {}
    if not args.skip_rag:
        t0 = time.time()
        st = SentenceTransformer(args.embed_model, device=device)
        st.max_seq_length = 256
        embedder_bytes = int(sum(p.numel() * p.element_size() for p in st.parameters()))
        embedder_params = int(sum(p.numel() for p in st.parameters()))
        Nchunks = args.corpus_tokens // 64
        chunks_tok = np.ascontiguousarray(corpus[:Nchunks * 64].reshape(Nchunks, 64), dtype=np.int64)
        corpus_texts = tok.batch_decode(chunks_tok.tolist(), skip_special_tokens=True)
        t_e = time.time()
        E = st.encode(corpus_texts, batch_size=256, convert_to_numpy=True, normalize_embeddings=True,
                      show_progress_bar=False).astype(np.float32)
        rag_build = {'embedder_load_and_index_build_s': round(time.time() - t0, 2),
                     'index_encode_only_s': round(time.time() - t_e, 2),
                     'n_chunks': int(Nchunks), 'embed_dim': int(E.shape[1]),
                     'embedding_matrix_bytes_fp32': int(E.nbytes),
                     'embedding_matrix_bytes_fp16': int(E.size * 2),
                     'corpus_chunks_uint16': int(chunks_tok.size * 2),
                     'embedder_params': embedder_params, 'embedder_bytes_fp32': embedder_bytes}
        E_t = F.normalize(torch.from_numpy(E).to(device).float(), dim=1)
        qtexts = tok.batch_decode(C.tolist(), skip_special_tokens=True)
        sep_ids = np.asarray(tok.encode('\n\n', add_special_tokens=False), dtype=np.int64)
        if sep_ids.size == 0:
            sep_ids = np.asarray([tok.eos_token_id if tok.eos_token_id is not None else 0], dtype=np.int64)
        print(f'[s9] RAG index ready chunks={Nchunks} build={rag_build["embedder_load_and_index_build_s"]}s', flush=True)

    def v4_readout(hf, cent_d, A_flat, BT_flat):
        """hf: (N,D) fp16 -> h_ad (N,D) fp16."""
        N = hf.size(0)
        hn = F.normalize(hf.float(), dim=1)
        route = (hn @ cent_d.float().T).argmax(1)
        flat = route.unsqueeze(1) * rank + ar
        flat = flat.reshape(-1)
        Ar = A_flat.index_select(0, flat).view(N, rank, D)
        Br = BT_flat.index_select(0, flat).view(N, rank, D)
        u = torch.einsum('nd,nrd->nr', hf, Ar)
        delta = torch.einsum('nr,nrd->nd', u, Br)
        return hf + delta

    def base_forward_h(x):
        return base(x, use_cache=False).last_hidden_state

    # ---------------- single-query methods (batch=1) ----------------
    def run_base_single(i):
        inp = np.concatenate([C[i], T[i, :-1]])[None, :]
        x = torch.as_tensor(inp, dtype=torch.long, device=device)
        y = torch.as_tensor(T[i][None, :], dtype=torch.long, device=device)
        h = base_forward_h(x)[:, 63:127, :].reshape(-1, D).half()
        logits = h @ W_half.T
        return float(F.cross_entropy(logits.float(), y.reshape(-1), reduction='none').sum().item())

    def run_freeze_single(i):
        inp = np.concatenate([C[i], T[i, :-1]])[None, :]
        x = torch.as_tensor(inp, dtype=torch.long, device=device)
        y = torch.as_tensor(T[i][None, :], dtype=torch.long, device=device)
        h = base_forward_h(x)[:, 63:127, :].reshape(-1, D).half()
        h_ad = v4_readout(h, cent_d, A_flat, BT_flat)
        logits = h_ad @ W_half.T
        return float(F.cross_entropy(logits.float(), y.reshape(-1), reduction='none').sum().item())

    def rag_prompt_one(idxs, i):
        k = len(idxs)
        parts = []
        for j in idxs:
            parts.append(chunks_tok[j])
            parts.append(sep_ids)
        pref = np.concatenate(parts)
        pl = len(pref)
        inp = np.concatenate([pref, C[i], T[i, :-1]])
        ps = pl + 63
        return inp, ps

    def run_rag_single(i, k, detailed=False, equal_budget=False):
        t0_ = time.perf_counter() if detailed else None
        qe = st.encode([qtexts[i]], convert_to_numpy=True, normalize_embeddings=True,
                       show_progress_bar=False).astype(np.float32)[0]
        if detailed:
            sync(); t1_ = time.perf_counter()
        qt = torch.from_numpy(qe).to(device)
        vals, idx = torch.topk(E_t @ qt, k)
        idxs = idx.cpu().numpy()
        if detailed:
            t2_ = time.perf_counter()
        if equal_budget:
            # equal input length to base/freeze: retrieved chunk + T[:-1] (drops C)
            inp = np.concatenate([chunks_tok[idxs[0]], T[i, :-1]])
            ps = 63
        else:
            inp, ps = rag_prompt_one(idxs, i)
        x = torch.as_tensor(inp[None, :], dtype=torch.long, device=device)
        y = torch.as_tensor(T[i][None, :], dtype=torch.long, device=device)
        h = base_forward_h(x)[:, ps:ps + 64, :].reshape(-1, D).half()
        logits = h @ W_half.T
        loss = float(F.cross_entropy(logits.float(), y.reshape(-1), reduction='none').sum().item())
        if detailed:
            sync(); t3_ = time.perf_counter()
            return loss, (t1_ - t0_) * 1000, (t2_ - t1_) * 1000, (t3_ - t2_) * 1000
        return loss

    # warmup
    for i in range(4):
        for _ in range(2):
            run_base_single(i); run_freeze_single(i)
            if st is not None:
                run_rag_single(i, 1); run_rag_single(i, 4); run_rag_single(i, 1, equal_budget=True)
    sync()

    nq = min(args.speed_queries, nq_all)
    methods = ['base', 'freeze_v4'] + ([] if args.skip_rag else ['rag_top1', 'rag_top4', 'rag_eq_top1'])
    res_ms = {m: [] for m in methods}
    rag_comp = {'embed_ms': [], 'retrieve_ms': [], 'forward_ms': [], 'top1': [], 'top4': [], 'eq_top1': []}
    losses_check = {m: 0.0 for m in methods}
    rng = np.random.default_rng(0)
    t_start = time.time()
    for rep in range(args.speed_repeats):
        for i in range(nq):
            order = rng.permutation(methods)
            for m in order:
                sync(); t = time.perf_counter()
                if m == 'base':
                    loss = run_base_single(i)
                elif m == 'freeze_v4':
                    loss = run_freeze_single(i)
                elif m == 'rag_top1':
                    loss = run_rag_single(i, 1)
                elif m == 'rag_top4':
                    loss = run_rag_single(i, 4)
                else:
                    loss = run_rag_single(i, 1, equal_budget=True)
                sync(); dt = (time.perf_counter() - t) * 1000
                res_ms[m].append(dt)
                losses_check[m] += loss
    # detailed RAG component breakdown over nq queries (one repeat)
    if st is not None:
        eq_comp = {'embed_ms': [], 'retrieve_ms': [], 'forward_ms': []}
        for i in range(nq):
            for k, eb in ((1, False), (4, False), (1, True)):
                sync(); loss, t_emb, t_ret, t_fwd = run_rag_single(i, k, detailed=True, equal_budget=eb)
                if eb:
                    rag_comp['eq_top1'].append(loss)
                    eq_comp['embed_ms'].append(t_emb); eq_comp['retrieve_ms'].append(t_ret); eq_comp['forward_ms'].append(t_fwd)
                else:
                    rag_comp['top1' if k == 1 else 'top4'].append(loss)
                    if k == 1:
                        rag_comp['embed_ms'].append(t_emb)
                        rag_comp['retrieve_ms'].append(t_ret)
                        rag_comp['forward_ms'].append(t_fwd)
        rag_comp['eq_components'] = {k: stats(v) for k, v in eq_comp.items()}
    single_out = {m: stats(v) for m, v in res_ms.items()}
    single_out['rag_components'] = {k: stats(v) for k, v in rag_comp.items() if k in ('embed_ms', 'retrieve_ms', 'forward_ms')}
    single_out['rag_eq_components'] = rag_comp.get('eq_components', {})
    single_out['elapsed_s'] = round(time.time() - t_start, 1)
    single_out['speed_check_nll'] = {m: round(losses_check[m] / (nq * args.speed_repeats * 64), 6) for m in methods}
    print('[s9] SINGLE-QUERY (ms, batch=1):', flush=True)
    for m in methods:
        v = single_out[m]
        print(f'  {m:10s} mean={v["mean"]:8.3f} median={v["median"]:8.3f} p95={v["p95"]:8.3f}', flush=True)
    for k, v in single_out['rag_components'].items():
        print(f'  rag_{k:10s} mean={v["mean"]:8.3f} median={v["median"]:8.3f}', flush=True)
    if single_out.get('rag_eq_components'):
        print('  rag_eq_components:', {kk: round(vv['mean'], 3) for kk, vv in single_out['rag_eq_components'].items()}, flush=True)
    print('  fp16 speed-check NLL:', single_out['speed_check_nll'], flush=True)

    # ---------------- batch throughput ----------------
    def base_np(i, B):
        ii = range(i, i + B)
        inp = np.stack([np.concatenate([C[j], T[j, :-1]]) for j in ii], 0)
        y = T[i:i + B]
        x = torch.as_tensor(inp, dtype=torch.long, device=device)
        yt = torch.as_tensor(y, dtype=torch.long, device=device)
        h = base_forward_h(x)[:, 63:127, :].reshape(-1, D).half()
        logits = h @ W_half.T
        return float(F.cross_entropy(logits.float(), yt.reshape(-1), reduction='none').sum().item())

    def freeze_np(i, B):
        ii = range(i, i + B)
        inp = np.stack([np.concatenate([C[j], T[j, :-1]]) for j in ii], 0)
        y = T[i:i + B]
        x = torch.as_tensor(inp, dtype=torch.long, device=device)
        yt = torch.as_tensor(y, dtype=torch.long, device=device)
        h = base_forward_h(x)[:, 63:127, :].reshape(-1, D).half()
        h_ad = v4_readout(h, cent_d, A_flat, BT_flat)
        logits = h_ad @ W_half.T
        return float(F.cross_entropy(logits.float(), yt.reshape(-1), reduction='none').sum().item())

    def rag_np(i, B, k, equal_budget=False):
        ii = list(range(i, i + B))
        qes = st.encode([qtexts[j] for j in ii], convert_to_numpy=True, normalize_embeddings=True,
                        show_progress_bar=False).astype(np.float32)
        qt = torch.from_numpy(qes).to(device)
        scores = qt @ E_t.T
        _, idx = torch.topk(scores, k, dim=1)
        idx_np = idx.cpu().numpy()
        if equal_budget:
            pref_arr = chunks_tok[idx_np[:, 0]]
            inp = np.concatenate([pref_arr, T[i:i + B, :-1]], axis=1)
            ps = 63
        else:
            prefs = []
            for b in range(B):
                parts = []
                for j in idx_np[b]:
                    parts.append(chunks_tok[j]); parts.append(sep_ids)
                prefs.append(np.concatenate(parts))
            pl = len(prefs[0])
            pref_arr = np.stack(prefs, 0)
            inp = np.concatenate([pref_arr, C[i:i + B], T[i:i + B, :-1]], axis=1)
            ps = pl + 63
        x = torch.as_tensor(inp, dtype=torch.long, device=device)
        yt = torch.as_tensor(T[i:i + B], dtype=torch.long, device=device)
        h = base_forward_h(x)[:, ps:ps + 64, :].reshape(-1, D).half()
        logits = h @ W_half.T
        return float(F.cross_entropy(logits.float(), yt.reshape(-1), reduction='none').sum().item())

    tq = min(args.throughput_queries, nq_all)
    batches = [int(x) for x in args.throughput_batches.split(',')]
    tp_out = {}
    for B in batches:
        nqb = (tq // B) * B
        if nqb == 0:
            continue
        # warmup
        for i in range(0, min(B * 2, nqb), B):
            base_np(i, B); freeze_np(i, B)
            if st is not None:
                rag_np(i, B, 1); rag_np(i, B, 4); rag_np(i, B, 1, equal_budget=True)
        sync()
        per = {}
        tp_methods = ['base', 'freeze_v4'] + ([] if args.skip_rag else ['rag_top1', 'rag_top4', 'rag_eq_top1'])
        for m in tp_methods:
            times = []
            for rep in range(args.throughput_repeats):
                sync(); t = time.perf_counter()
                for i in range(0, nqb, B):
                    if m == 'base':
                        base_np(i, B)
                    elif m == 'freeze_v4':
                        freeze_np(i, B)
                    elif m == 'rag_top1':
                        rag_np(i, B, 1)
                    elif m == 'rag_top4':
                        rag_np(i, B, 4)
                    else:
                        rag_np(i, B, 1, equal_budget=True)
                sync(); times.append(time.perf_counter() - t)
            med = float(np.median(times))
            per[m] = {'queries': int(nqb), 'batch': int(B), 'elapsed_s_median': round(med, 4),
                      'times_s': [round(x, 4) for x in times], 'qps': round(nqb / med, 2)}
        tp_out[str(B)] = per
        print(f'[s9] BATCH THROUGHPUT batch={B} queries={nqb}:', flush=True)
        for m in tp_methods:
            print(f'  {m:10s} qps={per[m]["qps"]:8.2f} elapsed={per[m]["elapsed_s_median"]:.4f}s', flush=True)

    out = {'args': vars(args), 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
           'K': K, 'rank': rank, 'single_query': single_out, 'batch_throughput': tp_out,
           'rag_build': rag_build, 'elapsed_s': round(time.time() - t_all, 1)}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=1)
    print('[s9] SAVED', args.out, 'elapsed', out['elapsed_s'], flush=True)


if __name__ == '__main__':
    main()
