"""Exp23: Defreeze proxy on SmolLM2-360M (T4) -- frozen slices grow into active params.

Two modes:
  synthetic : 8 fictional knowledge packs (novel entities/facts base LM cannot know)
  natural   : 8 fresh FineWeb-Edu slices (skip 10M), ~127k train + 4k eval tokens each

Protocol per slice / query stream:
  - base LM frozen (SmolLM2-360M), slice = residual rank-r LoRA on post-norm hidden state
      h' = h + B_k(A_k h)
  - initially every slice is FROZEN (not active); model = base only
  - queries arrive one at a time (shuffled stream across slices)
  - query hidden state -> centroid router picks slice (oracle slice id also reported)
  - if picked slice is not active: DEFROST it = train its adapter once on that slice's
    frozen training tokens (one-time cost), add it to active set (active params grow)
  - then score continuation with base + defrosted slice adapter
  - accuracy: per-slice base vs defreeze vs wrong-slice/random-slice controls vs dense RAG
  - controls: wrong slice adapter, random slice adapter, RAG top1/top4 (MiniLM on GPU)
  - speed: single-query randomized-order benchmark (base / defreeze / RAG top1)
  - cost: one-time defrost training + N * per-query latency vs RAG index build + N * RAG
"""
import argparse, hashlib, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ----------------------------- common helpers -----------------------------
def get_base_and_head(model):
    return model.model, model.get_output_embeddings().weight


def stats(a):
    a = np.asarray(a, dtype=np.float64)
    return {'mean': round(float(a.mean()), 3), 'median': round(float(np.median(a)), 3),
            'p95': round(float(np.percentile(a, 95)), 3), 'min': round(float(a.min()), 3),
            'max': round(float(a.max()), 3), 'n': int(len(a))}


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
        'gain_ci95': [round(float(np.percentile(boots, 2.5)), 6),
                      round(float(np.percentile(boots, 97.5)), 6)],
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
        'ci95': [round(float(np.percentile(boots, 2.5)), 6),
                 round(float(np.percentile(boots, 97.5)), 6)],
        'p_le_0': round(float((boots <= 0).mean()), 5),
        'window_t_stat': round(float(d.mean() / se), 3) if se > 0 else None,
        'frac_windows_a_better': round(float((d > 0).mean()), 4),
        'n_windows': int(W), 'n_tokens': int(nt),
    }


# ----------------------------- data -----------------------------
def collect_tokens(tokenizer, skip_tokens, n_tokens):
    from datasets import load_dataset
    ds = load_dataset('HuggingFaceFW/fineweb-edu', 'sample-10BT', split='train', streaming=True)
    toks = []; skipped = 0; docs = 0; t0 = time.time()
    for doc in ds:
        text = doc.get('text', '')
        if not text.strip():
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if skipped < skip_tokens:
            skipped += len(ids)
            continue
        toks.extend(ids); docs += 1
        if len(toks) >= n_tokens:
            break
        if len(toks) % 200000 < len(ids):
            print(f'  [data] collected={len(toks):,}/{n_tokens:,} docs={docs} ({time.time()-t0:.1f}s)', flush=True)
    arr = np.asarray(toks[:n_tokens], dtype=np.int64)
    print(f'[data] skip={skip_tokens:,} got={len(arr):,} docs={docs} elapsed={time.time()-t0:.1f}s', flush=True)
    return arr


DOMAINS = [
    dict(prefix='Zorblax', kind='compound',
         attrs=[('melting point', lambda rng: f'{rng.randint(120,990)} kelvin'),
                ('density', lambda rng: f'{rng.randint(1,12)}.{rng.randint(0,9)} grams per cubic centimetre'),
                ('color', lambda rng: rng.choice(['amber', 'cobalt', 'ochre', 'jade', 'violet', 'crimson'])),
                ('industrial use', lambda rng: rng.choice(['ceramics', 'catalysis', 'glassmaking', 'pigments', 'batteries', 'coatings']))]),
    dict(prefix='Quenric', kind='star system',
         attrs=[('distance', lambda rng: f'{rng.randint(12,890)} light years'),
                ('number of planets', lambda rng: f'{rng.randint(2,14)} planets'),
                ('primary color', lambda rng: rng.choice(['pale blue', 'deep orange', 'bright gold', 'soft green', 'dull red'])),
                ('constellation', lambda rng: rng.choice(['Velorum', 'Orphion', 'Draconis', 'Caelum', 'Lyra Minor', 'Asterion']))]),
    dict(prefix='Veltrix', kind='organism',
         attrs=[('habitat', lambda rng: rng.choice(['thermal vents', 'salt marshes', 'alpine caves', 'deep reefs', 'desert dunes', 'moss canopies'])),
                ('diet', lambda rng: rng.choice(['mineral salts', 'fungal spores', 'insects', 'algae', 'small crustaceans', 'nectar'])),
                ('lifespan', lambda rng: f'{rng.randint(2,180)} years'),
                ('body length', lambda rng: f'{rng.randint(3,95)} centimetres')]),
    dict(prefix='Marnok', kind='treaty',
         attrs=[('year', lambda rng: f'{rng.randint(1400,1990)}'),
                ('signatories', lambda rng: f'{rng.randint(3,24)} states'),
                ('city', lambda rng: rng.choice(['Brannock', 'Telford', 'Marrowgate', 'Kestrel Bay', 'Dunhollow', 'Ashcross'])),
                ('subject', lambda rng: rng.choice(['trade routes', 'river rights', 'timber quotas', 'border surveys', 'fishing limits']))]),
    dict(prefix='Seldra', kind='protocol',
         attrs=[('port', lambda rng: f'{rng.randint(2000,65000)}'),
                ('encoding', lambda rng: rng.choice(['base 36', 'ternary', 'varint', 'run length', 'arithmetic', 'delta coding'])),
                ('year', lambda rng: f'{rng.randint(1960,2025)}'),
                ('author', lambda rng: rng.choice(['Halden', 'Ostrix', 'Verrick', 'Morn', 'Talsin', 'Bexley']))]),
    dict(prefix='Thromble', kind='mineral',
         attrs=[('hardness', lambda rng: f'{rng.randint(2,9)}.{rng.randint(0,9)}'),
                ('luster', lambda rng: rng.choice(['glassy', 'waxy', 'metallic', 'pearly', 'dull', 'silky'])),
                ('location', lambda rng: rng.choice(['north basin', 'copper ridge', 'black cliffs', 'red valley', 'salt flats', 'iron hills'])),
                ('color', lambda rng: rng.choice(['rust', 'slate', 'ivory', 'moss green', 'ink blue', 'smoke grey']))]),
    dict(prefix='Palix', kind='therapy',
         attrs=[('dose', lambda rng: f'{rng.randint(5,450)} milligrams'),
                ('target', lambda rng: rng.choice(['fever', 'inflammation', 'anemia', 'migraine', 'infection', 'posture'])),
                ('trial size', lambda rng: f'{rng.randint(40,900)} patients'),
                ('route', lambda rng: rng.choice(['oral', 'topical', 'inhaled', 'injected', 'sublingual']))]),
    dict(prefix='Wexon', kind='language',
         attrs=[('speakers', lambda rng: f'{rng.randint(200,90000)} speakers'),
                ('region', lambda rng: rng.choice(['eastern isles', 'high plateau', 'lower delta', 'western steppe', 'northern fjords'])),
                ('family', lambda rng: rng.choice(['Ostric', 'Talenic', 'Vardic', 'Mirese', 'Kaldic', 'Surnic'])),
                ('script', lambda rng: rng.choice(['runic', 'syllabic', 'cursive', 'pictographic', 'alphabetic']))]),
]

TRAIN_TEMPLATES = [
    '{e} is a {kind}; its {a0} is {v0}, its {a1} is {v1}, its {a2} is {v2}, and its {a3} is {v3}.',
    'Registry entry for {e}, a {kind}: {a0} is {v0}; {a1} is {v1}; {a2} is {v2}; {a3} is {v3}.',
    'Archive record: the {kind} {e} has {a0} {v0}, {a1} {v1}, {a2} {v2}, and {a3} {v3}.',
]
EVAL_TEMPLATES = [
    'Fact card for {e} ({kind}): {a0} = {v0}. {a1} = {v1}. {a2} = {v2}. {a3} = {v3}.',
    'Data check on the {kind} {e}: {a0} {v0}; {a1} {v1}; {a2} {v2}; {a3} {v3}.',
    'Listing {e}, {kind}: {a0} -- {v0}; {a1} -- {v1}; {a2} -- {v2}; {a3} -- {v3}.',
]


def build_synthetic_slices(tok, n_slices, n_entities, train_tokens_target, n_eval_examples, seed=0):
    rng = random.Random(seed + 777)
    train_list, eval_list, facts = [], [], []
    for s in range(n_slices):
        spec = DOMAINS[s % len(DOMAINS)]
        ents = []
        for i in range(n_entities):
            e = f"{spec['prefix']}-{i+1:02d}"
            vals = [fn(rng) for _, fn in spec['attrs']]
            d = {'e': e, 'kind': spec['kind']}
            for j, ((an, _), v) in enumerate(zip(spec['attrs'], vals)):
                d[f'a{j}'] = an; d[f'v{j}'] = v
            ents.append(d)
        # train paragraphs: repeat templates / shuffle entity order deterministically
        train_ids = []
        c = 0
        while len(train_ids) < train_tokens_target:
            order = ents[:]
            rng.shuffle(order)
            for d in order:
                tpl = TRAIN_TEMPLATES[c % len(TRAIN_TEMPLATES)]
                ids = tok.encode(tpl.format(**d), add_special_tokens=False)
                train_ids.extend(ids)
                if len(train_ids) >= train_tokens_target * 2:
                    break
            c += 1
        train_ids = train_ids[:train_tokens_target]
        # eval text: held-out templates, deterministic order
        eval_ids = []
        need = n_eval_examples * 128
        c = 0
        while len(eval_ids) < need:
            for d in ents:
                tpl = EVAL_TEMPLATES[c % len(EVAL_TEMPLATES)]
                eval_ids.extend(tok.encode(tpl.format(**d), add_special_tokens=False))
                if len(eval_ids) >= need + 512:
                    break
            c += 1
        eval_ids = eval_ids[:need]
        train_list.append(np.asarray(train_ids, dtype=np.int64))
        eval_list.append(np.asarray(eval_ids, dtype=np.int64))
        facts.append({'prefix': spec['prefix'], 'kind': spec['kind'], 'n_entities': n_entities,
                      'example_train': TRAIN_TEMPLATES[0].format(**ents[0]),
                      'example_eval': EVAL_TEMPLATES[0].format(**ents[0])})
    return train_list, eval_list, facts


def build_natural_slices(tok, n_slices, slice_tokens, n_eval_examples, skip_tokens=10_000_000):
    total = n_slices * slice_tokens
    arr = collect_tokens(tok, skip_tokens, total)
    eval_toks = n_eval_examples * 128
    train_list, eval_list = [], []
    for s in range(n_slices):
        sl = arr[s * slice_tokens:(s + 1) * slice_tokens]
        train_list.append(sl[:slice_tokens - eval_toks])
        eval_list.append(sl[slice_tokens - eval_toks:])
    return train_list, eval_list, {'skip_tokens': skip_tokens, 'slice_tokens': slice_tokens,
                                   'eval_tokens_per_slice': eval_toks}


# ----------------------------- LM / adapter ops -----------------------------
def apply_adapter(h, A, B):
    """h (...,D) float -> h + F.linear(F.linear(h, A), B); A (r,D), B (D,r)."""
    return h + F.linear(F.linear(h, A), B)


@torch.no_grad()
def extract_slice_hidden(base, tokens, device, D, batch=32):
    nwin = len(tokens) // 128
    x = torch.from_numpy(np.ascontiguousarray(tokens[:nwin * 128].reshape(nwin, 128)).astype(np.int64)).to(device)
    Hs, Ys = [], []
    for i in range(0, nwin, batch):
        xb = x[i:i + batch]
        h = base(xb, use_cache=False).last_hidden_state[:, 63:127, :].float().cpu()
        y = xb[:, 64:128].cpu()
        Hs.append(h.reshape(-1, D)); Ys.append(y.reshape(-1))
    return torch.cat(Hs, 0), torch.cat(Ys, 0)


@torch.no_grad()
def compute_slice_centroids(base, slice_tokens, device, D, sample_windows=32, batch=16):
    cents = []
    for toks in slice_tokens:
        nwin = min(sample_windows, len(toks) // 128)
        x = torch.from_numpy(np.ascontiguousarray(toks[:nwin * 128].reshape(nwin, 128)).astype(np.int64)).to(device)
        acc = None; n = 0
        for i in range(0, nwin, batch):
            xb = x[i:i + batch]
            h = base(xb, use_cache=False).last_hidden_state[:, 63:127, :].float()
            hn = F.normalize(h.reshape(-1, D), dim=1).sum(0)
            acc = hn if acc is None else acc + hn
            n += h.size(0) * h.size(1)
        c = F.normalize(acc / max(1, n), dim=0)
        cents.append(c.float().cpu())
    return torch.stack(cents, 0)


def train_slice_adapter(base, W, tokens, rank, epochs, lr, batch, seed, device, D, log_prefix=''):
    """Defrost operation: extract hidden states for this slice, train rank-r residual adapter once."""
    t0 = time.time()
    H, Y = extract_slice_hidden(base, tokens, device, D, batch=32)
    t_ext = time.time() - t0
    N = H.size(0)
    g = torch.Generator(device='cpu'); g.manual_seed(seed)
    A = (torch.randn(rank, D, generator=g) * 0.01).to(device).requires_grad_(True)
    B = torch.zeros(D, rank, device=device, requires_grad=True)
    opt = torch.optim.AdamW([A, B], lr=lr, weight_decay=0.01)
    H_d = H.to(device)
    Y_d = Y.to(device)
    bs = min(batch, N)
    t1 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, bs):
            j = perm[i:i + bs]
            hb = H_d[j]; yb = Y_d[j]
            h2 = apply_adapter(hb, A, B)
            logits = F.linear(h2, W)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    t_train = time.time() - t1
    A_out = A.detach().float().cpu(); B_out = B.detach().float().cpu()
    del H_d, Y_d
    torch.cuda.empty_cache()
    s = {'extract_s': round(t_ext, 2), 'train_s': round(t_train, 2), 'total_s': round(time.time() - t0, 2),
         'n_train_tokens': int(len(tokens)), 'n_windows': int(len(tokens) // 128), 'n_vectors': int(N)}
    print(f"{log_prefix}[defrost] vectors={N} extract={t_ext:.1f}s train={t_train:.1f}s total={s['total_s']:.1f}s", flush=True)
    return A_out, B_out, s


@torch.no_grad()
def eval_hidden_cache(base, C, T, device, D, batch=8):
    """Run base LM once on [C, T[:-1]]; return H (N,64,D) fp32 cpu and Y (N,64) long cpu."""
    N = len(C); Hs = []; Ys = []
    for i in range(0, N, batch):
        b = min(batch, N - i)
        inp = np.concatenate([C[i:i + b], T[i:i + b, :-1]], axis=1)
        x = torch.as_tensor(inp, dtype=torch.long, device=device)
        y = torch.as_tensor(T[i:i + b], dtype=torch.long, device=device)
        h = base(x, use_cache=False).last_hidden_state[:, 63:127, :].float().cpu()
        Hs.append(h); Ys.append(y.cpu())
    return torch.cat(Hs, 0), torch.cat(Ys, 0)


@torch.no_grad()
def losses_with_adapters(H, Y, adapter_idx, adapters, W, batch=64):
    """H (N,64,D) fp32, Y (N,64), adapter_idx (N,) int; adapters list of (A,B) cpu fp32."""
    N, Tl, D = H.shape
    W = W.cpu()
    losses = np.zeros(N, dtype=np.float64)
    for i in range(0, N, batch):
        b = min(batch, N - i)
        hb = H[i:i + b].clone()
        idx = adapter_idx[i:i + b]
        for j in range(b):
            k = int(idx[j])
            if k < 0:
                continue
            A, B = adapters[k]
            hb[j] = apply_adapter(hb[j], A, B)
        logits = hb.reshape(-1, D) @ W.T
        loss = F.cross_entropy(logits, Y[i:i + b].reshape(-1), reduction='none').view(b, Tl).sum(1)
        losses[i:i + b] = loss.double().numpy()
    return losses


@torch.no_grad()
def router_routes(H, cents):
    """H (N,64,D) -> routes using first scored hidden state (after 64-token context)."""
    q = F.normalize(H[:, 0, :].float(), dim=1)
    return (q @ cents.float().T).argmax(1).numpy()


# ----------------------------- dense RAG -----------------------------
@torch.no_grad()
def build_rag_index(st, tok, corpus_tokens, device, k_chunk=64, batch=256):
    t0 = time.time()
    nchunks = len(corpus_tokens) // k_chunk
    chunks_tok = np.ascontiguousarray(corpus_tokens[:nchunks * k_chunk].reshape(nchunks, k_chunk), dtype=np.int64)
    texts = tok.batch_decode(chunks_tok.tolist(), skip_special_tokens=True)
    t1 = time.time()
    E = st.encode(texts, batch_size=batch, convert_to_numpy=True, normalize_embeddings=True,
                  show_progress_bar=False).astype(np.float32)
    t_enc = time.time() - t1
    E_t = F.normalize(torch.from_numpy(E).to(device).float(), dim=1)
    print(f'[rag] chunks={nchunks} encode={t_enc:.1f}s load+build={time.time()-t0:.1f}s', flush=True)
    return chunks_tok, E_t, {'n_chunks': int(nchunks), 'chunk_tokens': k_chunk,
                             'build_total_s': round(time.time() - t0, 2), 'encode_s': round(t_enc, 2),
                             'embedding_bytes_fp32': int(E.nbytes), 'embedding_bytes_fp16': int(E.size * 2),
                             'chunks_bytes_uint16': int(chunks_tok.size * 2)}


@torch.no_grad()
def rag_retrieve(st, E_t, qtexts, maxk=4, batch=256, device='cuda'):
    t0 = time.time()
    Qs = []
    for i in range(0, len(qtexts), batch):
        Qs.append(st.encode(qtexts[i:i + batch], batch_size=batch, convert_to_numpy=True,
                            normalize_embeddings=True, show_progress_bar=False).astype(np.float32))
    Q = np.concatenate(Qs, 0)
    Q_t = F.normalize(torch.from_numpy(Q).to(device).float(), dim=1)
    idxs = np.zeros((len(qtexts), maxk), dtype=np.int64)
    sims = np.zeros((len(qtexts), maxk), dtype=np.float32)
    for i in range(0, len(qtexts), 256):
        sc = Q_t[i:i + 256] @ E_t.T
        v, ii = torch.topk(sc, maxk, dim=1)
        sims[i:i + 256] = v.cpu().numpy(); idxs[i:i + 256] = ii.cpu().numpy()
    print(f'[rag] query encode+retrieve for {len(qtexts)} queries: {time.time()-t0:.2f}s', flush=True)
    return idxs, sims, round(time.time() - t0, 3)


@torch.no_grad()
def eval_rag_losses(base, W, chunks_tok, indices, C, T, sep_ids, device, batch=8):
    N = len(C); k = indices.shape[1]; Tlen = T.shape[1]
    pref_len = k * (chunks_tok.shape[1] + sep_ids.size)
    pred_start = pref_len + C.shape[1] - 1
    losses = np.zeros(N, dtype=np.float64)
    t0 = time.time()
    for i in range(0, N, batch):
        b = min(batch, N - i)
        pref = chunks_tok[indices[i:i + b]]
        if sep_ids.size:
            sep = np.broadcast_to(sep_ids.reshape(1, 1, -1), (b, k, sep_ids.size))
            pref = np.concatenate([pref, sep], axis=2)
        pref = pref.reshape(b, -1)
        inp = np.concatenate([pref, C[i:i + b], T[i:i + b, :-1]], axis=1)
        x = torch.as_tensor(inp, dtype=torch.long, device=device)
        y = torch.as_tensor(T[i:i + b], dtype=torch.long, device=device)
        h = base(x, use_cache=False).last_hidden_state[:, pred_start:pred_start + Tlen, :].float()
        logits = h.reshape(-1, h.size(-1)) @ W
        loss = F.cross_entropy(logits, y.reshape(-1), reduction='none').view(b, Tlen).sum(1)
        losses[i:i + b] = loss.double().cpu().numpy()
    print(f'[rag] eval k={k} {N} examples elapsed={time.time()-t0:.1f}s nll={losses.sum()/(N*Tlen):.5f}', flush=True)
    return losses


# ----------------------------- main -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['synthetic', 'natural'], default='synthetic')
    ap.add_argument('--model', default='HuggingFaceTB/SmolLM2-360M')
    ap.add_argument('--embed-model', default='sentence-transformers/all-MiniLM-L6-v2')
    ap.add_argument('--n-slices', type=int, default=8)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--train-batch', type=int, default=2048)
    ap.add_argument('--n-eval-examples', type=int, default=32)
    ap.add_argument('--synthetic-train-tokens', type=int, default=32768)
    ap.add_argument('--synthetic-entities', type=int, default=40)
    ap.add_argument('--natural-slice-tokens', type=int, default=131072)
    ap.add_argument('--natural-skip-tokens', type=int, default=10_000_000)
    ap.add_argument('--speed-queries', type=int, default=64)
    ap.add_argument('--speed-repeats', type=int, default=3)
    ap.add_argument('--skip-rag', action='store_true')
    ap.add_argument('--out-dir', default='/content/freeze_v4/results')
    ap.add_argument('--run-dir', default='/content/freeze_v4/runs')
    ap.add_argument('--tag', default='defreeze_synth')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    device = torch.device('cuda')
    assert torch.cuda.is_available(), 'CUDA T4 required'
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True); os.makedirs(args.run_dir, exist_ok=True)
    t_all = time.time()
    print('[s11] args', json.dumps(vars(args)), flush=True)
    print('[s11] gpu', torch.cuda.get_device_name(0), 'torch', torch.__version__, flush=True)

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base, head = get_base_and_head(model)
    W = head.detach().float().cpu()
    W_dev = W.to(device)
    W_half = head.detach().half().contiguous()
    tok = AutoTokenizer.from_pretrained(args.model)
    D = W.shape[1]; V = W.shape[0]
    base_params = int(sum(p.numel() for p in model.parameters()))
    print(f'[s11] model loaded params={base_params:,} D={D} V={V} ({time.time()-t0:.1f}s)', flush=True)

    # ---- data ----
    t0 = time.time()
    if args.mode == 'synthetic':
        train_list, eval_list, data_info = build_synthetic_slices(
            tok, args.n_slices, args.synthetic_entities, args.synthetic_train_tokens,
            args.n_eval_examples, seed=args.seed)
    else:
        train_list, eval_list, data_info = build_natural_slices(
            tok, args.n_slices, args.natural_slice_tokens, args.n_eval_examples,
            skip_tokens=args.natural_skip_tokens)
    print(f'[s11] data mode={args.mode} slices={len(train_list)} train_toks={[len(x) for x in train_list]} '
          f'eval_toks={[len(x) for x in eval_list]} ({time.time()-t0:.1f}s)', flush=True)
    if args.mode == 'synthetic':
        print('[s11] synthetic example train:', data_info[0]['example_train'], flush=True)
        print('[s11] synthetic example eval :', data_info[0]['example_eval'], flush=True)

    # ---- eval examples per slice ----
    C_list, T_list = [], []
    for s in range(args.n_slices):
        arr = np.ascontiguousarray(eval_list[s][:args.n_eval_examples * 128].reshape(args.n_eval_examples, 128)).astype(np.int64)
        C_list.append(arr[:, :64]); T_list.append(arr[:, 64:])
    C = np.concatenate(C_list, 0); T = np.concatenate(T_list, 0)
    slice_of_ex = np.repeat(np.arange(args.n_slices), args.n_eval_examples)
    N_ex = len(C); Tlen = 64
    print(f'[s11] eval examples={N_ex} targets={N_ex*Tlen} per_slice={args.n_eval_examples}', flush=True)

    # ---- one-time freeze build: centroids (router) ----
    t0 = time.time()
    cents = compute_slice_centroids(base, train_list, device, D, sample_windows=32, batch=16)
    centroid_s = time.time() - t0
    print(f'[s11] centroids built {tuple(cents.shape)} ({centroid_s:.2f}s)', flush=True)

    # ---- base hidden states cached for accuracy ----
    t0 = time.time()
    H_eval, Y_eval = eval_hidden_cache(base, C, T, device, D, batch=8)
    print(f'[s11] eval base hidden cache {tuple(H_eval.shape)} ({time.time()-t0:.1f}s)', flush=True)

    routes_router = router_routes(H_eval, cents)
    router_acc = float((routes_router == slice_of_ex).mean())
    per_slice_router_acc = [round(float((routes_router[slice_of_ex == s] == s).mean()), 3) for s in range(args.n_slices)]
    print(f'[s11] centroid router acc={router_acc:.3f} per_slice={per_slice_router_acc}', flush=True)

    # ---- simulate lazy defrost stream with oracle slice id (order shuffled) ----
    rng = np.random.default_rng(args.seed + 123)
    order = rng.permutation(N_ex)
    adapters = [None] * args.n_slices
    train_cache = {}
    events = []
    active_slices = set()
    defrost_train_total_s = 0.0

    def ensure_defrosted(k, qi, stage):
        nonlocal defrost_train_total_s
        if adapters[k] is not None:
            return False
        t_df = time.time()
        A, B, st = train_slice_adapter(base, W_dev, train_list[k], args.rank, args.epochs,
                                       args.lr, args.train_batch, args.seed * 100 + k, device, D,
                                       log_prefix=f'  [s11 {stage} slice={k}] ')
        adapters[k] = (A, B)
        train_cache[k] = st
        defrost_train_total_s += st['total_s']
        return True

    t_stream = time.time()
    for qi in order:
        k = int(slice_of_ex[qi])
        was_new = ensure_defrosted(k, qi, 'oracle')
        if was_new:
            active_slices.add(k)
            ev = {'event': len(events) + 1, 'query_index': int(qi), 'slice': k,
                  'defrost_s': train_cache[k]['total_s'], 'extract_s': train_cache[k]['extract_s'],
                  'train_s': train_cache[k]['train_s'],
                  'active_slices': len(active_slices),
                  'active_adapter_params': len(active_slices) * 2 * args.rank * D,
                  'active_params': base_params + len(active_slices) * 2 * args.rank * D,
                  'active_params_pct_growth': round(100.0 * len(active_slices) * 2 * args.rank * D / base_params, 5),
                  'active_adapter_mb_fp32': round(len(active_slices) * 2 * args.rank * D * 4 / 1e6, 3),
                  'cumulative_defrost_train_s': round(defrost_train_total_s, 2)}
            events.append(ev)
            print(f"[s11] DEFROST #{ev['event']} slice={k} at query={qi} time={ev['defrost_s']}s "
                  f"active_slices={ev['active_slices']} active_params={ev['active_params']:,} "
                  f"(+{ev['active_params_pct_growth']}%)", flush=True)
    stream_elapsed_s = time.time() - t_stream
    print(f'[s11] oracle stream done defrost_total={defrost_train_total_s:.1f}s event_sim_elapsed={stream_elapsed_s:.1f}s', flush=True)

    # ---- simulate router-routed stream (uses cached adapters; measures real routing end-to-end) ----
    active_r = set()
    router_stream_defrosts = []
    for qi in order:
        k_route = int(routes_router[qi])
        if k_route not in active_r:
            # ensure adapter exists (may already have been trained in oracle stream)
            if adapters[k_route] is None:
                ensure_defrosted(k_route, qi, 'router')
            active_r.add(k_route)
            router_stream_defrosts.append({'query_index': int(qi), 'slice': k_route,
                                           'true_slice': int(slice_of_ex[qi]),
                                           'correct_route': bool(k_route == int(slice_of_ex[qi]))})

    # ---- batched accuracy evaluations from cached H_eval ----
    @torch.no_grad()
    def loss_from_hidden(adapter_idx):
        losses = np.zeros(N_ex, dtype=np.float64)
        # process in small example chunks to keep logits memory bounded
        for start in range(0, N_ex, 16):
            end = min(N_ex, start + 16)
            idxc = adapter_idx[start:end]
            hc = H_eval[start:end].clone()
            for k in np.unique(idxc):
                k = int(k)
                if k < 0:
                    continue
                A, B = adapters[k]
                m = idxc == k
                hc[m] = apply_adapter(hc[m], A, B)
            logits = hc.reshape(-1, D) @ W.T
            yb = Y_eval[start:end].reshape(-1)
            losses[start:end] = F.cross_entropy(logits, yb, reduction='none').view(-1, Tlen).sum(1).double().numpy()
        return losses

    base_losses = loss_from_hidden(np.full(N_ex, -1, dtype=np.int64))
    defreeze_losses = loss_from_hidden(slice_of_ex.astype(np.int64))
    wrong_losses = loss_from_hidden(((slice_of_ex + 1) % args.n_slices).astype(np.int64))
    rng2 = np.random.default_rng(args.seed + 999)
    rand_idx = rng2.integers(0, args.n_slices, size=N_ex)
    # ensure random idx != true slice? keep naive random slice control (could occasionally match)
    rand_losses = loss_from_hidden(rand_idx.astype(np.int64))
    router_losses = loss_from_hidden(routes_router.astype(np.int64))
    # stream oracle == using each query's true slice adapter; stream router == routing each query
    stream_losses_defreeze = defreeze_losses.copy()
    stream_losses_router = router_losses.copy()

    acc = {
        'base': windows_ci(base_losses, base_losses, Tlen),
        'defreeze_oracle_route': windows_ci(base_losses, defreeze_losses, Tlen),
        'wrong_slice_adapter': windows_ci(base_losses, wrong_losses, Tlen),
        'random_slice_adapter': windows_ci(base_losses, rand_losses, Tlen),
        'defreeze_router_route': windows_ci(base_losses, router_losses, Tlen),
        'stream_defreeze_oracle': windows_ci(base_losses, stream_losses_defreeze, Tlen),
        'stream_defreeze_router': windows_ci(base_losses, stream_losses_router, Tlen),
        'router_accuracy': round(router_acc, 4),
        'per_slice_router_accuracy': per_slice_router_acc,
        'per_slice': [],
        'contrasts': {
            'defreeze_vs_wrong': pair_contrast(defreeze_losses, wrong_losses, Tlen, label='defreeze - wrong'),
            'defreeze_vs_random': pair_contrast(defreeze_losses, rand_losses, Tlen, label='defreeze - random'),
            'defreeze_vs_router_route': pair_contrast(defreeze_losses, router_losses, Tlen, label='defreeze - router'),
        },
    }
    for s in range(args.n_slices):
        m = slice_of_ex == s
        b = windows_ci(base_losses[m], base_losses[m], Tlen)
        d = windows_ci(base_losses[m], defreeze_losses[m], Tlen)
        acc['per_slice'].append({'slice': s, 'base_nll': b['nll'], 'defreeze_nll': d['nll'],
                                 'gain': d['gain_vs_base'], 'ci95': d['gain_ci95'],
                                 'router_acc': per_slice_router_acc[s]})
    print('[s11] ACCURACY:', flush=True)
    for k in ['base', 'defreeze_oracle_route', 'defreeze_router_route', 'wrong_slice_adapter',
              'random_slice_adapter', 'stream_defreeze_oracle', 'stream_defreeze_router']:
        v = acc[k]
        print(f"  {k:26s} nll={v['nll']:.5f} gain={v['gain_vs_base']:+.5f} ci={v['gain_ci95']} "
              f"win_better={v['frac_windows_better']}", flush=True)
    for k, v in acc['contrasts'].items():
        print(f"  contrast {k}: {v['gain_a_over_b']:+.5f} ci={v['ci95']}", flush=True)

    # ---- dense RAG baseline ----
    rag_out = {}
    st = None; chunks_tok = None; E_t = None
    if not args.skip_rag:
        from sentence_transformers import SentenceTransformer
        t0 = time.time()
        st = SentenceTransformer(args.embed_model, device=device)
        st.max_seq_length = 256
        embedder_params = int(sum(p.numel() for p in st.parameters()))
        embedder_bytes = int(sum(p.numel() * p.element_size() for p in st.parameters()))
        corpus_all = np.concatenate(train_list, 0)
        chunks_tok, E_t, rb = build_rag_index(st, tok, corpus_all, device, k_chunk=64, batch=256)
        rb['embedder_load_s'] = round(time.time() - t0 - rb['build_total_s'], 2)
        rb['embedder_params'] = embedder_params; rb['embedder_bytes_fp32'] = embedder_bytes
        rb['index_only_mb_fp32'] = round((rb['embedding_bytes_fp32'] + rb['chunks_bytes_uint16']) / 1e6, 3)
        rb['index_only_mb_fp16'] = round((rb['embedding_bytes_fp16'] + rb['chunks_bytes_uint16']) / 1e6, 3)
        rb['full_system_mb_fp32'] = round((rb['embedding_bytes_fp32'] + rb['chunks_bytes_uint16'] + embedder_bytes) / 1e6, 3)
        qtexts = tok.batch_decode(C.tolist(), skip_special_tokens=True)
        idxs, sims, qr_s = rag_retrieve(st, E_t, qtexts, maxk=4, batch=256, device=device)
        sep_ids = np.asarray(tok.encode('\n\n', add_special_tokens=False), dtype=np.int64)
        if sep_ids.size == 0:
            sep_ids = np.asarray([tok.eos_token_id if tok.eos_token_id is not None else 0], dtype=np.int64)
        t0 = time.time()
        rag_top1 = eval_rag_losses(base, W_dev.T, chunks_tok, idxs[:, :1], C, T, sep_ids, device, batch=8)
        rag_top4 = eval_rag_losses(base, W_dev.T, chunks_tok, idxs[:, :4], C, T, sep_ids, device, batch=8)
        rag_eval_s = time.time() - t0
        rb.update({'query_encode_retrieve_s': qr_s, 'rag_eval_s': round(rag_eval_s, 1),
                   'top1_cosine_mean': round(float(sims[:, 0].mean()), 4),
                   'top4_cosine_mean': round(float(sims[:, :4].mean()), 4),
                   'corpus_tokens': int(len(corpus_all))})
        rag_out = {
            'build': rb,
            'quality': {
                'rag_top1': windows_ci(base_losses, rag_top1, Tlen),
                'rag_top4': windows_ci(base_losses, rag_top4, Tlen),
            },
            'contrasts': {
                'defreeze_vs_rag_top1': pair_contrast(defreeze_losses, rag_top1, Tlen, label='defreeze - rag_top1'),
                'defreeze_vs_rag_top4': pair_contrast(defreeze_losses, rag_top4, Tlen, label='defreeze - rag_top4'),
                'rag_top1_vs_base': pair_contrast(base_losses, rag_top1, Tlen, label='base - rag_top1'),
            },
            'per_slice': [],
        }
        for s in range(args.n_slices):
            m = slice_of_ex == s
            d = windows_ci(base_losses[m], rag_top1[m], Tlen)
            rag_out['per_slice'].append({'slice': s, 'rag_top1_nll': d['nll'], 'gain': d['gain_vs_base'], 'ci95': d['gain_ci95']})
        print('[s11] RAG:', flush=True)
        for k, v in rag_out['quality'].items():
            print(f"  {k:12s} nll={v['nll']:.5f} gain={v['gain_vs_base']:+.5f} ci={v['gain_ci95']}", flush=True)
        for k, v in rag_out['contrasts'].items():
            print(f"  contrast {k}: {v['gain_a_over_b']:+.5f} ci={v['ci95']}", flush=True)

    # ---- same-GPU speed benchmark (single query, randomized order, CUDA sync) ----
    def sync():
        torch.cuda.synchronize()

    A_half = [a.half().to(device).contiguous() for a, _ in adapters]
    B_half = [b.half().to(device).contiguous() for _, b in adapters]

    def run_base_single(i):
        inp = np.concatenate([C[i], T[i, :-1]])[None, :]
        x = torch.as_tensor(inp, dtype=torch.long, device=device)
        y = torch.as_tensor(T[i][None, :], dtype=torch.long, device=device)
        h = base(x, use_cache=False).last_hidden_state[:, 63:127, :].reshape(-1, D).half()
        logits = h @ W_half.T
        return float(F.cross_entropy(logits.float(), y.reshape(-1), reduction='none').sum().item())

    def run_defreeze_single(i, k=None):
        if k is None:
            k = int(slice_of_ex[i])
        inp = np.concatenate([C[i], T[i, :-1]])[None, :]
        x = torch.as_tensor(inp, dtype=torch.long, device=device)
        y = torch.as_tensor(T[i][None, :], dtype=torch.long, device=device)
        h = base(x, use_cache=False).last_hidden_state[:, 63:127, :].half()
        h_ad = h + F.linear(F.linear(h, A_half[k]), B_half[k])
        logits = h_ad.reshape(-1, D) @ W_half.T
        return float(F.cross_entropy(logits.float(), y.reshape(-1), reduction='none').sum().item())

    def rag_prompt_one(idx_list, i):
        parts = []
        for j in idx_list:
            parts.append(chunks_tok[j]); parts.append(sep_ids)
        pref = np.concatenate(parts)
        pl = len(pref)
        inp = np.concatenate([pref, C[i], T[i, :-1]])
        return inp, pl + 63

    def run_rag_single(i, k):
        qe = st.encode([qtexts[i]], convert_to_numpy=True, normalize_embeddings=True,
                       show_progress_bar=False).astype(np.float32)[0]
        qt = torch.from_numpy(qe).to(device)
        vals, idx = torch.topk(E_t @ qt, k)
        idxs_ = idx.cpu().numpy()
        inp, ps = rag_prompt_one(idxs_, i)
        x = torch.as_tensor(inp[None, :], dtype=torch.long, device=device)
        y = torch.as_tensor(T[i][None, :], dtype=torch.long, device=device)
        h = base(x, use_cache=False).last_hidden_state[:, ps:ps + 64, :].reshape(-1, D).half()
        logits = h @ W_half.T
        return float(F.cross_entropy(logits.float(), y.reshape(-1), reduction='none').sum().item())

    methods = ['base', 'defreeze'] + ([] if args.skip_rag else ['rag_top1'])
    nq = min(args.speed_queries, N_ex)
    # warmup
    for i in range(min(4, nq)):
        run_base_single(i); run_defreeze_single(i)
        if st is not None:
            run_rag_single(i, 1)
    sync()
    res_ms = {m: [] for m in methods}
    speed_loss = {m: 0.0 for m in methods}
    rng3 = np.random.default_rng(args.seed + 5)
    t_speed = time.time()
    for rep in range(args.speed_repeats):
        for i in range(nq):
            for m in rng3.permutation(methods):
                sync(); t = time.perf_counter()
                if m == 'base':
                    loss = run_base_single(i)
                elif m == 'defreeze':
                    loss = run_defreeze_single(i)
                else:
                    loss = run_rag_single(i, 1)
                sync(); dt = (time.perf_counter() - t) * 1000.0
                res_ms[m].append(dt); speed_loss[m] += loss
    speed_out = {m: stats(res_ms[m]) for m in methods}
    speed_out['speed_check_nll'] = {m: round(speed_loss[m] / (nq * args.speed_repeats * Tlen), 6) for m in methods}
    speed_out['n_queries'] = nq; speed_out['repeats'] = args.speed_repeats
    speed_out['elapsed_s'] = round(time.time() - t_speed, 1)
    print('[s11] SPEED single-query (ms, batch=1):', flush=True)
    for m in methods:
        v = speed_out[m]
        print(f"  {m:10s} mean={v['mean']:.3f} median={v['median']:.3f} p95={v['p95']:.3f}", flush=True)
    print('  speed check NLL:', speed_out['speed_check_nll'], flush=True)

    # ---- storage ----
    slice_params = 2 * args.rank * D
    frozen_raw_tokens = sum(len(x) for x in train_list)
    storage = {
        'base_params': base_params,
        'slice_adapter_params': int(slice_params),
        'total_defrosted_adapter_params': int(args.n_slices * slice_params),
        'total_defrosted_active_params': int(base_params + args.n_slices * slice_params),
        'active_params_growth_pct_after_all': round(100.0 * args.n_slices * slice_params / base_params, 4),
        'frozen_raw_train_tokens': int(frozen_raw_tokens),
        'frozen_raw_tokens_mb_uint16': round(frozen_raw_tokens * 2 / 1e6, 3),
        'centroids_mb_fp32': round(cents.numel() * 4 / 1e6, 3),
        'all_adapters_mb_fp32': round(args.n_slices * slice_params * 4 / 1e6, 3),
        'all_adapters_mb_fp16': round(args.n_slices * slice_params * 2 / 1e6, 3),
    }

    # ---- cost model ----
    freeze_build_s = centroid_s + defrost_train_total_s
    cost = {
        'freeze_build_s': round(freeze_build_s, 2),
        'freeze_centroid_build_s': round(centroid_s, 2),
        'freeze_defrost_train_total_s': round(defrost_train_total_s, 2),
        'freeze_defrost_train_per_slice_s': {str(k): train_cache[k]['total_s'] for k in sorted(train_cache)},
    }
    if rag_out:
        rag_build_s = rag_out['build']['build_total_s']
        per_q_f_ms = speed_out['defreeze']['mean']; per_q_r_ms = speed_out['rag_top1']['mean']
        per_q_b_ms = speed_out['base']['mean']
        diff_s_per_q = (per_q_r_ms - per_q_f_ms) / 1000.0
        cost.update({
            'rag_build_s': round(rag_build_s, 2),
            'base_single_ms': per_q_b_ms,
            'defreeze_single_ms': per_q_f_ms,
            'rag_top1_single_ms': per_q_r_ms,
            'defreeze_overhead_vs_base_ms': round(per_q_f_ms - per_q_b_ms, 3),
            'rag_overhead_vs_base_ms': round(per_q_r_ms - per_q_b_ms, 3),
            'per_query_saving_ms': round(per_q_r_ms - per_q_f_ms, 3),
            'build_diff_freeze_minus_rag_s': round(freeze_build_s - rag_build_s, 2),
        })
        if diff_s_per_q > 0:
            be = max(0.0, freeze_build_s - rag_build_s) / diff_s_per_q
            cost['break_even_queries'] = int(math.ceil(be))
            for Q in (100_000, 1_000_000, 10_000_000):
                f_h = (freeze_build_s + Q * per_q_f_ms / 1000.0) / 3600.0
                r_h = (rag_build_s + Q * per_q_r_ms / 1000.0) / 3600.0
                cost[f'total_gpu_hours_{Q}'] = {'defreeze': round(f_h, 2), 'rag': round(r_h, 2),
                                                 'saving_h': round(r_h - f_h, 2)}
        else:
            cost['break_even_queries'] = None
            cost['note'] = 'defreeze not faster per query in this run; no positive break-even'

    out = {
        'args': vars(args), 'mode': args.mode, 'gpu': torch.cuda.get_device_name(0),
        'torch': torch.__version__, 'model': args.model, 'd_model': D, 'vocab': V,
        'base_params': base_params, 'n_slices': args.n_slices, 'rank': args.rank,
        'n_examples': N_ex, 'targets': N_ex * Tlen,
        'data_info': data_info,
        'defrost_events': events,
        'stream': {
            'oracle_defrost_train_total_s': round(defrost_train_total_s, 2),
            'oracle_stream_elapsed_s': round(stream_elapsed_s, 2),
            'router_defrost_events': router_stream_defrosts,
        },
        'centroid_build_s': round(centroid_s, 2),
        'accuracy': acc,
        'rag': rag_out,
        'speed': speed_out,
        'storage': storage,
        'cost': cost,
        'total_elapsed_s': round(time.time() - t_all, 1),
    }
    out_path = os.path.join(args.out_dir, f's11_defreeze_{args.tag}.json')
    json.dump(out, open(out_path, 'w'), indent=1)
    # save adapters / centroids / eval records for local analysis
    save = {'centroids': cents.half(), 'slice_of_ex': slice_of_ex,
            'base_losses': base_losses, 'defreeze_losses': defreeze_losses,
            'wrong_losses': wrong_losses, 'rand_losses': rand_losses,
            'router_losses': router_losses, 'router_routes': routes_router,
            'stream_losses_defreeze': stream_losses_defreeze, 'stream_losses_router': stream_losses_router,
            'C': C, 'T': T}
    for k, (a, b) in enumerate(adapters):
        if a is None:
            continue
        save[f'A_{k}'] = a.half(); save[f'B_{k}'] = b.half()
    if rag_out:
        save['rag_top1'] = rag_top1; save['rag_top4'] = rag_top4
    np.savez_compressed(os.path.join(args.out_dir, f's11_defreeze_{args.tag}_records.npz'), **save)
    print(f'[s11] SAVED {out_path} total_elapsed={time.time()-t_all:.1f}s', flush=True)


if __name__ == '__main__':
    main()
