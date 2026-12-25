"""Exp26: Topic-slot Freeze on real FineWeb-Edu text WITHOUT QA pairs.

Core changes vs Exp24/25
  * "slot" replaces "slice": each topic slot = one residual slot adapter (post-norm hidden state
    inside base model, rank r) + that topic's sentence-level index with provenance.
  * Training data are raw web documents (FineWeb-Edu), NOT question-answer pairs: next-token CE
    on cached base hidden states across all text tokens.
  * Slot index adds RAG-like capabilities inside Freeze: sentence retrieval using the base model's
    own embedding layer (in_mean) + TF-IDF hybrid (no external embedder at inference),
    provenance (url/date/score) per sentence, registry with checksums and adapter reload/removal.
  * Live verification: per-token numeric evidence gate + claim-span check + correction turn where
    the model is told its draft conflicts with slot evidence and must correct or hedge.
  * Real-scale data: thousands of FineWeb-Edu docs -> N topic slots, each with tens of thousands
    of real tokens, tens of thousands of indexed sentences, factual cloze probes auto-built from
    train docs (eval only -- never trained on).

Stages (each saves checkpoints/partial JSON; --resume-friendly via data/train caches):
  1 data+topic slots+sentence index
  2 raw-text slot adapter training (cached-hidden fast path)
  3 held-out NLL: base / slot adapter / routed / MiniLM RAG / self-retrieval RAG / slot full
  4 factual cloze probe accuracy (MC) for all methods
  5 open-ended draft + live token gate + evidence-checked repair
  6 latency benchmark vs RAG (paired, randomized)
  7 removal/reload check + registry save
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from s15_slot_lib import (SlotFreeze, save_adapter, load_adapter, adapter_sha256, base_checksum,
                          to_py, sync, lat_summary, paired_diff_ci, acc_ci, embed_in_mean_batch,
                          SlotRetriever, slot_max_scores, make_msgs, render_msgs, generate_row_list,
                          generate_with_token_gate, extract_last_hidden, build_windows,
                          train_cached_adapter, nll_from_cached_hidden, nll_with_context,
                          split_sentences, build_probes, parse_mc, is_hedge, span_in_answer,
                          unsupported_claims, norm_text, normalize_num, NUM_TOKEN_RE)
from if_lib import get_model_and_tok, embed_texts


def collect_pool(tok, skip_tokens, pool_docs, max_doc_tokens):
    from datasets import load_dataset
    ds = load_dataset('HuggingFaceFW/fineweb-edu', 'sample-10BT', split='train', streaming=True)
    docs = []
    skipped = 0
    t0 = time.time()
    for doc in ds:
        text = doc.get('text', '')
        if not text.strip():
            continue
        ids = tok.encode(text, add_special_tokens=False)
        if skipped < skip_tokens:
            skipped += len(ids)
            continue
        ids = ids[:max_doc_tokens]
        if len(ids) < 100:
            continue
        docs.append({
            'id': str(doc.get('id', '')),
            'url': str(doc.get('url', '')),
            'date': str(doc.get('date', '')),
            'int_score': doc.get('int_score'),
            'text': tok.decode(ids, skip_special_tokens=True),
            'n_tok': int(len(ids)),
        })
        if len(docs) % 500 == 0:
            print(f"[data] pool={len(docs)}/{pool_docs} elapsed={time.time() - t0:.1f}s", flush=True)
        if len(docs) >= pool_docs:
            break
    print(f"[data] pool done docs={len(docs)} skipped_tokens={skipped:,} elapsed={time.time() - t0:.1f}s",
          flush=True)
    return docs


def make_topic_slots(docs, n_slots, train_tokens_per_slot, eval_tokens_per_slot, seed=0, n_keywords=5):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import normalize as l2norm
    texts = [d['text'][:2400] for d in docs]
    vec = TfidfVectorizer(stop_words='english', max_features=30000, sublinear_tf=True,
                          min_df=2, max_df=0.6)
    X = vec.fit_transform(texts)
    n_comp = min(64, max(2, X.shape[1] - 1), X.shape[0] - 1)
    Z = l2norm(TruncatedSVD(n_components=n_comp, random_state=seed).fit_transform(X))
    km = KMeans(n_clusters=n_slots, n_init=10, random_state=seed).fit(Z)
    labels = km.labels_
    terms = np.array(vec.get_feature_names_out())
    slots = []
    for k in range(n_slots):
        idxs = np.where(labels == k)[0].tolist()
        idxs.sort(key=lambda i: (float(docs[i].get('int_score') or 0), docs[i]['n_tok']), reverse=True)
        Xk = X[idxs]
        mean_vec = np.asarray(Xk.mean(0)).ravel()
        top_terms = [str(terms[j]) for j in np.argsort(-mean_vec)[:n_keywords]]
        topic = ', '.join(top_terms[:4])
        train_docs, eval_docs = [], []
        tok_acc = 0
        for i in idxs:
            if tok_acc < train_tokens_per_slot:
                train_docs.append(docs[i]); tok_acc += docs[i]['n_tok']
            else:
                break
        used = {d['id'] for d in train_docs}
        eval_acc = 0
        for i in idxs:
            if docs[i]['id'] in used:
                continue
            if eval_acc < eval_tokens_per_slot:
                eval_docs.append(docs[i]); eval_acc += docs[i]['n_tok']
            else:
                break
        used_eval = {d['id'] for d in eval_docs}
        slots.append({
            'slot': k, 'topic': topic, 'keywords': top_terms,
            'train_docs': train_docs, 'eval_docs': eval_docs,
            'train_tokens': int(tok_acc), 'eval_tokens': int(eval_acc),
            'n_pool_docs': len(idxs),
        })
    return slots


def build_slot_sentences(slots, seed=0):
    sent_texts, sent_slot, sent_url, sent_date, sent_score = [], [], [], [], []
    slot_sent_indices = []
    for sl in slots:
        k = sl['slot']
        seen = set(); idxs = []
        for d in sl['train_docs']:
            seen_doc = set()
            for s in split_sentences(d['text']):
                ns = ' '.join(s.lower().split())
                if ns in seen or ns in seen_doc:
                    continue
                if ns.count('____') or len(ns) < 30:
                    continue
                seen.add(ns); seen_doc.add(ns)
                gi = len(sent_texts)
                sent_texts.append(s)
                sent_slot.append(k)
                sent_url.append(d['url']); sent_date.append(d['date']); sent_score.append(d['int_score'])
                idxs.append(gi)
        slot_sent_indices.append(idxs)
        sl['n_sentences'] = len(idxs)
    return (sent_texts, np.asarray(sent_slot, dtype=np.int16), sent_url, sent_date, sent_score,
            slot_sent_indices)


def doc_token_stream(tok, docs, max_tokens):
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    out = []
    for d in docs:
        ids = tok.encode(d['text'], add_special_tokens=False)
        out.extend(ids)
        out.append(eos)
        if len(out) > max_tokens + 256:
            break
    return np.asarray(out[:max_tokens + 129], dtype=np.int64)


def nll_window_hidden_single(model, H_row, Y_row, adapter, start=64):
    W = model.lm_head.weight
    h = H_row.unsqueeze(0).to('cuda').float()
    if adapter is not None:
        A, B = adapter
        h = h + F.linear(F.linear(h, A), B)
    logits = F.linear(h[:, start:, :].to(W.dtype), W).float()
    y = Y_row[start:].to('cuda').long()
    return float(F.cross_entropy(logits[0], y, reduction='mean').item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    ap.add_argument('--cache-dir', default='/content/freeze_v10/cache')
    ap.add_argument('--out-dir', default='/content/freeze_v10/results')
    ap.add_argument('--work-dir', default='/content/freeze_v10/cache')
    ap.add_argument('--tag', default='slot_seed0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--skip-tokens', type=int, default=10_000_000)
    ap.add_argument('--pool-docs', type=int, default=4000)
    ap.add_argument('--n-slots', type=int, default=16)
    ap.add_argument('--train-tokens-per-slot', type=int, default=65536)
    ap.add_argument('--eval-tokens-per-slot', type=int, default=4096)
    ap.add_argument('--max-doc-tokens', type=int, default=2200)
    ap.add_argument('--rank', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--batch-windows', type=int, default=8)
    ap.add_argument('--loss-start', type=int, default=32)
    ap.add_argument('--probes-per-slot', type=int, default=10)
    ap.add_argument('--open-probes-per-slot', type=int, default=4)
    ap.add_argument('--nll-windows-per-slot', type=int, default=32)
    ap.add_argument('--nll-rag-windows-per-slot', type=int, default=4)
    ap.add_argument('--dense-w', type=float, default=0.5)
    ap.add_argument('--speed-queries', type=int, default=16)
    ap.add_argument('--speed-repeats', type=int, default=2)
    ap.add_argument('--speed-max-new-tokens', type=int, default=8)
    ap.add_argument('--skip-rag', action='store_true')
    ap.add_argument('--retrain', action='store_true')
    ap.add_argument('--skip-data-cache', action='store_true')
    ap.add_argument('--skip-train', action='store_true', help='reuse cached adapters only')
    ap.add_argument('--skip-latency', action='store_true')
    ap.add_argument('--bench-in-mean', type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.work_dir, exist_ok=True)
    adapter_dir = os.path.join(args.out_dir, 'adapters')
    os.makedirs(adapter_dir, exist_ok=True)
    assert torch.cuda.is_available(), 'CUDA required'
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    t_all = time.time()
    print('[s15] args', json.dumps(vars(args)), flush=True)

    results = {'args': vars(args), 'env': {
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0)}}

    def save_partial(tag='partial'):
        try:
            path = os.path.join(args.out_dir, f's15_{args.tag}_{tag}.json')
            tmp = path + '.tmp'
            json.dump(to_py(results), open(tmp, 'w'), indent=1)
            os.replace(tmp, path)
        except Exception as e:
            print('[s15] partial save failed:', repr(e), flush=True)

    # ==================================================================================
    # 1. SETUP + DATA + TOPIC SLOTS + SENTENCE INDEX
    # ==================================================================================
    t0 = time.time()
    model, tok = get_model_and_tok(args.model, args.cache_dir)
    base_params = int(sum(p.numel() for p in model.parameters()))
    D = model.config.hidden_size
    freeze = SlotFreeze(model, rank=args.rank, seed=args.seed)
    model._slot_freeze = freeze
    base_hash_start = base_checksum(model)
    results.update({'model': args.model, 'd_model': D, 'base_params': base_params,
                    'slot_params_per_slot': freeze.params_per_slot(), 'rank': args.rank,
                    'base_sha256_start': base_hash_start, 'trainable_base_params': int(
                        sum(p.numel() for p in model.parameters() if p.requires_grad)),
                    'adapter_tap': 'post-norm hidden state (output of model.model.norm) before lm_head'})
    print(f"[s15] model={args.model} params={base_params:,} D={D} rank={args.rank} "
          f"slot_params={freeze.params_per_slot():,} sha={base_hash_start[:16]}…", flush=True)

    data_path = os.path.join(args.work_dir, f'{args.tag}_data.pt')
    data = None
    if os.path.exists(data_path) and not args.skip_data_cache:
        try:
            data = torch.load(data_path, map_location='cpu', weights_only=False)
            print(f"[s15] loaded cached data {data_path} ({os.path.getsize(data_path)/1e6:.1f} MB)", flush=True)
        except Exception as e:
            print('[s15] data cache load failed:', repr(e), flush=True); data = None
    if data is None:
        t0 = time.time()
        docs = collect_pool(tok, args.skip_tokens, args.pool_docs, args.max_doc_tokens)
        slots = make_topic_slots(docs, args.n_slots, args.train_tokens_per_slot,
                                 args.eval_tokens_per_slot, seed=args.seed)
        for sl in slots:
            print(f"[slot {sl['slot']:2d}] topic={sl['topic'][:60]!r} train_docs={len(sl['train_docs'])} "
                  f"train_tok={sl['train_tokens']:,} eval_docs={len(sl['eval_docs'])} eval_tok={sl['eval_tokens']:,}",
                  flush=True)
        K = len(slots)
        min_train = min(s['train_tokens'] for s in slots)
        if min_train < args.train_tokens_per_slot * 0.25:
            raise RuntimeError(f'not enough train tokens in some topic slot: min={min_train}; '
                               f'increase --pool-docs')
        (sent_texts, sent_slot, sent_url, sent_date, sent_score,
         slot_sent_indices) = build_slot_sentences(slots, seed=args.seed)
        print(f"[s15] sentences indexed={len(sent_texts):,} per_slot="
              f"{[len(x) for x in slot_sent_indices]}", flush=True)
        probes = build_probes(sent_texts, sent_slot, sent_url, sent_date, slot_sent_indices,
                              n_per_slot=args.probes_per_slot, seed=args.seed)
        print(f"[s15] probes built={len(probes)} span_types="
              f"{ {t: sum(1 for p in probes if p['span_type'] == t) for t in ['year','num','entity']} }",
              flush=True)
        t_emb = time.time()
        sent_in_mean = embed_in_mean_batch(model, tok, sent_texts, batch_size=256, max_len=96, fp16=True)
        # sanity equivalence check vs if_lib.embed_texts on a sample
        chk_idx = list(range(0, len(sent_texts), max(1, len(sent_texts) // 12)))[:12]
        ref = embed_texts(model, tok, [sent_texts[i] for i in chk_idx], batch_size=8,
                          kinds=('in_mean',))['in_mean']
        emb_diff = float(np.abs(ref.astype(np.float32) - sent_in_mean[chk_idx].astype(np.float32)).max())
        print(f"[s15] in_mean embeddings {sent_in_mean.shape} in {time.time() - t_emb:.1f}s "
              f"max_abs_diff_vs_if_lib={emb_diff:.3e}", flush=True)
        mini_emb = None
        if not args.skip_rag:
            from sentence_transformers import SentenceTransformer
            t_m = time.time()
            st_gpu = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cuda',
                                         cache_folder=args.cache_dir)
            st_gpu.max_seq_length = 128
            mini_emb = st_gpu.encode(sent_texts, batch_size=256, convert_to_numpy=True,
                                     normalize_embeddings=True, show_progress_bar=False).astype(np.float16)
            print(f"[s15] MiniLM sentence embeddings {mini_emb.shape} in {time.time() - t_m:.1f}s", flush=True)
        data = {
            'slots': slots, 'sent_texts': sent_texts, 'sent_slot': sent_slot,
            'sent_url': sent_url, 'sent_date': sent_date, 'sent_score': sent_score,
            'slot_sent_indices': slot_sent_indices, 'probes': probes,
            'sent_in_mean': sent_in_mean, 'mini_emb': mini_emb,
            'emb_diff_vs_if_lib': emb_diff,
            'data_meta': {'pool_docs': len(docs), 'skip_tokens': args.skip_tokens,
                          'n_pool_tokens': int(sum(d['n_tok'] for d in docs)),
                          'elapsed_s': round(time.time() - t0, 1)},
        }
        tmp = data_path + '.tmp'
        torch.save(data, tmp); os.replace(tmp, data_path)
        print(f"[s15] data cached -> {data_path} ({os.path.getsize(data_path)/1e6:.1f} MB)", flush=True)

    slots = data['slots']; K = len(slots)
    sent_texts = data['sent_texts']; sent_slot = data['sent_slot'].astype(np.int64)
    sent_url = data['sent_url']; sent_date = data['sent_date']
    slot_sent_indices = data['slot_sent_indices']; probes = data['probes']
    sent_in_mean = data['sent_in_mean']; mini_emb = data.get('mini_emb')
    emb_diff = data.get('emb_diff_vs_if_lib')

    from sklearn.feature_extraction.text import TfidfVectorizer
    t_tf = time.time()
    tfidf_vec = TfidfVectorizer(stop_words='english', sublinear_tf=True, max_features=150000,
                                ngram_range=(1, 1), min_df=1)
    tfidf_mat = tfidf_vec.fit_transform(sent_texts)
    retriever = SlotRetriever(sent_in_mean, tfidf_vec, tfidf_mat, sent_slot, K,
                              mini_emb=mini_emb, device='cuda')
    print(f"[s15] sentence index: {len(sent_texts):,} sentences, tfidf vocab={len(tfidf_vec.vocabulary_):,} "
          f"({time.time() - t_tf:.1f}s)", flush=True)
    results['data'] = {
        'source': 'HuggingFaceFW/fineweb-edu sample-10BT', 'meta': data.get('data_meta', {}),
        'n_slots': K, 'total_train_tokens': int(sum(s['train_tokens'] for s in slots)),
        'total_eval_tokens': int(sum(s['eval_tokens'] for s in slots)),
        'total_sentences': len(sent_texts), 'n_probes': len(probes),
        'emb_in_mean_max_abs_diff_vs_if_lib': emb_diff,
        'slots': [{'slot': s['slot'], 'topic': s['topic'], 'keywords': s['keywords'],
                   'n_train_docs': len(s['train_docs']), 'n_eval_docs': len(s['eval_docs']),
                   'train_tokens': s['train_tokens'], 'eval_tokens': s['eval_tokens'],
                   'n_sentences': len(slot_sent_indices[s['slot']])} for s in slots],
    }
    results['index'] = {'kind': 'sentence-level slot index with provenance', 'n_sentences': len(sent_texts),
                        'dense_dim': int(sent_in_mean.shape[1]),
                        'minilm_dim': int(mini_emb.shape[1]) if mini_emb is not None else None,
                        'dense_model': 'base model embed_tokens mean-pool (in_mean), no transformer forward',
                        'lexical': 'sklearn TF-IDF cosine', 'hybrid_dense_w': args.dense_w}
    save_partial()

    # ==================================================================================
    # 2. RAW-TEXT SLOT ADAPTER TRAINING (cached hidden states, NO QA pairs)
    # ==================================================================================
    train_out = []
    base_win_nll, ad_win_nll = [], []            # full held-out eval windows
    base_win_slot, ad_win_slot = [], []
    rag_eval_items = []
    eval_store = {}                              # slot -> (H_ev, Y_ev, base_win, ad_win, win_in list, win_tgt list)
    total_train_s = 0.0; total_extract_s = 0.0
    for sl in slots:
        k = int(sl['slot'])
        apath = os.path.join(adapter_dir, f'{args.tag}_slot{k}.pt')
        tstats_path = os.path.join(args.work_dir, f'{args.tag}_train_slot{k}.json')
        t_slot0 = time.time()
        tstats = None
        if os.path.exists(apath) and os.path.exists(tstats_path) and not args.retrain:
            try:
                tstats = json.load(open(tstats_path))
                load_adapter(apath, freeze, k)
                print(f"[s15] slot {k}: reused cached adapter {apath}", flush=True)
            except Exception as e:
                print('[s15] adapter cache load failed:', repr(e), flush=True); tstats = None
        if tstats is None:
            train_toks = doc_token_stream(tok, sl['train_docs'], args.train_tokens_per_slot)
            n_win = min(args.train_tokens_per_slot // 128, (len(train_toks) - 1) // 128)
            X, Y = build_windows(train_toks, win=128, stride=128, max_windows=n_win)
            print(f"[s15] slot {k}: raw train windows={len(X)} tokens={len(X) * 128:,}", flush=True)
            t_ex = time.perf_counter()
            H = extract_last_hidden(model, X.tolist(), batch_size=16, freeze=freeze, adapter_k=-1)
            Y_t = torch.from_numpy(Y.astype(np.int32))
            ex_s = time.perf_counter() - t_ex
            total_extract_s += ex_s
            tstats = train_cached_adapter(model, freeze, k, H, Y_t, epochs=args.epochs, lr=args.lr,
                                          weight_decay=args.weight_decay,
                                          batch_windows=args.batch_windows,
                                          loss_start=args.loss_start, seed=args.seed)
            tstats['extract_s'] = round(ex_s, 2)
            tstats['n_train_tokens'] = int(len(X) * 128)
            tstats['n_train_docs'] = len(sl['train_docs'])
            save_adapter(apath, freeze, k)
            tstats['adapter_path'] = apath
            tstats['adapter_sha256'] = adapter_sha256(apath)
            json.dump(tstats, open(tstats_path, 'w'), indent=1)
            total_train_s += float(tstats.get('train_s', 0.0))
            print(f"[s15] slot {k}: trained {tstats['n_params']:,} params in {tstats['train_s']}s "
                  f"(extract {tstats['extract_s']}s) loss {tstats['first_loss']} -> {tstats['last_loss']} "
                  f"sha={tstats['adapter_sha256'][:12]}…", flush=True)
            del H, Y_t, X, Y
            torch.cuda.empty_cache()
        else:
            total_train_s += float(tstats.get('train_s', 0.0))
            total_extract_s += float(tstats.get('extract_s', 0.0))
        train_out.append(tstats)

        # held-out eval hidden (unseen eval docs of the same slot)
        ev_toks = doc_token_stream(tok, sl['eval_docs'], args.eval_tokens_per_slot)
        n_ev_win = min(args.nll_windows_per_slot, (len(ev_toks) - 1) // 128)
        X_ev, Y_ev = build_windows(ev_toks, win=128, stride=128, max_windows=n_ev_win)
        H_ev = extract_last_hidden(model, X_ev.tolist(), batch_size=16, freeze=freeze, adapter_k=-1)
        Y_ev_t = torch.from_numpy(Y_ev.astype(np.int32))
        bwin, bmean, bntok = nll_from_cached_hidden(model, H_ev, Y_ev_t, adapter=None, start=64)
        A, B = freeze.adapters[k]
        awin, amean, antok = nll_from_cached_hidden(model, H_ev, Y_ev_t, adapter=(A, B), start=64)
        base_win_slot.extend([k] * len(bwin)); ad_win_slot.extend([k] * len(awin))
        base_win_nll.extend(bwin); ad_win_nll.extend(awin)
        eval_store[k] = {'H_ev': H_ev, 'Y_ev': Y_ev_t, 'base_win': bwin, 'ad_win': awin,
                         'win_in': X_ev, 'win_tgt': Y_ev}
        # choose a subset of eval windows for (expensive) RAG-context NLL scoring
        rag_sel = list(range(0, n_ev_win, max(1, n_ev_win // max(1, args.nll_rag_windows_per_slot))))
        rag_sel = rag_sel[:args.nll_rag_windows_per_slot]
        for wi in rag_sel:
            rag_eval_items.append({'slot': k, 'win_idx': int(wi), 'win_in': X_ev[wi].tolist(),
                                   'win_tgt': Y_ev[wi].tolist(),
                                   'query': tok.decode(X_ev[wi][:64].tolist(), skip_special_tokens=True)})
        print(f"[s15] slot {k}: held-out NLL base={bmean:.5f} adapter={amean:.5f} "
              f"gain={bmean - amean:+.5f} (windows={len(bwin)} tokens={bntok})", flush=True)
        del H_ev
        torch.cuda.empty_cache()

    adapter_params_total = K * freeze.params_per_slot()
    train_summary = {
        'per_slot': train_out, 'total_train_s': round(total_train_s, 2),
        'total_extract_s': round(total_extract_s, 2),
        'total_adapter_params': int(adapter_params_total),
        'adapter_params_pct_of_base': round(100.0 * adapter_params_total / base_params, 5),
        'active_params_all_slots': int(base_params + adapter_params_total),
        'base_weights_unchanged_after_train': bool(base_checksum(model) == base_hash_start),
        'note': 'raw-text next-token CE on all text tokens (positions 32..127 of 128-token windows), no QA pairs',
    }
    results['training'] = train_summary
    print(f"[s15] TRAINING done slots={K} total_train_s={total_train_s:.1f} extract_s={total_extract_s:.1f} "
          f"adapter_params={adapter_params_total:,} (+{train_summary['adapter_params_pct_of_base']}%) "
          f"base_unchanged={train_summary['base_weights_unchanged_after_train']}", flush=True)
    save_partial()

    # ==================================================================================
    # 3. HELD-OUT NLL + RAG CONTEXT NLL
    # ==================================================================================
    nll_out = {}
    if base_win_nll:
        b_full = np.asarray(base_win_nll); a_full = np.asarray(ad_win_nll)
        nll_out['full_eval_windows'] = {
            'n_windows': int(len(b_full)), 'n_tokens_each': 64,
            'base_nll': round(float(b_full.mean()), 5),
            'adapter_oracle_nll': round(float(a_full.mean()), 5),
            'gain_vs_base': round(float(b_full.mean() - a_full.mean()), 5),
            'base_vs_adapter_contrast': paired_diff_ci(a_full, b_full),  # negative => adapter lower NLL
            'per_slot': [{'slot': int(k),
                          'base_nll': round(float(np.mean(eval_store[k]['base_win'])), 5),
                          'adapter_nll': round(float(np.mean(eval_store[k]['ad_win'])), 5),
                          'gain': round(float(np.mean(eval_store[k]['base_win']) -
                                              np.mean(eval_store[k]['ad_win'])), 5)}
                         for k in range(K)],
        }
        print(f"[s15] NLL(full {len(b_full)} windows): base={nll_out['full_eval_windows']['base_nll']:.5f} "
              f"adapter={nll_out['full_eval_windows']['adapter_oracle_nll']:.5f} "
              f"gain={nll_out['full_eval_windows']['gain_vs_base']:+.5f}", flush=True)

    # Prepare query embeddings for RAG eval items
    if rag_eval_items:
        q_in_eval = embed_in_mean_batch(model, tok, [it['query'] for it in rag_eval_items],
                                        batch_size=128, max_len=128, fp16=False).astype(np.float32)
        qt_gpu = torch.from_numpy(q_in_eval).to('cuda')
        dense_eval = retriever.dense_scores_gpu(qt_gpu).cpu().numpy()       # (N,S)
        lex_eval = retriever.tfidf_scores([it['query'] for it in rag_eval_items]).T  # (N,S)
        mini_eval = None
        if retriever.M is not None:
            from sentence_transformers import SentenceTransformer
            st_gpu = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cuda',
                                         cache_folder=args.cache_dir)
            st_gpu.max_seq_length = 128
            qm = st_gpu.encode([it['query'] for it in rag_eval_items], batch_size=64,
                               convert_to_numpy=True, normalize_embeddings=True,
                               show_progress_bar=False).astype(np.float32)
            mini_eval = retriever.mini_scores_gpu(torch.from_numpy(qm).to('cuda')).cpu().numpy()

        per_item = {m: [] for m in ['base', 'adapter_oracle', 'adapter_routed', 'adapter_wrong',
                                    'rag_minilm_top4', 'slot_rag_top4', 'slot_full']}
        route_correct = 0
        for i, it in enumerate(rag_eval_items):
            k = it['slot']; wi = it['win_idx']
            ev = eval_store[k]
            bwin = ev['base_win'][wi]; awin = ev['ad_win'][wi]
            drow = dense_eval[i]
            slot_sc = slot_max_scores(drow, sent_slot, K)
            routed = int(np.argmax(slot_sc))
            route_correct += int(routed == k)
            hybrid = args.dense_w * drow + (1.0 - args.dense_w) * lex_eval[i]
            top_h, _ = retriever.retrieve_precomputed(hybrid, topk=4)
            ctx_h = '\n\n'.join(sent_texts[j] for j in top_h)
            if mini_eval is not None:
                top_m, _ = retriever.retrieve_precomputed(mini_eval[i], topk=4)
                ctx_m = '\n\n'.join(sent_texts[j] for j in top_m)
            else:
                ctx_m = ctx_h
            A, B = freeze.adapters[routed] if routed in freeze.adapters else (None, None)
            if routed == k:
                a_routed_nll = awin
            else:
                H_row = ev['H_ev'][wi]; Y_row = ev['Y_ev'][wi]
                ad_r = (freeze.adapters[routed] if routed in freeze.adapters else None)
                a_routed_nll = nll_window_hidden_single(model, H_row, Y_row, ad_r, start=64)
            nll_m, _, _ = nll_with_context(model, tok, freeze, ctx_m, it['win_in'], it['win_tgt'],
                                           adapter_k=-1, start=64)
            nll_sr, _, _ = nll_with_context(model, tok, freeze, ctx_h, it['win_in'], it['win_tgt'],
                                            adapter_k=-1, start=64)
            nll_sf, _, _ = nll_with_context(model, tok, freeze, ctx_h, it['win_in'], it['win_tgt'],
                                            adapter_k=routed, start=64)
            wrong_k = (k + 1) % K
            a_wrong_nll = nll_window_hidden_single(model, ev['H_ev'][wi], ev['Y_ev'][wi],
                                                   freeze.adapters[wrong_k], start=64)
            per_item['base'].append(bwin); per_item['adapter_oracle'].append(awin)
            per_item['adapter_routed'].append(a_routed_nll)
            per_item['adapter_wrong'].append(a_wrong_nll)
            per_item['rag_minilm_top4'].append(nll_m)
            per_item['slot_rag_top4'].append(nll_sr)
            per_item['slot_full'].append(nll_sf)
        sub = {'n_windows': len(rag_eval_items), 'route_acc': round(route_correct / max(1, len(rag_eval_items)), 4),
               'methods': {}, 'contrasts_vs_base': {}}
        for m, vals in per_item.items():
            v = np.asarray(vals)
            sub['methods'][m] = {'mean_nll': round(float(v.mean()), 5)}
            if m != 'base':
                c = paired_diff_ci(v, np.asarray(per_item['base']))
                sub['contrasts_vs_base'][m] = {'gain_vs_base': round(float(np.mean(per_item['base']) - v.mean()), 5),
                                                'nll_a_minus_b': c}
            print(f"[s15] NLL(subset {len(v)}): {m:20s} nll={v.mean():.5f}", flush=True)
        nll_out['rag_subset'] = sub
    results['nll'] = nll_out
    save_partial()

    # ==================================================================================
    # 4. FACTUAL CLOZE PROBE ACCURACY (multiple-choice, generation)
    # ==================================================================================
    probe_out = {}
    if probes:
        P = len(probes)
        masked_q = [p['masked'] for p in probes]
        Q_in = embed_in_mean_batch(model, tok, masked_q, batch_size=128, max_len=96, fp16=False).astype(np.float32)
        Qt = torch.from_numpy(Q_in).to('cuda')
        dense_p = retriever.dense_scores_gpu(Qt).cpu().numpy()                 # (P,S)
        lex_p = retriever.tfidf_scores(masked_q).T                            # (P,S)
        mini_p = None
        if retriever.M is not None and not args.skip_rag:
            from sentence_transformers import SentenceTransformer
            st_gpu = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cuda',
                                         cache_folder=args.cache_dir)
            st_gpu.max_seq_length = 128
            t0 = time.time()
            qm = st_gpu.encode(masked_q, batch_size=128, convert_to_numpy=True,
                               normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            mini_p = retriever.mini_scores_gpu(torch.from_numpy(qm).to('cuda')).cpu().numpy()
            print(f"[s15] MiniLM probe query encode {len(masked_q)} in {time.time() - t0:.1f}s", flush=True)

        # retrieval recall@4
        rec_methods = ['dense', 'tfidf', 'hybrid'] + (['minilm'] if mini_p is not None else [])
        rec = {m: [] for m in rec_methods}
        top4_by_probe = {m: [] for m in rec_methods}
        for i, p in enumerate(probes):
            scores_m = {
                'dense': dense_p[i],
                'tfidf': lex_p[i],
                'hybrid': args.dense_w * dense_p[i] + (1.0 - args.dense_w) * lex_p[i],
            }
            if mini_p is not None:
                scores_m['minilm'] = mini_p[i]
            for m in rec_methods:
                idxs, _ = retriever.retrieve_precomputed(scores_m[m], topk=4)
                top4_by_probe[m].append([int(x) for x in idxs])
                rec[m].append(int(p['sent_global']) in set(int(x) for x in idxs))
        results['retrieval'] = {'recall_at_4': {m: acc_ci(rec[m]) for m in rec_methods},
                                'top4_source_hit': {m: int(sum(rec[m])) for m in rec_methods},
                                'n_probes': P}
        print("[s15] RETRIEVAL recall@4:", {m: round(float(np.mean(rec[m])), 4) for m in rec_methods}, flush=True)

        # per-probe score tables for evidence context (hybrid) & minilm context
        hybrid_ctx = []; minilm_ctx = []
        node_slots = []
        for i, p in enumerate(probes):
            drow = dense_p[i]
            routed = int(np.argmax(slot_max_scores(drow, sent_slot, K)))
            node_slots.append(routed)
            ih = top4_by_probe['hybrid'][i]
            hybrid_ctx.append('\n\n'.join(sent_texts[j] for j in ih))
            if mini_p is not None:
                im = top4_by_probe['minilm'][i]
                minilm_ctx.append('\n\n'.join(sent_texts[j] for j in im))
            else:
                minilm_ctx.append(hybrid_ctx[-1])

        methods = ['base_plain', 'adapter_oracle', 'adapter_routed', 'adapter_wrong_slot',
                   'rag_minilm_top4', 'slot_rag_top4', 'slot_full']
        items_by_method = {m: [] for m in methods}
        for i, p in enumerate(probes):
            mc_q = p['mc_question']
            items_by_method['base_plain'].append({'msgs': make_msgs(mc_q, None), 'adapter_k': -1})
            items_by_method['adapter_oracle'].append({'msgs': make_msgs(mc_q, None), 'adapter_k': int(p['slot'])})
            items_by_method['adapter_routed'].append({'msgs': make_msgs(mc_q, None), 'adapter_k': int(node_slots[i])})
            items_by_method['adapter_wrong_slot'].append(
                {'msgs': make_msgs(mc_q, None), 'adapter_k': int((p['slot'] + 1) % K)})
            items_by_method['rag_minilm_top4'].append(
                {'msgs': make_msgs(mc_q, minilm_ctx[i]), 'adapter_k': -1})
            items_by_method['slot_rag_top4'].append(
                {'msgs': make_msgs(mc_q, hybrid_ctx[i]), 'adapter_k': -1})
            items_by_method['slot_full'].append(
                {'msgs': make_msgs(mc_q, hybrid_ctx[i]), 'adapter_k': int(node_slots[i])})
        probe_metrics = {}
        probe_records = []
        for i, p in enumerate(probes):
            probe_records.append({'probe_id': i, 'slot': int(p['slot']), 'span_type': p['span_type'],
                                  'gold': p['span'], 'gold_letter': p['gold_letter'],
                                  'routed_slot': int(node_slots[i]),
                                  'retrieved_minilm': top4_by_probe.get('minilm', top4_by_probe['hybrid'])[i],
                                  'retrieved_hybrid': top4_by_probe['hybrid'][i],
                                  'source_hit_minilm': bool(rec['minilm'][i]) if 'minilm' in rec else None,
                                  'source_hit_hybrid': bool(rec['hybrid'][i]),
                                  'answers': {}})
        for m in methods:
            t0 = time.time()
            texts, _ = generate_row_list(model, tok, freeze, items_by_method[m],
                                         max_new_tokens=3, batch_size=16)
            corr = []; invalid = 0
            for i, (p, tx) in enumerate(zip(probes, texts)):
                letter = parse_mc(tx)
                if letter is None:
                    invalid += 1
                    ok = False
                else:
                    ok = (letter == p['gold_letter'])
                corr.append(ok)
                probe_records[i]['answers'][m] = {'raw': tx, 'letter': letter, 'correct': bool(ok)}
            probe_metrics[m] = acc_ci(corr)
            probe_metrics[m]['invalid_outputs'] = int(invalid)
            probe_metrics[m]['gen_s'] = round(time.time() - t0, 1)
            print(f"[s15] PROBE {m:20s} acc={probe_metrics[m]['accuracy']:.4f} "
                  f"({probe_metrics[m]['correct']}/{probe_metrics[m]['n']}) ci={probe_metrics[m]['ci95']} "
                  f"invalid={invalid} gen_s={probe_metrics[m]['gen_s']}", flush=True)
        # per-slot accuracy for key methods
        for m in ['base_plain', 'adapter_oracle', 'adapter_routed', 'rag_minilm_top4', 'slot_rag_top4', 'slot_full']:
            probe_metrics[m]['per_slot_acc'] = [
                round(float(np.mean([probe_records[i]['answers'][m]['correct'] for i, p in enumerate(probes)
                                     if p['slot'] == k])), 3) if any(p['slot'] == k for p in probes) else None
                for k in range(K)]
        probe_out = {'metrics': probe_metrics, 'records': probe_records,
                     'n_probes': P, 'routing_acc': round(float(np.mean([int(p['slot']) == node_slots[i]
                                                                        for i, p in enumerate(probes)])), 4)}
        # store hybrid evidence context in probe records for verification stage (recompute there)
        results['probes'] = probe_out
        save_partial()

    # ==================================================================================
    # 5. OPEN-ENDED DRAFT + LIVE TOKEN GATE + CLAIM REPAIR
    # ==================================================================================
    ver_out = {}
    if probes:
        open_probes = []
        counts = {}
        for p in probes:
            k = int(p['slot'])
            if counts.get(k, 0) < args.open_probes_per_slot:
                open_probes.append(p); counts[k] = counts.get(k, 0) + 1
        O = len(open_probes)
        # evidence per open probe via hybrid retrieval
        open_ctx, open_routed, open_top4 = [], [], []
        for p in open_probes:
            i = int(p['probe_id'])
            drow = dense_p[i]
            routed = int(np.argmax(slot_max_scores(drow, sent_slot, K)))
            open_routed.append(routed)
            ih = top4_by_probe['hybrid'][i]
            open_top4.append([int(x) for x in ih])
            open_ctx.append('\n\n'.join(sent_texts[j] for j in ih))
        # 5a batched methods
        draft_items = []; ctx_base_items = []; ctx_full_items = []; minilm_ctx_open = []
        for i, p in enumerate(open_probes):
            oq = p['open_question']
            draft_items.append({'msgs': make_msgs(oq, None), 'adapter_k': int(open_routed[i])})
            ctx_base_items.append({'msgs': make_msgs(oq, open_ctx[i]), 'adapter_k': -1})
            ctx_full_items.append({'msgs': make_msgs(oq, open_ctx[i]), 'adapter_k': int(open_routed[i])})
        draft_txt, _ = generate_row_list(model, tok, freeze, draft_items, max_new_tokens=8, batch_size=16)
        ctx_base_txt, _ = generate_row_list(model, tok, freeze, ctx_base_items, max_new_tokens=8, batch_size=16)
        ctx_full_txt, _ = generate_row_list(model, tok, freeze, ctx_full_items, max_new_tokens=8, batch_size=16)
        # base draft
        base_draft_items = [{'msgs': make_msgs(p['open_question'], None), 'adapter_k': -1} for p in open_probes]
        base_draft_txt, _ = generate_row_list(model, tok, freeze, base_draft_items, max_new_tokens=8, batch_size=16)

        # 5b live token gate on each draft (no evidence in prompt; numeric tokens checked against slot evidence)
        gated_txt = []; gate_stats = []
        t_g = time.time()
        for i, p in enumerate(open_probes):
            tx, st = generate_with_token_gate(model, tok, freeze, p['open_question'],
                                              adapter_k=int(open_routed[i]),
                                              evidence_text=open_ctx[i], context=None,
                                              max_new_tokens=8)
            gated_txt.append(tx); gate_stats.append(st)
        gate_s = round(time.time() - t_g, 1)

        # 5c claim-level verification + correction turn
        repaired_txt = [None] * O; repair_flags = []; repair_bad_before = []
        rep_items = []; rep_map = []
        for i, p in enumerate(open_probes):
            draft = gated_txt[i]
            bad = [] if is_hedge(draft) else unsupported_claims(draft, open_ctx[i], ignore_terms=(p['mc_question'],))
            repair_bad_before.append(bad)
            if bad:
                msgs = [{'role': 'system', 'content': 'You are a precise factual assistant. Use only the slot evidence. '
                                                      'If the evidence does not support an answer, say you are not sure.'},
                        {'role': 'user', 'content': f"Slot evidence:\n{open_ctx[i]}\n\nQuestion: {p['open_question']}\n"
                                                    f"Your previous answer: {draft}\n"
                                                    f"It conflicts with the slot evidence. Give the corrected short answer "
                                                    f"using only the evidence, or say you are not sure."}]
                rep_items.append({'msgs': msgs, 'adapter_k': int(open_routed[i])})
                rep_map.append(i); repair_flags.append(True)
            else:
                repaired_txt[i] = draft; repair_flags.append(False)
        if rep_items:
            rep_out, _ = generate_row_list(model, tok, freeze, rep_items, max_new_tokens=12, batch_size=16)
            for j, i in enumerate(rep_map):
                repaired_txt[i] = rep_out[j]
        # ensure order / length and no missing entries
        assert len(repaired_txt) == O and all(t is not None for t in repaired_txt)

        def eval_open(texts, label):
            corr = [span_in_answer(t, p['span']) for t, p in zip(texts, open_probes)]
            hedge = [is_hedge(t) for t in texts]
            bad_unsup = 0; bad_cases = []
            for t, p, ctx in zip(texts, open_probes, open_ctx):
                bad = [] if is_hedge(t) else unsupported_claims(t, ctx, ignore_terms=(p['mc_question'],))
                if bad:
                    bad_unsup += 1; bad_cases.append({'probe_id': p['probe_id'], 'answer': t, 'claims': bad[:3]})
            return {'n': len(texts), 'acc': acc_ci(corr), 'hedge_rate': round(float(np.mean(hedge)), 4),
                    'hedge_n': int(sum(hedge)), 'unsupported_claim_rate': round(bad_unsup / max(1, len(texts)), 4),
                    'unsupported_cases': bad_cases[:6], 'mean_chars': round(float(np.mean([len(t) for t in texts])), 1)}

        def _by_type(texts):
            out = {}
            for st in ['year', 'num', 'entity']:
                rows = [(t, p) for t, p in zip(texts, open_probes) if p['span_type'] == st]
                if rows:
                    ok = [span_in_answer(t, p['span']) for t, p in rows]
                    out[st] = {'n': len(rows), 'correct': int(sum(ok)), 'acc': round(float(np.mean(ok)), 4)}
            return out

        by_type = {
            'base_draft': _by_type(base_draft_txt),
            'adapter_routed_draft': _by_type(draft_txt),
            'adapter_token_gated': _by_type(gated_txt),
            'slot_full_ctx_adapter': _by_type(ctx_full_txt),
            'verified_repair_from_gated': _by_type(repaired_txt),
        }
        ver_out = {
            'n_open_probes': O,
            'methods': {
                'base_draft': eval_open(base_draft_txt, 'base_draft'),
                'adapter_routed_draft': eval_open(draft_txt, 'adapter_routed_draft'),
                'adapter_token_gated': dict(eval_open(gated_txt, 'adapter_token_gated'),
                                            gate_active_n=int(sum(1 for s in gate_stats if s['gate_active'])),
                                            blocked_tokens_total=int(sum(s['blocked_tokens'] for s in gate_stats)),
                                            bypass_tokens_total=int(sum(s.get('bypass_tokens', 0) for s in gate_stats)),
                                            gate_s=gate_s),
                'slot_rag_top4_ctx': eval_open(ctx_base_txt, 'slot_rag_top4_ctx'),
                'slot_full_ctx_adapter': eval_open(ctx_full_txt, 'slot_full_ctx_adapter'),
                'verified_repair_from_gated': dict(eval_open(repaired_txt, 'verified_repair'),
                                                    repair_triggered_n=int(sum(repair_flags))),
            },
            'by_span_type': by_type,
            'examples': [],
        }
        for i in range(min(12, O)):
            ver_out['examples'].append({
                'probe_id': open_probes[i]['probe_id'], 'slot': int(open_probes[i]['slot']),
                'question': open_probes[i]['open_question'], 'gold': open_probes[i]['span'],
                'evidence_top4': open_ctx[i][:500],
                'draft': draft_txt[i], 'gated': gated_txt[i], 'gate_stats': gate_stats[i],
                'unsupported_before': repair_bad_before[i][:3], 'repair_triggered': bool(repair_flags[i]),
                'final': repaired_txt[i],
            })
        for m, v in ver_out['methods'].items():
            print(f"[s15] VERIFY {m:28s} acc={v['acc']['accuracy']:.4f} hedge={v['hedge_rate']:.3f} "
                  f"unsupported={v['unsupported_claim_rate']:.3f}", flush=True)
        results['verification'] = ver_out
        save_partial()

    # ==================================================================================
    # 6. LATENCY BENCHMARK VS RAG (paired, randomized)
    # ==================================================================================
    speed_out = {}
    if probes and not args.skip_latency:
        from sentence_transformers import SentenceTransformer
        st_gpu = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cuda',
                                     cache_folder=args.cache_dir) if not args.skip_rag else None
        if st_gpu is not None:
            st_gpu.max_seq_length = 128
        # stratified queries: first speed_queries open-style probes, across slots
        per_s = max(1, args.speed_queries // K)
        sidx = []
        for k in range(K):
            cnt = 0
            for i, p in enumerate(probes):
                if p['slot'] == k and cnt < per_s:
                    sidx.append(i); cnt += 1
        sidx = sidx[:args.speed_queries]
        methods = ['base_plain', 'slot_adapter_only', 'slot_full', 'slot_rag_top4']
        if st_gpu is not None:
            methods.append('rag_minilm_top4')

        def timed_gen(m, p, q):
            # returns (pre_ms, gen_ms, info)
            info = {}
            if m == 'base_plain':
                pre = 0.0
                sync(); t0 = time.perf_counter()
                out, _ = generate_row_list(model, tok, freeze,
                                           [{'msgs': make_msgs(q, None), 'adapter_k': -1}],
                                           max_new_tokens=args.speed_max_new_tokens, batch_size=1)
                sync(); gen = (time.perf_counter() - t0) * 1000.0
                info['adapter'] = -1
            elif m == 'slot_adapter_only':
                sync(); t0 = time.perf_counter()
                qe = embed_in_mean_batch(model, tok, [p['masked']], batch_size=1, max_len=96, fp16=False)[0]
                sc = (retriever.E @ torch.from_numpy(qe).to('cuda')).cpu().numpy()
                routed = int(np.argmax(slot_max_scores(sc, sent_slot, K)))
                sync(); pre = (time.perf_counter() - t0) * 1000.0
                sync(); t0 = time.perf_counter()
                out, _ = generate_row_list(model, tok, freeze,
                                           [{'msgs': make_msgs(q, None), 'adapter_k': routed}],
                                           max_new_tokens=args.speed_max_new_tokens, batch_size=1)
                sync(); gen = (time.perf_counter() - t0) * 1000.0
                info['adapter'] = routed
            elif m in ('slot_full', 'slot_rag_top4'):
                sync(); t0 = time.perf_counter()
                qe = embed_in_mean_batch(model, tok, [p['masked']], batch_size=1, max_len=96, fp16=False)[0]
                ds = (retriever.E @ torch.from_numpy(qe).to('cuda')).cpu().numpy()
                ls = retriever.tfidf_scores([p['masked']])[:, 0]
                hs = args.dense_w * ds + (1.0 - args.dense_w) * ls
                routed = int(np.argmax(slot_max_scores(ds, sent_slot, K)))
                top, _ = retriever.retrieve_precomputed(hs, topk=4)
                ctx = '\n\n'.join(sent_texts[j] for j in top)
                sync(); pre = (time.perf_counter() - t0) * 1000.0
                ak = routed if m == 'slot_full' else -1
                sync(); t0 = time.perf_counter()
                out, _ = generate_row_list(model, tok, freeze,
                                           [{'msgs': make_msgs(q, ctx), 'adapter_k': ak}],
                                           max_new_tokens=args.speed_max_new_tokens, batch_size=1)
                sync(); gen = (time.perf_counter() - t0) * 1000.0
                info['adapter'] = ak; info['ctx_tokens'] = len(tok.encode(ctx, add_special_tokens=False))
            elif m == 'rag_minilm_top4':
                sync(); t0 = time.perf_counter()
                qm = st_gpu.encode([p['masked']], convert_to_numpy=True, normalize_embeddings=True,
                                   show_progress_bar=False, batch_size=1).astype(np.float32)
                ms = (retriever.M @ torch.from_numpy(qm[0]).to('cuda')).cpu().numpy()
                top, _ = retriever.retrieve_precomputed(ms, topk=4)
                ctx = '\n\n'.join(sent_texts[j] for j in top)
                sync(); pre = (time.perf_counter() - t0) * 1000.0
                sync(); t0 = time.perf_counter()
                out, _ = generate_row_list(model, tok, freeze,
                                           [{'msgs': make_msgs(q, ctx), 'adapter_k': -1}],
                                           max_new_tokens=args.speed_max_new_tokens, batch_size=1)
                sync(); gen = (time.perf_counter() - t0) * 1000.0
                info['adapter'] = -1; info['ctx_tokens'] = len(tok.encode(ctx, add_special_tokens=False))
            return pre, gen, info, out[0]

        # warmup
        for m in methods:
            timed_gen(m, probes[sidx[0]], probes[sidx[0]]['open_question'])
        rng4 = np.random.default_rng(args.seed + 5)
        samples = {m: [] for m in methods}
        correct = {m: 0 for m in methods}
        t_sp = time.time()
        for rep in range(args.speed_repeats):
            for i in sidx:
                p = probes[i]; q = p['open_question']
                for m in rng4.permutation(methods):
                    m = str(m)
                    pre, gen, info, ans = timed_gen(m, p, q)
                    ok = span_in_answer(ans, p['span'])
                    samples[m].append({'pre_ms': pre, 'gen_ms': gen, 'total_ms': pre + gen, 'correct': bool(ok),
                                       'ans_tokens': len(tok.encode(ans, add_special_tokens=False)),
                                       'ctx_tokens': info.get('ctx_tokens')})
                    correct[m] += int(ok)
        for m in methods:
            s = samples[m]
            tot = [x['total_ms'] for x in s]; pre = [x['pre_ms'] for x in s]; gen = [x['gen_ms'] for x in s]
            ctx_toks = [x['ctx_tokens'] for x in s if x['ctx_tokens'] is not None]
            speed_out[m] = {
                'n': len(s), 'total_ms': lat_summary(tot), 'pre_ms': lat_summary(pre), 'gen_ms': lat_summary(gen),
                'mean_pre_ms': round(float(np.mean(pre)), 3), 'mean_gen_ms': round(float(np.mean(gen)), 3),
                'acc_on_speed_queries': round(correct[m] / max(1, len(s)), 4),
                'mean_answer_tokens': round(float(np.mean([x['ans_tokens'] for x in s])), 2),
                'mean_ctx_tokens': round(float(np.mean(ctx_toks)), 1) if ctx_toks else None,
                'raw_total_ms': [round(x, 3) for x in tot],
            }
            print(f"[s15] SPEED {m:22s} total={speed_out[m]['total_ms']['mean']:.1f}ms "
                  f"(p50={speed_out[m]['total_ms']['p50']:.1f} p95={speed_out[m]['total_ms']['p95']:.1f}) "
                  f"pre={speed_out[m]['mean_pre_ms']:.1f} gen={speed_out[m]['mean_gen_ms']:.1f} "
                  f"ans_tok={speed_out[m]['mean_answer_tokens']:.1f} acc={speed_out[m]['acc_on_speed_queries']:.3f}",
                  flush=True)
        paired = {}
        base_vals = [x['total_ms'] for x in samples['base_plain']]
        if 'slot_full' in samples:
            sf = [x['total_ms'] for x in samples['slot_full']]
            for o in methods:
                if o == 'slot_full':
                    continue
                paired[f'slot_full_minus_{o}'] = paired_diff_ci(sf, [x['total_ms'] for x in samples[o]])
        for o in methods:
            if o != 'base_plain':
                paired[f'{o}_minus_base_plain'] = paired_diff_ci([x['total_ms'] for x in samples[o]], base_vals)
        speed_out['paired'] = paired
        speed_out['meta'] = {'nq': len(sidx), 'repeats': args.speed_repeats,
                             'max_new_tokens': args.speed_max_new_tokens, 'elapsed_s': round(time.time() - t_sp, 1),
                             'query_probe_ids': [int(probes[i]['probe_id']) for i in sidx]}
        # token-gate decode latency on a small subset (no evidence context in prompt)
        gate_lat = []
        for i in sidx[:min(8, len(sidx))]:
            p = probes[i]
            sync(); t0 = time.perf_counter()
            _ = generate_with_token_gate(model, tok, freeze, p['open_question'], adapter_k=int(p['slot']),
                                         evidence_text='', context=None, max_new_tokens=args.speed_max_new_tokens)
            sync(); gate_lat.append(round((time.perf_counter() - t0) * 1000.0, 2))
        speed_out['token_gate_decode_ms'] = lat_summary(gate_lat)
        results['speed'] = speed_out
        save_partial()

    # ==================================================================================
    # 7. REMOVAL / RELOAD CHECK + REGISTRY
    # ==================================================================================
    removal = {}
    if probes:
        # probes of slot 0 that adapter would be trained on (use open subset of slot 0)
        p0 = [p for p in probes if p['slot'] == 0][:min(8, max(1, sum(1 for p in probes if p['slot'] == 0)))]
        q0 = [p['open_question'] for p in p0]
        items0 = [{'msgs': make_msgs(q, None), 'adapter_k': 0} for q in q0]
        before, _ = generate_row_list(model, tok, freeze, items0, max_new_tokens=8, batch_size=8)
        freeze.remove(0)
        after_remove, _ = generate_row_list(model, tok, freeze,
                                            [{'msgs': make_msgs(q, None), 'adapter_k': 0} for q in q0],
                                            max_new_tokens=8, batch_size=8)
        ap0 = os.path.join(adapter_dir, f'{args.tag}_slot0.pt')
        load_adapter(ap0, freeze, 0)
        after_reload, _ = generate_row_list(model, tok, freeze, items0, max_new_tokens=8, batch_size=8)
        removal = {
            'slot': 0, 'n': len(p0),
            'adapter_present_correct': int(sum(span_in_answer(t, p['span']) for t, p in zip(before, p0))),
            'adapter_removed_correct': int(sum(span_in_answer(t, p['span']) for t, p in zip(after_remove, p0))),
            'changed_answers_after_remove': int(sum(a != b for a, b in zip(before, after_remove))),
            'identical_after_reload': int(sum(a == b for a, b in zip(before, after_reload))),
            'base_sha256_start': base_hash_start, 'base_sha256_end': base_checksum(model),
            'base_weights_unchanged': bool(base_checksum(model) == base_hash_start),
            'trainable_params_in_base': int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        }
        print(f"[s15] REMOVAL slot=0 correct {removal['adapter_present_correct']}/{len(p0)} -> "
              f"{removal['adapter_removed_correct']}/{len(p0)} after remove; changed={removal['changed_answers_after_remove']} "
              f"identical_after_reload={removal['identical_after_reload']}/{len(p0)} "
              f"base_unchanged={removal['base_weights_unchanged']}", flush=True)
    results['removal_reload'] = removal

    # registry & index artifact
    t_reg = time.time()
    registry = {
        'format_version': 1, 'tag': args.tag, 'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'model': args.model, 'base_params': base_params, 'base_sha256': base_hash_start,
        'adapter_tap': 'post-norm hidden state (model.model.norm output), inside base model before lm_head',
        'rank': args.rank, 'slot_params': freeze.params_per_slot(), 'n_slots': K,
        'training': {'data': 'HuggingFaceFW/fineweb-edu sample-10BT raw text, no QA pairs',
                     'objective': 'next-token CE, all tokens positions 32..127 of 128-token windows',
                     'epochs': args.epochs, 'lr': args.lr, 'batch_windows': args.batch_windows,
                     'total_train_tokens': int(sum(s['train_tokens'] for s in slots))},
        'retrieval': {'dense': 'base embed_tokens in_mean (no transformer forward)', 'lexical': 'TF-IDF cosine',
                      'hybrid_dense_w': args.dense_w, 'top_k': 4},
        'verification': {'token_gate': 'live numeric-prefix evidence gate during greedy decoding',
                         'claim_check': 'numeric + capitalised entity spans vs top-k slot evidence',
                         'repair': 'conflict prompt -> corrected answer or explicit hedge'},
        'slots': [],
        'index_artifact': None,
    }
    for sl in slots:
        k = int(sl['slot'])
        apath = os.path.join(adapter_dir, f'{args.tag}_slot{k}.pt')
        ts = next((t for t in train_out if t and int(t['slot']) == k), {})
        registry['slots'].append({
            'slot': k, 'topic': sl['topic'], 'keywords': sl['keywords'],
            'n_train_docs': len(sl['train_docs']), 'n_eval_docs': len(sl['eval_docs']),
            'train_tokens': sl['train_tokens'], 'eval_tokens': sl['eval_tokens'],
            'n_sentences': len(slot_sent_indices[k]),
            'source_urls_sample': [d['url'] for d in sl['train_docs'][:3]],
            'adapter_path': apath if os.path.exists(apath) else None,
            'adapter_sha256': adapter_sha256(apath) if os.path.exists(apath) else None,
            'adapter_params': freeze.params_per_slot(),
            'train_s': ts.get('train_s'), 'first_loss': ts.get('first_loss'), 'last_loss': ts.get('last_loss'),
        })
    try:
        idx_path = os.path.join(args.out_dir, f'{args.tag}_slot_index.npz')
        save_kwargs = dict(sentences=np.asarray(sent_texts, dtype=object), slot=sent_slot.astype(np.int16),
                           in_mean=sent_in_mean.astype(np.float16),
                           urls=np.asarray(sent_url, dtype=object), dates=np.asarray(sent_date, dtype=object))
        if mini_emb is not None:
            save_kwargs['minilm'] = mini_emb.astype(np.float16)
        np.savez(idx_path, **save_kwargs)
        registry['index_artifact'] = {'path': idx_path, 'bytes': os.path.getsize(idx_path),
                                       'sha256': adapter_sha256(idx_path)}
    except Exception as e:
        print('[s15] index artifact save failed:', repr(e), flush=True)
    reg_path = os.path.join(args.out_dir, f's15_{args.tag}_registry.json')
    json.dump(to_py(registry), open(reg_path, 'w'), indent=1)
    results['registry'] = {'path': reg_path, 'slots': len(registry['slots']),
                           'index_artifact': registry['index_artifact'],
                           'created_at': registry['created_at']}
    results['total_elapsed_s'] = round(time.time() - t_all, 1)
    out_path = os.path.join(args.out_dir, f's15_{args.tag}.json')
    json.dump(to_py(results), open(out_path, 'w'), indent=1)
    print(f"[s15] DONE total_elapsed_s={results['total_elapsed_s']} saved={out_path}", flush=True)


if __name__ == '__main__':
    main()
