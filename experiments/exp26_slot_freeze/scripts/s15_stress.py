"""Auxiliary Exp26 stress test: retrieval + MC cloze accuracy under degraded queries.

Main probes query with the full masked source sentence, which is nearly verbatim in the slot
sentence index (recall@4 = 1.0 is therefore an easy/upper-bound case). Here we re-run retrieval
and context-grounded MC answering for:
  * full     : the masked source sentence (baseline)
  * drop40   : same sentence with 40% of non-blank words randomly removed
  * window8  : only the 4 words before/after the blank (short clue query)
No extra training; uses the same data cache and TF-IDF index as s15_slot_freeze.py.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s15_slot_lib import (SlotFreeze, SlotRetriever, slot_max_scores, embed_in_mean_batch,
                          make_msgs, generate_row_list, parse_mc, acc_ci, to_py)
from if_lib import get_model_and_tok


def make_variants(masked, seed):
    words = masked.split()
    blank_idx = [i for i, w in enumerate(words) if '____' in w]
    out = {'full': masked}
    rng = np.random.default_rng(seed + 77)
    keep = [w for w in words if ('____' in w) or (rng.random() > 0.4)]
    out['drop40'] = ' '.join(keep) if keep else masked
    if blank_idx:
        i = blank_idx[0]
        lo = max(0, i - 4); hi = min(len(words), i + 5)
        out['window8'] = ' '.join(words[lo:hi])
    else:
        out['window8'] = masked
    return out


def mc_question(query, choices):
    return ("Fill in the missing value in the sentence.\n"
            f"Sentence: {query}\nChoices:\n" +
            "\n".join(f"{'ABCD'[j]}) {choices[j]}" for j in range(4)) +
            "\nAnswer with only the letter.")


def main():
    out_dir = '/content/freeze_v10/results'
    data_path = '/content/freeze_v10/cache/slot_seed0_data.pt'
    t0 = time.time()
    model, tok = get_model_and_tok('Qwen/Qwen2.5-0.5B-Instruct', '/content/freeze_v10/cache')
    freeze = SlotFreeze(model, rank=32, seed=0)
    data = torch.load(data_path, map_location='cpu', weights_only=False)
    slots = data['slots']; K = len(slots)
    sent_texts = data['sent_texts']; sent_slot = data['sent_slot'].astype(np.int64)
    probes = data['probes']; sent_in_mean = data['sent_in_mean']; mini_emb = data['mini_emb']
    from sklearn.feature_extraction.text import TfidfVectorizer
    tfidf_vec = TfidfVectorizer(stop_words='english', sublinear_tf=True, max_features=150000,
                                ngram_range=(1, 1), min_df=1)
    tfidf_mat = tfidf_vec.fit_transform(sent_texts)
    retriever = SlotRetriever(sent_in_mean, tfidf_vec, tfidf_mat, sent_slot, K,
                              mini_emb=mini_emb, device='cuda')
    from sentence_transformers import SentenceTransformer
    st_gpu = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cuda',
                                 cache_folder='/content/freeze_v10/cache')
    st_gpu.max_seq_length = 128
    print(f'[stress] loaded in {time.time() - t0:.1f}s sentences={len(sent_texts)} probes={len(probes)}',
          flush=True)

    var_names = ['full', 'drop40', 'window8']
    all_variants = {}
    for i, p in enumerate(probes):
        vs = make_variants(p['masked'], i)
        for vn in var_names:
            all_variants.setdefault(vn, []).append(vs[vn])
    results = {'n_probes': len(probes), 'dense_w': 0.5, 'variants': {}}
    for vn in var_names:
        queries = all_variants[vn]
        t1 = time.time()
        q_in = embed_in_mean_batch(model, tok, queries, batch_size=128, max_len=96, fp16=False).astype(np.float32)
        dense = retriever.dense_scores_gpu(torch.from_numpy(q_in).to('cuda')).cpu().numpy()
        lex = retriever.tfidf_scores(queries).T
        qm = st_gpu.encode(queries, batch_size=128, convert_to_numpy=True, normalize_embeddings=True,
                           show_progress_bar=False).astype(np.float32)
        mini = retriever.mini_scores_gpu(torch.from_numpy(qm).to('cuda')).cpu().numpy()
        rec = {'dense': [], 'tfidf': [], 'hybrid': [], 'minilm': []}
        route_ok = []
        top4_hybrid = []
        for i, p in enumerate(probes):
            sm = {'dense': dense[i], 'tfidf': lex[i],
                  'hybrid': 0.5 * dense[i] + 0.5 * lex[i], 'minilm': mini[i]}
            for m in rec:
                idxs, _ = retriever.retrieve_precomputed(sm[m], topk=4)
                if m == 'hybrid':
                    top4_hybrid.append([int(x) for x in idxs])
                rec[m].append(int(p['sent_global']) in set(int(x) for x in idxs))
            routed = int(np.argmax(slot_max_scores(dense[i], sent_slot, K)))
            route_ok.append(int(routed == int(p['slot'])))
        items = []
        for i, p in enumerate(probes):
            ctx = '\n\n'.join(sent_texts[j] for j in top4_hybrid[i])
            q = mc_question(queries[i], p['choices'])
            items.append({'msgs': make_msgs(q, ctx), 'adapter_k': -1})
        texts, _ = generate_row_list(model, tok, freeze, items, max_new_tokens=3, batch_size=16)
        corr = []
        for p, tx in zip(probes, texts):
            letter = parse_mc(tx)
            corr.append(bool(letter == p['gold_letter']))
        results['variants'][vn] = {
            'n': len(probes),
            'mean_query_words': round(float(np.mean([len(q.split()) for q in queries])), 2),
            'recall_at_4': {m: acc_ci(rec[m]) for m in rec},
            'routing_acc': round(float(np.mean(route_ok)), 4),
            'slot_hybrid_top4_mc_acc': dict(acc_ci(corr),
                                            mean_answer_tokens=round(float(np.mean([len(tok.encode(t, add_special_tokens=False)) for t in texts])), 2)),
            'elapsed_s': round(time.time() - t1, 1),
        }
        print(f'[stress] {vn:8s} words={results["variants"][vn]["mean_query_words"]:.1f} '
              f'recall4=' + ','.join(f'{m}:{np.mean(rec[m]):.3f}' for m in rec) +
              f' route={results["variants"][vn]["routing_acc"]:.3f} '
              f'mc_acc={results["variants"][vn]["slot_hybrid_top4_mc_acc"]["accuracy"]:.4f} '
              f'({results["variants"][vn]["slot_hybrid_top4_mc_acc"]["correct"]}/{len(probes)}) '
              f'{results["variants"][vn]["elapsed_s"]}s', flush=True)
        results['variants'][vn]['examples'] = [
            {'probe_id': int(probes[i]['probe_id']), 'slot': int(probes[i]['slot']),
             'query': queries[i][:220], 'gold': probes[i]['span'],
             'gold_sentence_hit_at_4': bool(rec['hybrid'][i]),
             'mc_correct': bool(corr[i]), 'mc_raw': texts[i]}
            for i in range(min(5, len(probes)))
        ]
    results['total_elapsed_s'] = round(time.time() - t0, 1)
    out_path = os.path.join(out_dir, 's15_stress_queries.json')
    json.dump(to_py(results), open(out_path, 'w'), indent=1)
    print('[stress] DONE', out_path, results['total_elapsed_s'], flush=True)


if __name__ == '__main__':
    main()
