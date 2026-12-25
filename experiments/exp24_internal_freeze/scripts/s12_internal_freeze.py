"""Exp24: Internal Freeze v5 -- frozen slices inside the base model, LM-embedding gate/router,
lazy defrost into internal layer adapters, retention with Freeze disabled, RAG baselines.
Run on Colab T4 (Qwen2.5-0.5B-Instruct)."""
import argparse, hashlib, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from if_data import (build_freeze_slices, build_cal_unknown, KNOWN_QA, gold_match, make_messages)
from if_lib import (get_model_and_tok, InternalFreeze, generate_batch, train_slice_adapter,
                    embed_texts, router_scores, chat_ids)
from if_eval import (fit_eval_probe, bin_metrics, paired_acc_contrast, acc_ci, build_internal_vector_rag)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def base_checksum(model):
    """SHA-256 over slices of base weights; adapters live outside these tensors."""
    h = hashlib.sha256()
    for name in ['model.embed_tokens.weight',
                 'model.layers.0.self_attn.q_proj.weight',
                 'model.layers.12.mlp.gate_proj.weight',
                 'model.layers.23.self_attn.v_proj.weight',
                 'model.norm.weight']:
        p = dict(model.named_parameters())[name].detach()
        if p.ndim == 2:
            p = p[:256]
        arr = p.contiguous().cpu().view(torch.uint8).numpy()
        h.update(name.encode()); h.update(arr.tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    ap.add_argument('--cache-dir', default='/content/freeze_v5/cache')
    ap.add_argument('--out-dir', default='/content/freeze_v5/results')
    ap.add_argument('--tag', default='internal_seed0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-slices', type=int, default=8)
    ap.add_argument('--n-entities', type=int, default=10)
    ap.add_argument('--n-eval-per-slice', type=int, default=12)
    ap.add_argument('--layers', default='12,16,20,23')
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--train-batch', type=int, default=8)
    ap.add_argument('--max-new-tokens', type=int, default=8)
    ap.add_argument('--speed-queries', type=int, default=24)
    ap.add_argument('--speed-repeats', type=int, default=3)
    ap.add_argument('--skip-rag', action='store_true')
    ap.add_argument('--skip-speed', action='store_true')
    ap.add_argument('--skip-shared', action='store_true')
    ap.add_argument('--shared-rank', type=int, default=0, help='0 -> rank * n_slices (same total params as all slices)')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = 'cuda'
    assert torch.cuda.is_available(), 'CUDA required'
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    t_all = time.time()
    print('[s12] args', json.dumps(vars(args)), flush=True)

    t0 = time.time()
    model, tok = get_model_and_tok(args.model, args.cache_dir)
    base_params = int(sum(p.numel() for p in model.parameters()))
    D = model.config.hidden_size
    layer_idxs = [int(x) for x in args.layers.split(',')]
    freeze = InternalFreeze(model, layer_idxs, rank=args.rank, seed=args.seed)
    model._freeze_ref = freeze
    slice_params = freeze.params_per_slice()
    trainable_initial = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    base_hash_start = base_checksum(model)
    assert trainable_initial == 0, 'base weights must be frozen'
    print(f'[s12] model loaded params={base_params:,} D={D} layers={layer_idxs} rank={args.rank} '
          f'slice_params={slice_params:,} trainable_before={trainable_initial} '
          f'base_sha256={base_hash_start[:16]} ({time.time()-t0:.1f}s)', flush=True)

    # ---------------- data ----------------
    slices = build_freeze_slices(args.n_slices, args.n_entities, args.n_eval_per_slice, seed=args.seed)
    test_unk = []
    for sl in slices:
        test_unk.extend(sl['eval'])
    cal_unk = build_cal_unknown(n_per_domain=20, seed=args.seed)
    K = len(slices)
    print(f'[s12] data: slices={K} train_pairs={[len(s["train"]) for s in slices]} '
          f'eval_per_slice={[len(s["eval"]) for s in slices]} cal_unk={len(cal_unk)}', flush=True)
    print('[s12] example train:', slices[0]['train'][0], flush=True)
    print('[s12] example eval :', slices[0]['eval'][0], flush=True)
    print('[s12] example cal  :', cal_unk[0], flush=True)

    # ---------------- base generations ----------------
    known_qs = [q for q, a in KNOWN_QA]; known_gold = [a for q, a in KNOWN_QA]
    t0 = time.time()
    known_ans, known_lp, _ = generate_batch(model, tok, freeze, known_qs, adapter_k=-1,
                                            max_new_tokens=args.max_new_tokens, batch_size=16, need_logprob=True)
    known_corr = [gold_match(a, g) for a, g in zip(known_ans, known_gold)]
    cal_ans, cal_lp, _ = generate_batch(model, tok, freeze, [x['q'] for x in cal_unk], adapter_k=-1,
                                        max_new_tokens=args.max_new_tokens, batch_size=16, need_logprob=True)
    unk_qs = [x['q'] for x in test_unk]; unk_gold = [x['a'] for x in test_unk]
    unk_ans, unk_lp, _ = generate_batch(model, tok, freeze, unk_qs, adapter_k=-1,
                                        max_new_tokens=args.max_new_tokens, batch_size=16, need_logprob=True)
    unk_corr = [gold_match(a, g) for a, g in zip(unk_ans, unk_gold)]
    print(f'[s12] base gen: known curated acc={np.mean(known_corr):.3f} ({sum(known_corr)}/{len(known_corr)}) '
          f'unknown eval acc={np.mean(unk_corr):.3f} ({sum(unk_corr)}/{len(unk_corr)}) ({time.time()-t0:.1f}s)', flush=True)

    # ---------------- embeddings (LM internal) ----------------
    kinds = ('in_mean', 'l12_mean', 'l12_last', 'final_mean', 'final_last')
    t0 = time.time()
    E_known = embed_texts(model, tok, known_qs, kinds=kinds)
    E_cal = embed_texts(model, tok, [x['q'] for x in cal_unk], kinds=kinds)
    E_unk = embed_texts(model, tok, unk_qs, kinds=kinds)
    train_qs_per_slice = [[ex['q'] for ex in sl['train']] for sl in slices]
    flat_train_qs = [q for qs in train_qs_per_slice for q in qs]
    E_train = embed_texts(model, tok, flat_train_qs, kinds=kinds)
    offsets = np.cumsum([0] + [len(qs) for qs in train_qs_per_slice])
    slice_keys = {kind: [E_train[kind][offsets[i]:offsets[i + 1]] for i in range(K)] for kind in kinds}
    emb_time = time.time() - t0
    print(f'[s12] embeddings built kinds={kinds} n_train_q={len(flat_train_qs)} ({emb_time:.1f}s)', flush=True)

    # ---------------- gate calibration (known=0, unknown=1) ----------------
    corr_idx = [i for i, c in enumerate(known_corr) if c]
    rng = np.random.default_rng(args.seed + 42)
    rng.shuffle(corr_idx)
    n_cal = min(40, max(5, len(corr_idx) * 2 // 3))
    cal_known_idx = corr_idx[:n_cal]
    test_known_idx = corr_idx[n_cal:]
    if len(test_known_idx) < 8:
        test_known_idx = corr_idx[n_cal // 2:]
        cal_known_idx = corr_idx[:n_cal // 2]
    print(f'[s12] curated known base-correct pool={len(corr_idx)}/{len(known_qs)}; '
          f'gate cal_known={len(cal_known_idx)} test_known={len(test_known_idx)}', flush=True)
    n_ck = len(cal_known_idx); n_cu = len(cal_unk); n_tk = len(test_known_idx); n_tu = len(test_unk)
    y_cal = np.array([0] * n_ck + [1] * n_cu)
    y_test = np.array([0] * n_tk + [1] * n_tu)
    conf_cal = np.array([known_lp[i] for i in cal_known_idx] + cal_lp, dtype=float)
    conf_test = np.array([known_lp[i] for i in test_known_idx] + unk_lp, dtype=float)

    gate_variants = {}
    for kind in kinds:
        Xc = np.concatenate([E_known[kind][cal_known_idx], E_cal[kind]], 0)
        Xt = np.concatenate([E_known[kind][test_known_idx], E_unk[kind]], 0)
        prob, met = fit_eval_probe(Xc, y_cal, Xt, y_test, seed=args.seed)
        met['prob_test'] = prob.tolist()
        gate_variants[f'probe_{kind}'] = met
    # confidence-only
    prob_conf, met_conf = fit_eval_probe(conf_cal[:, None], y_cal, conf_test[:, None], y_test, seed=args.seed)
    met_conf['prob_test'] = prob_conf.tolist()
    gate_variants['confidence_only'] = met_conf
    # combined in_mean + confidence (+ l12_mean + confidence)
    for kind in ('in_mean', 'l12_mean'):
        Xc = np.concatenate([E_known[kind][cal_known_idx], E_cal[kind]], 0)
        Xt = np.concatenate([E_known[kind][test_known_idx], E_unk[kind]], 0)
        Xc2 = np.concatenate([Xc, conf_cal[:, None] * 2.0], axis=1)
        Xt2 = np.concatenate([Xt, conf_test[:, None] * 2.0], axis=1)
        prob, met = fit_eval_probe(Xc2, y_cal, Xt2, y_test, seed=args.seed)
        met['prob_test'] = prob.tolist()
        gate_variants[f'probe_{kind}_plus_conf'] = met
    # choose final gate by calibration CV balanced accuracy (tie-break: probe_in_mean)
    cand = ['probe_in_mean', 'probe_in_mean_plus_conf', 'probe_l12_mean_plus_conf',
            'confidence_only', 'probe_l12_mean', 'probe_final_mean']
    best_name = max(cand, key=lambda n: gate_variants[n]['cal_cv_balanced_accuracy'])
    gate_prob_test = np.array(gate_variants[best_name]['prob_test'])
    gate_prob_known = gate_prob_test[:n_tk]
    gate_prob_unk = gate_prob_test[n_tk:]
    gate_test_metrics = {k: v for k, v in gate_variants[best_name].items() if k != 'prob_test'}
    print(f'[s12] GATE selected={best_name} (by cal CV)', flush=True)
    for name, v in gate_variants.items():
        print(f"  {name:28s} calCV={v['cal_cv_balanced_accuracy']:.3f} test acc={v['accuracy']:.3f} "
              f"bal={v['balanced_accuracy']:.3f} AUROC={v['auroc']} TPR_unk={v['tpr_unknown_detected']:.3f} "
              f"TNR_known={v['tnr_known_left_to_base']:.3f}", flush=True)

    # ---------------- router (slice identity from LM embeddings) ----------------
    router_out = {}
    primary_kind = 'in_mean'
    for kind in kinds:
        sc = router_scores(E_unk[kind], slice_keys[kind])
        pred = sc.argmax(1)
        true = np.array([x['slice'] for x in test_unk])
        acc = float((pred == true).mean())
        per = [round(float((pred[true == s] == s).mean()), 3) for s in range(K)]
        router_out[kind] = {'accuracy': round(acc, 4), 'per_slice': per}
    routes = router_scores(E_unk[primary_kind], slice_keys[primary_kind]).argmax(1)
    true_slices = np.array([x['slice'] for x in test_unk])
    route_acc = float((routes == true_slices).mean())
    # compact slice-centroid router ablation (stores only K vectors instead of all keys)
    cents = np.stack([F.normalize(torch.from_numpy(keys).float(), dim=1).mean(0).numpy()
                      for keys in slice_keys[primary_kind]], 0)
    cents = cents / (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9)
    cen_routes = (E_unk[primary_kind] @ cents.T).argmax(1)
    router_out['centroid_in_mean'] = {'accuracy': round(float((cen_routes == true_slices).mean()), 4),
                                       'per_slice': [round(float((cen_routes[true_slices == s] == s).mean()), 3) for s in range(K)],
                                       'n_vectors_stored': int(K)}
    # open-set router confidence: max cosine to any frozen slice key (zero parameters)
    def maxcos(E, kind):
        return router_scores(E, slice_keys[kind]).max(axis=1)
    mc_unk = maxcos(E_unk[primary_kind], primary_kind)
    mc_known = maxcos(E_known[primary_kind], primary_kind)[test_known_idx]
    mc_cal = maxcos(E_cal[primary_kind], primary_kind)
    try:
        from sklearn.metrics import roc_auc_score
        auc_in_vs_calout = float(roc_auc_score(np.r_[np.ones(len(mc_unk)), np.zeros(len(mc_cal))],
                                               np.r_[mc_unk, mc_cal]))
        auc_in_vs_known = float(roc_auc_score(np.r_[np.ones(len(mc_unk)), np.zeros(len(mc_known))],
                                              np.r_[mc_unk, mc_known]))
    except Exception:
        auc_in_vs_calout = None; auc_in_vs_known = None
    open_set = {
        'in_freeze_unknown_maxcos_mean': round(float(mc_unk.mean()), 4),
        'out_of_freeze_cal_maxcos_mean': round(float(mc_cal.mean()), 4),
        'real_known_maxcos_mean': round(float(mc_known.mean()), 4),
        'auroc_in_freeze_vs_out_of_freeze': round(auc_in_vs_calout, 4) if auc_in_vs_calout is not None else None,
        'auroc_in_freeze_vs_real_known': round(auc_in_vs_known, 4) if auc_in_vs_known is not None else None,
    }
    print(f'[s12] ROUTER primary={primary_kind} acc={route_acc:.3f}; ablations:',
          {k: v['accuracy'] for k, v in router_out.items()}, flush=True)
    print(f'[s12] ROUTER open-set (maxcos): in-FREEZE={open_set["in_freeze_unknown_maxcos_mean"]:.3f} '
          f'out-of-FREEZE={open_set["out_of_freeze_cal_maxcos_mean"]:.3f} real-known={open_set["real_known_maxcos_mean"]:.3f} '
          f'AUROC in-vs-out={open_set["auroc_in_freeze_vs_out_of_freeze"]} in-vs-known={open_set["auroc_in_freeze_vs_real_known"]}', flush=True)

    # ---------------- RAG baselines ----------------
    rag_out = {}
    st = None; mini_embeddings = None; vec_chunk_emb = None
    chunks = [c for sl in slices for c in sl['chunks']]
    chunk_slice = np.array([sl['slice'] for sl in slices for _ in sl['chunks']])
    if not args.skip_rag:
        t0 = time.time()
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device=device)
        st.max_seq_length = 256
        embedder_params = int(sum(p.numel() for p in st.parameters()))
        embedder_bytes = int(sum(p.numel() * p.element_size() for p in st.parameters()))
        t_enc = time.time()
        mini_embeddings = st.encode(chunks, batch_size=128, convert_to_numpy=True,
                                    normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        mini_q = st.encode(unk_qs, batch_size=128, convert_to_numpy=True,
                           normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        mini_build_s = time.time() - t_enc
        sims = mini_q @ mini_embeddings.T
        order = np.argsort(-sims, axis=1)
        rag_build = {'embedder_load_s': round(t_enc - t0, 2), 'encode_s': round(mini_build_s, 2),
                     'build_total_s': round(time.time() - t0, 2), 'n_chunks': len(chunks),
                     'embedder_params': embedder_params, 'embedder_bytes_fp32': embedder_bytes,
                     'embedding_bytes_fp32': int(mini_embeddings.nbytes),
                     'embedding_bytes_fp16': int(mini_embeddings.size * 2),
                     'chunk_text_bytes': int(sum(len(c) for c in chunks))}
        t0 = time.time()
        for kk in (1, 4):
            idxs = order[:, :kk]
            ctxs = ["\n\n".join(chunks[j] for j in row) for row in idxs]
            ans, el = generate_batch(model, tok, freeze, unk_qs, adapter_k=-1, contexts=ctxs,
                                     max_new_tokens=args.max_new_tokens, batch_size=8)
            corr = [gold_match(a, g) for a, g in zip(ans, unk_gold)]
            rag_out[f'minilm_top{kk}'] = {'answers': ans, 'correct': corr,
                                           'acc': acc_ci(corr), 'gen_s': round(el, 2)}
            print(f'[s12] RAG MiniLM top{kk}: acc={np.mean(corr):.3f} ({sum(corr)}/{len(corr)}) gen={el:.1f}s', flush=True)
        rag_build['query_eval_total_s'] = round(time.time() - t0, 2)
        rag_out['mini_build'] = rag_build
        # Internal vector RAG: chunks embedded with the model's own embedding layer
        t0 = time.time()
        E_chunks = embed_texts(model, tok, chunks, kinds=(primary_kind,))[primary_kind]
        vec_build_s = time.time() - t0
        vec_out = {'vec_build_s': round(vec_build_s, 2), 'n_chunks': len(chunks),
                   'embedding_bytes_fp16': int(E_chunks.size * 2),
                   'embedding_bytes_fp32': int(E_chunks.size * 4)}
        for kk in (1, 4):
            idxs, vsims = build_internal_vector_rag(E_unk[primary_kind], E_chunks, chunks, maxk=kk)
            ctxs = ["\n\n".join(chunks[j] for j in row) for row in idxs]
            ans, el = generate_batch(model, tok, freeze, unk_qs, adapter_k=-1, contexts=ctxs,
                                     max_new_tokens=args.max_new_tokens, batch_size=8)
            corr = [gold_match(a, g) for a, g in zip(ans, unk_gold)]
            rag_out[f'internal_vec_top{kk}'] = {'answers': ans, 'correct': corr,
                                                 'acc': acc_ci(corr), 'gen_s': round(el, 2)}
            print(f'[s12] RAG internal-vec top{kk}: acc={np.mean(corr):.3f} ({sum(corr)}/{len(corr)}) gen={el:.1f}s', flush=True)
        rag_out['internal_vec_build'] = vec_out

    # ---------------- lazy defrost stream (end-to-end gate) ----------------
    stream_n_known = min(20, len(test_known_idx))
    stream_known_pos = list(range(stream_n_known))  # positions in test_known arrays
    seq = [('known', i) for i in stream_known_pos] + [('unknown', i) for i in range(n_tu)]
    rng2 = np.random.default_rng(args.seed + 123)
    perm = rng2.permutation(len(seq))
    seq = [seq[j] for j in perm]
    defrosted = {}
    defrost_stats = {}
    events = []
    stream_records = []
    cum_defrost = 0.0
    active_set = set()
    for step, (tag, i) in enumerate(seq):
        if tag == 'known':
            q = known_qs[test_known_idx[i]]
            gold = known_gold[test_known_idx[i]]
            p_unk = float(gate_prob_known[i])
            went_unknown = p_unk >= 0.5
            if not went_unknown:
                ans = known_ans[test_known_idx[i]]; ok = known_corr[test_known_idx[i]]
                route = -1; defrosted_now = False
            else:
                qe = embed_texts(model, tok, [q], kinds=(primary_kind,))[primary_kind][0:1]
                route = int(router_scores(qe, slice_keys[primary_kind])[0].argmax())
                defrosted_now = route not in defrosted
                if defrosted_now:
                    if route not in freeze.adapters:
                        freeze.add_slice(route)
                    snap = freeze.snapshot_params(route)
                    ts = time.time()
                    stt = train_slice_adapter(model, tok, freeze, route, slices[route]['train'],
                                              epochs=args.epochs, lr=args.lr, batch_size=args.train_batch,
                                              log_prefix='  [stream]', seed=args.seed)
                    stt['wall_s'] = round(time.time() - ts, 2)
                    if snap is not None:
                        stt['param_delta_norm'] = round(freeze.param_delta_norm(route, snap), 4)
                    else:
                        stt['param_delta_norm'] = None
                    defrost_stats[route] = stt; defrosted[route] = True; active_set.add(route)
                    cum_defrost += stt['total_s']
                    ev = {'event': len(events) + 1, 'stream_step': step, 'query_tag': tag,
                          'query_index': int(i), 'slice': int(route), 'defrost_wall_s': stt['wall_s'],
                          'defrost_train_s': stt['total_s'], 'active_slices': len(active_set),
                          'active_adapter_params': len(active_set) * slice_params,
                          'active_params': base_params + len(active_set) * slice_params,
                          'active_growth_pct': round(100.0 * len(active_set) * slice_params / base_params, 5),
                          'cumulative_defrost_s': round(cum_defrost, 2),
                          'train_loss_first': stt['first_batch_loss'],
                          'train_loss_last': stt['final_batch_loss']}
                    events.append(ev)
                    print(f"[s12] DEFROST #{ev['event']} slice={route} at step={step} ({tag} i={i}) "
                          f"t={stt['wall_s']}s active={len(active_set)}/{K} "
                          f"params={ev['active_params']:,} (+{ev['active_growth_pct']}%)", flush=True)
                ans_b, _ = generate_batch(model, tok, freeze, [q], adapter_k=route,
                                          max_new_tokens=args.max_new_tokens, batch_size=1)
                ans = ans_b[0]; ok = gold_match(ans, gold); defrosted_now = defrosted_now
            # for known branch defrosted_now defined in else; normalize
            if tag == 'known' and not went_unknown:
                defrosted_now = False
            stream_records.append({'step': step, 'tag': tag, 'index': int(i), 'question': q, 'gold': gold,
                                   'gate_prob_unknown': round(p_unk, 4), 'went_unknown': bool(went_unknown),
                                   'route': int(route), 'defrosted_now': bool(defrosted_now),
                                   'answer': ans, 'correct': bool(ok)})
        else:
            q = unk_qs[i]; gold = unk_gold[i]
            p_unk = float(gate_prob_unk[i])
            went_unknown = p_unk >= 0.5
            if not went_unknown:
                ans = unk_ans[i]; ok = unk_corr[i]; route = -1; defrosted_now = False
            else:
                route = int(routes[i])
                defrosted_now = route not in defrosted
                if defrosted_now:
                    if route not in freeze.adapters:
                        freeze.add_slice(route)
                    snap = freeze.snapshot_params(route)
                    ts = time.time()
                    stt = train_slice_adapter(model, tok, freeze, route, slices[route]['train'],
                                              epochs=args.epochs, lr=args.lr, batch_size=args.train_batch,
                                              log_prefix='  [stream]', seed=args.seed)
                    stt['wall_s'] = round(time.time() - ts, 2)
                    if snap is not None:
                        stt['param_delta_norm'] = round(freeze.param_delta_norm(route, snap), 4)
                    else:
                        stt['param_delta_norm'] = None
                    defrost_stats[route] = stt; defrosted[route] = True; active_set.add(route)
                    cum_defrost += stt['total_s']
                    ev = {'event': len(events) + 1, 'stream_step': step, 'query_tag': tag,
                          'query_index': int(i), 'slice': int(route), 'defrost_wall_s': stt['wall_s'],
                          'defrost_train_s': stt['total_s'], 'active_slices': len(active_set),
                          'active_adapter_params': len(active_set) * slice_params,
                          'active_params': base_params + len(active_set) * slice_params,
                          'active_growth_pct': round(100.0 * len(active_set) * slice_params / base_params, 5),
                          'cumulative_defrost_s': round(cum_defrost, 2),
                          'train_loss_first': stt['first_batch_loss'],
                          'train_loss_last': stt['final_batch_loss']}
                    events.append(ev)
                    print(f"[s12] DEFROST #{ev['event']} slice={route} at step={step} ({tag} i={i}) "
                          f"t={stt['wall_s']}s active={len(active_set)}/{K} "
                          f"params={ev['active_params']:,} (+{ev['active_growth_pct']}%)", flush=True)
                ans_b, _ = generate_batch(model, tok, freeze, [q], adapter_k=route,
                                          max_new_tokens=args.max_new_tokens, batch_size=1)
                ans = ans_b[0]; ok = gold_match(ans, gold)
            stream_records.append({'step': step, 'tag': tag, 'index': int(i), 'question': q, 'gold': gold,
                                   'gate_prob_unknown': round(p_unk, 4), 'went_unknown': bool(went_unknown),
                                   'route': int(route), 'defrosted_now': bool(defrosted_now),
                                   'answer': ans, 'correct': bool(ok)})
    # defrost any slices not triggered during the stream (for offline post-defrost evaluation)
    extra_defrost = []
    for s in range(K):
        if s not in defrosted:
            ts = time.time()
            stt = train_slice_adapter(model, tok, freeze, s, slices[s]['train'], epochs=args.epochs,
                                      lr=args.lr, batch_size=args.train_batch, log_prefix='  [extra]',
                                      seed=args.seed)
            stt['wall_s'] = round(time.time() - ts, 2)
            defrost_stats[s] = stt; defrosted[s] = True; active_set.add(s)
            cum_defrost += stt['total_s']
            extra_defrost.append({'slice': s, 'wall_s': stt['wall_s'], 'total_s': stt['total_s']})
            events.append({'event': len(events) + 1, 'stream_step': None, 'query_tag': 'extra',
                           'query_index': None, 'slice': int(s), 'defrost_wall_s': stt['wall_s'],
                           'defrost_train_s': stt['total_s'], 'active_slices': len(active_set),
                           'active_adapter_params': len(active_set) * slice_params,
                           'active_params': base_params + len(active_set) * slice_params,
                           'active_growth_pct': round(100.0 * len(active_set) * slice_params / base_params, 5),
                           'cumulative_defrost_s': round(cum_defrost, 2),
                           'train_loss_first': stt['first_batch_loss'],
                           'train_loss_last': stt['final_batch_loss']})
    stream_unk = [r for r in stream_records if r['tag'] == 'unknown']
    stream_known = [r for r in stream_records if r['tag'] == 'known']
    stream_summary = {
        'unknown_accuracy': acc_ci([r['correct'] for r in stream_unk]),
        'known_accuracy': acc_ci([r['correct'] for r in stream_known]),
        'n_defrost_events': len([e for e in events if e['query_tag'] != 'extra']),
        'n_extra_defrosts': len(extra_defrost),
        'defrost_wall_total_s': round(sum(e['defrost_wall_s'] for e in events if e['query_tag'] != 'extra'), 2),
        'oracle_stream_expected': None,
    }
    print(f"[s12] STREAM (gate={best_name}): unknown acc={stream_summary['unknown_accuracy']['accuracy']:.3f} "
          f"known acc={stream_summary['known_accuracy']['accuracy']:.3f} defrosts={stream_summary['n_defrost_events']} "
          f"extra={len(extra_defrost)}", flush=True)

    # ---------------- post-defrost evaluations (batched by adapter) ----------------
    def eval_assignment(assign, label=''):
        ans = [None] * n_tu; corr = [False] * n_tu
        assign = np.asarray(assign)
        for a in sorted(set(assign.tolist())):
            idxs = np.where(assign == a)[0]
            qs = [unk_qs[i] for i in idxs]
            outs, _ = generate_batch(model, tok, freeze, qs, adapter_k=int(a),
                                     max_new_tokens=args.max_new_tokens, batch_size=12)
            for j, i in enumerate(idxs):
                ans[i] = outs[j]; corr[i] = gold_match(outs[j], unk_gold[i])
        print(f'[s12] {label}: acc={np.mean(corr):.3f} ({sum(corr)}/{len(corr)})', flush=True)
        return ans, corr

    t0 = time.time()
    post_oracle_ans, post_oracle_corr = eval_assignment(true_slices, 'post_defrost_no_freeze_oracle')
    post_router_ans, post_router_corr = eval_assignment(routes, 'post_defrost_no_freeze_router')
    wrong_assign = (true_slices + 1) % K
    wrong_ans, wrong_corr = eval_assignment(wrong_assign, 'wrong_slice_adapter')
    rng3 = np.random.default_rng(args.seed + 999)
    rand_assign = rng3.integers(0, K, size=n_tu)
    rand_ans, rand_corr = eval_assignment(rand_assign, 'random_slice_adapter')
    # merged all adapters: sum of all slice deltas at every layer (shared-weight interference test)
    merged_ans, _ = generate_batch(model, tok, freeze, unk_qs, adapter_k=-1, mode='sum',
                                   max_new_tokens=args.max_new_tokens, batch_size=12)
    merged_corr = [gold_match(a, g) for a, g in zip(merged_ans, unk_gold)]
    t_known_qs = [known_qs[i] for i in test_known_idx]; t_known_gold = [known_gold[i] for i in test_known_idx]
    merged_k_ans, _ = generate_batch(model, tok, freeze, t_known_qs, adapter_k=-1, mode='sum',
                                     max_new_tokens=args.max_new_tokens, batch_size=12)
    merged_k_corr = [gold_match(a, g) for a, g in zip(merged_k_ans, t_known_gold)]
    base_k_corr = [known_corr[i] for i in test_known_idx]
    print(f'[s12] merged_all: unknown acc={np.mean(merged_corr):.3f} known acc={np.mean(merged_k_corr):.3f} '
          f'(base known acc={np.mean(base_k_corr):.3f})', flush=True)
    # seen-template internalization check: exact training-template questions (same phrasing as SFT data)
    rng_s = np.random.default_rng(args.seed + 321)
    seen_items = []
    for s, sl in enumerate(slices):
        idxs = rng_s.choice(len(sl['train']), size=min(8, len(sl['train'])), replace=False)
        for j in idxs:
            seen_items.append({'slice': s, 'q': sl['train'][j]['q'], 'a': sl['train'][j]['a']})
    seen_qs = [x['q'] for x in seen_items]; seen_gold = [x['a'] for x in seen_items]
    seen_true_slices = np.array([x['slice'] for x in seen_items])
    seen_base_ans, _ = generate_batch(model, tok, freeze, seen_qs, adapter_k=-1,
                                      max_new_tokens=args.max_new_tokens, batch_size=16)
    seen_base_corr = [gold_match(a, g) for a, g in zip(seen_base_ans, seen_gold)]
    seen_post_ans = [None] * len(seen_items); seen_post_corr = [False] * len(seen_items)
    for a in sorted(set(seen_true_slices.tolist())):
        idxs = np.where(seen_true_slices == a)[0]
        outs, _ = generate_batch(model, tok, freeze, [seen_qs[i] for i in idxs], adapter_k=int(a),
                                 max_new_tokens=args.max_new_tokens, batch_size=12)
        for j, i in enumerate(idxs):
            seen_post_ans[i] = outs[j]; seen_post_corr[i] = gold_match(outs[j], seen_gold[i])
    print(f'[s12] seen-template check: base acc={np.mean(seen_base_corr):.3f} '
          f'post_defrost_oracle acc={np.mean(seen_post_corr):.3f}', flush=True)
    post_eval_s = time.time() - t0
    post = {
        'seen_template_base': {'acc': acc_ci(seen_base_corr)},
        'seen_template_oracle': {'acc': acc_ci(seen_post_corr), 'answers': seen_post_ans, 'correct': seen_post_corr},
        'seen_template_per_slice': [{'slice': s, 'base_acc': round(float(np.mean(np.array(seen_base_corr)[seen_true_slices == s])), 4),
                                     'post_oracle_acc': round(float(np.mean(np.array(seen_post_corr)[seen_true_slices == s])), 4)}
                                    for s in range(K)],
        'post_defrost_oracle': {'acc': acc_ci(post_oracle_corr), 'answers': post_oracle_ans, 'correct': post_oracle_corr},
        'post_defrost_router': {'acc': acc_ci(post_router_corr), 'answers': post_router_ans, 'correct': post_router_corr},
        'wrong_slice': {'acc': acc_ci(wrong_corr), 'answers': wrong_ans, 'correct': wrong_corr},
        'random_slice': {'acc': acc_ci(rand_corr), 'answers': rand_ans, 'correct': rand_corr},
        'merged_all_unknown': {'acc': acc_ci(merged_corr), 'answers': merged_ans, 'correct': merged_corr},
        'merged_all_known': {'acc': acc_ci(merged_k_corr), 'correct': merged_k_corr},
        'base_known_test': acc_ci(base_k_corr),
        'per_slice_post_oracle': [],
        'per_slice_base': [],
    }
    for s in range(K):
        m = true_slices == s
        post['per_slice_post_oracle'].append({'slice': s, 'acc': round(float(np.mean(np.array(post_oracle_corr)[m])), 4),
                                              'base_acc': round(float(np.mean(np.array(unk_corr)[m])), 4),
                                              'router_acc': round(float(np.mean(routes[m] == s)), 4)})
        post['per_slice_base'].append({'slice': s, 'acc': round(float(np.mean(np.array(unk_corr)[m])), 4)})
    print(f'[s12] post eval time {post_eval_s:.1f}s', flush=True)
    # checkpoint partial results to disk right after the expensive defrost+eval phase
    try:
        partial = {
            'args': vars(args), 'gate_selected': best_name,
            'gate_variants': {k: {kk: vv for kk, vv in v.items() if kk != 'prob_test'} for k, v in gate_variants.items()},
            'router': {'primary': primary_kind, 'accuracy': round(route_acc, 4), 'ablations': router_out, 'open_set': open_set},
            'base': {'known': acc_ci(known_corr), 'unknown': acc_ci(unk_corr)},
            'rag': {k: {'acc': v['acc'], 'gen_s': v.get('gen_s')} for k, v in rag_out.items()
                    if isinstance(v, dict) and 'acc' in v},
            'stream_summary': stream_summary, 'n_stream_records': len(stream_records),
            'defrost_total_s': round(sum(st['total_s'] for st in defrost_stats.values()), 2),
            'post': {k: ({kk: vv for kk, vv in v.items() if kk not in ('answers', 'correct')}
                         if isinstance(v, dict) else v) for k, v in post.items()},
        }
        json.dump(partial, open(os.path.join(args.out_dir, f's12_{args.tag}_partial.json'), 'w'), indent=1)
        print('[s12] partial results saved', flush=True)
    except Exception as e:
        print('[s12] partial save failed', repr(e), flush=True)

    # ---------------- shared-weight sequential baseline (forgetting test) ----------------
    shared_out = {}
    if not args.skip_shared:
        shared_id = K
        shared_rank = args.shared_rank if args.shared_rank > 0 else args.rank * K
        freeze.add_slice(shared_id, rank=shared_rank)
        shared_params = len(freeze.layers) * 2 * shared_rank * D
        shared_stages = []
        forgetting = []
        t_sh = time.time()
        for s in range(K):
            ts = time.time()
            stt = train_slice_adapter(model, tok, freeze, shared_id, slices[s]['train'],
                                      epochs=args.epochs, lr=args.lr, batch_size=args.train_batch,
                                      log_prefix='  [shared]', seed=args.seed)
            row = []
            for s2 in range(K):
                qs2 = [x['q'] for x in slices[s2]['eval']]
                g2 = [x['a'] for x in slices[s2]['eval']]
                outs, _ = generate_batch(model, tok, freeze, qs2, adapter_k=shared_id,
                                         max_new_tokens=args.max_new_tokens, batch_size=12)
                row.append(round(float(np.mean([gold_match(a, g) for a, g in zip(outs, g2)])), 4))
            forgetting.append(row)
            shared_stages.append({'stage': s, 'slice': s, 'train_s': stt['train_s'],
                                  'wall_s': round(time.time() - ts, 2),
                                  'first_batch_loss': stt['first_batch_loss'],
                                  'final_batch_loss': stt['final_batch_loss'],
                                  'acc_after_stage': row})
            print(f'[s12] SHARED stage {s+1}/{K} (slice {s}): train={stt["train_s"]:.1f}s acc_per_slice={row}', flush=True)
        shared_ans, _ = generate_batch(model, tok, freeze, unk_qs, adapter_k=shared_id,
                                       max_new_tokens=args.max_new_tokens, batch_size=12)
        shared_corr = [gold_match(a, g) for a, g in zip(shared_ans, unk_gold)]
        shared_out = {'rank': shared_rank, 'params': shared_params, 'n_stages': K,
                      'total_train_s': round(sum(x['train_s'] for x in shared_stages), 2),
                      'total_wall_s': round(time.time() - t_sh, 2),
                      'stages': shared_stages,
                      'forgetting_matrix_rows_stage_cols_slice': forgetting,
                      'final_acc_all': acc_ci(shared_corr),
                      'final_per_slice_acc': [round(float(np.mean(np.array(shared_corr)[true_slices == s])), 4) for s in range(K)],
                      'last_slice_acc': forgetting[-1][-1] if forgetting else None,
                      'first_slice_acc_final': forgetting[-1][0] if forgetting else None,
                      'answers': shared_ans, 'correct': shared_corr}
        print(f'[s12] SHARED final: acc={np.mean(shared_corr):.3f} '
              f'per-slice={shared_out["final_per_slice_acc"]} train_total={shared_out["total_train_s"]}s', flush=True)

    # ---------------- speed benchmark ----------------
    speed_out = {}
    if not args.skip_speed:
        nq = min(args.speed_queries, n_tu)
        sidx = list(range(nq))
        # warmup
        generate_batch(model, tok, freeze, [unk_qs[0]], adapter_k=-1, max_new_tokens=args.max_new_tokens, batch_size=1)
        generate_batch(model, tok, freeze, [unk_qs[0]], adapter_k=int(true_slices[0]), max_new_tokens=args.max_new_tokens, batch_size=1)
        embed_texts(model, tok, [unk_qs[0]], kinds=(primary_kind,))
        def sync(): torch.cuda.synchronize()
        methods = ['base_gen_only', 'base_gate_path', 'freeze_probe_adapter']
        if st is not None:
            methods += ['rag_minilm_top1', 'rag_minilm_top4', 'rag_internal_vec_top1']
        res_ms = {m: [] for m in methods}
        sp_corr = {m: 0 for m in methods}
        rng4 = np.random.default_rng(args.seed + 5)
        t_sp = time.time()
        for rep in range(args.speed_repeats):
            for i in sidx:
                for m in rng4.permutation(methods):
                    sync(); t = time.perf_counter()
                    if m == 'base_gen_only':
                        ans_ = generate_batch(model, tok, freeze, [unk_qs[i]], adapter_k=-1,
                                              max_new_tokens=args.max_new_tokens, batch_size=1)[0]
                        ans = ans_[0]
                    elif m == 'base_gate_path':
                        _ = embed_texts(model, tok, [unk_qs[i]], kinds=(primary_kind,))
                        ans_ = generate_batch(model, tok, freeze, [unk_qs[i]], adapter_k=-1,
                                              max_new_tokens=args.max_new_tokens, batch_size=1)[0]
                        ans = ans_[0]
                    elif m == 'freeze_probe_adapter':
                        qe = embed_texts(model, tok, [unk_qs[i]], kinds=(primary_kind,))[primary_kind][0:1]
                        rt = int(router_scores(qe, slice_keys[primary_kind])[0].argmax())
                        # scoring gate (probe itself takes negligible time; include router+embedding)
                        ans_ = generate_batch(model, tok, freeze, [unk_qs[i]], adapter_k=rt,
                                              max_new_tokens=args.max_new_tokens, batch_size=1)[0]
                        ans = ans_[0]
                    elif m.startswith('rag_minilm'):
                        kk = 1 if m.endswith('top1') else 4
                        qe = st.encode([unk_qs[i]], convert_to_numpy=True, normalize_embeddings=True,
                                       show_progress_bar=False).astype(np.float32)[0]
                        sims = mini_embeddings @ qe
                        top = np.argsort(-sims)[:kk]
                        ctx = "\n\n".join(chunks[j] for j in top)
                        ans_ = generate_batch(model, tok, freeze, [unk_qs[i]], adapter_k=-1, contexts=[ctx],
                                              max_new_tokens=args.max_new_tokens, batch_size=1)[0]
                        ans = ans_[0]
                    else:
                        qe = E_unk[primary_kind][i:i + 1]
                        idxs, _ = build_internal_vector_rag(qe, E_chunks, chunks, maxk=1)
                        ctx = "\n\n".join(chunks[j] for j in idxs[0])
                        ans_ = generate_batch(model, tok, freeze, [unk_qs[i]], adapter_k=-1, contexts=[ctx],
                                              max_new_tokens=args.max_new_tokens, batch_size=1)[0]
                        ans = ans_[0]
                    sync(); dt = (time.perf_counter() - t) * 1000.0
                    res_ms[m].append(dt)
                    if gold_match(ans, unk_gold[i]):
                        sp_corr[m] += 1
        speed_out = {'n_queries': nq, 'repeats': args.speed_repeats, 'elapsed_s': round(time.time() - t_sp, 1)}
        for m in methods:
            a = np.asarray(res_ms[m], dtype=float)
            speed_out[m] = {'mean_ms': round(float(a.mean()), 3), 'median_ms': round(float(np.median(a)), 3),
                            'p95_ms': round(float(np.percentile(a, 95)), 3),
                            'speed_check_acc': round(sp_corr[m] / (nq * args.speed_repeats), 4)}
        print('[s12] SPEED single-query (ms):', {m: (speed_out[m]['mean_ms'], speed_out[m]['speed_check_acc']) for m in methods}, flush=True)
    else:
        E_chunks = None

    # ---------------- storage / cost ----------------
    n_chunks = len(chunks)
    n_key_vecs = len(flat_train_qs)
    frozen_vec_bytes_fp16 = int(n_key_vecs * D * 2)
    frozen_vec_bytes_fp32 = int(n_key_vecs * D * 4)
    chunk_vec_bytes_fp16 = int(n_chunks * D * 2)
    total_adapter_params = K * slice_params
    frozen_raw_tokens = 0
    for sl in slices:
        for ex in sl['train']:
            frozen_raw_tokens += len(tok.encode(ex['q'] + ' ' + str(ex['a']), add_special_tokens=False))
    storage = {
        'base_params': base_params, 'slice_adapter_params': slice_params,
        'total_adapter_params': total_adapter_params,
        'active_params_start': base_params, 'active_params_end': base_params + total_adapter_params,
        'active_growth_pct': round(100.0 * total_adapter_params / base_params, 5),
        'slice_adapter_mb_fp32': round(slice_params * 4 / 1e6, 3),
        'slice_adapter_mb_fp16': round(slice_params * 2 / 1e6, 3),
        'all_adapters_mb_fp32': round(total_adapter_params * 4 / 1e6, 3),
        'all_adapters_mb_fp16': round(total_adapter_params * 2 / 1e6, 3),
        'frozen_key_vectors': n_key_vecs, 'key_dim': D,
        'frozen_vectors_mb_fp32': round(frozen_vec_bytes_fp32 / 1e6, 3),
        'frozen_vectors_mb_fp16': round(frozen_vec_bytes_fp16 / 1e6, 3),
        'frozen_fact_chunk_vectors': n_chunks,
        'frozen_fact_chunk_vectors_mb_fp16': round(chunk_vec_bytes_fp16 / 1e6, 3),
        'frozen_raw_train_tokens': int(frozen_raw_tokens),
        'frozen_raw_text_mb': round(frozen_raw_tokens * 2 / 1e6, 3),
        'centroids_mb_fp16': round(K * D * 2 / 1e6, 4),
    }
    if not args.skip_rag:
        mb = rag_out['mini_build']
        storage['rag_minilm_index_mb_fp32'] = round((mb['embedding_bytes_fp32'] + mb['chunk_text_bytes']) / 1e6, 3)
        storage['rag_minilm_index_mb_fp16'] = round((mb['embedding_bytes_fp16'] + mb['chunk_text_bytes']) / 1e6, 3)
        storage['rag_minilm_full_system_mb'] = round((mb['embedding_bytes_fp32'] + mb['chunk_text_bytes'] + mb['embedder_bytes_fp32']) / 1e6, 3)
        storage['rag_internal_vec_index_mb_fp16'] = round((rag_out['internal_vec_build']['embedding_bytes_fp16'] + mb['chunk_text_bytes']) / 1e6, 3)

    defrost_total_s = sum(st['total_s'] for st in defrost_stats.values())
    defrost_wall_total_s = sum(st.get('wall_s', st['total_s']) for st in defrost_stats.values())
    freeze_build_s = emb_time + defrost_total_s
    cost = {'freeze_embed_slices_s': round(emb_time, 2), 'freeze_defrost_train_total_s': round(defrost_total_s, 2),
            'freeze_defrost_wall_total_s': round(defrost_wall_total_s, 2),
            'freeze_build_total_s': round(freeze_build_s, 2),
            'defrost_per_slice': {str(k): {'total_s': v['total_s'], 'wall_s': v.get('wall_s'),
                                           'first_batch_loss': v['first_batch_loss'],
                                           'final_batch_loss': v['final_batch_loss'],
                                           'epoch_losses': v['epoch_losses']} for k, v in sorted(defrost_stats.items())}}
    if not args.skip_rag:
        rag_build_s = rag_out['mini_build']['build_total_s']
        cost['rag_minilm_build_s'] = rag_build_s
        cost['freeze_minus_rag_build_s'] = round(freeze_build_s - rag_build_s, 2)
        if speed_out:
            def get_ms(m):
                return speed_out[m]['mean_ms'] if m in speed_out else None
            b = get_ms('base_gate_path'); bgen = get_ms('base_gen_only'); f = get_ms('freeze_probe_adapter'); r1 = get_ms('rag_minilm_top1'); r4 = get_ms('rag_minilm_top4')
            cost.update({'base_ms': b, 'base_gen_only_ms': bgen, 'freeze_probe_adapter_ms': f, 'rag_minilm_top1_ms': r1, 'rag_minilm_top4_ms': r4})
            if f is not None and r1 is not None:
                saving = (r1 - f) / 1000.0
                cost['per_query_saving_vs_rag_top1_ms'] = round(r1 - f, 3)
                if saving > 0:
                    be = max(0.0, freeze_build_s - rag_build_s) / saving
                    cost['break_even_queries_vs_rag_top1'] = int(math.ceil(be))
                    for Q in (100_000, 1_000_000, 10_000_000):
                        fh = (freeze_build_s + Q * f / 1000.0) / 3600.0
                        rh = (rag_build_s + Q * r1 / 1000.0) / 3600.0
                        cost[f'total_gpu_hours_{Q}'] = {'freeze': round(fh, 2), 'rag_minilm_top1': round(rh, 2),
                                                        'saving_h': round(rh - fh, 2)}
                else:
                    cost['break_even_queries_vs_rag_top1'] = None
                    cost['note'] = 'Freeze not faster per query in this run'

    # ---------------- Freeze-data removal check ----------------
    n_train_pairs_list = [len(sl['train']) for sl in slices]
    key_mat_ckpt = np.concatenate(slice_keys[primary_kind], 0).astype(np.float16)
    sample_n = min(12, n_tu)
    stride = max(1, n_tu // sample_n)
    sample_idx = list(range(0, n_tu, stride))[:sample_n]
    slice_keys.clear()
    for sl in slices:
        sl['train'] = []
        sl['chunks'] = []
    chunks = []
    E_chunks = None; E_train = None; flat_train_qs = []
    rem_ans = [None] * len(sample_idx)
    by_slice = {}
    for j, i in enumerate(sample_idx):
        by_slice.setdefault(int(true_slices[i]), []).append((j, i))
    for s_id, pairs in sorted(by_slice.items()):
        outs, _ = generate_batch(model, tok, freeze, [unk_qs[i] for _, i in pairs], adapter_k=s_id,
                                 max_new_tokens=args.max_new_tokens, batch_size=12)
        for (j, i), a in zip(pairs, outs):
            rem_ans[j] = a
    rem_corr = [gold_match(rem_ans[j], unk_gold[i]) for j, i in enumerate(sample_idx)]
    identical = [bool(str(rem_ans[j]).strip() == str(post_oracle_ans[i]).strip()) for j, i in enumerate(sample_idx)]
    removal_out = {'n_queries': len(sample_idx), 'indices': [int(i) for i in sample_idx],
                   'acc_after_freeze_data_removed': acc_ci(rem_corr),
                   'answers_identical_to_post_oracle': int(sum(identical)),
                   'answers': rem_ans,
                   'note': 'slice train data, chunk texts and frozen key vectors cleared; generation uses only the base model + defrosted internal adapters; no gate/router/retrieval'}
    print(f'[s12] REMOVAL CHECK (Freeze data cleared): acc={np.mean(rem_corr):.3f} '
          f'identical_to_post_oracle={sum(identical)}/{len(sample_idx)}', flush=True)
    base_hash_end = base_checksum(model)
    base_weights_unchanged = bool(base_hash_end == base_hash_start)
    print(f'[s12] BASE WEIGHTS CHECK: unchanged={base_weights_unchanged} sha256={base_hash_end[:16]}', flush=True)

    # ---------------- assemble output ----------------
    out = {
        'args': vars(args), 'model': args.model, 'gpu': torch.cuda.get_device_name(0),
        'torch': torch.__version__, 'd_model': D, 'base_params': base_params,
        'layer_idxs': layer_idxs, 'rank': args.rank, 'n_slices': K,
        'base_weights': {'sha256_start': base_hash_start, 'sha256_end': base_hash_end,
                         'unchanged': base_weights_unchanged,
                         'trainable_params_initial': trainable_initial},
        'data': {'n_entities_per_slice': args.n_entities, 'n_eval_per_slice': args.n_eval_per_slice,
                 'n_test_unknown': n_tu, 'n_cal_unknown': n_cu, 'n_known_curated': len(known_qs),
                 'known_base_correct_pool': len(corr_idx), 'n_gate_cal_known': n_ck, 'n_gate_test_known': n_tk,
                 'slices': [{'slice': sl['slice'], 'prefix': sl['prefix'], 'kind': sl['kind'],
                             'n_facts': len(sl['facts']), 'n_train_pairs': n_train_pairs_list[i],
                             'n_eval': len(sl['eval'])} for i, sl in enumerate(slices)]},
        'base': {'known_curated_acc': acc_ci(known_corr), 'unknown_eval_acc': acc_ci(unk_corr),
                 'test_known_acc': acc_ci(base_k_corr),
                 'examples': {'unknown': [{'q': unk_qs[i], 'gold': unk_gold[i], 'ans': unk_ans[i],
                                           'correct': bool(unk_corr[i])} for i in range(min(8, n_tu))]}},
        'gate': {'selected': best_name, 'threshold': 0.5,
                 'test': gate_test_metrics,
                 'variants': {k: {kk: vv for kk, vv in v.items() if kk != 'prob_test'} for k, v in gate_variants.items()},
                 'predicted_unknown': {'test_known': gate_prob_known.tolist(), 'test_unknown': gate_prob_unk.tolist()}},
        'router': {'primary': primary_kind, 'accuracy': round(route_acc, 4),
                   'per_slice': [round(float(np.mean(routes[true_slices == s] == s)), 4) for s in range(K)],
                   'ablations': router_out, 'open_set': open_set, 'routes': routes.tolist()},
        'defrost': {'stream_events': events, 'extra_defrosts': extra_defrost,
                    'per_slice': {str(k): v for k, v in defrost_stats.items()},
                    'total_train_s': round(defrost_total_s, 2),
                    'base_weights_unchanged': base_weights_unchanged},
        'stream': {'records': stream_records, 'summary': stream_summary},
        'post_defrost': post,
        'shared_weight_baseline': shared_out,
        'removal_check': removal_out,
        'contrasts': {
            'post_oracle_minus_base': paired_acc_contrast(post_oracle_corr, unk_corr, label='post_oracle-base'),
            'post_router_minus_base': paired_acc_contrast(post_router_corr, unk_corr, label='post_router-base'),
            'post_oracle_minus_wrong': paired_acc_contrast(post_oracle_corr, wrong_corr, label='post_oracle-wrong'),
            'post_oracle_minus_random': paired_acc_contrast(post_oracle_corr, rand_corr, label='post_oracle-random'),
        },
        'rag': {k: ({kk: vv for kk, vv in v.items() if kk not in ('answers', 'correct')} | {'correct': v['correct']})
                for k, v in rag_out.items() if isinstance(v, dict) and 'acc' in v} | {
            'build': rag_out.get('mini_build'), 'internal_vec_build': rag_out.get('internal_vec_build')},
        'speed': speed_out, 'storage': storage, 'cost': cost,
        'total_elapsed_s': round(time.time() - t_all, 1),
    }
    if shared_out:
        out['contrasts']['shared_minus_post_oracle'] = paired_acc_contrast(
            shared_out['correct'], post_oracle_corr, label='shared_sequential-post_oracle')
    # add rag contrasts
    if not args.skip_rag:
        for name in ('minilm_top1', 'minilm_top4', 'internal_vec_top1', 'internal_vec_top4'):
            key = name if name.startswith('internal') else name
            if key in rag_out:
                c = rag_out[key]['correct']
                out['contrasts'][f'post_oracle_minus_{name}'] = paired_acc_contrast(post_oracle_corr, c, label=f'post_oracle-{name}')
                out['contrasts'][f'rag_{name}_minus_base'] = paired_acc_contrast(c, unk_corr, label=f'{name}-base')
    # compact rag output in json (keep per-query correctness but not all long answers)
    if isinstance(out.get('rag'), dict):
        for k in list(out['rag'].keys()):
            v = out['rag'][k]
            if isinstance(v, dict):
                v.pop('answers', None)
    out_path = os.path.join(args.out_dir, f's12_{args.tag}.json')
    json.dump(out, open(out_path, 'w'), indent=1)
    # save records npz + adapter checkpoint
    npz = {
        'unk_q': np.array(unk_qs, dtype=object), 'unk_gold': np.array(unk_gold, dtype=object),
        'unk_slice': true_slices, 'base_correct': np.array(unk_corr),
        'base_ans': np.array(unk_ans, dtype=object),
        'gate_prob_known': gate_prob_known, 'gate_prob_unk': gate_prob_unk,
        'routes': routes, 'post_oracle_correct': np.array(post_oracle_corr),
        'post_router_correct': np.array(post_router_corr),
        'wrong_correct': np.array(wrong_corr), 'random_correct': np.array(rand_corr),
        'merged_correct': np.array(merged_corr),
        'test_known_idx': np.array(test_known_idx), 'cal_known_idx': np.array(cal_known_idx),
    }
    if not args.skip_rag:
        for name in ('minilm_top1', 'minilm_top4', 'internal_vec_top1', 'internal_vec_top4'):
            if name in rag_out:
                npz[f'rag_{name}_correct'] = np.array(rag_out[name]['correct'])
    if shared_out:
        npz['shared_correct'] = np.array(shared_out['correct'])
    np.savez_compressed(os.path.join(args.out_dir, f's12_{args.tag}_records.npz'), **npz)
    ckpt = {}
    for k in sorted(freeze.adapters.keys()):
        for l in layer_idxs:
            A, B = freeze.adapters[k][l]
            ckpt[f'A_{k}_{l}'] = A.detach().cpu().half()
            ckpt[f'B_{k}_{l}'] = B.detach().cpu().half()
    ckpt['slice_keys_in_mean'] = torch.from_numpy(key_mat_ckpt)
    torch.save(ckpt, os.path.join(args.out_dir, f's12_{args.tag}_state.pt'))
    print(f'[s12] SAVED {out_path} total_elapsed={time.time()-t_all:.1f}s', flush=True)


if __name__ == '__main__':
    main()
