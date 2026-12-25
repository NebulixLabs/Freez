"""Task runners for Exp24 stage 2 (QA gate, math, code, routing, retention).
Supports resumable per-method caching via a shared JSON `cache` dict + `save` callback."""
import json, time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score

from if_data import gold_match
from if_lib import embed_texts, router_scores
from if_eval import bin_metrics, paired_acc_contrast, acc_ci
from s13_lib import (qa_msgs, trivia_match, gen_messages, gsm_msgs, gsm_train_msgs,
                     extract_answer_number, num_eq, mbpp_msgs, mbpp_train_msgs,
                     test_mbpp, he_msgs, test_humaneval, train_internal_adapter)


def cv_probe(X, y, seed=5, folds=5, Cs=(0.01, 0.1, 1.0, 10.0)):
    X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=int)
    n_pos = int((y == 1).sum()); n_neg = int((y == 0).sum())
    n_splits = min(folds, n_pos, n_neg)
    if n_splits < 2:
        # degenerate tiny-sample case (smoke tests only): no meaningful CV possible
        m = {'n': int(len(y)), 'tp': 0, 'fn': 0, 'tn': 0, 'fp': 0, 'accuracy': 0.5,
             'balanced_accuracy': 0.5, 'tpr_unknown_detected': 0.5, 'tnr_known_left_to_base': 0.5,
             'false_positive_rate_known': 0.5, 'false_negative_rate_unknown': 0.5, 'auroc': None,
             'folds': 0, 'chosen_C': [], 'oof_prob': [0.5] * len(y), 'degenerate': True}
        return m
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y)); chosen = []
    for tr, te in skf.split(X, y):
        p_tr = int((y[tr] == 1).sum()); n_tr = int((y[tr] == 0).sum())
        inner_k = min(4, p_tr, n_tr)
        best = None
        for C in Cs:
            pipe = make_pipeline(StandardScaler(with_mean=False),
                                 LogisticRegression(C=C, max_iter=5000, solver='lbfgs'))
            if inner_k >= 2:
                inner = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=seed + 1)
                sc = cross_val_score(pipe, X[tr], y[tr], cv=inner, scoring='balanced_accuracy').mean()
            else:
                sc = 0.0
            if best is None or sc > best[0] + 1e-9:
                best = (float(sc), C, pipe)
        _, C, pipe = best
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
        chosen.append(C)
    m = bin_metrics(y, oof)
    m['auroc'] = round(float(roc_auc_score(y, oof)), 4) if len(set(y.tolist())) > 1 else None
    m['folds'] = int(n_splits); m['chosen_C'] = chosen
    m['oof_prob'] = [round(float(x), 5) for x in oof]
    return m


def _probe_wrap(X, y, seed):
    m = cv_probe(X, y, seed=seed + 5)
    m['accuracy'] = round(float(m['accuracy']), 4)
    return m


# ============================== 1. real QA + gate ==============================
def run_qa_task(model, tok, freeze, args, qa_main, qa_ret, known, cache=None, save=None, cache_key='qa'):
    if cache is not None and cache_key in cache:
        print(f'[s13] QA loaded from cache ({cache_key})', flush=True)
        return cache[cache_key]
    t0 = time.time()
    qs = [x['q'] for x in qa_main]
    msgs = [qa_msgs(q) for q in qs]
    ans, lp, gen_s = gen_messages(model, tok, freeze, msgs, adapter_k=-1,
                                  max_new_tokens=args.qa_max_new, batch_size=16, need_logprob=True)
    corr = [bool(trivia_match(a, x['aliases'])) for a, x in zip(ans, qa_main)]
    base_acc = acc_ci(corr)
    print(f'[s13] QA base: n={len(qs)} acc={base_acc["accuracy"]:.3f} '
          f'({base_acc["correct"]}/{len(qs)}) gen={gen_s:.1f}s', flush=True)
    for i in range(min(3, len(qs))):
        print(f'  QA ex {i}: Q={qs[i]!r} gold={qa_main[i]["answer"]!r} pred={ans[i]!r} ok={corr[i]}', flush=True)

    kinds = ('in_mean', 'l12_mean', 'final_mean')
    E = embed_texts(model, tok, qs, kinds=kinds)
    y = np.array([0 if c else 1 for c in corr], dtype=int)  # 1 = base does not know -> Freeze
    conf = np.asarray(lp, dtype=float)[:, None] * 2.0
    variants = {}
    variants['confidence_only'] = _probe_wrap(conf, y, args.seed)
    for kind in kinds:
        variants[f'probe_{kind}'] = _probe_wrap(E[kind], y, args.seed)
        variants[f'probe_{kind}_plus_conf'] = _probe_wrap(np.concatenate([E[kind], conf], axis=1), y, args.seed)
    best_name = max(variants.keys(), key=lambda k: (variants[k]['balanced_accuracy'], variants[k]['auroc'] or 0))
    print(f'[s13] QA GATE (5-fold OOF; base-wrong=unknown): n={len(y)} base_wrong={(y == 1).sum()} base_right={(y == 0).sum()}', flush=True)
    for k, v in variants.items():
        print(f'  {k:26s} acc={v["accuracy"]:.3f} bal={v["balanced_accuracy"]:.3f} AUROC={v["auroc"]} '
              f'TPR_wrong={v["tpr_unknown_detected"]:.3f} TNR_right={v["tnr_known_left_to_base"]:.3f}', flush=True)
    print(f'[s13] QA GATE selected={best_name}', flush=True)
    out = {
        'base': {'acc': base_acc, 'gen_s': round(gen_s, 2), 'answers': ans, 'correct': corr,
                 'mean_logprob': [round(float(x), 4) for x in lp]},
        'gate': {'selected': best_name, 'label_def': 'y=1 means base answer wrong (Freeze needed); y=0 base right',
                 'n': int(len(y)), 'n_unknown': int((y == 1).sum()), 'n_known': int((y == 0).sum()),
                 'selected_metrics': {k: v for k, v in variants[best_name].items() if k != 'oof_prob'},
                 'variants': {k: {kk: vv for kk, vv in v.items() if kk != 'oof_prob'} for k, v in variants.items()},
                 'oof_prob': {k: v['oof_prob'] for k, v in variants.items()}},
        'elapsed_s': round(time.time() - t0, 1),
    }
    if cache is not None:
        cache[cache_key] = out
        if save:
            save()
    return out


# ============================== 2. GSM8K reasoning ==============================
def run_math_task(model, tok, freeze, args, gsm_train, gsm_eval, st, adapter_k=0,
                  cache=None, save=None, adapter_load_path=None, adapter_save_path=None):
    t0 = time.time()
    mc = cache.setdefault('math', {}) if cache is not None else {}
    ev_msgs = [gsm_msgs(x['q']) for x in gsm_eval]
    gold = [x['gold'] for x in gsm_eval]

    def eval_method(adapter, msgs_list, batch_size, label, key):
        if key in mc:
            r = mc[key]
            print(f'[s13] MATH {label}: loaded cached acc={r["acc"]["accuracy"]:.3f} ({r["acc"]["correct"]}/{r["acc"]["n"]})', flush=True)
            return r, r['correct']
        ts = time.time()
        ans, gen_s = gen_messages(model, tok, freeze, msgs_list, adapter_k=adapter,
                                  max_new_tokens=args.gsm_max_new, batch_size=batch_size)
        corr = [bool(num_eq(extract_answer_number(a), g)) for a, g in zip(ans, gold)]
        print(f'[s13] MATH {label}: acc={np.mean(corr):.3f} ({sum(corr)}/{len(corr)}) gen={gen_s:.1f}s', flush=True)
        r = {'acc': acc_ci(corr), 'answers': ans, 'correct': corr, 'gen_s': round(gen_s, 2),
             'ms_per_q': round(1000.0 * gen_s / max(1, len(msgs_list)), 2)}
        mc[key] = r
        if save:
            save()
        return r, corr

    base_res, base_corr = eval_method(-1, ev_msgs, args.gsm_batch, 'base_cot', 'base_cot')

    # ---- defrost math adapter ----
    train_msgs = [gsm_train_msgs(x['q'], x['solution']) for x in gsm_train]
    train_stats = train_internal_adapter(model, tok, freeze, adapter_k, train_msgs,
                                         epochs=args.gsm_epochs, lr=args.gsm_lr,
                                         batch_size=args.gsm_batch, max_len=args.gsm_max_len,
                                         grad_accum=args.gsm_accum, seed=args.seed,
                                         log_prefix='[math]', log_every=40,
                                         load_path=adapter_load_path, save_path=adapter_save_path)
    train_stats = mc.get('train_stats', train_stats)
    mc['train_stats'] = train_stats
    if save:
        save()
    ad_res, ad_corr = eval_method(adapter_k, ev_msgs, args.gsm_batch, 'math_adapter_cot', 'math_adapter_cot')

    out = {'n_train': len(gsm_train), 'n_eval': len(gsm_eval), 'train_stats': train_stats,
           'base_cot': base_res, 'math_adapter_cot': ad_res, 'contrasts': {}}
    out['contrasts']['adapter_minus_base'] = paired_acc_contrast(ad_corr, base_corr, label='math_adapter-base')

    if st is not None and not args.skip_rag:
        tr_q = [x['q'] for x in gsm_train]; ev_q = [x['q'] for x in gsm_eval]
        t_emb = time.time()
        tr_emb = st.encode(tr_q, batch_size=128, convert_to_numpy=True, normalize_embeddings=True,
                           show_progress_bar=False).astype(np.float32)
        ev_emb = st.encode(ev_q, batch_size=128, convert_to_numpy=True, normalize_embeddings=True,
                           show_progress_bar=False).astype(np.float32)
        sims = ev_emb @ tr_emb.T
        kk = min(args.gsm_rag_k, len(gsm_train))
        top_idx = np.argsort(-sims, axis=1)[:, :kk]
        rag_msgs = []
        for i in range(len(gsm_eval)):
            exs = [{'q': gsm_train[j]['q'], 'solution': gsm_train[j]['solution']} for j in top_idx[i]]
            rag_msgs.append(gsm_msgs(gsm_eval[i]['q'], rag_examples=exs))
        rag_key = f'rag_top{kk}'
        rag_res, rag_corr = eval_method(-1, rag_msgs, max(2, args.gsm_batch // 2), rag_key, rag_key)
        rag_res['retrieval_encode_s'] = round(time.time() - t_emb, 2)
        out[rag_key] = rag_res
        out['contrasts'][f'rag_top{kk}_minus_base'] = paired_acc_contrast(rag_corr, base_corr, label=f'rag_top{kk}-base')
        out['contrasts'][f'adapter_minus_rag_top{kk}'] = paired_acc_contrast(ad_corr, rag_corr, label=f'math_adapter-rag_top{kk}')
        if not args.skip_math_rag_combo:
            combo_res, combo_corr = eval_method(adapter_k, rag_msgs, max(2, args.gsm_batch // 2),
                                                f'adapter_plus_rag_top{kk}', 'adapter_plus_rag')
            out['adapter_plus_rag'] = combo_res
            out['contrasts'][f'adapter_plus_rag_minus_base'] = paired_acc_contrast(combo_corr, base_corr, label='adapter_plus_rag-base')
            out['contrasts'][f'adapter_plus_rag_minus_rag'] = paired_acc_contrast(combo_corr, rag_corr, label='adapter_plus_rag-rag')
            out['contrasts'][f'adapter_plus_rag_minus_adapter'] = paired_acc_contrast(combo_corr, ad_corr, label='adapter_plus_rag-adapter')
    out['elapsed_s'] = round(time.time() - t0, 1)
    if cache is not None:
        cache['math_out'] = out
        if save:
            save()
    return out


# ============================== 3. MBPP / HumanEval coding ==============================
def run_code_task(model, tok, freeze, args, mbpp_pool, mbpp_eval, he_items, st, adapter_k=1,
                  cache=None, save=None, adapter_load_path=None, adapter_save_path=None,
                  scratch=None):
    t0 = time.time()
    cc = cache.setdefault('code', {}) if cache is not None else {}

    def eval_code(adapter, msgs_list, items, batch_size, label, key, mode='mbpp', max_new=None):
        if key in cc:
            r = cc[key]
            print(f'[s13] CODE {label}: loaded cached pass@1={r["acc"]["accuracy"]:.3f} ({r["acc"]["correct"]}/{r["acc"]["n"]})', flush=True)
            return r, r['correct']
        ts = time.time()
        ans, gen_s = gen_messages(model, tok, freeze, msgs_list, adapter_k=adapter,
                                  max_new_tokens=max_new or args.code_max_new, batch_size=batch_size)
        passed = []; errs = []
        for a, it in zip(ans, items):
            if mode == 'mbpp':
                ok, err, _ = test_mbpp(a, it, timeout=args.code_timeout)
            else:
                ok, err, _ = test_humaneval(a, it, timeout=args.code_timeout)
            passed.append(bool(ok)); errs.append(err[:160])
        print(f'[s13] CODE {label}: pass@1={np.mean(passed):.3f} ({sum(passed)}/{len(passed)}) '
              f'gen={gen_s:.1f}s total={time.time()-ts:.1f}s', flush=True)
        r = {'acc': acc_ci(passed), 'answers': ans, 'correct': passed, 'errors': errs,
             'gen_s': round(gen_s, 2), 'wall_s': round(time.time() - ts, 2)}
        cc[key] = r
        if save:
            save()
        return r, passed

    ev_msgs = [mbpp_msgs(x['text'], x['name']) for x in mbpp_eval]
    base_res, base_corr = eval_code(-1, ev_msgs, mbpp_eval, 8, 'mbpp_base_zs', 'base_zs')

    train_msgs = [mbpp_train_msgs(x['text'], x['name'], x['code']) for x in mbpp_pool]
    train_stats = train_internal_adapter(model, tok, freeze, adapter_k, train_msgs,
                                         epochs=args.code_epochs, lr=args.code_lr,
                                         batch_size=args.code_batch, max_len=args.code_max_len,
                                         grad_accum=args.code_accum, seed=args.seed,
                                         log_prefix='[code]', log_every=30,
                                         load_path=adapter_load_path, save_path=adapter_save_path)
    train_stats = cc.get('train_stats', train_stats)
    cc['train_stats'] = train_stats
    if save:
        save()
    ad_res, ad_corr = eval_code(adapter_k, ev_msgs, mbpp_eval, 8, 'mbpp_code_adapter_zs', 'code_adapter_zs')

    out = {'n_train': len(mbpp_pool), 'n_eval': len(mbpp_eval), 'train_stats': train_stats,
           'base_zs': base_res, 'code_adapter_zs': ad_res, 'contrasts': {}}
    out['contrasts']['adapter_minus_base'] = paired_acc_contrast(ad_corr, base_corr, label='code_adapter-base')

    if st is not None and not args.skip_rag:
        pool_txt = [x['text'] for x in mbpp_pool]; ev_txt = [x['text'] for x in mbpp_eval]
        t_emb = time.time()
        pool_emb = st.encode(pool_txt, batch_size=128, convert_to_numpy=True, normalize_embeddings=True,
                             show_progress_bar=False).astype(np.float32)
        ev_emb = st.encode(ev_txt, batch_size=128, convert_to_numpy=True, normalize_embeddings=True,
                           show_progress_bar=False).astype(np.float32)
        sims = ev_emb @ pool_emb.T
        kk = min(args.code_rag_k, len(mbpp_pool))
        top_idx = np.argsort(-sims, axis=1)[:, :kk]
        rag_msgs = []
        for i, it in enumerate(mbpp_eval):
            exs = [{'prompt': mbpp_pool[j]['prompt'], 'code': mbpp_pool[j]['code']} for j in top_idx[i]]
            rag_msgs.append(mbpp_msgs(it['text'], it['name'], rag_examples=exs))
        rag_key = f'rag_top{kk}'
        rag_res, rag_corr = eval_code(-1, rag_msgs, mbpp_eval, 4, f'mbpp_{rag_key}', rag_key)
        rag_res['retrieval_encode_s'] = round(time.time() - t_emb, 2)
        out[rag_key] = rag_res
        out['contrasts'][f'rag_top{kk}_minus_base'] = paired_acc_contrast(rag_corr, base_corr, label=f'rag_top{kk}-base')
        out['contrasts'][f'adapter_minus_rag_top{kk}'] = paired_acc_contrast(ad_corr, rag_corr, label=f'code_adapter-rag_top{kk}')
        if not args.skip_code_rag_combo:
            combo_res, combo_corr = eval_code(adapter_k, rag_msgs, mbpp_eval, 4,
                                              f'mbpp_adapter_plus_{rag_key}', 'adapter_plus_rag')
            out['adapter_plus_rag'] = combo_res
            out['contrasts'][f'adapter_plus_rag_minus_base'] = paired_acc_contrast(combo_corr, base_corr, label='adapter_plus_rag-base')
            out['contrasts'][f'adapter_plus_rag_minus_rag'] = paired_acc_contrast(combo_corr, rag_corr, label='adapter_plus_rag-rag')
            out['contrasts'][f'adapter_plus_rag_minus_adapter'] = paired_acc_contrast(combo_corr, ad_corr, label='adapter_plus_rag-adapter')

    if he_items and not args.skip_he:
        he_msgs_list = [he_msgs(x['prompt']) for x in he_items]
        he_base, he_base_corr = eval_code(-1, he_msgs_list, he_items, 4, 'humaneval_base_zs', 'he_base_zs', mode='he')
        he_ad, he_ad_corr = eval_code(adapter_k, he_msgs_list, he_items, 4, 'humaneval_code_adapter_zs', 'he_code_adapter_zs', mode='he')
        out['humaneval_base_zs'] = he_base; out['humaneval_code_adapter_zs'] = he_ad
        out['contrasts']['humaneval_adapter_minus_base'] = paired_acc_contrast(he_ad_corr, he_base_corr, label='he_adapter-base')
    out['elapsed_s'] = round(time.time() - t0, 1)
    if cache is not None:
        cache['code_out'] = out
        if save:
            save()
    return out


# ============================== 4. routing + end-to-end + retention ==============================
def _route_eval(model, tok, eval_texts_by_domain, keys_by_domain, kinds=('in_mean', 'l12_mean', 'final_mean')):
    all_texts = []
    for dom in eval_texts_by_domain:
        all_texts.extend(eval_texts_by_domain[dom])
    E_eval = embed_texts(model, tok, all_texts, kinds=kinds)
    key_texts = []
    key_layout = []
    for dom in keys_by_domain:
        key_layout.append((dom, len(key_texts), len(key_texts) + len(keys_by_domain[dom])))
        key_texts.extend(keys_by_domain[dom])
    E_keys = embed_texts(model, tok, key_texts, kinds=kinds)
    res = {}
    slice_names = [nm for nm, _, _ in key_layout]
    K = len(slice_names)
    for kind in kinds:
        slice_keys = [E_keys[kind][a:b] for _, a, b in key_layout]
        domains = list(eval_texts_by_domain.keys())
        routes_by_dom = {}
        off = 0
        for dom in domains:
            n = len(eval_texts_by_domain[dom])
            sc = router_scores(E_eval[kind][off:off + n], slice_keys)
            routes_by_dom[dom] = sc.argmax(1)
            off += n
        per = {}
        all_true, all_pred = [], []
        cm = np.zeros((K, K), dtype=int)
        for dom in domains:
            pred = routes_by_dom[dom]
            if dom not in slice_names:
                per[dom] = None
                continue
            n = len(eval_texts_by_domain[dom])
            true = np.full(n, slice_names.index(dom), dtype=int)
            per[dom] = round(float((pred == true).mean()), 4)
            all_true.extend(true.tolist()); all_pred.extend(pred.tolist())
            for t, p in zip(true, pred):
                cm[t, p] += 1
        acc = round(float((np.array(all_true) == np.array(all_pred)).mean()), 4) if all_true else None
        res[kind] = {'accuracy': acc, 'per_domain': per, 'confusion_true_rows_pred_cols': cm.tolist(),
                     'domains': domains, 'routes': {d: routes_by_dom[d].tolist() for d in domains},
                     'n_keys': {d: len(keys_by_domain[d]) for d in keys_by_domain}}
    return res


def run_routing_retention(model, tok, freeze, args, data, qa_res, math_res, code_res,
                          adapter_math=0, adapter_code=1, cache=None, save=None):
    t0 = time.time()
    rc = cache.setdefault('routing', {}) if cache is not None else {}
    known = data['known']; qa_ret = data['qa_ret']; qa_main = data['qa_main']
    gsm_train, gsm_eval = data['gsm_train'], data['gsm_eval']
    mbpp_pool, mbpp_eval = data['mbpp_pool'], data['mbpp_eval']

    keys_by_domain = {
        'math': [x['q'] for x in gsm_train[:min(200, len(gsm_train))]],
        'code': [x['text'] for x in mbpp_pool],
        'general': [q for q, _ in known] + [x['q'] for x in qa_ret],
    }
    eval_by_domain = {
        'math': [x['q'] for x in gsm_eval],
        'code': [x['text'] for x in mbpp_eval],
        'general': [x['q'] for x in qa_main],
    }
    if 'router' in rc:
        routing = rc['router']; primary_kind = rc['router_primary']
        print(f'[s13] ROUTER 3-way: loaded cached', flush=True)
    else:
        routing = _route_eval(model, tok, eval_by_domain, keys_by_domain)
        primary_kind = 'in_mean'
        rc['router'] = routing; rc['router_primary'] = primary_kind
        if save:
            save()
    print(f'[s13] ROUTER 3-way: ' + ', '.join(f"{k}={v['accuracy']:.3f}" for k, v in routing.items()), flush=True)
    print(f'  in_mean per-domain={routing[primary_kind]["per_domain"]} cm={routing[primary_kind]["confusion_true_rows_pred_cols"]}', flush=True)
    R = routing[primary_kind]['routes']

    def qa_eval(adapter, msgs_list, items, label, key, batch_size=16, mode='single'):
        if key in rc:
            r = rc[key]
            print(f'[s13] QA_RET {label}: loaded cached acc={np.mean(r["correct"]):.3f} ({sum(r["correct"])}/{len(r["correct"])})', flush=True)
            return r, r['correct']
        ts = time.time()
        ans, gen_s = gen_messages(model, tok, freeze, msgs_list, adapter_k=adapter,
                                  max_new_tokens=args.qa_max_new, batch_size=batch_size, mode=mode)
        corr = [bool(trivia_match(a, it['aliases'])) for a, it in zip(ans, items)]
        print(f'[s13] QA_RET {label}: acc={np.mean(corr):.3f} ({sum(corr)}/{len(corr)}) gen={gen_s:.1f}s', flush=True)
        r = {'answers': ans, 'correct': corr, 'gen_s': round(gen_s, 2)}
        rc[key] = r
        if save:
            save()
        return r, corr

    if 'retention' in rc:
        retention = rc['retention']
    else:
        ret_items = [{'q': q, 'aliases': [a], 'group': 'curated_known'} for q, a in known] + \
                    [{'q': x['q'], 'aliases': x['aliases'], 'group': 'trivia_ret', 'answer': x['answer']} for x in qa_ret]
        ret_msgs = [qa_msgs(x['q']) for x in ret_items]
        _, base_ret = qa_eval(-1, ret_msgs, ret_items, 'base', 'ret_base')
        _, math_ret = qa_eval(adapter_math, ret_msgs, ret_items, 'math_adapter_forced', 'ret_math')
        _, code_ret = qa_eval(adapter_code, ret_msgs, ret_items, 'code_adapter_forced', 'ret_code')
        _, sum_ret = qa_eval(-1, ret_msgs, ret_items, 'sum_both_adapters', 'ret_sum', mode='sum')
        ret_route = _route_eval(model, tok, {'general': [x['q'] for x in ret_items]},
                                {kk: keys_by_domain[kk] for kk in ['math', 'code']} |
                                {'general': keys_by_domain['general'] + [x['q'] for x in qa_main]})[primary_kind]['routes']['general']
        routed_ret = []
        for i in range(len(ret_items)):
            r = ret_route[i]
            if r == 0: routed_ret.append(math_ret[i])
            elif r == 1: routed_ret.append(code_ret[i])
            else: routed_ret.append(base_ret[i])
        print(f'[s13] QA_RET routed_3way: acc={np.mean(routed_ret):.3f} ({sum(routed_ret)}/{len(routed_ret)}) '
              f'misroutes_to_skill={(np.array(ret_route) != 2).sum()}', flush=True)
        groups = sorted(set(x['group'] for x in ret_items))
        def by_group(corr):
            return {g: {'acc': acc_ci([c for c, it in zip(corr, ret_items) if it['group'] == g]),
                        'n': sum(1 for it in ret_items if it['group'] == g)} for g in groups}
        retention = {
            'n_items': len(ret_items), 'routed_acc': acc_ci(routed_ret),
            'routed_misroutes_to_skill': int((np.array(ret_route) != 2).sum()),
            'routed_route_counts': {str(k): int((np.array(ret_route) == k).sum()) for k in range(3)},
            'base': {'acc': acc_ci(base_ret), 'by_group': by_group(base_ret)},
            'math_adapter_forced': {'acc': acc_ci(math_ret), 'by_group': by_group(math_ret)},
            'code_adapter_forced': {'acc': acc_ci(code_ret), 'by_group': by_group(code_ret)},
            'sum_both_adapters': {'acc': acc_ci(sum_ret), 'by_group': by_group(sum_ret)},
            'contrasts': {
                'math_forced_minus_base': paired_acc_contrast(math_ret, base_ret, label='math_forced-base'),
                'code_forced_minus_base': paired_acc_contrast(code_ret, base_ret, label='code_forced-base'),
                'sum_minus_base': paired_acc_contrast(sum_ret, base_ret, label='sum-base'),
                'routed_minus_base': paired_acc_contrast(routed_ret, base_ret, label='routed-base'),
            },
        }
        rc['retention'] = retention
        if save:
            save()

    if 'qa_main_forced' in rc:
        qa_math_corr = rc['qa_main_forced']['math']; qa_code_corr = rc['qa_main_forced']['code']
    else:
        qa_main_msgs = [qa_msgs(x['q']) for x in qa_main]
        _, qa_math_corr = qa_eval(adapter_math, qa_main_msgs, qa_main, 'qa_main_math_forced', 'qa_main_math_forced_key')
        _, qa_code_corr = qa_eval(adapter_code, qa_main_msgs, qa_main, 'qa_main_code_forced', 'qa_main_code_forced_key')
        rc['qa_main_forced'] = {'math': qa_math_corr, 'code': qa_code_corr}
        if save:
            save()

    base_math = math_res['base_cot']['correct']; ad_math = math_res['math_adapter_cot']['correct']
    base_code = code_res['base_zs']['correct']; ad_code = code_res['code_adapter_zs']['correct']
    base_qa = qa_res['base']['correct']
    r_math = np.array(R['math']); r_code = np.array(R['code']); r_qa = np.array(R['general'])
    routed_math = [ad_math[i] if r_math[i] == 0 else base_math[i] for i in range(len(base_math))]
    routed_code = [ad_code[i] if r_code[i] == 1 else base_code[i] for i in range(len(base_code))]
    routed_qa = [base_qa[i] if r_qa[i] == 2 else (qa_math_corr[i] if r_qa[i] == 0 else qa_code_corr[i])
                 for i in range(len(base_qa))]
    all_base = list(base_math) + list(base_code) + list(base_qa)
    all_routed = list(routed_math) + list(routed_code) + list(routed_qa)
    e2e = {
        'math': {'base': acc_ci(base_math), 'routed': acc_ci(routed_math),
                 'routed_minus_base': paired_acc_contrast(routed_math, base_math, label='e2e_math'),
                 'base_correct_if_no_route': int(sum(base_math)), 'adapter_correct_if_always': int(sum(ad_math))},
        'code': {'base': acc_ci(base_code), 'routed': acc_ci(routed_code),
                 'routed_minus_base': paired_acc_contrast(routed_code, base_code, label='e2e_code'),
                 'base_correct_if_no_route': int(sum(base_code)), 'adapter_correct_if_always': int(sum(ad_code))},
        'qa_general': {'base': acc_ci(base_qa), 'routed': acc_ci(routed_qa),
                       'routed_minus_base': paired_acc_contrast(routed_qa, base_qa, label='e2e_qa'),
                       'math_forced_acc': round(float(np.mean(qa_math_corr)), 4),
                       'code_forced_acc': round(float(np.mean(qa_code_corr)), 4)},
        'mixed_all': {'n': len(all_base), 'base': acc_ci(all_base), 'routed': acc_ci(all_routed),
                      'routed_minus_base': paired_acc_contrast(all_routed, all_base, label='e2e_mixed')},
    }
    print(f'[s13] E2E routed: math {np.mean(base_math):.3f}->{np.mean(routed_math):.3f} | '
          f'code {np.mean(base_code):.3f}->{np.mean(routed_code):.3f} | '
          f'qa {np.mean(base_qa):.3f}->{np.mean(routed_qa):.3f} | '
          f'mixed {np.mean(all_base):.3f}->{np.mean(all_routed):.3f}', flush=True)
    out = {'router_3way': routing, 'router_primary': primary_kind,
           'retention': retention, 'end_to_end': e2e,
           'elapsed_s': round(time.time() - t0, 1)}
    if cache is not None:
        cache['routing_out'] = out
        if save:
            save()
    return out
