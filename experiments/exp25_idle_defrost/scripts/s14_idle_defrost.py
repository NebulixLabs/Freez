"""Exp25: Latency-free / idle-time defrost on top of internal Freeze (Qwen2.5-0.5B-Instruct, T4).

Stages
  1. Setup: base model + InternalFreeze (Exp24 architecture), synthetic slice QA data,
     fast in_mean gate/router (Exp24's selected probe_in_mean), MiniLM + internal-vec RAG index.
  2. Micro-step timing: preemption granularity for micro_batch in {1,2,4,8} and fp32/fp16 lm_head loss.
  3. Interference test: real slice-0 defrost in a preemptible background worker while short
     queries arrive; latency + GPU-lock wait vs no-training control.
  4. Real-time stream simulation: query arrivals with exponential gaps; queries are served
     immediately (never wait for defrost); unknown slices are enqueued to the idle worker.
     After the stream ends, remaining defrost completes in idle.
  5. Post-defrost evaluation: gate/router/adapter accuracy, active params growth, checksums.
  6. Latency benchmark vs RAG: base, freeze_fast (embedding-only gate + router + adapter),
     RAG MiniLM GPU/CPU top-4, internal-vector RAG top-4; randomized paired ordering;
     plus forced-length (min_new_tokens = max_new_tokens) control.
  7. Removal check: clear adapters -> base answers revert, base weights checksum unchanged.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from if_data import build_freeze_slices, build_cal_unknown, KNOWN_QA, gold_match
from if_lib import (get_model_and_tok, InternalFreeze, generate_batch, embed_texts, router_scores)
from if_eval import bin_metrics, acc_ci
from s14_idle_lib import (embed_in_mean_fast, fit_in_mean_probe, fast_gate_route, SliceTrainer,
                          IdleDefrostWorker)


def to_py(o):
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def base_checksum(model):
    """SHA-256 over fixed slices of base weights (same as Exp24 s12)."""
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
        h.update(name.encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def sync():
    torch.cuda.synchronize()


def lat_summary(vals):
    a = np.asarray(vals, dtype=float)
    if len(a) == 0:
        return {'n': 0, 'mean': None, 'median': None, 'p50': None, 'p95': None, 'max': None, 'min': None}
    return {'n': int(len(a)), 'mean': round(float(a.mean()), 3), 'median': round(float(np.median(a)), 3),
            'p50': round(float(np.percentile(a, 50)), 3), 'p95': round(float(np.percentile(a, 95)), 3),
            'max': round(float(a.max()), 3), 'min': round(float(a.min()), 3)}


def paired_diff_ci(a, b, n_boot=3000, seed=123):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    return {'label': 'a_minus_b', 'n': int(len(d)), 'mean_diff': round(float(d.mean()), 3),
            'ci95': [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
            'p_le_0': round(float((boots <= 0).mean()), 5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    ap.add_argument('--cache-dir', default='/content/freeze_v9/cache')
    ap.add_argument('--out-dir', default='/content/freeze_v9/results')
    ap.add_argument('--tag', default='idle_seed0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-slices', type=int, default=8)
    ap.add_argument('--n-entities', type=int, default=10)
    ap.add_argument('--n-eval-per-slice', type=int, default=12)
    ap.add_argument('--layers', default='8,12,16,20,23')
    ap.add_argument('--rank', type=int, default=32)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--train-batch', type=int, default=8)
    ap.add_argument('--micro-batch', type=int, default=8, help='preemption granularity; 8=train-batch (one step per chunk)')
    ap.add_argument('--loss-fp16', type=int, default=1, help='1 = fp16 lm_head matmul + fp32 CE')
    ap.add_argument('--idle-grace', type=float, default=0.0, help='0 = preemptible; >0 = strict idle window')
    ap.add_argument('--interf-queries', type=int, default=12)
    ap.add_argument('--interf-tokens', type=int, default=8)
    ap.add_argument('--interf-repeats', type=int, default=4)
    ap.add_argument('--stream-gap', type=float, default=0.55, help='mean exponential inter-arrival gap (s)')
    ap.add_argument('--stream-max-new-tokens', type=int, default=8)
    ap.add_argument('--speed-queries', type=int, default=24)
    ap.add_argument('--speed-repeats', type=int, default=3)
    ap.add_argument('--speed-max-new-tokens', type=int, default=32)
    ap.add_argument('--forced-len', type=int, default=32)
    ap.add_argument('--forced-queries', type=int, default=8)
    ap.add_argument('--forced-reps', type=int, default=2)
    ap.add_argument('--skip-microstep', action='store_true')
    ap.add_argument('--bench-loss-fp16', type=int, default=0)
    ap.add_argument('--skip-interference', action='store_true')
    ap.add_argument('--skip-stream', action='store_true')
    ap.add_argument('--skip-speed', action='store_true')
    ap.add_argument('--skip-rag', action='store_true')
    ap.add_argument('--skip-removal', action='store_true')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    assert torch.cuda.is_available(), 'CUDA required'
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    t_all = time.time()
    print('[s14] args', json.dumps(vars(args)), flush=True)

    results = {'args': vars(args), 'env': {
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}

    def save_partial(tag='partial'):
        try:
            path = os.path.join(args.out_dir, f's14_{args.tag}_{tag}.json')
            json.dump(to_py(results), open(path, 'w'), indent=1)
        except Exception as e:
            print('[s14] partial save failed:', repr(e), flush=True)

    # ==================================================================================
    # 1. SETUP: model, internal freeze, data, fast gate/router, RAG index
    # ==================================================================================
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
    results.update({
        'model': args.model, 'd_model': D, 'base_params': base_params,
        'layer_idxs': layer_idxs, 'rank': args.rank, 'slice_params_per_slice': slice_params,
        'trainable_before_defrost': trainable_initial, 'base_sha256_start': base_hash_start,
        'model_load_s': round(time.time() - t0, 1),
    })
    print(f"[s14] model loaded params={base_params:,} D={D} layers={layer_idxs} rank={args.rank} "
          f"slice_params={slice_params:,} load={time.time() - t0:.1f}s", flush=True)

    slices = build_freeze_slices(args.n_slices, args.n_entities, args.n_eval_per_slice, seed=args.seed)
    K = len(slices)
    test_unk = [ev for sl in slices for ev in sl['eval']]
    unk_qs = [x['q'] for x in test_unk]
    unk_gold = [x['a'] for x in test_unk]
    true_slices = np.array([x['slice'] for x in test_unk], dtype=np.int64)
    n_tu = len(unk_qs)
    cal_unk = build_cal_unknown(n_per_domain=20, seed=args.seed)
    known_qs = [q for q, a in KNOWN_QA]
    known_gold = [a for q, a in KNOWN_QA]
    print(f"[s14] data: K={K} train_pairs={[len(s['train']) for s in slices]} "
          f"eval_per_slice={[len(s['eval']) for s in slices]} cal_unk={len(cal_unk)} known={len(known_qs)}", flush=True)

    gate_tokens = 8
    t0 = time.time()
    known_ans, _ = generate_batch(model, tok, freeze, known_qs, adapter_k=-1,
                                  max_new_tokens=gate_tokens, batch_size=16)
    known_corr = [gold_match(a, g) for a, g in zip(known_ans, known_gold)]
    cal_ans, _ = generate_batch(model, tok, freeze, [x['q'] for x in cal_unk], adapter_k=-1,
                                max_new_tokens=gate_tokens, batch_size=16)
    unk_ans, _ = generate_batch(model, tok, freeze, unk_qs, adapter_k=-1,
                                max_new_tokens=gate_tokens, batch_size=16)
    unk_corr = [gold_match(a, g) for a, g in zip(unk_ans, unk_gold)]
    base_gen_s = time.time() - t0
    print(f"[s14] base gen: known_correct={sum(known_corr)}/{len(known_corr)} "
          f"unknown eval acc={np.mean(unk_corr):.4f} ({sum(unk_corr)}/{n_tu}) ({base_gen_s:.1f}s)", flush=True)

    # Fast embedding-only features (exact replica of if_lib.embed_texts in_mean)
    t0 = time.time()
    E_known = embed_in_mean_fast(model, tok, known_qs)
    E_cal = embed_in_mean_fast(model, tok, [x['q'] for x in cal_unk])
    E_unk = embed_in_mean_fast(model, tok, unk_qs)
    n_check = min(16, n_tu)
    ref = embed_texts(model, tok, unk_qs[:n_check], kinds=('in_mean',), batch_size=16)['in_mean']
    emb_max_abs_diff = float(np.abs(ref - E_unk[:n_check]).max())
    emb_fast_s = time.time() - t0
    print(f"[s14] embeddings in_mean fast: max_abs_diff_vs_if_lib={emb_max_abs_diff:.3e} ({emb_fast_s:.2f}s)", flush=True)

    train_qs_per_slice = [[ex['q'] for ex in sl['train']] for sl in slices]
    flat_train_qs = [q for qs in train_qs_per_slice for q in qs]
    E_train = embed_in_mean_fast(model, tok, flat_train_qs)
    offsets = np.cumsum([0] + [len(qs) for qs in train_qs_per_slice])
    slice_keys = [E_train[offsets[i]:offsets[i + 1]] for i in range(K)]

    # Gate calibration (identical split logic to Exp24 s12)
    corr_idx = [i for i, c in enumerate(known_corr) if c]
    rng = np.random.default_rng(args.seed + 42)
    rng.shuffle(corr_idx)
    n_cal = min(40, max(5, len(corr_idx) * 2 // 3))
    cal_known_idx = corr_idx[:n_cal]
    test_known_idx = corr_idx[n_cal:]
    if len(test_known_idx) < 8:
        test_known_idx = corr_idx[n_cal // 2:]
        cal_known_idx = corr_idx[:n_cal // 2]
    n_ck, n_cu, n_tk = len(cal_known_idx), len(cal_unk), len(test_known_idx)
    y_cal = np.array([0] * n_ck + [1] * n_cu)
    y_test = np.array([0] * n_tk + [1] * n_tu)
    Xc = np.concatenate([E_known[cal_known_idx], E_cal], 0)
    Xt = np.concatenate([E_known[test_known_idx], E_unk], 0)
    gate_pipe, gate_cv = fit_in_mean_probe(Xc, y_cal, seed=args.seed)
    prob_test = gate_pipe.predict_proba(Xt)[:, 1]
    gate_metrics = bin_metrics(y_test, prob_test)
    gate_metrics.update(gate_cv)
    gate_metrics.update({'selected': 'probe_in_mean_fast', 'n_cal_known': n_ck, 'n_cal_unknown': n_cu,
                         'n_test_known': n_tk, 'n_test_unknown': n_tu})
    results['gate'] = gate_metrics
    print(f"[s14] GATE selected=probe_in_mean_fast cv_bal={gate_cv['cal_cv_balanced_accuracy']:.3f} "
          f"test acc={gate_metrics['accuracy']:.3f} bal={gate_metrics['balanced_accuracy']:.3f} "
          f"AUROC={gate_metrics.get('auroc')} TPR_unk={gate_metrics['tpr_unknown_detected']:.3f} "
          f"TNR_known={gate_metrics['tnr_known_left_to_base']:.3f}", flush=True)

    sc_r = router_scores(E_unk, slice_keys)
    routes = sc_r.argmax(1)
    route_acc = float((routes == true_slices).mean())
    router_out = {'primary': 'in_mean', 'accuracy': round(route_acc, 4),
                  'per_slice': [round(float((routes[true_slices == k] == k).mean()), 3) for k in range(K)]}
    results['router'] = router_out
    print(f"[s14] ROUTER in_mean acc={route_acc:.4f} per_slice={router_out['per_slice']}", flush=True)

    # RAG indexes
    st_gpu = None
    st_cpu = None
    mini_emb = None
    chunk_emb_in = None
    chunks = [c for sl in slices for c in sl['chunks']]
    rag_build = {}
    if not args.skip_rag:
        from sentence_transformers import SentenceTransformer
        t0 = time.time()
        st_gpu = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cuda',
                                     cache_folder=args.cache_dir)
        st_gpu.max_seq_length = 256
        mini_emb = st_gpu.encode(chunks, batch_size=128, convert_to_numpy=True,
                                 normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        st_cpu = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu',
                                     cache_folder=args.cache_dir)
        st_cpu.max_seq_length = 256
        t_minilm = time.time() - t0
        chunk_emb_in = embed_in_mean_fast(model, tok, chunks)
        rag_build = {
            'n_chunks': len(chunks), 'minilm_load_and_index_s': round(t_minilm, 2),
            'minilm_embedder_params': int(sum(p.numel() for p in st_gpu.parameters())),
            'chunk_internal_in_mean_mean_token_len': round(float(np.mean(
                [len(tok.encode(c, add_special_tokens=False)) for c in chunks])), 1),
            'minilm_embedding_bytes_fp32': int(mini_emb.nbytes),
        }
        results['rag_build'] = rag_build
        print('[s14] RAG built', rag_build, flush=True)
    results['data'] = {'n_slices': K, 'n_unknown_eval': n_tu,
                       'train_pairs_per_slice': [len(s['train']) for s in slices],
                       'base_known_correct': int(sum(known_corr)), 'base_known_total': len(known_corr),
                       'base_unknown_acc': acc_ci(unk_corr), 'base_gen_s': round(base_gen_s, 2),
                       'emb_fast_max_abs_diff': emb_max_abs_diff}
    save_partial()

    # ==================================================================================
    # 2. MICRO-STEP TIMING (preemption granularity)
    # ==================================================================================
    micro_timing = {}
    if not args.skip_microstep:
        print('[s14] micro-step timing (scratch slice 99)...', flush=True)
        lf_modes = [1, 0] if args.bench_loss_fp16 else [int(bool(args.loss_fp16))]
        for lf in lf_modes:
            for mb in [1, 2, 4, 8]:
                freeze.adapters.pop(99, None)
                tr = SliceTrainer(model, tok, freeze, 99, slices[0]['train'], epochs=1, lr=args.lr,
                                  batch_size=args.train_batch, micro_batch=mb, seed=args.seed,
                                  loss_fp16=bool(lf))
                durs = []
                freeze.mode = 'single'
                freeze.active_k = 99
                model.eval()
                try:
                    for i in range(12):
                        if tr.done:
                            break
                        sync()
                        t = time.perf_counter()
                        tr.micro_step()
                        sync()
                        dt = (time.perf_counter() - t) * 1000.0
                        if i >= 4:
                            durs.append(dt)
                finally:
                    freeze.active_k = -1
                    freeze.adapters.pop(99, None)
                key = f'mb{mb}_fp16loss{lf}'
                micro_timing[key] = {
                    'micro_batch': mb, 'loss_fp16': bool(lf), 'n': len(durs),
                    'mean_ms': round(float(np.mean(durs)), 2) if durs else None,
                    'median_ms': round(float(np.median(durs)), 2) if durs else None,
                    'max_ms': round(float(np.max(durs)), 2) if durs else None,
                }
                print('  ', key, micro_timing[key], flush=True)
        results['microstep_timing'] = micro_timing
        save_partial()

    # ==================================================================================
    # 3. INTERFERENCE TEST: queries while slice-0 defrost trains in background
    # ==================================================================================
    worker = IdleDefrostWorker(
        model, tok, freeze, slices, epochs=args.epochs, lr=args.lr,
        batch_size=args.train_batch, micro_batch=args.micro_batch, weight_decay=0.01,
        max_len=160, seed=args.seed, loss_fp16=bool(args.loss_fp16),
        idle_grace_s=args.idle_grace, adapter_dir=os.path.join(args.out_dir, 'adapters'),
        tag=args.tag, verbose=True)
    worker.start()

    interference = {}
    if not args.skip_interference:
        nq_i = min(args.interf_queries, len(known_qs))
        probe_qs = known_qs[:nq_i]
        # warmup
        with worker.request_slot():
            generate_batch(model, tok, freeze, [probe_qs[0]], adapter_k=-1,
                           max_new_tokens=args.interf_tokens, batch_size=1)
            sync()

        def timed_base(q):
            with worker.request_slot() as slot:
                sync()
                t0 = time.perf_counter()
                ans_, _ = generate_batch(model, tok, freeze, [q], adapter_k=-1,
                                         max_new_tokens=args.interf_tokens, batch_size=1)
                sync()
                dt = (time.perf_counter() - t0) * 1000.0
            return dt, slot.wait_ms

        ctrl_lat, ctrl_wait = [], []
        for rep in range(2):
            for q in probe_qs:
                dt, w = timed_base(q)
                ctrl_lat.append(dt)
                ctrl_wait.append(w)

        worker.enqueue(0)
        t_poll = time.perf_counter()
        while time.perf_counter() - t_poll < 30.0:
            if worker.current == 0 or 0 in worker.ready:
                break
            time.sleep(0.005)

        act_lat, act_wait = [], []
        probe_during_training = 0
        rng_i = np.random.default_rng(args.seed + 31)
        for rep in range(args.interf_repeats):
            for q in probe_qs:
                time.sleep(float(rng_i.uniform(0.02, 0.30)))
                running = (worker.current == 0)
                if running:
                    probe_during_training += 1
                dt, w = timed_base(q)
                act_lat.append(dt)
                act_wait.append(w)

        wait_s = worker.wait_all(log_prefix='[worker][interf]')
        interference = {
            'probe_queries': nq_i, 'interf_tokens': args.interf_tokens,
            'control': {'latency_ms': lat_summary(ctrl_lat), 'lock_wait_ms': lat_summary(ctrl_wait)},
            'during_background_defrost': {
                'latency_ms': lat_summary(act_lat), 'lock_wait_ms': lat_summary(act_wait),
                'n_samples': len(act_lat), 'n_probes_with_training_running': int(probe_during_training),
                'defrost_running_after_probes': bool(worker.current == 0 and 0 not in worker.ready),
            },
            'slice0_job': worker.jobs.get(0),
            'wait_to_finish_slice0_after_probes_s': wait_s,
            'idle_grace_s': args.idle_grace, 'micro_batch': args.micro_batch,
        }
        interference['latency_delta_mean_ms'] = round(
            interference['during_background_defrost']['latency_ms']['mean']
            - interference['control']['latency_ms']['mean'], 2)
        results['interference'] = interference
        print('[s14] INTERFERENCE control_mean=%.1fms active_mean=%.1fms delta=%.1fms lock_wait_mean=%.2fms '
              'lock_wait_p95=%.2fms lock_wait_max=%.2fms probes_during_training=%d/%d' % (
                  interference['control']['latency_ms']['mean'],
                  interference['during_background_defrost']['latency_ms']['mean'],
                  interference['latency_delta_mean_ms'],
                  interference['during_background_defrost']['lock_wait_ms']['mean'],
                  interference['during_background_defrost']['lock_wait_ms']['p95'],
                  interference['during_background_defrost']['lock_wait_ms']['max'],
                  probe_during_training, len(act_lat)), flush=True)
        save_partial()

    # ==================================================================================
    # 4. REAL-TIME STREAM SIMULATION (queries never wait for defrost)
    # ==================================================================================
    stream_res = {}
    if not args.skip_stream:
        n_known_stream = min(20, len(test_known_idx))
        seq = [('unknown', i) for i in range(n_tu)] + [('known', j) for j in range(n_known_stream)]
        rng_s = np.random.default_rng(args.seed + 123)
        perm = rng_s.permutation(len(seq))
        seq = [seq[j] for j in perm]
        gaps = np.clip(rng_s.exponential(args.stream_gap, size=len(seq)), 0.03, 3.0)
        recs = []
        defrost_events = []
        t_stream0 = time.perf_counter()
        next_arr = t_stream0
        for step, (tag, i) in enumerate(seq):
            next_arr += float(gaps[step])
            now = time.perf_counter()
            sleep_s = next_arr - now
            arrived_late = 0.0
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                arrived_late = -sleep_s
            arrive_t = time.perf_counter()
            if tag == 'known':
                q = known_qs[test_known_idx[i]]
                gold = known_gold[test_known_idx[i]]
            else:
                q = unk_qs[i]
                gold = unk_gold[i]
            queued_new = False
            with worker.request_slot() as slot:
                t_g0 = time.perf_counter()
                emb = embed_in_mean_fast(model, tok, [q])[0]
                p_unk, route, rscore = fast_gate_route(emb, gate_pipe, slice_keys, thr=0.5)
                sync()
                gate_ms = (time.perf_counter() - t_g0) * 1000.0
                went_unknown = p_unk >= 0.5
                if went_unknown:
                    ready_before = route in worker.ready
                    if not ready_before:
                        queued_new = worker.enqueue(route)
                    adapter_k = int(route) if ready_before else -1
                else:
                    route = -1
                    ready_before = True
                    adapter_k = -1
                t_gen0 = time.perf_counter()
                ans_b, _ = generate_batch(model, tok, freeze, [q], adapter_k=adapter_k,
                                          max_new_tokens=args.stream_max_new_tokens, batch_size=1)
                sync()
                gen_ms = (time.perf_counter() - t_gen0) * 1000.0
                ans = ans_b[0]
            serve_done = time.perf_counter()
            ok = gold_match(ans, gold)
            if tag == 'unknown' and went_unknown and (not ready_before) and queued_new:
                defrost_events.append({'step': step, 'slice': int(route),
                                       'true_slice': int(true_slices[i]),
                                       't': round(serve_done - t_stream0, 3)})
            recs.append({
                'step': step, 'tag': tag, 'index': int(i),
                'true_slice': int(true_slices[i]) if tag == 'unknown' else None,
                'question': q, 'gold': gold, 'p_unk': round(p_unk, 4),
                'went_unknown': bool(went_unknown), 'route': int(route) if went_unknown else -1,
                'adapter_used': int(adapter_k), 'slice_ready_before': bool(ready_before),
                'queued_new': bool(queued_new), 'answer': ans, 'correct': bool(ok),
                't_arrive_s': round(arrive_t - t_stream0, 3),
                'arrived_late_s': round(arrived_late, 3),
                'slot_wait_ms': round(slot.wait_ms, 3), 'gate_ms': round(gate_ms, 3),
                'gen_ms': round(gen_ms, 3),
                'serve_ms': round((serve_done - arrive_t) * 1000.0, 3),
            })
            if (step + 1) % 20 == 0:
                print(f"[s14] stream step {step + 1}/{len(seq)} ready={sorted(worker.ready)} "
                      f"t={time.perf_counter() - t_stream0:.1f}s", flush=True)
        t_stream_end = time.perf_counter()
        stream_len_s = round(t_stream_end - t_stream0, 2)
        ready_at_stream_end = sorted(worker.ready)
        wait_s = worker.wait_all(log_prefix='[worker][stream]')
        t_all_ready = time.perf_counter()

        unk_recs = [r for r in recs if r['tag'] == 'unknown']
        known_recs = [r for r in recs if r['tag'] == 'known']
        unk_ready = [r for r in unk_recs if r['went_unknown'] and r['slice_ready_before']]
        unk_not_ready = [r for r in unk_recs if r['went_unknown'] and not r['slice_ready_before']]
        unk_gate_miss = [r for r in unk_recs if not r['went_unknown']]

        def acc_of(rs):
            if not rs:
                return {'n': 0, 'accuracy': None}
            return acc_ci([r['correct'] for r in rs])

        jobs = worker.jobs
        all_chunk = worker.chunk_ms
        stream_res = {
            'n_queries': len(recs), 'stream_len_s': stream_len_s,
            'stream_gap_mean_s': args.stream_gap, 'stream_max_new_tokens': args.stream_max_new_tokens,
            'n_unknown': len(unk_recs), 'n_known': len(known_recs),
            'n_enqueue_events': len(defrost_events), 'defrost_events': defrost_events,
            'enqueued_slices': sorted(set(e['slice'] for e in defrost_events)),
            'ready_slices_at_stream_end': ready_at_stream_end,
            'queries_all': {
                'serve_ms': lat_summary([r['serve_ms'] for r in recs]),
                'slot_wait_ms': lat_summary([r['slot_wait_ms'] for r in recs]),
                'gate_ms': lat_summary([r['gate_ms'] for r in recs]),
                'gen_ms': lat_summary([r['gen_ms'] for r in recs]),
                'n_arrived_late': int(sum(1 for r in recs if r['arrived_late_s'] > 0.01)),
                'max_arrived_late_s': round(max(r['arrived_late_s'] for r in recs), 3),
            },
            'unknown_with_adapter_ready': {
                'n': len(unk_ready), 'acc': acc_of(unk_ready),
                'serve_ms': lat_summary([r['serve_ms'] for r in unk_ready]),
                'slot_wait_ms': lat_summary([r['slot_wait_ms'] for r in unk_ready]),
            },
            'unknown_before_slice_ready': {
                'n': len(unk_not_ready), 'acc': acc_of(unk_not_ready),
                'serve_ms': lat_summary([r['serve_ms'] for r in unk_not_ready]),
                'slot_wait_ms': lat_summary([r['slot_wait_ms'] for r in unk_not_ready]),
            },
            'unknown_gate_miss': {'n': len(unk_gate_miss), 'acc': acc_of(unk_gate_miss)},
            'known': {'n': len(known_recs), 'acc': acc_of(known_recs),
                      'serve_ms': lat_summary([r['serve_ms'] for r in known_recs])},
            'unknown_all': {'n': len(unk_recs), 'acc': acc_of(unk_recs)},
            'idle_wait_after_stream_for_remaining_defrost_s': wait_s,
            'time_stream_start_to_all_defrosted_s': round(t_all_ready - t_stream0, 2),
            'ready_slices_final': sorted(worker.ready),
            'defrost_jobs': {str(k): v for k, v in sorted(jobs.items())},
            'defrost_chunks_ms': lat_summary(all_chunk),
            'total_defrost_train_s': round(float(sum(v['train_s'] for v in jobs.values())), 2),
            'n_micro_batches_total': int(sum(v['n_micro_batches'] for v in jobs.values())),
            'active_params_at_start': base_params,
            'active_params_after_stream': base_params + len(worker.ready) * slice_params,
            'active_growth_pct_after_stream': round(100.0 * len(worker.ready) * slice_params / base_params, 5),
            'records': recs,
        }
        results['stream'] = stream_res
        print(f"[s14] STREAM served={len(recs)} in {stream_len_s}s | unknown adapter-ready n={len(unk_ready)} "
              f"acc={stream_res['unknown_with_adapter_ready']['acc'].get('accuracy')} | "
              f"before-ready n={len(unk_not_ready)} acc={stream_res['unknown_before_slice_ready']['acc'].get('accuracy')} | "
              f"gate-miss n={len(unk_gate_miss)} | known n={len(known_recs)} "
              f"acc={stream_res['known']['acc'].get('accuracy')} | slot_wait p95={stream_res['queries_all']['slot_wait_ms']['p95']}ms "
              f"max={stream_res['queries_all']['slot_wait_ms']['max']}ms | "
              f"time_to_all_defrosted={stream_res['time_stream_start_to_all_defrosted_s']}s "
              f"(wait after stream {wait_s}s) | total_defrost_train_s={stream_res['total_defrost_train_s']}", flush=True)
        save_partial()

    if worker._thread is not None:
        worker.stop()

    # ==================================================================================
    # 5. POST-DEFROST EVALUATION
    # ==================================================================================
    post = {}
    prob_unk_eval, routes_post, rscores_post = fast_gate_route(E_unk, gate_pipe, slice_keys, thr=0.5)
    pred_unk = prob_unk_eval >= 0.5
    post_ans = [None] * n_tu
    post_corr = [False] * n_tu
    per_slice_post = []
    per_slice_base = []
    per_slice_router = []
    for k in range(K):
        idxs = np.where(true_slices == k)[0]
        outs, _ = generate_batch(model, tok, freeze, [unk_qs[i] for i in idxs], adapter_k=k,
                                 max_new_tokens=8, batch_size=12)
        for j, i in enumerate(idxs):
            post_ans[i] = outs[j]
            post_corr[i] = gold_match(outs[j], unk_gold[i])
        per_slice_post.append({'slice': k, 'acc': round(float(np.mean([post_corr[i] for i in idxs])), 4),
                               'base_acc': round(float(np.mean([unk_corr[i] for i in idxs])), 4),
                               'router_acc': round(float((routes_post[idxs] == k).mean()), 4)})
        per_slice_base.append({'slice': k, 'acc': round(float(np.mean([unk_corr[i] for i in idxs])), 4)})
        per_slice_router.append(round(float((routes_post[idxs] == k).mean()), 4))
    e2e_ans = [None] * n_tu
    e2e_corr = [False] * n_tu
    for k in sorted(worker.ready):
        idxs = np.where(pred_unk & (routes_post == k))[0]
        if len(idxs) == 0:
            continue
        outs, _ = generate_batch(model, tok, freeze, [unk_qs[i] for i in idxs], adapter_k=int(k),
                                 max_new_tokens=8, batch_size=12)
        for j, i in enumerate(idxs):
            e2e_ans[i] = outs[j]
            e2e_corr[i] = gold_match(outs[j], unk_gold[i])
    for i in range(n_tu):
        if not pred_unk[i]:
            e2e_ans[i] = unk_ans[i]
            e2e_corr[i] = unk_corr[i]
    base_hash_after = base_checksum(model)
    post = {
        'ready_slices': sorted(worker.ready), 'n_ready': len(worker.ready),
        'oracle_route_adapter_accuracy': acc_ci(post_corr),
        'e2e_gate_router_adapter_accuracy': acc_ci(e2e_corr),
        'gate_tpr_unknown_on_eval': round(float(pred_unk.mean()), 4),
        'router_accuracy_on_eval': round(float((routes_post == true_slices).mean()), 4),
        'base_unknown_accuracy': acc_ci(unk_corr),
        'per_slice': per_slice_post,
        'active_params_start': base_params,
        'active_params_end': base_params + len(worker.ready) * slice_params,
        'adapter_params_added': len(worker.ready) * slice_params,
        'active_growth_pct': round(100.0 * len(worker.ready) * slice_params / base_params, 5),
        'base_sha256_before': base_hash_start, 'base_sha256_after_defrost': base_hash_after,
        'base_weights_unchanged': bool(base_hash_after == base_hash_start),
        'e2e_answers': e2e_ans, 'e2e_correct': e2e_corr,
    }
    results['post_defrost'] = post
    print(f"[s14] POST-DEFROST ready={len(worker.ready)}/{K} oracle_route_acc={post['oracle_route_adapter_accuracy']['accuracy']:.4f} "
          f"e2e_gate_router_acc={post['e2e_gate_router_adapter_accuracy']['accuracy']:.4f} "
          f"(base {post['base_unknown_accuracy']['accuracy']:.4f}) "
          f"active_params={post['active_params_end']:,} (+{post['active_growth_pct']}%) "
          f"base_unchanged={post['base_weights_unchanged']}", flush=True)
    save_partial()

    # ==================================================================================
    # 6. LATENCY BENCHMARK VS RAG (paired, randomized order)
    # ==================================================================================
    speed_out = {}
    if not args.skip_speed:
        sl_len = [len(sl['eval']) for sl in slices]
        base_off = np.cumsum([0] + sl_len)
        nq = min(args.speed_queries, n_tu)
        per_slice_q = max(1, nq // K)
        sidx = []
        for k in range(K):
            for j in range(min(per_slice_q, sl_len[k])):
                sidx.append(int(base_off[k] + j))
        sidx = sidx[:max(1, nq)]

        methods = ['base_plain', 'freeze_fast']
        if st_cpu is not None and st_gpu is not None and not args.skip_rag:
            methods += ['rag_minilm_gpu_top4', 'rag_minilm_cpu_top4']
        if chunk_emb_in is not None:
            methods += ['rag_internal_vec_top4']

        def gen_only(q, adapter_k, contexts, mnt, min_nt=None):
            sync()
            t0 = time.perf_counter()
            ans_, _ = generate_batch(model, tok, freeze, [q], adapter_k=adapter_k, contexts=contexts,
                                     max_new_tokens=mnt, batch_size=1, min_new_tokens=min_nt)
            sync()
            return ans_[0], (time.perf_counter() - t0) * 1000.0

        def method_run(m, q, mnt, min_nt=None):
            info = {'pre_ms': 0.0, 'gen_ms': None, 'slot_wait_ms': 0.0}
            if m == 'base_plain':
                ans, g = gen_only(q, -1, None, mnt, min_nt)
                info['gen_ms'] = g
            elif m == 'freeze_fast':
                with worker.request_slot() as slot:
                    info['slot_wait_ms'] = slot.wait_ms
                    sync()
                    t0 = time.perf_counter()
                    emb = embed_in_mean_fast(model, tok, [q])[0]
                    p_unk, route, rscore = fast_gate_route(emb, gate_pipe, slice_keys, thr=0.5)
                    sync()
                    pre = (time.perf_counter() - t0) * 1000.0
                    ak = int(route) if route in worker.ready else -1
                    ans, g = gen_only(q, ak, None, mnt, min_nt)
                info['pre_ms'] = pre
                info['gen_ms'] = g
                info['route'] = int(route)
                info['adapter_used'] = ak
            elif m in ('rag_minilm_gpu_top4', 'rag_minilm_cpu_top4'):
                st_use = st_gpu if m.endswith('gpu_top4') else st_cpu
                sync()
                t0 = time.perf_counter()
                qe = st_use.encode([q], convert_to_numpy=True, normalize_embeddings=True,
                                   show_progress_bar=False, batch_size=1).astype(np.float32)[0]
                sims = mini_emb @ qe
                top = np.argsort(-sims)[:4]
                ctx = "\n\n".join(chunks[j] for j in top)
                sync()
                pre = (time.perf_counter() - t0) * 1000.0
                ans, g = gen_only(q, -1, [ctx], mnt, min_nt)
                info['pre_ms'] = pre
                info['gen_ms'] = g
                info['ctx_tokens'] = int(len(tok.encode(ctx, add_special_tokens=False)))
            elif m == 'rag_internal_vec_top4':
                sync()
                t0 = time.perf_counter()
                qe = embed_in_mean_fast(model, tok, [q])[0]
                sims = chunk_emb_in @ qe
                top = np.argsort(-sims)[:4]
                ctx = "\n\n".join(chunks[j] for j in top)
                sync()
                pre = (time.perf_counter() - t0) * 1000.0
                ans, g = gen_only(q, -1, [ctx], mnt, min_nt)
                info['pre_ms'] = pre
                info['gen_ms'] = g
                info['ctx_tokens'] = int(len(tok.encode(ctx, add_special_tokens=False)))
            return ans, info

        # warmup
        for m in methods:
            method_run(m, unk_qs[sidx[0]], args.speed_max_new_tokens)
        rng4 = np.random.default_rng(args.seed + 5)
        samples = {m: [] for m in methods}
        corr_count = {m: 0 for m in methods}
        t_sp = time.time()
        for rep in range(args.speed_repeats):
            for i in sidx:
                for m in rng4.permutation(methods):
                    m = str(m)
                    ans, info = method_run(m, unk_qs[i], args.speed_max_new_tokens)
                    info['total_ms'] = info['pre_ms'] + info['gen_ms']
                    info['correct'] = bool(gold_match(ans, unk_gold[i]))
                    info['ans_tokens'] = int(len(tok.encode(ans, add_special_tokens=False)))
                    samples[m].append(info)
                    corr_count[m] += int(info['correct'])
        for m in methods:
            s = samples[m]
            pre = [x['pre_ms'] for x in s]
            gen = [x['gen_ms'] for x in s]
            tot = [x['total_ms'] for x in s]
            speed_out[m] = {
                'n': len(s), 'total_ms': lat_summary(tot),
                'pre_ms': lat_summary(pre), 'gen_ms': lat_summary(gen),
                'mean_pre_ms': round(float(np.mean(pre)), 3),
                'mean_gen_ms': round(float(np.mean(gen)), 3),
                'speed_check_acc': round(corr_count[m] / max(1, len(s)), 4),
                'mean_answer_tokens': round(float(np.mean([x['ans_tokens'] for x in s])), 2),
                'mean_ctx_tokens': (round(float(np.mean([x['ctx_tokens'] for x in s])), 1)
                                    if 'ctx_tokens' in s[0] else None),
                'raw_total_ms': [round(x, 3) for x in tot],
            }
            print(f"[s14] SPEED {m:24s} total={speed_out[m]['total_ms']['mean']:.1f}ms "
                  f"(p50={speed_out[m]['total_ms']['p50']:.1f} p95={speed_out[m]['total_ms']['p95']:.1f}) "
                  f"pre={speed_out[m]['mean_pre_ms']:.1f} gen={speed_out[m]['mean_gen_ms']:.1f} "
                  f"ans_tok={speed_out[m]['mean_answer_tokens']:.1f} acc={speed_out[m]['speed_check_acc']:.3f}", flush=True)

        paired = {}
        if 'freeze_fast' in samples:
            fl = [x['total_ms'] for x in samples['freeze_fast']]
            for other in methods:
                if other == 'freeze_fast':
                    continue
                paired[f'freeze_fast_minus_{other}'] = paired_diff_ci(fl, [x['total_ms'] for x in samples[other]])
        speed_out['paired'] = paired
        speed_out['meta'] = {'nq': len(sidx), 'repeats': args.speed_repeats,
                             'max_new_tokens': args.speed_max_new_tokens,
                             'elapsed_s': round(time.time() - t_sp, 1),
                             'query_indices': sidx}

        # forced-length control: isolate prefill + fixed decode length from natural EOS
        fl_out = {}
        if args.forced_len > 0 and args.forced_queries > 0:
            fl_methods = [m for m in methods if m in ('base_plain', 'freeze_fast',
                                                      'rag_minilm_gpu_top4', 'rag_minilm_cpu_top4')]
            fl_idx = sidx[:min(args.forced_queries, len(sidx))]
            fl_samples = {m: [] for m in fl_methods}
            for m in fl_methods:
                method_run(m, unk_qs[fl_idx[0]], args.forced_len, min_nt=args.forced_len)
            rng5 = np.random.default_rng(args.seed + 77)
            for rep in range(args.forced_reps):
                for i in fl_idx:
                    for m in rng5.permutation(fl_methods):
                        m = str(m)
                        ans, info = method_run(m, unk_qs[i], args.forced_len, min_nt=args.forced_len)
                        info['total_ms'] = info['pre_ms'] + info['gen_ms']
                        info['ans_tokens'] = int(len(tok.encode(ans, add_special_tokens=False)))
                        fl_samples[m].append(info)
            for m in fl_methods:
                s = fl_samples[m]
                fl_out[m] = {
                    'n': len(s), 'total_ms': lat_summary([x['total_ms'] for x in s]),
                    'mean_pre_ms': round(float(np.mean([x['pre_ms'] for x in s])), 3),
                    'mean_gen_ms': round(float(np.mean([x['gen_ms'] for x in s])), 3),
                    'forced_len': args.forced_len,
                }
                print(f"[s14] FORCED({args.forced_len}) {m:24s} total={fl_out[m]['total_ms']['mean']:.1f}ms "
                      f"pre={fl_out[m]['mean_pre_ms']:.1f} gen={fl_out[m]['mean_gen_ms']:.1f}", flush=True)
            fl_out['meta'] = {'forced_len': args.forced_len, 'queries': len(fl_idx), 'reps': args.forced_reps}
            fl_out['paired'] = {}
            if 'freeze_fast' in fl_samples:
                flv = [x['total_ms'] for x in fl_samples['freeze_fast']]
                for other in fl_methods:
                    if other != 'freeze_fast':
                        fl_out['paired'][f'freeze_fast_minus_{other}'] = paired_diff_ci(
                            flv, [x['total_ms'] for x in fl_samples[other]])
        speed_out['forced_length'] = fl_out
        results['speed'] = speed_out
        save_partial()

    # ==================================================================================
    # 7. REMOVAL CHECK + FINAL SAVE
    # ==================================================================================
    removal = {}
    if not args.skip_removal:
        n_rem = min(12, n_tu)
        stride = max(1, n_tu // n_rem)
        rem_idx = list(range(0, n_tu, stride))[:n_rem]
        before_ans = [unk_ans[i] for i in rem_idx]
        before_corr = [bool(unk_corr[i]) for i in rem_idx]
        freeze.adapters.clear()
        freeze.active_k = -1
        rem_ans, _ = generate_batch(model, tok, freeze, [unk_qs[i] for i in rem_idx], adapter_k=-1,
                                    max_new_tokens=8, batch_size=12)
        rem_corr = [bool(gold_match(a, unk_gold[i])) for a, i in zip(rem_ans, rem_idx)]
        base_hash_end = base_checksum(model)
        removal = {
            'n': n_rem, 'sample_indices': rem_idx,
            'before_clear_correct': before_corr, 'after_clear_correct': rem_corr,
            'identical_answers': int(sum(1 for a, b in zip(rem_ans, before_ans) if a == b)),
            'base_sha256_start': base_hash_start, 'base_sha256_end': base_hash_end,
            'base_weights_unchanged': bool(base_hash_end == base_hash_start),
            'trainable_params_after_clear': int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        }
        results['removal_check'] = removal
        print(f"[s14] REMOVAL identical_answers={removal['identical_answers']}/{n_rem} "
              f"base_unchanged={removal['base_weights_unchanged']}", flush=True)

    results['total_elapsed_s'] = round(time.time() - t_all, 1)
    out_path = os.path.join(args.out_dir, f's14_{args.tag}.json')
    json.dump(to_py(results), open(out_path, 'w'), indent=1)
    print(f"[s14] DONE total_elapsed_s={results['total_elapsed_s']} saved={out_path}", flush=True)


if __name__ == '__main__':
    main()
