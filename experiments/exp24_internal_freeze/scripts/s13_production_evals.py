"""Exp24 stage 2: production-style evals on Qwen2.5-0.5B-Instruct (T4).
Real QA (TriviaQA + base-failure gate), reasoning (GSM8K), coding (MBPP sanitized + HumanEval),
3-way internal routing (math / code / general), retention/forgetting with Freeze disabled.
"""
import argparse, hashlib, json, os, random, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from if_data import KNOWN_QA
from if_lib import get_model_and_tok, InternalFreeze
from s13_lib import load_trivia, load_gsm, load_mbpp, load_humaneval
from s13_tasks import run_qa_task, run_math_task, run_code_task, run_routing_retention


def base_checksum(model):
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
    ap.add_argument('--tag', default='prod_seed0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--layers', default='8,12,16,20,23')
    ap.add_argument('--rank', type=int, default=16)
    # QA
    ap.add_argument('--qa-n', type=int, default=200)
    ap.add_argument('--ret-n', type=int, default=120)
    ap.add_argument('--qa-max-new', type=int, default=16)
    # GSM8K
    ap.add_argument('--gsm-train-n', type=int, default=1500)
    ap.add_argument('--gsm-eval-n', type=int, default=80)
    ap.add_argument('--gsm-epochs', type=int, default=2)
    ap.add_argument('--gsm-lr', type=float, default=2e-4)
    ap.add_argument('--gsm-batch', type=int, default=4)
    ap.add_argument('--gsm-accum', type=int, default=2)
    ap.add_argument('--gsm-max-len', type=int, default=288)
    ap.add_argument('--gsm-max-new', type=int, default=320)
    ap.add_argument('--gsm-rag-k', type=int, default=2)
    ap.add_argument('--skip-math-rag-combo', action='store_true')
    # coding
    ap.add_argument('--code-train-n', type=int, default=163)
    ap.add_argument('--code-eval-n', type=int, default=70)
    ap.add_argument('--code-epochs', type=int, default=12)
    ap.add_argument('--code-lr', type=float, default=5e-4)
    ap.add_argument('--code-batch', type=int, default=4)
    ap.add_argument('--code-accum', type=int, default=2)
    ap.add_argument('--code-max-len', type=int, default=288)
    ap.add_argument('--code-max-new', type=int, default=224)
    ap.add_argument('--code-rag-k', type=int, default=2)
    ap.add_argument('--code-timeout', type=float, default=4.0)
    ap.add_argument('--he-n', type=int, default=35)
    ap.add_argument('--skip-code-rag-combo', action='store_true')
    # switches
    ap.add_argument('--skip-rag', action='store_true')
    ap.add_argument('--skip-math', action='store_true')
    ap.add_argument('--skip-code', action='store_true')
    ap.add_argument('--skip-he', action='store_true')
    ap.add_argument('--skip-routing', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    assert torch.cuda.is_available()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    t_all = time.time()
    print('[s13] args', json.dumps(vars(args)), flush=True)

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
    print(f'[s13] model loaded params={base_params:,} D={D} layers={layer_idxs} rank={args.rank} '
          f'slice_params={slice_params:,} trainable_before={trainable_initial} ({time.time()-t0:.1f}s)', flush=True)

    # ---------------- data ----------------
    t0 = time.time()
    trivia = load_trivia(args.qa_n + args.ret_n, seed=args.seed + 11)
    qa_main = trivia[:args.qa_n]
    qa_ret = trivia[args.qa_n:args.qa_n + args.ret_n]
    known = list(KNOWN_QA)
    if not args.skip_math:
        gsm_train, gsm_eval = load_gsm(args.gsm_train_n, args.gsm_eval_n, seed=args.seed + 23)
    else:
        gsm_train, gsm_eval = [], []
    if not args.skip_code:
        mbpp_pool, mbpp_eval = load_mbpp(args.code_train_n, args.code_eval_n, seed=args.seed + 37)
        he_items = load_humaneval(args.he_n, seed=args.seed + 37) if args.he_n > 0 else []
    else:
        mbpp_pool, mbpp_eval, he_items = [], [], []
    print(f'[s13] data: qa_main={len(qa_main)} qa_ret={len(qa_ret)} curated={len(known)} '
          f'gsm_train={len(gsm_train)} gsm_eval={len(gsm_eval)} mbpp_pool={len(mbpp_pool)} '
          f'mbpp_eval={len(mbpp_eval)} humaneval={len(he_items)} ({time.time()-t0:.1f}s)', flush=True)
    print('[s13] QA ex:', qa_main[0]['q'], '| gold:', qa_main[0]['answer'], flush=True)
    if gsm_eval:
        print('[s13] GSM ex:', gsm_eval[0]['q'][:160], '| gold:', gsm_eval[0]['gold'], flush=True)
    if mbpp_eval:
        print('[s13] MBPP ex:', mbpp_eval[0]['task_id'], mbpp_eval[0]['text'][:140], '| name:', mbpp_eval[0]['name'], flush=True)

    st = None
    if not args.skip_rag:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cuda')
        st.max_seq_length = 256
        print('[s13] MiniLM RAG embedder loaded', flush=True)

    # ---------------- tasks ----------------
    qa_res = {}; math_res = {}; code_res = {}; routing_res = {}

    def save_partial(stage):
        try:
            p = {'args': vars(args), 'stage': stage, 'qa': qa_res, 'math': math_res,
                 'code': code_res, 'routing_retention': routing_res}
            json.dump(p, open(os.path.join(args.out_dir, f's13_{args.tag}_partial.json'), 'w'), indent=1)
            print(f'[s13] partial saved ({stage})', flush=True)
        except Exception as e:
            print('[s13] partial save failed', repr(e), flush=True)

    # resumable cache: every method result and both trained skill adapters are persisted per step
    cache_path = os.path.join(args.out_dir, f's13_{args.tag}_cache.json')
    cache = {}
    if os.path.exists(cache_path):
        try:
            cache = json.load(open(cache_path))
            print(f'[s13] resume cache loaded keys={list(cache.keys())}', flush=True)
        except Exception as e:
            print('[s13] cache load failed, starting fresh:', repr(e), flush=True)
            cache = {}
    def save_cache():
        tmp = cache_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(cache, f)
        os.replace(tmp, cache_path)
        print(f'[s13] cache saved keys={list(cache.keys())}', flush=True)
    math_adapter_path = os.path.join(args.out_dir, f's13_{args.tag}_math_adapter.pt')
    code_adapter_path = os.path.join(args.out_dir, f's13_{args.tag}_code_adapter.pt')

    qa_res = run_qa_task(model, tok, freeze, args, qa_main, qa_ret, known, cache=cache, save=save_cache)
    save_partial('qa')
    if gsm_eval:
        math_res = run_math_task(model, tok, freeze, args, gsm_train, gsm_eval, st, adapter_k=0,
                                 cache=cache, save=save_cache,
                                 adapter_load_path=math_adapter_path, adapter_save_path=math_adapter_path)
        save_partial('qa_math')
    if mbpp_eval:
        code_res = run_code_task(model, tok, freeze, args, mbpp_pool, mbpp_eval, he_items, st, adapter_k=1,
                                 cache=cache, save=save_cache,
                                 adapter_load_path=code_adapter_path, adapter_save_path=code_adapter_path)
        save_partial('qa_math_code')
    if gsm_eval and mbpp_eval and not args.skip_routing:
        data = {'known': known, 'qa_main': qa_main, 'qa_ret': qa_ret, 'gsm_train': gsm_train,
                'gsm_eval': gsm_eval, 'mbpp_pool': mbpp_pool, 'mbpp_eval': mbpp_eval}
        routing_res = run_routing_retention(model, tok, freeze, args, data, qa_res, math_res, code_res,
                                            adapter_math=0, adapter_code=1, cache=cache, save=save_cache)
        save_partial('qa_math_code_routing')

    # ---------------- storage / cost summary ----------------
    n_adapters = int(math_res != {}) + int(code_res != {})
    total_adapter_params = n_adapters * slice_params
    defrost_total_s = 0.0
    if math_res:
        defrost_total_s += math_res['train_stats'].get('total_s', 0.0)
    if code_res:
        defrost_total_s += code_res['train_stats'].get('total_s', 0.0)
    storage = {
        'base_params': base_params, 'slice_adapter_params': slice_params, 'n_adapters_trained': n_adapters,
        'total_adapter_params': total_adapter_params,
        'active_params_start': base_params, 'active_params_end': base_params + total_adapter_params,
        'active_growth_pct': round(100.0 * total_adapter_params / base_params, 5),
        'slice_adapter_mb_fp32': round(slice_params * 4 / 1e6, 3),
        'slice_adapter_mb_fp16': round(slice_params * 2 / 1e6, 3),
        'all_adapters_mb_fp32': round(total_adapter_params * 4 / 1e6, 3),
        'all_adapters_mb_fp16': round(total_adapter_params * 2 / 1e6, 3),
    }
    base_hash_end = base_checksum(model)
    out = {
        'args': vars(args), 'model': args.model, 'gpu': torch.cuda.get_device_name(0),
        'torch': torch.__version__, 'd_model': D, 'base_params': base_params,
        'layer_idxs': layer_idxs, 'rank': args.rank,
        'base_weights': {'sha256_start': base_hash_start, 'sha256_end': base_hash_end,
                         'unchanged': bool(base_hash_start == base_hash_end),
                         'trainable_params_initial': trainable_initial},
        'data_sizes': {'qa_main': len(qa_main), 'qa_ret': len(qa_ret), 'known_curated': len(known),
                       'gsm_train': len(gsm_train), 'gsm_eval': len(gsm_eval),
                       'mbpp_pool': len(mbpp_pool), 'mbpp_eval': len(mbpp_eval), 'humaneval': len(he_items)},
        'qa': qa_res, 'math': math_res, 'code': code_res,
        'routing_retention': routing_res,
        'storage': storage,
        'cost': {'defrost_train_total_s': round(defrost_total_s, 2),
                 'defrost_math_s': math_res['train_stats']['total_s'] if math_res else None,
                 'defrost_code_s': code_res['train_stats']['total_s'] if code_res else None,
                 'qa_base_gen_s': qa_res['base']['gen_s']},
        'total_elapsed_s': round(time.time() - t_all, 1),
    }
    out_path = os.path.join(args.out_dir, f's13_{args.tag}.json')
    json.dump(out, open(out_path, 'w'), indent=1)

    npz = {'qa_base_correct': np.array(qa_res['base']['correct'])}
    if math_res:
        npz['math_base_correct'] = np.array(math_res['base_cot']['correct'])
        npz['math_adapter_correct'] = np.array(math_res['math_adapter_cot']['correct'])
        for k in ('rag_top2', f'rag_top{min(args.gsm_rag_k, 9)}'):
            if k in math_res:
                npz[f'math_{k}_correct'] = np.array(math_res[k]['correct'])
        if 'adapter_plus_rag' in math_res:
            npz['math_adapter_plus_rag_correct'] = np.array(math_res['adapter_plus_rag']['correct'])
    if code_res:
        npz['code_base_correct'] = np.array(code_res['base_zs']['correct'])
        npz['code_adapter_correct'] = np.array(code_res['code_adapter_zs']['correct'])
        if f'rag_top{min(args.code_rag_k, 9)}' in code_res:
            npz['code_rag_correct'] = np.array(code_res[f'rag_top{min(args.code_rag_k, 9)}']['correct'])
        if 'adapter_plus_rag' in code_res:
            npz['code_adapter_plus_rag_correct'] = np.array(code_res['adapter_plus_rag']['correct'])
    np.savez_compressed(os.path.join(args.out_dir, f's13_{args.tag}_records.npz'), **npz)
    ckpt = {}
    for k in sorted(freeze.adapters.keys()):
        for l in layer_idxs:
            A, B = freeze.adapters[k][l]
            ckpt[f'A_{k}_{l}'] = A.detach().cpu().half()
            ckpt[f'B_{k}_{l}'] = B.detach().cpu().half()
    ckpt['adapter_ids'] = {'math': 0 if math_res else None, 'code': 1 if code_res else None}
    torch.save(ckpt, os.path.join(args.out_dir, f's13_{args.tag}_state.pt'))
    print(f'[s13] SAVED {out_path} total_elapsed={time.time()-t_all:.1f}s', flush=True)


if __name__ == '__main__':
    main()
