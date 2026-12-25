"""Shared-weight sequential baseline for Exp24: one internal adapter trained sequentially on
all synthetic slices (same per-slice recipe as the routed slice adapters). Measures forgetting."""
import argparse, json, os, random, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from if_data import build_freeze_slices, gold_match
from if_lib import get_model_and_tok, InternalFreeze, generate_batch, train_slice_adapter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    ap.add_argument('--cache-dir', default='/content/freeze_v6/cache')
    ap.add_argument('--out-dir', default='/content/freeze_v6/results')
    ap.add_argument('--tag', default='shared_rank32')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-slices', type=int, default=8)
    ap.add_argument('--n-entities', type=int, default=10)
    ap.add_argument('--n-eval-per-slice', type=int, default=12)
    ap.add_argument('--layers', default='8,12,16,20,23')
    ap.add_argument('--rank', type=int, default=32)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--train-batch', type=int, default=8)
    ap.add_argument('--max-new-tokens', type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    t_all = time.time()
    model, tok = get_model_and_tok(args.model, args.cache_dir)
    base_params = int(sum(p.numel() for p in model.parameters()))
    layer_idxs = [int(x) for x in args.layers.split(',')]
    freeze = InternalFreeze(model, layer_idxs, rank=args.rank, seed=args.seed)
    model._freeze_ref = freeze
    freeze.add_slice(0)
    slice_params = freeze.params_per_slice()
    slices = build_freeze_slices(args.n_slices, args.n_entities, args.n_eval_per_slice, seed=args.seed)
    K = len(slices)
    eval_qs = [[x['q'] for x in sl['eval']] for sl in slices]
    eval_gold = [[x['a'] for x in sl['eval']] for sl in slices]

    def eval_matrix():
        rows = []
        for s in range(K):
            ans, _ = generate_batch(model, tok, freeze, eval_qs[s], adapter_k=0,
                                    max_new_tokens=args.max_new_tokens, batch_size=12)
            rows.append(round(float(np.mean([gold_match(a, g) for a, g in zip(ans, eval_gold[s])])), 4))
        return rows

    stages = []; matrix = []

    def save(partial=True):
        out = {'args': vars(args), 'n_slices': K, 'rank': args.rank, 'params': slice_params,
               'base_params': base_params, 'stages': stages,
               'forgetting_matrix_rows_stage_cols_slice': matrix,
               'final_per_slice_acc': matrix[-1] if matrix else None,
               'final_mean_acc': round(float(np.mean(matrix[-1])), 4) if matrix else None,
               'elapsed_s': round(time.time() - t_all, 1), 'partial': partial}
        json.dump(out, open(os.path.join(args.out_dir, f's12b_{args.tag}.json'), 'w'), indent=1)

    print('[s12b] start', json.dumps(vars(args)), flush=True)
    for s in range(K):
        ts = time.time()
        stt = train_slice_adapter(model, tok, freeze, 0, slices[s]['train'], epochs=args.epochs,
                                  lr=args.lr, batch_size=args.train_batch,
                                  log_prefix='  [shared]', seed=args.seed)
        row = eval_matrix()
        matrix.append(row)
        stages.append({'stage': s, 'trained_slice': s, 'train_s': stt['train_s'],
                       'wall_s': round(time.time() - ts, 2),
                       'first_batch_loss': stt['first_batch_loss'],
                       'final_batch_loss': stt['final_batch_loss'],
                       'epoch_losses': stt['epoch_losses'], 'acc_after_stage': row})
        print(f'[s12b] stage {s+1}/{K} train={stt["train_s"]:.1f}s '
              f'loss {stt["first_batch_loss"]} -> {stt["final_batch_loss"]} acc={row}', flush=True)
        save(partial=True)
    save(partial=False)
    print(f'[s12b] DONE final={matrix[-1]} mean={np.mean(matrix[-1]):.3f} saved', flush=True)


if __name__ == '__main__':
    main()
