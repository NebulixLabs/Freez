"""
Extra Experiments
=================
1. Loop depth ablation: n_loops in {1, 2, 4, 8} on the alphabet task.
2. Freeze size scaling: test tokens-per-frozen-param ratio hypothesis (target ~70).
3. Distractor entries: add noisy/wrong entries to Freeze and check robustness.
4. Memory update without retraining: update Freeze after training.

All results saved to results/extra/.
"""

import os, sys, json, math, time, random, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anthracite_core import Anthracite1

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS_DIR = os.path.join(ROOT, 'results', 'extra')
os.makedirs(RESULTS_DIR, exist_ok=True)

# Reuse Exp1 helpers
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'exp1_alphabet'))
from exp1_run import (
    VOCAB_SIZE, BOS_ID, EOS_ID, PAD_ID, Z_ID,
    TEXT_LETTERS, FREEZE_TRAIN_LETTERS,
    encode, decode, build_alphabet_sequences, collate,
    build_freeze_entries, train, measure_ppl, test_continuation,
)

DEVICE = torch.device('cpu')

BASE_CFG = dict(
    vocab_size       = VOCAB_SIZE,
    d_model          = 256,
    n_heads          = 4,
    d_ff             = 1024,
    max_seq_len      = 32,
    d_memory         = 128,
    n_freeze_entries = 128,
    top_k            = 4,
    dropout          = 0.1,
)

TRAIN_CFG = dict(n_epochs=50, batch_size=64, lr=3e-4, max_len=16, device=DEVICE, seed=0)

Z_FACTS = [
    ("Y Z", "Z"), ("after Y comes", "Z"),
    ("X Y Z", "Z"), ("the letter after Y", "Z"),
]
TRAIN_FACTS = [
    ("E follows D", "E"), ("J follows I", "J"),
    ("O follows N", "O"), ("T follows S", "T"), ("Y follows X", "Y"),
]


def make_and_train(n_loops: int, seed: int = 0):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    cfg = {**BASE_CFG, 'n_loops': n_loops}
    model = Anthracite1(**cfg).to(DEVICE)
    seqs = build_alphabet_sequences(8000, seed=seed)
    losses = train(model, seqs, **TRAIN_CFG)
    ppl = measure_ppl(model, seqs[:800], DEVICE)

    # Write Freeze
    train_k, train_v = build_freeze_entries(model, TRAIN_FACTS, DEVICE)
    z_k, z_v         = build_freeze_entries(model, Z_FACTS, DEVICE)
    all_k = torch.cat([train_k, z_k])
    all_v = torch.cat([train_v, z_v])
    model.freeze.write(all_k, all_v)
    return model, losses, ppl


# ══════════════════════════════════════════════════════════════════════════════
# Extra 1: Loop depth ablation
# ══════════════════════════════════════════════════════════════════════════════

def exp_loop_ablation():
    print("\n[Extra 1] Loop depth ablation")
    results = {}
    for n_loops in [1, 2, 4, 8]:
        print(f"  n_loops={n_loops}")
        t0 = time.time()
        model, losses, ppl = make_and_train(n_loops)
        elapsed = time.time() - t0
        z_res = test_continuation(model, "WXYZ", 4, DEVICE, f"loops_{n_loops}_Z")
        ab_res = test_continuation(model, "ABCD", 4, DEVICE, f"loops_{n_loops}_ABCD")
        params = model.count_params()['trainable']
        results[f'loops_{n_loops}'] = {
            'n_loops':   n_loops,
            'params':    params,
            'val_ppl':   round(ppl, 4),
            'final_loss':round(losses[-1], 4),
            'train_s':   round(elapsed, 2),
            'Z_found':   z_res['z_found'],
            'gate_on_Z': round(z_res['gate_mean'], 4),
            'gate_on_AB':round(ab_res['gate_mean'], 4),
        }
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Extra 2: Freeze size scaling (tokens-per-frozen-param ratio test)
# ══════════════════════════════════════════════════════════════════════════════

def exp_freeze_scaling():
    """
    For a fixed number of training tokens, vary the number of Freeze entries
    and measure how many tokens per frozen parameter are needed for reliable recall.
    Hypothesis: ~70 tokens per frozen parameter.
    """
    print("\n[Extra 2] Freeze size scaling")
    # Training tokens (approximate): 8000 seqs * avg_len ~8 chars = ~64K tokens
    N_TRAIN_TOKENS = 8000 * 8  # estimate

    results = {}
    for n_entries in [4, 8, 16, 32, 64, 128]:
        torch.manual_seed(0); random.seed(0); np.random.seed(0)
        cfg = {**BASE_CFG, 'n_loops': 4, 'n_freeze_entries': n_entries}
        model = Anthracite1(**cfg).to(DEVICE)
        seqs  = build_alphabet_sequences(8000, seed=0)
        train(model, seqs, **TRAIN_CFG)

        # Freeze entries: use only as many Z-related facts as we have entries
        z_k, z_v = build_freeze_entries(model, Z_FACTS[:min(4, n_entries)], DEVICE)
        model.freeze.write(z_k, z_v)

        frozen_params = n_entries * 2 * BASE_CFG['d_memory']
        ratio = N_TRAIN_TOKENS / max(frozen_params, 1)
        z_res = test_continuation(model, "WXYZ", 4, DEVICE, f"n_entries_{n_entries}")

        results[f'n_entries_{n_entries}'] = {
            'n_entries':     n_entries,
            'frozen_params': frozen_params,
            'train_tokens':  N_TRAIN_TOKENS,
            'tok_per_param': round(ratio, 2),
            'Z_found':       z_res['z_found'],
            'gate_mean':     round(z_res['gate_mean'], 4),
        }
        print(f"  n_entries={n_entries:4d}  frozen_params={frozen_params:6d}  "
              f"tok/param={ratio:6.1f}  Z_found={z_res['z_found']}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Extra 3: Distractor entries
# ══════════════════════════════════════════════════════════════════════════════

def exp_distractor_entries():
    """
    Add noisy/wrong entries alongside Z's correct entry and check robustness.
    """
    print("\n[Extra 3] Distractor entries")
    model, losses, ppl = make_and_train(4)
    z_k, z_v = build_freeze_entries(model, Z_FACTS, DEVICE)

    results = {}
    for n_distractors in [0, 4, 16, 64]:
        test_model = copy.deepcopy(model)
        if n_distractors == 0:
            test_model.freeze.write(z_k, z_v)
        else:
            # Random distractor keys and values
            torch.manual_seed(42)
            dist_k = torch.randn(n_distractors, BASE_CFG['d_memory'])
            dist_v = torch.randn(n_distractors, BASE_CFG['d_memory'])
            all_k = torch.cat([z_k, dist_k])
            all_v = torch.cat([z_v, dist_v])
            if all_k.shape[0] > BASE_CFG['n_freeze_entries']:
                all_k = all_k[:BASE_CFG['n_freeze_entries']]
                all_v = all_v[:BASE_CFG['n_freeze_entries']]
            test_model.freeze.write(all_k, all_v)

        z_res = test_continuation(test_model, "WXYZ", 4, DEVICE, f"distractors_{n_distractors}")
        results[f'distractors_{n_distractors}'] = {
            'n_distractors': n_distractors,
            'Z_found':       z_res['z_found'],
            'gate_mean':     round(z_res['gate_mean'], 4),
        }
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Extra 4: Memory update without retraining
# ══════════════════════════════════════════════════════════════════════════════

def exp_memory_update():
    """
    Train model, then update Freeze with new entries WITHOUT retraining.
    Shows that Freeze can be updated post-deployment.
    """
    print("\n[Extra 4] Memory update without retraining")
    model, losses, ppl = make_and_train(4)

    # Step 1: Empty memory — Z should fail
    res_empty = test_continuation(model, "WXYZ", 4, DEVICE, "before_update")

    # Step 2: Write Z into memory — no retraining
    z_k, z_v = build_freeze_entries(model, Z_FACTS, DEVICE)
    model.freeze.write(z_k, z_v)
    res_after = test_continuation(model, "WXYZ", 4, DEVICE, "after_update")

    # Step 3: Clear memory again
    model.freeze.mask[:] = False
    res_cleared = test_continuation(model, "WXYZ", 4, DEVICE, "after_clear")

    return {
        'before_update': res_empty,
        'after_update':  res_after,
        'after_clear':   res_cleared,
        'memory_update_works': res_after['z_found'] and not res_empty['z_found'],
    }


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    all_results = {}
    all_results['loop_ablation']    = exp_loop_ablation()
    all_results['freeze_scaling']   = exp_freeze_scaling()
    all_results['distractor_test']  = exp_distractor_entries()
    all_results['memory_update']    = exp_memory_update()

    out_path = os.path.join(RESULTS_DIR, 'extra_results.json')
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nExtra results saved to {out_path}")

    # Quick summary
    print("\n[Loop Ablation Summary]")
    for k, v in all_results['loop_ablation'].items():
        print(f"  loops={v['n_loops']}  ppl={v['val_ppl']}  Z={v['Z_found']}  gate={v['gate_on_Z']}")

    print("\n[Freeze Scaling Summary]")
    for k, v in all_results['freeze_scaling'].items():
        print(f"  entries={v['n_entries']:4d}  tok/param={v['tok_per_param']:7.1f}  Z={v['Z_found']}")

    print("\n[Distractor Summary]")
    for k, v in all_results['distractor_test'].items():
        print(f"  distractors={v['n_distractors']:4d}  Z={v['Z_found']}")

    print("\n[Memory Update]")
    mu = all_results['memory_update']
    print(f"  Before: Z={mu['before_update']['z_found']}  After: Z={mu['after_update']['z_found']}  Cleared: Z={mu['after_clear']['z_found']}")
    print(f"  Works: {mu['memory_update_works']}")
