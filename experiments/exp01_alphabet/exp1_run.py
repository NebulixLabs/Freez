"""
Experiment 1 (v2): Alphabet Test  --  Anthracite 1
=====================================================
Uses v2 logit-freeze architecture (logit_freeze=True, tie_weights=False).
This resolves the CE-suppression problem found in v1 smoke tests.

For the full analysis of v1 vs v2 see ARCHITECTURE_DECISIONS.md ADR-008.

Protocol:
  - Train ~1M-param looped transformer on alphabet sequences from A-Y.
    Z never appears anywhere in training text.
  - v2 Freeze: store values as tok_emb.weight[Z].detach() (stable input
    embedding). Logit correction = gate * retrieved @ tok_emb.T, applied
    AFTER the LM head (bypasses CE-suppressed lm_head.weight[Z]).
  - Test: does the model output Z after Y when Z is in Freeze?
  - Controls: empty / random / wrong memory, loop depth comparison, 3 seeds.
"""
import os, sys, json, math, time, random, copy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from anthracite_core import Anthracite1

ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, 'results', 'exp1')
LOGS_DIR    = os.path.join(ROOT, 'logs')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR,    exist_ok=True)

# ── Vocabulary ──────────────────────────────────────────────────────────────
SPECIAL    = ['<PAD>', '<BOS>', '<EOS>']
LETTERS    = [chr(ord('A') + i) for i in range(26)]
VOCAB      = SPECIAL + LETTERS
TOK2ID     = {t: i for i, t in enumerate(VOCAB)}
ID2TOK     = {i: t for t, i in TOK2ID.items()}
VOCAB_SIZE = len(VOCAB)       # 29

PAD_ID = TOK2ID['<PAD>']
BOS_ID = TOK2ID['<BOS>']
EOS_ID = TOK2ID['<EOS>']
Z_ID   = TOK2ID['Z']

# All 25 letters A-Y used in training text. Z fully held out.
TRAIN_LETTERS = LETTERS[:-1]   # A..Y

def encode(text):  return [TOK2ID[c] for c in text if c in TOK2ID]
def decode(ids):   return ''.join(ID2TOK.get(i, '?') for i in ids)


# ── Dataset ─────────────────────────────────────────────────────────────────

def build_alphabet_sequences(n, min_len=3, max_len=12, seed=0):
    rng = random.Random(seed); seqs = []; cycle = TRAIN_LETTERS * 10
    for _ in range(n):
        s = rng.randint(0, len(cycle) - max_len - 1)
        l = rng.randint(min_len, max_len)
        seqs.append([BOS_ID] + encode(''.join(cycle[s:s+l])) + [EOS_ID])
    return seqs

def collate(batch, max_len=16):
    padded = [(s[:max_len] + [PAD_ID] * (max_len - len(s[:max_len]))) for s in batch]
    t = torch.tensor(padded, dtype=torch.long)
    return t[:, :-1], t[:, 1:]


# ── Freeze encoding (v2: values = tok_emb row) ──────────────────────────────

def build_freeze_entries_v2(model, facts, device):
    """
    facts: list of (key_text, value_token_id)
    Keys : query_proj(mean_pool(tok_emb(key_text)))  [d_memory]
    Values: tok_emb.weight[value_token_id].detach()  [d_model]
    """
    model.eval(); ks = []; vs = []
    with torch.no_grad():
        for kt, val_id in facts:
            ki = torch.tensor(encode(kt) or [PAD_ID], dtype=torch.long, device=device)
            kv = model.freeze.query_proj(model.tok_emb(ki).mean(0, keepdim=True)).squeeze(0)
            vv = model.tok_emb.weight[val_id].detach().clone()
            ks.append(kv); vs.append(vv)
    return torch.stack(ks), torch.stack(vs)


# ── Training ─────────────────────────────────────────────────────────────────

def compute_loss(model, x, y):
    return F.cross_entropy(
        model(x)['logits'].reshape(-1, VOCAB_SIZE), y.reshape(-1), ignore_index=PAD_ID)

def train(model, seqs, n_epochs, batch_size, lr, max_len, device, seed=0):
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    model.train(); losses = []
    for epoch in range(n_epochs):
        rng.shuffle(seqs); el = 0.0; nb = 0
        for i in range(0, len(seqs), batch_size):
            x, y = collate(seqs[i:i+batch_size], max_len)
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); lv = compute_loss(model, x, y); lv.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            el += lv.item(); nb += 1
        sch.step(); avg = el / max(nb, 1); losses.append(avg)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{n_epochs}  loss={avg:.4f}")
    return losses

def measure_ppl(model, seqs, device, max_len=16):
    model.eval(); tot = 0.0; n = 0
    with torch.no_grad():
        for i in range(0, len(seqs), 128):
            x, y = collate(seqs[i:i+128], max_len)
            x, y = x.to(device), y.to(device)
            tot += compute_loss(model, x, y).item(); n += 1
    return math.exp(tot / max(n, 1))


# ── Probe ────────────────────────────────────────────────────────────────────

def test_continuation(model, prompt, n_tokens, device, label=''):
    model.eval()
    ids = torch.tensor([[BOS_ID] + encode(prompt)], dtype=torch.long, device=device)
    with torch.no_grad():
        out_ids  = model.generate(ids, max_new_tokens=n_tokens, greedy=True)
        gate_out = model(ids, return_gate_vals=True)
        gate_val = gate_out['gate_vals'].mean().item()
        top3     = model(ids)['logits'][0, -1, :].topk(3)
        t3t      = [ID2TOK.get(i.item(), '?') for i in top3.indices]
        t3p      = top3.values.softmax(0).tolist()
        pz       = model(ids)['logits'][0, -1, :].softmax(0)[Z_ID].item()

    new_tokens = decode(out_ids[0, ids.shape[1]:].tolist()
                        ).replace('<EOS>', '').replace('<PAD>', '')
    z_found = 'Z' in new_tokens
    top3_str = ' '.join(f"{t}({p:.2f})" for t, p in zip(t3t, t3p))
    print(f"  [{label:24s}] '{prompt}'->"
          f"'{new_tokens[:6]}' top3=[{top3_str}] P(Z)={pz:.4f} gate={gate_val:.3f}")
    return {'label': label, 'prompt': prompt, 'new_tokens': new_tokens,
            'z_found': z_found, 'gate_mean': round(gate_val, 5),
            'top3_tokens': t3t, 'top3_probs': [round(p, 4) for p in t3p],
            'p_z': round(pz, 6)}


# ── Main experiment ───────────────────────────────────────────────────────────

def run_experiment(seed, n_loops_list=[1, 4]):
    print(f"\n{'='*60}\nExperiment 1 (v2 logit-freeze) | seed={seed}\n{'='*60}")
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")

    # Approx 820K trainable params (d=256, d_ff=1024, 1 looped block)
    CFG = dict(
        vocab_size=VOCAB_SIZE, d_model=256, n_heads=4, d_ff=1024,
        max_seq_len=32, d_memory=128, n_freeze_entries=128, top_k=4, dropout=0.1,
    )
    N_EPOCHS = 100; BATCH_SIZE = 128; LR = 3e-4; MAX_LEN = 16

    all_seqs = build_alphabet_sequences(8000, seed=seed)
    n_val    = int(0.1 * len(all_seqs))
    val_seqs, train_seqs = all_seqs[:n_val], all_seqs[n_val:]
    print(f"  train={len(train_seqs)}  val={len(val_seqs)}")
    print(f"  Training letters: A-Y (25 letters). Z fully held out.")

    # Freeze facts: (key_text, token_id)
    Z_FACTS = [
        ("Y Z",               Z_ID),
        ("after Y comes",     Z_ID),
        ("X Y Z",             Z_ID),
        ("the letter after Y",Z_ID),
    ]

    all_results = {}
    for n_loops in n_loops_list:
        print(f"\n--- n_loops={n_loops} ---")
        model = Anthracite1(
            **{**CFG, 'n_loops': n_loops},
            logit_freeze=True, tie_weights=False,
        ).to(device)
        pi = model.count_params()
        print(f"  Trainable={pi['trainable']:,}  Frozen_buf={pi['frozen_buffers']:,}")

        t0 = time.time()
        losses = train(model, train_seqs, N_EPOCHS, BATCH_SIZE, LR, MAX_LEN, device, seed)
        elapsed = time.time() - t0
        vp = measure_ppl(model, val_seqs, device, MAX_LEN)
        print(f"  Val PPL={vp:.3f}  time={elapsed:.1f}s")

        # Baseline: P(Z) before Freeze
        ids_vwxy = torch.tensor([[BOS_ID] + encode("VWXY")], dtype=torch.long, device=device)
        pz_base = model(ids_vwxy)['logits'][0, -1, :].softmax(0)[Z_ID].item()

        # Write Z into Freeze
        zk, zv = build_freeze_entries_v2(model, Z_FACTS, device)
        model.freeze.write(zk, zv)
        pz_freeze = model(ids_vwxy)['logits'][0, -1, :].softmax(0)[Z_ID].item()
        print(f"  P(Z) before Freeze: {pz_base:.6f}  after: {pz_freeze:.6f}  "
              f"delta={pz_freeze-pz_base:+.6f}")

        ctrl_no_z = test_continuation(model, "VWXY", 5, device, "ctrl_no_Z_in_text")
        ctrl_z    = test_continuation(model, "VWXY", 5, device, "Z_in_freeze")
        ctrl_ab   = test_continuation(model, "ABCD", 5, device, "ABCD_known")
        ctrl_rs   = test_continuation(model, "RSTU", 5, device, "RSTU_known")

        # Controls
        em = copy.deepcopy(model); em.freeze.clear()
        ctrl_emp = test_continuation(em, "VWXY", 5, device, "empty_memory")

        rm = copy.deepcopy(model)
        rm.freeze.keys  = torch.randn_like(rm.freeze.keys)
        rm.freeze.values= torch.randn_like(rm.freeze.values)
        rm.freeze.mask[:len(zk)] = True
        ctrl_rnd = test_continuation(rm, "VWXY", 5, device, "random_memory")

        wm = copy.deepcopy(model)
        wk, wv = build_freeze_entries_v2(model, [("after Y", T_A := TOK2ID['A']),
                                                  ("Y Z",    T_A)], device)
        wm.freeze.write(wk, wv)
        ctrl_wng = test_continuation(wm, "VWXY", 5, device, "wrong_memory(Z->A)")

        all_results[f'loops_{n_loops}'] = {
            'n_loops':   n_loops,
            'trainable': pi['trainable'],
            'val_ppl':   round(vp, 4),
            'final_loss':round(losses[-1], 4),
            'losses':    [round(l, 5) for l in losses],
            'train_s':   round(elapsed, 2),
            'p_z_base':  round(pz_base,  6),
            'p_z_freeze':round(pz_freeze, 6),
            'delta_z':   round(pz_freeze - pz_base, 6),
            'ctrl_no_Z':  ctrl_no_z,
            'Z_in_freeze':ctrl_z,
            'ABCD_known': ctrl_ab,
            'RSTU_known': ctrl_rs,
            'ctrl_empty': ctrl_emp,
            'ctrl_random':ctrl_rnd,
            'ctrl_wrong': ctrl_wng,
        }
    return all_results


if __name__ == '__main__':
    SEEDS = [0, 1, 2]
    all_seed_results = {}
    for seed in SEEDS:
        all_seed_results[f'seed_{seed}'] = run_experiment(seed, n_loops_list=[1, 4])

    out_path = os.path.join(RESULTS_DIR, 'exp1_results.json')
    with open(out_path, 'w') as f:
        json.dump(all_seed_results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    print("\n" + "="*70)
    print("SUMMARY -- Experiment 1 (v2 logit-freeze)")
    print("="*70)
    print(f"{'Seed':>5} {'Loops':>6} {'Val PPL':>9} {'P(Z) no Freeze':>15} "
          f"{'P(Z) w/Freeze':>14} {'Z found':>8}")
    print("-"*70)
    for sk, sv in all_seed_results.items():
        sn = sk.split('_')[1]
        for lk, lv in sv.items():
            zf  = lv.get('Z_in_freeze', {})
            print(f"  {sn:>3}   {lv['n_loops']:>5}   {lv['val_ppl']:>8.3f}   "
                  f"{lv['p_z_base']:>14.6f}   {lv['p_z_freeze']:>13.6f}   "
                  f"{str(zf.get('z_found')):>7}")
