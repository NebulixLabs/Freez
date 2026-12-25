"""
Experiment 2: Synthetic Web-Text Test (~100K parameters)
=========================================================
Objective: Check whether Freeze works on more realistic, web-like text.

Protocol:
  1. Generate a synthetic dataset resembling random web text,
     with general language structure plus entity+fact statements.
  2. Train a ~100K-parameter model on it.
  3. Freeze a portion and store selected facts as vectors, held out from weights.
  4. Evaluate fact recall, perplexity, gate behavior, compute savings.

Metrics:
  - Fact-recall accuracy: Freeze vs no-Freeze
  - Perplexity: no degradation on normal text
  - Gate behavior: when it triggers, false positives and negatives
  - Compute saved vs training facts into weights
  - Baselines: same model without Freeze; same facts trained into weights
"""

import os, sys, json, math, time, random, copy, re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anthracite_core import Anthracite1

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS_DIR = os.path.join(ROOT, 'results', 'exp2')
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Vocabulary ──────────────────────────────────────────────────────────────
# Character-level: printable ASCII 32-126 + special tokens
SPECIAL_TOKS = ['<PAD>', '<BOS>', '<EOS>', '<UNK>']
ASCII_CHARS  = [chr(i) for i in range(32, 127)]   # space, printable ASCII
VOCAB        = SPECIAL_TOKS + ASCII_CHARS
TOK2ID       = {t: i for i, t in enumerate(VOCAB)}
ID2TOK       = {i: t for t, i in TOK2ID.items()}
VOCAB_SIZE   = len(VOCAB)      # 99

PAD_ID = TOK2ID['<PAD>']
BOS_ID = TOK2ID['<BOS>']
EOS_ID = TOK2ID['<EOS>']
UNK_ID = TOK2ID['<UNK>']

def encode(text: str) -> list[int]:
    return [TOK2ID.get(c, UNK_ID) for c in text]

def decode(ids: list[int]) -> str:
    return ''.join(ID2TOK.get(i, '?') for i in ids)


# ─── Synthetic dataset ───────────────────────────────────────────────────────

TEMPLATES_GENERAL = [
    "The {adj} {noun} was found near the {place}.",
    "Scientists discovered that {noun}s can {verb}.",
    "In {year}, the {adj} {noun} became famous.",
    "Many {noun}s live in the {place}.",
    "The {place} is known for its {adj} {noun}s.",
    "A recent study showed that {noun}s often {verb}.",
    "People enjoy {verb}ing in the {place}.",
    "The {adj} {noun} quickly learned to {verb}.",
]

TEMPLATES_FACT = [
    "The capital of {country} is {capital}.",
    "{person} invented the {invention}.",
    "The {animal} lives in {habitat}.",
    "{element} has atomic number {number}.",
    "The {river} flows through {place}.",
]

FILLERS = {
    'adj':       ['small', 'large', 'ancient', 'modern', 'bright', 'dark', 'fast', 'slow'],
    'noun':      ['bird', 'stone', 'tree', 'cloud', 'river', 'tower', 'wheel', 'lamp'],
    'place':     ['forest', 'mountain', 'ocean', 'desert', 'valley', 'island', 'cave'],
    'verb':      ['swim', 'fly', 'run', 'climb', 'sing', 'build', 'explore', 'dive'],
    'year':      ['1850', '1920', '1965', '1972', '2001', '2010', '2015', '2019'],
    'country':   ['Zendaria', 'Arvonia', 'Quelmar', 'Frostholm', 'Sundaris', 'Pyreth'],
    'capital':   ['Zendapolis', 'Arvon City', 'Quelport', 'Frostburg', 'Sunda', 'Pyremar'],
    'person':    ['Dr. Voss', 'Prof. Lund', 'Sir Healy', 'Lady Mira', 'Gen. Torc'],
    'invention': ['aethergraph', 'cryoforge', 'luminator', 'resonator', 'velocitor'],
    'animal':    ['veloxbird', 'stonecrab', 'glowfish', 'dustmole', 'cliffhare'],
    'habitat':   ['deep ocean', 'tundra plains', 'cloud forests', 'underground caves'],
    'element':   ['Vexium', 'Norite', 'Phelium', 'Zarkon', 'Crystite'],
    'number':    ['42', '73', '88', '95', '107', '113'],
    'river':     ['Velox', 'Norath', 'Quelmar', 'Ashfen', 'Dornvale'],
}


def generate_sentence(template: str, rng: random.Random) -> str:
    result = template
    for key, options in FILLERS.items():
        placeholder = '{' + key + '}'
        if placeholder in result:
            result = result.replace(placeholder, rng.choice(options), 1)
    return result


def build_facts_dataset(n_facts: int, seed: int) -> list[dict]:
    """
    Generate a fixed set of facts.  Returns list of dicts with
    'key' (prompt), 'value' (completion), 'full' (complete sentence).
    """
    rng = random.Random(seed + 999)
    facts = []
    for i in range(n_facts):
        t = rng.choice(TEMPLATES_FACT)
        sentence = generate_sentence(t, rng)
        # Key = sentence up to and including "is " / "invented " etc.
        # Simple split: key = everything up to last word, value = last word + '.'
        parts = sentence.rstrip('.').rsplit(' ', 1)
        if len(parts) == 2:
            key, val = parts[0] + ' ', parts[1] + '.'
        else:
            key, val = sentence[:-5], sentence[-5:]
        facts.append({'key': key, 'value': val, 'full': sentence})
    return facts


def build_webtext_dataset(
    n_general: int,
    facts_in_text: list[dict],
    seed: int,
) -> list[str]:
    """
    Mix general sentences with facts that ARE trained into the weights.
    """
    rng = random.Random(seed)
    sentences = []
    for _ in range(n_general):
        t = rng.choice(TEMPLATES_GENERAL)
        sentences.append(generate_sentence(t, rng))
    for f in facts_in_text:
        sentences.append(f['full'])
    rng.shuffle(sentences)
    return sentences


def sentences_to_sequences(
    sentences: list[str],
    max_len: int = 64,
) -> list[list[int]]:
    seqs = []
    for s in sentences:
        ids = [BOS_ID] + encode(s[:max_len - 2]) + [EOS_ID]
        seqs.append(ids)
    return seqs


def collate(batch: list[list[int]], max_len: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    padded = []
    for s in batch:
        s = s[:max_len]
        s = s + [PAD_ID] * (max_len - len(s))
        padded.append(s)
    t = torch.tensor(padded, dtype=torch.long)
    return t[:, :-1], t[:, 1:]


# ─── Training ────────────────────────────────────────────────────────────────

def compute_loss(model, x, y):
    out = model(x)
    return F.cross_entropy(
        out['logits'].reshape(-1, VOCAB_SIZE),
        y.reshape(-1),
        ignore_index=PAD_ID,
    )


def train(model, seqs, n_epochs, batch_size, lr, max_len, device, seed=0):
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    model.train()
    losses = []
    for epoch in range(n_epochs):
        rng.shuffle(seqs)
        epoch_loss, n_b = 0.0, 0
        for i in range(0, len(seqs), batch_size):
            batch = seqs[i:i+batch_size]
            x, y = collate(batch, max_len)
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = compute_loss(model, x, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += loss.item()
            n_b += 1
        sched.step()
        avg = epoch_loss / max(n_b, 1)
        losses.append(avg)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{n_epochs}  loss={avg:.4f}")
    return losses


def measure_ppl(model, seqs, device, max_len=64):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(seqs), 32):
            x, y = collate(seqs[i:i+32], max_len)
            x, y = x.to(device), y.to(device)
            total += compute_loss(model, x, y).item()
            n += 1
    return math.exp(total / max(n, 1))


# ─── Memory encoding ─────────────────────────────────────────────────────────

def encode_to_freeze(model: Anthracite1, texts: list[str], device):
    model.eval()
    vecs = []
    with torch.no_grad():
        for t in texts:
            ids = torch.tensor(encode(t[:30]), dtype=torch.long, device=device)
            if len(ids) == 0:
                ids = torch.zeros(1, dtype=torch.long, device=device)
            emb = model.tok_emb(ids).mean(0)
            vec = model.freeze.query_proj(emb.unsqueeze(0)).squeeze(0)
            vecs.append(vec)
    return torch.stack(vecs)


# ─── Fact recall evaluation ───────────────────────────────────────────────────

def eval_fact_recall(
    model: Anthracite1,
    facts: list[dict],
    device,
    max_new: int = 20,
) -> dict:
    """
    For each fact, give the model the key (prompt) and check if the
    generated text contains the expected value.
    Returns accuracy, per-fact results, and mean gate activation.
    """
    model.eval()
    correct = 0
    gate_vals_all = []
    per_fact = []
    with torch.no_grad():
        for fact in facts:
            prompt_ids = torch.tensor(
                [[BOS_ID] + encode(fact['key'])],
                dtype=torch.long, device=device
            )
            gen_ids = model.generate(prompt_ids, max_new_tokens=max_new, greedy=True)
            gen_text = decode(gen_ids[0, prompt_ids.shape[1]:].tolist())
            # Strip EOS and PAD
            gen_text = gen_text.replace('<EOS>', '').replace('<PAD>', '').strip()

            gate_out = model(prompt_ids, return_gate_vals=True)
            gv = gate_out['gate_vals'].mean().item()
            gate_vals_all.append(gv)

            hit = fact['value'].rstrip('.').lower() in gen_text.lower()
            correct += int(hit)
            per_fact.append({
                'key':      fact['key'],
                'expected': fact['value'],
                'got':      gen_text[:40],
                'hit':      hit,
                'gate':     round(gv, 4),
            })

    return {
        'accuracy':  round(correct / max(len(facts), 1), 4),
        'correct':   correct,
        'total':     len(facts),
        'gate_mean': round(float(np.mean(gate_vals_all)), 4),
        'per_fact':  per_fact,
    }


# ─── Gate analysis ───────────────────────────────────────────────────────────

def eval_gate_behavior(
    model: Anthracite1,
    normal_seqs: list[list[int]],
    fact_prompts: list[list[int]],
    device,
) -> dict:
    """Check gate activates more on unknown facts than on known text."""
    model.eval()
    normal_gates, fact_gates = [], []
    with torch.no_grad():
        for ids_list in normal_seqs[:100]:
            x = torch.tensor([ids_list[:16]], dtype=torch.long, device=device)
            if x.shape[1] < 2:
                continue
            out = model(x, return_gate_vals=True)
            normal_gates.append(out['gate_vals'].mean().item())
        for ids_list in fact_prompts[:50]:
            x = torch.tensor([ids_list[:16]], dtype=torch.long, device=device)
            if x.shape[1] < 2:
                continue
            out = model(x, return_gate_vals=True)
            fact_gates.append(out['gate_vals'].mean().item())
    return {
        'normal_gate_mean': round(float(np.mean(normal_gates)) if normal_gates else 0, 4),
        'fact_gate_mean':   round(float(np.mean(fact_gates)) if fact_gates else 0, 4),
        'gate_differential': round(
            float(np.mean(fact_gates) - np.mean(normal_gates))
            if (normal_gates and fact_gates) else 0, 4
        ),
    }


# ─── Main experiment ─────────────────────────────────────────────────────────

def run_experiment(seed: int) -> dict:
    print(f"\n{'='*60}")
    print(f"Experiment 2 — Web-Text Test  |  seed={seed}")
    print(f"{'='*60}")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = torch.device('cpu')

    # ── Hyperparameters (target ~100K trainable params) ───────────────────
    # d_model=64, d_ff=256, n_heads=2, 1 looped block:
    #   Attn: 4*64^2 = 16384
    #   FFN:  2*64*256 = 32768
    #   iter_emb(4,64): 256
    #   pos_emb(128,64): 8192
    #   tok_emb(99,64): 6336  (tied with head)
    #   LayerNorms + gate: ~8K
    #   Total ≈ 72K trainable
    # Freeze: 64 entries * 2 * 32 = 4096 frozen
    CFG = dict(
        vocab_size       = VOCAB_SIZE,
        d_model          = 64,
        n_heads          = 2,
        d_ff             = 256,
        n_loops          = 4,
        max_seq_len      = 128,
        d_memory         = 32,
        n_freeze_entries = 64,
        top_k            = 4,
        dropout          = 0.1,
    )

    N_FACTS_TOTAL  = 60     # 60 facts generated
    N_FACTS_TEXT   = 30     # 30 facts trained into weights (in text)
    N_FACTS_FREEZE = 20     # 20 facts placed in Freeze only (held out)
    N_FACTS_HELD   = 10     # 10 facts fully held out (never seen, test generalization)
    N_GENERAL      = 2000
    N_EPOCHS       = 50
    BATCH_SIZE     = 32
    LR             = 3e-4
    MAX_LEN        = 64

    # ── Generate facts ────────────────────────────────────────────────────
    all_facts = build_facts_dataset(N_FACTS_TOTAL, seed)
    facts_in_text   = all_facts[:N_FACTS_TEXT]
    facts_in_freeze = all_facts[N_FACTS_TEXT: N_FACTS_TEXT + N_FACTS_FREEZE]
    facts_held_out  = all_facts[N_FACTS_TEXT + N_FACTS_FREEZE:]

    print(f"  Facts in training text:  {len(facts_in_text)}")
    print(f"  Facts in Freeze only:    {len(facts_in_freeze)}")
    print(f"  Facts fully held out:    {len(facts_held_out)}")

    # ── Build datasets ────────────────────────────────────────────────────
    sentences     = build_webtext_dataset(N_GENERAL, facts_in_text, seed)
    all_seqs      = sentences_to_sequences(sentences, MAX_LEN)
    n_val         = int(0.1 * len(all_seqs))
    val_seqs, train_seqs = all_seqs[:n_val], all_seqs[n_val:]

    # Fact prompt sequences (for gate analysis)
    fact_prompt_seqs = sentences_to_sequences([f['key'] for f in facts_in_freeze], MAX_LEN)

    # ── Model A: WITH Freeze ──────────────────────────────────────────────
    print("\n  Training Model A (with Freeze training)...")
    model_a = Anthracite1(**CFG).to(device)
    param_info = model_a.count_params()
    print(f"  Trainable params: {param_info['trainable']:,}")
    print(f"  Frozen buffers:   {param_info['frozen_buffers']:,}")

    t0 = time.time()
    losses_a = train(model_a, train_seqs, N_EPOCHS, BATCH_SIZE, LR, MAX_LEN, device, seed)
    time_a = time.time() - t0
    ppl_a = measure_ppl(model_a, val_seqs, device, MAX_LEN)
    print(f"  Val PPL: {ppl_a:.3f}  |  Time: {time_a:.1f}s")

    # Write Freeze: Freeze-only facts
    freeze_keys = encode_to_freeze(model_a, [f['key'] for f in facts_in_freeze], device)
    freeze_vals = encode_to_freeze(model_a, [f['value'] for f in facts_in_freeze], device)
    model_a.freeze.write(freeze_keys, freeze_vals)

    # Evaluate
    recall_a_text   = eval_fact_recall(model_a, facts_in_text,   device)
    recall_a_freeze = eval_fact_recall(model_a, facts_in_freeze, device)
    recall_a_held   = eval_fact_recall(model_a, facts_held_out,  device)
    gate_a          = eval_gate_behavior(model_a, val_seqs, fact_prompt_seqs, device)

    # ── Model B: WITHOUT Freeze (baseline) ────────────────────────────────
    print("\n  Training Model B (without Freeze - baseline)...")
    cfg_b = {**CFG, 'n_freeze_entries': 1}  # keep structure, but no entries written
    model_b = Anthracite1(**cfg_b).to(device)

    t0 = time.time()
    losses_b = train(model_b, train_seqs, N_EPOCHS, BATCH_SIZE, LR, MAX_LEN, device, seed)
    time_b = time.time() - t0
    ppl_b   = measure_ppl(model_b, val_seqs, device, MAX_LEN)
    print(f"  Val PPL: {ppl_b:.3f}  |  Time: {time_b:.1f}s")

    recall_b_text   = eval_fact_recall(model_b, facts_in_text,   device)
    recall_b_freeze = eval_fact_recall(model_b, facts_in_freeze, device)

    # ── Model C: Facts trained into weights (compute upper bound) ─────────
    print("\n  Training Model C (freeze-facts baked into weights)...")
    # Include Freeze facts in the training text too
    all_sentences_c = build_webtext_dataset(N_GENERAL, facts_in_text + facts_in_freeze, seed)
    seqs_c = sentences_to_sequences(all_sentences_c, MAX_LEN)
    seqs_c_train = seqs_c[n_val:]

    model_c = Anthracite1(**cfg_b).to(device)
    t0 = time.time()
    losses_c = train(model_c, seqs_c_train, N_EPOCHS, BATCH_SIZE, LR, MAX_LEN, device, seed)
    time_c = time.time() - t0
    ppl_c   = measure_ppl(model_c, val_seqs, device, MAX_LEN)
    print(f"  Val PPL: {ppl_c:.3f}  |  Time: {time_c:.1f}s")

    recall_c_freeze = eval_fact_recall(model_c, facts_in_freeze, device)

    # ── Results ───────────────────────────────────────────────────────────
    results = {
        'seed': seed,
        'config': CFG,
        'facts_split': {
            'in_text':   N_FACTS_TEXT,
            'in_freeze': N_FACTS_FREEZE,
            'held_out':  N_FACTS_HELD,
        },
        'model_A_with_freeze': {
            'trainable_params': param_info['trainable'],
            'frozen_buffers':   param_info['frozen_buffers'],
            'train_time_s':     round(time_a, 2),
            'val_ppl':          round(ppl_a, 4),
            'final_loss':       round(losses_a[-1], 4),
            'losses':           [round(l,5) for l in losses_a],
            'recall_facts_in_text':   recall_a_text,
            'recall_facts_in_freeze': recall_a_freeze,
            'recall_facts_held_out':  recall_a_held,
            'gate_behavior':          gate_a,
        },
        'model_B_no_freeze': {
            'train_time_s':     round(time_b, 2),
            'val_ppl':          round(ppl_b, 4),
            'final_loss':       round(losses_b[-1], 4),
            'recall_facts_in_text':   recall_b_text,
            'recall_facts_in_freeze': recall_b_freeze,
        },
        'model_C_baked_facts': {
            'train_time_s':     round(time_c, 2),
            'val_ppl':          round(ppl_c, 4),
            'final_loss':       round(losses_c[-1], 4),
            'recall_facts_in_freeze': recall_c_freeze,
        },
    }

    # Print summary
    print(f"\n  {'Model':<12} {'Val PPL':>8} {'Recall (text)':>14} {'Recall (freeze)':>16} {'Time(s)':>8}")
    print(f"  {'-'*60}")
    print(f"  {'A (w/Freeze)':<12} {ppl_a:>8.3f} {recall_a_text['accuracy']:>14.3f} {recall_a_freeze['accuracy']:>16.3f} {time_a:>8.1f}")
    print(f"  {'B (no Freeze)':<12} {ppl_b:>8.3f} {recall_b_text['accuracy']:>14.3f} {recall_b_freeze['accuracy']:>16.3f} {time_b:>8.1f}")
    print(f"  {'C (baked)':<12} {ppl_c:>8.3f} {'N/A':>14} {recall_c_freeze['accuracy']:>16.3f} {time_c:>8.1f}")
    print(f"\n  Gate behavior (Model A):")
    print(f"    Normal text gate:  {gate_a['normal_gate_mean']:.4f}")
    print(f"    Fact prompt gate:  {gate_a['fact_gate_mean']:.4f}")
    print(f"    Differential:      {gate_a['gate_differential']:.4f}")

    return results


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    SEEDS = [0, 1, 2]
    all_results = {}
    for seed in SEEDS:
        r = run_experiment(seed)
        all_results[f'seed_{seed}'] = r

    out_path = os.path.join(RESULTS_DIR, 'exp2_results.json')
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")
