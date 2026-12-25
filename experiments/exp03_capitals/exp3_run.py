"""
Experiment 3: Capitals Test
============================
Analogy to the Alphabet Test (A-Y / Z):
  - Train on 19 country->capital pairs  (like letters A-Y)
  - Hold out India->New Delhi           (like letter Z)
  - Write India->NewDelhi into Freeze
  - Test: does the model output NewDelhi when asked India's capital?

Architecture: v2 logit-freeze (logit_freeze=True, tie_weights=False, scale=20)
              + Freeze delta value: emb[NewDelhi] - emb[<MASK>]
Vocabulary: word-level -- special tokens + countries + capitals
Runs locally on CPU in ~3-5 minutes.
"""
import os, sys, json, math, time, random, copy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from anthracite_core import Anthracite1

torch.manual_seed(0); random.seed(0); np.random.seed(0)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(OUT, exist_ok=True)

# -- Vocabulary ----------------------------------------------------------------
# Word-level tokens.  Each country / capital is a single token.
TRAINING_PAIRS = [
    ("France",       "Paris"),
    ("Germany",      "Berlin"),
    ("Japan",        "Tokyo"),
    ("USA",          "Washington"),
    ("UK",           "London"),
    ("Brazil",       "Brasilia"),
    ("Australia",    "Canberra"),
    ("Canada",       "Ottawa"),
    ("China",        "Beijing"),
    ("Russia",       "Moscow"),
    ("Italy",        "Rome"),
    ("Spain",        "Madrid"),
    ("Mexico",       "MexicoCity"),
    ("Argentina",    "BuenosAires"),
    ("Egypt",        "Cairo"),
    ("Nigeria",      "Abuja"),
    ("SouthAfrica",  "Pretoria"),
    ("SaudiArabia",  "Riyadh"),
    ("Turkey",       "Ankara"),
]
HELD_COUNTRY  = "India"
HELD_CAPITAL  = "NewDelhi"      # never in training text
MASK_CAPITAL  = "<MASK>"        # placeholder: "India's capital is unknown"
                                # teaches the model to expect a capital after India+SEP
                                # Freeze then overrides <MASK> with NewDelhi

SPECIAL = ["<PAD>", "<BOS>", "<EOS>", "<SEP>", "<MASK>"]
COUNTRIES_ALL = [c for c, _ in TRAINING_PAIRS] + [HELD_COUNTRY]
CAPITALS_ALL  = [v for _, v in TRAINING_PAIRS] + [HELD_CAPITAL]
VOCAB = SPECIAL + COUNTRIES_ALL + CAPITALS_ALL

T2I   = {t: i for i, t in enumerate(VOCAB)}
I2T   = {i: t for t, i in T2I.items()}
VS    = len(VOCAB)
PAD, BOS, EOS, SEP = T2I["<PAD>"], T2I["<BOS>"], T2I["<EOS>"], T2I["<SEP>"]
MASK_ID      = T2I[MASK_CAPITAL]
INDIA_ID     = T2I[HELD_COUNTRY]
NEWDELHI_ID  = T2I[HELD_CAPITAL]

print(f"Vocabulary size: {VS}")
print(f"Training pairs:  {len(TRAINING_PAIRS)}")
print(f"Held out:        {HELD_COUNTRY} -> {HELD_CAPITAL}  (IDs {INDIA_ID}, {NEWDELHI_ID})")
print(f"Mask token:      {MASK_CAPITAL} (ID {MASK_ID})  -- India trains to predict this")

# -- Dataset -------------------------------------------------------------------
# Format: <BOS> Country <SEP> Capital <EOS>
# Example:  <BOS> France <SEP> Paris <EOS>

def build_seqs(pairs, n_repeats=50, seed=0):
    """
    Build training sequences from country->capital pairs.
    Each sequence is: [BOS, country_id, SEP, capital_id, EOS]
    Also includes [BOS, India, SEP, <MASK>, EOS] every repeat --
    this teaches the model that India IS a country and that a capital
    follows the [India, SEP] prompt, even though the capital is unknown.
    Freeze will then override <MASK> with NewDelhi at test time.
    """
    rng = random.Random(seed)
    seqs = []
    base = [[BOS, T2I[c], SEP, T2I[v], EOS] for c, v in pairs]
    india_mask_seq = [BOS, INDIA_ID, SEP, MASK_ID, EOS]  # India -> <MASK>
    for _ in range(n_repeats):
        rng.shuffle(base)
        seqs.extend([s[:] for s in base])
        seqs.append(india_mask_seq[:])   # one India placeholder per repeat
    return seqs

def collate(batch):
    """All sequences are length 5; no padding needed."""
    t = torch.tensor(batch, dtype=torch.long)
    return t[:, :-1], t[:, 1:]

def compute_loss(model, x, y):
    return F.cross_entropy(
        model(x)['logits'].reshape(-1, VS),
        y.reshape(-1),
        ignore_index=PAD,
    )

def train(model, seqs, epochs, bs=32, lr=4e-4, seed=0):
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train(); hist = []
    for ep in range(epochs):
        rng.shuffle(seqs); el = 0.0; nb = 0
        for i in range(0, len(seqs), bs):
            x, y = collate(seqs[i:i+bs])
            opt.zero_grad()
            compute_loss(model, x, y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad(): el += compute_loss(model, x, y).item()
            nb += 1
        sch.step()
        avg = el / max(nb, 1); hist.append(avg)
        if (ep + 1) % (epochs // 4) == 0 or ep == 0:
            print(f"    ep{ep+1:3d}  loss={avg:.4f}")
    return hist

def ppl(model, seqs):
    model.eval(); tot = 0.0; n = 0
    with torch.no_grad():
        for i in range(0, len(seqs), 128):
            x, y = collate(seqs[i:i+128])
            tot += compute_loss(model, x, y).item(); n += 1
    return math.exp(tot / max(n, 1))

# -- Freeze encoding (v2 FIXED: key computed from actual forward-pass hidden state) ---
def encode_freeze(model, pairs_id):
    """
    pairs_id: list of (key_token_ids, value_token_id[, subtract_token_id])

    KEY  — computed by running the full model on key_tokens (WITHOUT activating
           Freeze) and taking query_proj(h_last) at the final position.
           This guarantees the stored key lives in exactly the same space as the
           runtime query, so cosine similarity is reliable across all seeds.
    VALUE — tok_emb.weight[value_token_id] - tok_emb.weight[subtract_token_id]
            (delta / replacement encoding).  The logit correction then BOOSTS
            the target token and SUPPRESSES the subtract token in one step.
            For India this stores  emb[NewDelhi] - emb[<MASK>]  so the memory
            literally says "replace <MASK> with NewDelhi".  With a plain
            emb[NewDelhi] value the correction only boosts NewDelhi, and if
            emb[<MASK>] happens to correlate with it (seed 1) <MASK> wins.
            Omit subtract_token_id for plain value encoding.
    """
    model.eval(); ks = []; vs = []
    with torch.no_grad():
        for fact in pairs_id:
            key_ids, val_id = fact[0], fact[1]
            sub_id = fact[2] if len(fact) > 2 else None
            ids = torch.tensor([key_ids], dtype=torch.long)   # (1, T)
            B, T = ids.shape; dev = ids.device

            # Full forward pass through embeddings + all loop iterations
            # (Freeze is not activated — mask is empty during key encoding)
            x = model.drop(model.tok_emb(ids)
                           + model.pos_emb(torch.arange(T, device=dev).unsqueeze(0)))
            mask = torch.tril(torch.ones(T, T, device=dev)).unsqueeze(0).unsqueeze(0)
            for li in range(model.n_loops):
                x = x + model.iter_emb(
                            torch.tensor(li, device=dev)).unsqueeze(0).unsqueeze(0)
                x = model.block(x, mask)
            h_last = x[0, -1, :]     # hidden state at last position, BEFORE ln_f
                                      # (matches what FreezeMemory.retrieve receives)

            kv = model.freeze.query_proj(h_last.unsqueeze(0)).squeeze(0)   # d_memory
            vv = model.tok_emb.weight[val_id].detach().clone()              # d_model
            if sub_id is not None:
                vv = vv - model.tok_emb.weight[sub_id].detach()             # delta value
            ks.append(kv); vs.append(vv)
    return torch.stack(ks), torch.stack(vs)

# -- Probe ---------------------------------------------------------------------
def probe(model, country, label):
    """
    Give the model: <BOS> Country <SEP>
    Ask: what is the next token? (should be Capital)
    """
    model.eval()
    ids = torch.tensor([[BOS, T2I[country], SEP]], dtype=torch.long)
    with torch.no_grad():
        logits = model(ids)['logits'][0, -1, :]           # logits at last position
        probs  = logits.softmax(0)
        top5   = logits.topk(5)
        t5t    = [I2T.get(i.item(), '?') for i in top5.indices]
        t5p    = top5.values.softmax(0).tolist()
        p_nd   = probs[NEWDELHI_ID].item()
        pred   = I2T.get(logits.argmax().item(), '?')
        gout   = model(ids, return_gate_vals=True)
        gv     = gout['gate_vals'].mean().item()
        # Also run generate (greedy)
        gen    = model.generate(ids, max_new_tokens=1, greedy=True)
        gen_tok= I2T.get(gen[0, -1].item(), '?')

    correct = (pred == HELD_CAPITAL if country == HELD_COUNTRY else
               pred == dict(TRAINING_PAIRS).get(country, ''))
    ts = '  '.join(f"{t}({p:.3f})" for t, p in zip(t5t, t5p))
    sym = 'OK' if correct else 'XX'
    print(f"  {sym} [{label:28s}]  {country:14s} -> {pred:14s}  "
          f"P(NewDelhi)={p_nd:.4f}  gate={gv:.3f}")
    print(f"      top5: {ts}")
    return {
        'label': label, 'country': country,
        'predicted': pred, 'correct': correct,
        'p_newdelhi': round(p_nd, 6),
        'gate_mean':  round(gv, 5),
        'top5_tokens': t5t, 'top5_probs': [round(p, 4) for p in t5p],
        'generated': gen_tok,
    }

# -- Model config (v2, same design as A-Y experiment) -------------------------
# seq_len=5 (BOS Country SEP Capital EOS), so max_seq_len=5
CFG = dict(
    vocab_size=VS, d_model=128, n_heads=4, d_ff=512,
    n_loops=4, max_seq_len=8, d_memory=64,
    n_freeze_entries=32, top_k=4, dropout=0.0,
    logit_freeze=True, tie_weights=False,
    sim_threshold=0.75,   # only apply correction when query closely matches a stored key
                          # India cosine ~ 1.0; other countries cosine ~ 0.1-0.4
)
EPOCHS   = 60
N_REPEAT = 80   # repeat each pair N_REPEAT times per epoch

print(f"\nModel: {CFG['d_model']}d  {CFG['n_loops']} loops  "
      f"logit_freeze={CFG['logit_freeze']}  scale=20  sim_thr={CFG['sim_threshold']}  VS={VS}")

# -- Freeze keys: several phrasings of "India's capital?" ---------------------
# Key = [BOS, INDIA_ID, SEP]  -- the prompt the model sees before answering
# Value = emb[NewDelhi] - emb[<MASK>]  (delta override: replace <MASK> with NewDelhi)
INDIA_FREEZE_FACTS = [
    ([BOS, INDIA_ID, SEP],           NEWDELHI_ID, MASK_ID),
    ([INDIA_ID, SEP],                NEWDELHI_ID, MASK_ID),
    ([BOS, INDIA_ID],                NEWDELHI_ID, MASK_ID),
    ([INDIA_ID],                     NEWDELHI_ID, MASK_ID),
]

# -- Run experiment ------------------------------------------------------------
all_results = {}

for seed in [0, 1, 2]:
    print(f"\n{'='*58}\nSeed {seed}\n{'='*58}")
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)

    seqs = build_seqs(TRAINING_PAIRS, n_repeats=N_REPEAT, seed=seed)
    n_val = int(0.1 * len(seqs))
    val_s, trn_s = seqs[:n_val], seqs[n_val:]
    print(f"  train={len(trn_s)}  val={len(val_s)}")

    model = Anthracite1(**CFG)
    # scale=20: correction > logit[<MASK>]; sim_threshold=0.75 keeps it India-only — confirmed needed from scale_demo ablation
    with torch.no_grad():
        model.freeze_logit_scale.fill_(20.0)
    p = model.count_params()
    print(f"  Trainable={p['trainable']:,}  Frozen_buf={p['frozen_buffers']:,}  "
          f"scale={model.freeze_logit_scale.item():.1f}")

    t0 = time.time()
    hist = train(model, trn_s, EPOCHS, bs=64, lr=4e-4, seed=seed)
    elapsed = time.time() - t0
    vp = ppl(model, val_s)
    print(f"  Val PPL={vp:.3f}  time={elapsed:.1f}s")

    # -- Check known capitals work BEFORE writing Freeze -------------------
    print("\n  Known capitals (before Freeze write):")
    known_ok = []
    for country, capital in random.sample(TRAINING_PAIRS, 5):
        r = probe(model, country, f"known_{country}")
        known_ok.append(r['correct'])
    n_known_correct = sum(known_ok)
    print(f"  Known accuracy: {n_known_correct}/{len(known_ok)}")

    # -- Baseline: India without Freeze ------------------------------------
    print("\n  India WITHOUT Freeze (baseline -- should predict <MASK>):")
    baseline = probe(model, HELD_COUNTRY, "India_no_Freeze")
    baseline_correct = (baseline['predicted'] == MASK_CAPITAL)

    # -- Write India -> NewDelhi into Freeze -------------------------------
    freeze_keys, freeze_vals = encode_freeze(model, INDIA_FREEZE_FACTS)
    model.freeze.write(freeze_keys, freeze_vals)
    print("\n  India WITH Freeze (main test):")
    with_freeze = probe(model, HELD_COUNTRY, "India_WITH_Freeze")

    # -- Verify known capitals still work after Freeze ---------------------
    print("\n  Known capitals still correct after Freeze?")
    post_checks = []
    for country, capital in TRAINING_PAIRS[:5]:
        r = probe(model, country, f"post_{country}")
        post_checks.append(r)

    # -- Controls ----------------------------------------------------------
    print("\n  Controls:")

    # 1. Empty memory
    em = copy.deepcopy(model); em.freeze.clear()
    ctrl_empty = probe(em, HELD_COUNTRY, "ctrl_EMPTY_memory")

    # 2. Random memory
    rm = copy.deepcopy(model)
    rm.freeze.keys   = torch.randn_like(rm.freeze.keys)
    rm.freeze.values = torch.randn_like(rm.freeze.values)
    rm.freeze.mask[:len(freeze_keys)] = True
    ctrl_rand = probe(rm, HELD_COUNTRY, "ctrl_RANDOM_memory")

    # 3. Wrong memory: India -> Paris (wrong capital, should NOT give NewDelhi)
    wm = copy.deepcopy(model)
    wrong_facts = [([BOS, INDIA_ID, SEP], T2I["Paris"], MASK_ID),
                   ([INDIA_ID, SEP],       T2I["Paris"], MASK_ID)]
    wk, wv = encode_freeze(model, wrong_facts)
    wm.freeze.write(wk, wv)
    ctrl_wrong = probe(wm, HELD_COUNTRY, "ctrl_WRONG_India->Paris")

    # 4. Gate differential: India prompt vs known country prompts
    model.eval()
    gates_known = []
    gates_india = []
    with torch.no_grad():
        for c, _ in TRAINING_PAIRS:
            ids = torch.tensor([[BOS, T2I[c], SEP]], dtype=torch.long)
            g = model(ids, return_gate_vals=True)['gate_vals'].mean().item()
            gates_known.append(g)
        ids_india = torch.tensor([[BOS, INDIA_ID, SEP]], dtype=torch.long)
        for _ in range(10):
            g = model(ids_india, return_gate_vals=True)['gate_vals'].mean().item()
            gates_india.append(g)
    gate_known_mean = float(np.mean(gates_known))
    gate_india_mean = float(np.mean(gates_india))
    print(f"\n  Gate: known countries={gate_known_mean:.4f}  India={gate_india_mean:.4f}  "
          f"diff={gate_india_mean-gate_known_mean:+.4f}")

    # -- Verdict -----------------------------------------------------------
    main_pass = (with_freeze['predicted'] == HELD_CAPITAL and
                 baseline_correct and                           # baseline must say <MASK>
                 not ctrl_empty['predicted'] == HELD_CAPITAL and
                 not ctrl_rand['predicted'] == HELD_CAPITAL)

    print(f"\n  {'='*50}")
    print(f"  BASELINE:   India -> {baseline['predicted']:15s}  "
          f"expected=<MASK>  {'OK' if baseline_correct else 'XX'}")
    print(f"  MAIN TEST:  India -> {with_freeze['predicted']:15s}  "
          f"expected=NewDelhi  {'OK PASS' if with_freeze['predicted']==HELD_CAPITAL else 'XX FAIL'}")
    print(f"  EMPTY MEM:  India -> {ctrl_empty['predicted']:15s}  (should NOT be NewDelhi)")
    print(f"  RANDOM MEM: India -> {ctrl_rand['predicted']:15s}  (should NOT be NewDelhi)")
    print(f"  WRONG MEM:  India -> {ctrl_wrong['predicted']:15s}  (should be Paris, not NewDelhi)")
    print(f"  KNOWN CAPS: {n_known_correct}/{len(known_ok)} correct before Freeze  |  "
          f"{sum(1 for r in post_checks if r['correct'])}/{len(post_checks)} correct after Freeze")
    print(f"  VERDICT: {'OK PASS' if main_pass else 'XX FAIL (see above)'}")

    all_results[f'seed_{seed}'] = {
        'val_ppl':          round(vp, 4),
        'train_s':          round(elapsed, 2),
        'final_loss':       round(hist[-1], 4),
        'losses':           [round(l, 5) for l in hist],
        'baseline':         baseline,
        'with_freeze':      with_freeze,
        'ctrl_empty':       ctrl_empty,
        'ctrl_random':      ctrl_rand,
        'ctrl_wrong':       ctrl_wrong,
        'known_before':     n_known_correct,
        'known_after':      sum(1 for r in post_checks if r['correct']),
        'known_total':      len(post_checks),
        'gate_known':       round(gate_known_mean, 4),
        'gate_india':       round(gate_india_mean, 4),
        'gate_diff':        round(gate_india_mean - gate_known_mean, 4),
        'verdict':          'PASS' if main_pass else 'FAIL',
    }

# -- Save & summary ------------------------------------------------------------
out_path = os.path.join(OUT, 'exp3_capitals_results.json')
with open(out_path, 'w') as f:
    json.dump(all_results, f, indent=2)

print(f"\n\n{'='*58}")
print("SUMMARY -- Experiment 3: Capitals Test")
print(f"{'='*58}")
print(f"{'Seed':>5}  {'Baseline':>14}  {'With Freeze':>14}  "
      f"{'Empty':>8}  {'Gate diff':>10}  {'Verdict':>8}")
print("-"*70)
for sk, sv in all_results.items():
    sn = sk.split('_')[1]
    print(f"  {sn:>3}   {sv['baseline']['predicted']:>13}   "
          f"{sv['with_freeze']['predicted']:>13}   "
          f"{sv['ctrl_empty']['predicted']:>7}   "
          f"{sv['gate_diff']:>+9.4f}   {sv['verdict']:>7}")
print(f"\nResults saved: {out_path}")
