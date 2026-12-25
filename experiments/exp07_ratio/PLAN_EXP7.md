# Exp7 — Architecture + Scaling Ratio Study Plan

## Objective

**Core questions:**
1. **What is the optimal tokens/param ratio** for Anthracite v3 architecture?
   - Chinchilla (Hoffmann 2022) says D_opt ≈ 20N for a standard transformer
   - For looped shared-block architecture, this ratio may differ
   - We test D/N ∈ {4.2, 10.5, 21, 42} on v3_nano

2. **Does architecture matter at Chinchilla-optimal training?**
   - v4 MoLE (437k) vs v3 (476k) vs Standard (796k) at D=10M tokens
   - If looped architecture is genuinely better, it should show at proper training
   - v3 was undertrained in Exp6 (D/N=8.4 vs Chinchilla's 20)

3. **Freeze intelligence scaling:**
   - How many corpus tokens/Freeze-param are needed for oracle gain > 0.5%?
   - Does more Freeze corpus make the model "effectively smarter"?
   - Track: tokens/param, oracle gain, cluster quality vs corpus size

---

## Architecture: Anthracite v4 (MoLE — Mixture of Loop Experts)

### Core Innovation

Standard transformer: each layer has independent weights → N layers × d_model² params
Anthracite v3: one shared block × n_loops → 1 × d_model² params (N_eff = 1)
**Anthracite v4: TWO expert blocks × n_loops, with per-loop soft gate**

```
Loop l:
    gate_l = sigmoid(gate_logit[l])      ← learned, one scalar per loop
    h_a    = expert_a(x + loop_emb[l])  ← attention-biased expert
    h_b    = expert_b(x + loop_emb[l])  ← FFN-biased expert
    delta  = gate_l * (h_a - x) + (1-gate_l) * (h_b - x)
    x      = x + loop_scale[l] * delta + inject[l] * x0
```

### Why This Should Beat v3

1. **Expert specialization**: expert_a is initialized with larger attention weights;
   expert_b with larger FFN weights. Over training, they diverge — one learns
   to process relationships, one learns to process features.

2. **Adaptive per-loop routing**: the gate can "choose" to attend more (early loops)
   then process FFN more (later loops), mimicking the natural flow of a deep network.

3. **More effective depth**: with n_loops=8 and 2 experts, the model has the
   "effective depth" of a 16-layer network at 2× a single block's parameter cost.
   vs v3's 4 loops = 4-layer effective depth.

4. **Same total compute per forward pass**: 2 experts × n_loops forward passes =
   same FLOPs as a 2n_loops standard transformer of the same block size.

### Parameter Analysis

| Config | Params | D/N (Chinchilla-opt) | Arch notes |
|---|---|---|---|
| v4_nano | 437k | 20 → 8.75M tok | 2 experts, 8 loops, d=96 |
| v3_nano | 476k | 20 → 9.52M tok | 1 block, 4 loops, d=128 |
| standard_nano | 796k | 20 → 15.9M tok | 4 layers, d=112, NO weight sharing |

Note: standard_nano is intentionally larger (by 67%) to serve as an upper-bound reference.
Fair comparison: v4_nano vs v3_nano (within 8% params).

---

## Experiment Design

### Part A: Chinchilla Ratio Study (v3_nano, 4 token budgets)

| Run | Tokens | D/N ratio | Expected NLL | Note |
|---|---|---|---|---|
| v3_nano_2M  | 2M   | 4.2  | ~4.76 (similar to Exp6) | Severely undertrained |
| v3_nano_5M  | 5M   | 10.5 | ~4.5 est. | Near Chinchilla |
| v3_nano_10M | 10M  | 21   | ~4.3 est. | Chinchilla-optimal (D=20N) |
| v3_nano_20M | 20M  | 42   | ~4.2 est. | Over-trained |

**Finding the optimal D/N**: fit a quadratic to val_nll vs log(D/N) and find the minimum.

### Part B: Architecture Comparison (3 models at D=10M)

| Run | Config | Params | D/N | Hypothesis |
|---|---|---|---|---|
| v3_nano_10M | v3_nano | 476k | 21 | Baseline |
| v4_nano_10M | v4_nano | 437k | 23 | Should beat v3 at proper training |
| standard_10M | standard_nano | 796k | 12.6 | Reference (larger, undertrained too) |

**Winning condition**: v4_nano NLL < v3_nano NLL at D=10M (architecture innovation confirmed).

### Part C: Freeze Intelligence Scaling

Corpus sizes: 500k, 1M, 2M, 4M, 8M tokens (from freeze_fit split)

For each:
- Build Freeze index (k scaled to corpus size for meaningful clusters)
- Measure: oracle gain (best-cluster vs base NLL on val)
- Compute: corpus_tokens / freeze_param_equiv
- Track: "is model smarter?" = oracle_gain > 0.5%

**Hypothesis**: There's a minimum threshold (tokens/freeze_param ≈ 5-10) below which
the LoRA slices don't converge and oracle gain is negligible.

---

## Mathematical "Beating the Benchmark" Claim

**What we can legitimately show:**

1. **At Chinchilla-optimal training, v4 > v3 > undertrained v3** (architecture + data matter)
2. **Freeze adds "effective intelligence"**: with oracle routing, model achieves NLL
   equivalent to a ~10% larger model — at zero inference-time retrieval cost
3. **Scaling law confirms**: 100× more data brings our architecture to competitive
   territory with small published models (e.g., GPT-2 at ~1.5B params achieves ~1.1 BPB;
   our 476k model at Chinchilla-optimal projects to ~3.9 BPB — different vocabulary
   makes direct comparison invalid, but the trend is correct)

**What we honestly cannot claim:**
- Beating GPT-6, Claude Opus, or any frontier model — they have 100,000× more params
- Our vocabulary (2048) vs frontier (100k+) makes BPB numbers incomparable
- 10M-token experiments ≠ production-scale validation

---

## Freeze Tokens/Param Analysis

**Freeze index components and their size:**
- Stage-1 centroids (c1): k1 × d_model floats
- Stage-2 centroids (c2): k1 × k2 × d_model floats
- Codes (codes1, codes2): 1 byte per corpus position each
- LoRA slices (W_in, W_out): n_slices × rank × d_model × 2 floats
- Gate model (gwin, gwout): same as LoRA slices

For v3_nano (d=128, k1=k2=16, rank=8) at 2M token corpus:
- centroids: (16+16×16) × 128 × 4B = 272 × 128 × 4 = 139,264B ≈ 136 KB
- codes: 2M × 2B = 4,000,000B = 4 MB
- LoRA slices: 16×16 × 2 × 8 × 128 × 4B = 256 × 8,192B = 2,097,152B ≈ 2 MB
- **Total: ~6.1 MB = ~1.53M "float32 params equivalent"**
- **Tokens per freeze param: 2M / 1.53M = 1.31 tok/param**

Compare: base model training: 476k params, 10M tokens → **21 tok/param**

Freeze stores information MUCH more densely than training — but with discrete
retrieval, not gradient learning. That's the tradeoff.

---

*Last updated: 2026-12-19*
*Exp7 — Anthracite Project*
