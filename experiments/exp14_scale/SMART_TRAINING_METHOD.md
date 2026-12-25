# Anthracite Smart Training Method (STM)
## "Pink Cow" — What Makes a Model Actually Smart, Not Just Big

> Standard architecture + standard training = standard model.
> To go beyond Anthropic/OpenAI, the training METHOD matters, not just the architecture.

> **Translation note:** One Hinglish sentence from the original design note was translated to English. Otherwise the note is unchanged. The original is preserved at [`evidence/original_hinglish_reports/SMART_TRAINING_METHOD.original.md`](../../evidence/original_hinglish_reports/SMART_TRAINING_METHOD.original.md). This note is a design document; the current empirical status is in section 7 and in [`EXP14_REPORT.md`](EXP14_REPORT.md). Some claims in the design sections (for example "Freeze zero extra forward passes" and comparisons to o1) are proposals, not established results.

---

## 1. Why Open Source Models Can't Beat Proprietary Ones

| Factor | Open Source | Proprietary (Anthropic/OpenAI) |
|---|---|---|
| Architecture | Same (Transformer) | Same (Transformer) |
| Data size | Similar (Common Crawl etc.) | Similar |
| **Data curation** | ❌ Noisy, unfiltered | ✅ Heavy filtering + synthetic |
| **Post-training** | ❌ Basic SFT/DPO | ✅ RLHF + Constitutional AI + PRM |
| **Test-time compute** | ❌ Fixed forward pass | ✅ Chain-of-thought, o1/o3 style |
| **Reasoning training** | ❌ Predict next token only | ✅ Train on reasoning traces |
| **Self-improvement** | ❌ Static after training | ✅ Iterative refinement |

**Conclusion:** The gap is in TRAINING METHOD, not architecture.

---

## 2. The Anthracite STM Pipeline

### Phase 1: Base Training (Standard)
```
FineWeb-Edu → BPE Tokenizer → Causal LM Training
                                    ↓
                              Base Model (learns language statistics)
```
Nothing special here. Standard next-token prediction on clean data.

### Phase 2: Reasoning Injection (THE KEY INNOVATION)

**Problem:** Standard LM training teaches the model to predict the MOST LIKELY next token.
But the most likely token is often wrong for reasoning tasks.

**Solution:** Train on REASONING TRACES, not just answers.

```
Standard: "What is 7 × 8?" → "56"
STM:      "What is 7 × 8?" → "Let me think step by step.
           7 × 8 means 7 added to itself 8 times.
           7 × 2 = 14, 7 × 4 = 28, 7 × 8 = 56.
           The answer is 56."
```

**How to generate reasoning traces at scale:**
1. Take a dataset of (question, answer) pairs
2. Use a larger model (or the same model with beam search) to generate step-by-step solutions
3. Filter: keep only traces where the final answer is correct
4. Train the smaller model on these filtered traces

This is essentially what OpenAI does with o1 — but we can do it openly.

### Phase 3: Adaptive Compute (Our ThinkGate, Fixed)

**The idea:** Easy questions need 2 loops. Hard questions need 8 loops.
This saves compute on easy tasks and allocates more on hard tasks.

**How to train it (Poisson Depth + Curriculum):**

```python
# During training:
# 1. Sample random depth per batch
R = max(2, min(N, poisson(lambda=N)))

# 2. Run only R loops
for loop in range(R):
    x = block(x)
    
# 3. Compute loss at the depth we stopped
loss = cross_entropy(lm_head(x), targets)

# 4. Gate learns: "at this depth, is the output good enough?"
gate_target = 1.0 if loss_at_this_depth ≈ loss_at_full_depth else 0.0
```

**At inference:** Gate decides when to stop. Easy text → 2-3 loops. Hard text → 8 loops.
This is our version of o1's "thinking time."

### Phase 4: Memory Augmentation (Freeze at Scale)

**The idea:** Instead of baking all knowledge into weights (expensive, slow to update),
store knowledge externally and retrieve it at inference.

```
Training corpus (100M tokens)
         ↓
    Forward pass → Extract hidden states
         ↓
    K-means clustering (K=256)
         ↓
    Per-cluster LoRA adapters (rank-8)
         ↓
    Gate MLP learns routing
         ↓
At inference: hidden state → gate → select adapter → apply
              Zero extra forward passes needed!
```

**Why this beats RAG:**
- RAG needs a retriever model (extra forward pass, extra latency)
- Freeze uses a tiny MLP gate (microseconds, not milliseconds)
- Freeze adapters modify the hidden state directly (deeper integration)

### Phase 5: Self-Improvement Loop

```
Step 1: Model generates solutions to problems
Step 2: Verify which solutions are correct (automated checker)
Step 3: Fine-tune on correct solutions only
Step 4: Repeat from Step 1 with harder problems
```

This creates a CURRICULUM where the model:
- Gets better at easy problems first
- Then tackles harder problems
- Then even harder ones
- Self-generates training data at each level

---

## 3. Benchmark Strategy: How to Approach 1.0

Current frontier models score ~0.85-0.95 on standard benchmarks.
The gap to 1.0 is in:

| Gap | Cause | Fix |
|---|---|---|
| Reasoning errors | Model "guesses" instead of thinking | Chain-of-thought training |
| Knowledge gaps | Model doesn't know the fact | Freeze memory / RAG |
| Ambiguity | Multiple valid answers, model picks wrong one | Calibration training |
| Edge cases | Unusual phrasing confuses model | Diverse training data |

**Our approach to close each gap:**

1. **Reasoning:** Train on step-by-step solutions (Phase 2)
2. **Knowledge:** Freeze memory stores facts externally (Phase 4)  
3. **Ambiguity:** Train with multiple valid answers, reward all correct ones
4. **Edge cases:** Augment training data with paraphrases

---

## 4. Realistic Milestones

| Milestone | What it proves | Scale needed | Status |
|---|---|---|---|
| ThinkGate adaptive | Compute allocation works | 2M params, 10M tokens | 🔄 Testing now |
| Freeze improves Horizon | External memory works at scale | 10M params, 20M tokens | 🔄 Testing now |
| LoopMemory helps (or confirmed dead) | Cross-loop memory value | 2M params, 10M tokens | 🔄 Testing now |
| Reasoning traces improve small model | STM Phase 2 works | 10M params, 10M tokens | 📋 Next |
| Self-improvement loop | Model gets better iteratively | 10M+ params | 📋 Future |
| Benchmark score >0.5 avg | Above random, real knowledge | 50M+ params, 1B tokens | 📋 Needs compute |
| Benchmark score >0.7 avg | Competitive with small LLMs | 100M+ params, 10B tokens | 📋 Needs serious compute |

**Honest truth:** Score 1.0 (true AGI) needs:
- 10B+ parameters
- 1T+ training tokens  
- Months of GPU cluster time
- Breakthrough in reasoning training

We can't get there with a free T4. But we CAN prove the COMPONENTS that would enable it.

---

## 5. The Architecture That Could Scale

```
┌─────────────────────────────────────────────────┐
│                ANTHRACITE STM                     │
│                                                   │
│  Input tokens                                     │
│      ↓                                            │
│  Embedding (tok + RoPE)                           │
│      ↓                                            │
│  ┌─────────────────────────────────────┐          │
│  │  ADAPTIVE LOOP (ThinkGate controls) │          │
│  │                                     │          │
│  │  For each loop:                     │          │
│  │    1. Loop embedding (which pass)   │          │
│  │    2. Shared Block (MHA + SwiGLU)   │          │
│  │    3. Freeze lookup (if available)  │          │
│  │    4. ThinkGate: continue or exit?  │          │
│  │                                     │          │
│  │  Easy text: 2-3 loops (fast)        │          │
│  │  Hard text: 8+ loops (thorough)     │          │
│  └─────────────────────────────────────┘          │
│      ↓                                            │
│  RMSNorm → LM Head → Logits                      │
│                                                   │
│  Training: Poisson depth + reasoning traces       │
│  Memory: Freeze (offline clustered LoRA)          │
│  Self-improve: generate → verify → retrain        │
└─────────────────────────────────────────────────┘
```

---

## 6. What We're Proving Today (Exp14)

| Test | Question | How we answer it |
|---|---|---|
| **Ablation** | Does LoopMemory help? Does ThinkGate learn? | 4 configs: full, no_memory, no_gate, minimal |
| **Freeze at scale** | Can Freeze improve a 10M pretrained model? | Horizon-10M + 20M token Freeze index |
| **Adaptive compute** | Does ThinkGate use fewer loops on easy text? | Measure loops on easy vs hard validation windows |
| **Component value** | Which components earn their parameter cost? | NLL comparison across ablation configs |

If Freeze improves Horizon AND ThinkGate becomes adaptive, those are real contributions
worth publishing. If they don't work, we document the failure honestly and redesign.

---

## 7. Empirical status update (2026-12-20)

| Component / STM phase | Evidence | Measured status |
|---|---|---|
| ThinkGate adaptive exit | Exp14 v2, Exp16 v3, Exp20 v4 | **Not yet useful.** v2 always ran 8 loops; v3 saved ≤0.34 loops at slightly worse NLL; v4 (joint, variable depth) saves 0.40 loops vs fixed d5 for +0.0047 NLL, weak easy/hard split, oracle headroom ~0.155 NLL. Use fixed depth 5–8. |
| Freeze memory | Exp14 Freeze on Horizon-10M | Tiny gain: NLL 3.7171 → 3.7157 (+0.0014). Works mechanically; not impactful yet. |
| LoopMemory | Exp14 ablation | Hurt NLL by ~+0.38 in that test; not recommended. |
| Phase 2: reasoning traces | Exp18 GSM8K (4.45M params, 10M FineWeb) | **Not demonstrated.** Trace SFT learned format (82% parsed) but exact-match 1.0% vs 1.5% answer-only. Scale-limited. |
| Phase 5: self-improvement loop | Exp19 hard-k ICL (base 87.5%) | **No edge over labeled SFT.** RFT 94.9→94.1% vs SFT 93.8→96.1% over 3 rounds. Untested at low base accuracy/scale. |
| MoE with embedder topics | Exp17 (top-1/fixed topics) | Lost to dense (+0.095 / +0.184 NLL); KMeans clusters lexical. |
| MoE top-2 + shared expert | Exp21 (active-matched, same val slice) | **First MoE win:** −0.0924 NLL vs 3.6M dense at equal active params (2.47× total); shared adds −0.0149 NLL for +24.5% active. 10B proposal still untested. |

---

*Anthracite STM — Smart Training Method*
*Designed 2026-12-20. Components under empirical validation.*
