# Experiment 27 — All-Slices-Active 0.51B Model: Base 494,032,768 + 16,056,320 Always-On Slice Params (Qwen2.5-0.5B-Instruct, T4)

> Model: `Qwen/Qwen2.5-0.5B-Instruct` (fp16 base, 494,032,768 params, hidden_size 896, 24 layers, tied embeddings)
> Hardware: single Colab Tesla T4 (15,360 MiB), PyTorch 2.14.1+cu130, transformers 5.24.1
> Runs: `active_all_seed0_joint` (580.23 s train, 604.0 s total) and `active_all_seed0_separate` (467.66 s train, 486.4 s total)
> Question: can the base model take extra per-slice parameters (to reach ~0.51B total), train **all** slices, and keep **all** added parameters active at inference — without a gate/router — and still answer every slice plus retain general ability?

---

## 1. What was tested

The user's proposal, made concrete:

- **Base:** frozen Qwen2.5-0.5B-Instruct, **494,032,768** active parameters (0 trainable).
- **Added slice parameters:** 8 slices, each a residual rank-224 LoRA tap on decoder layers `8,12,16,20,23` (same `InternalFreeze` mechanism as Exp24, just wider).
  - per slice: `5 layers × 2 × 224 × 896 = 2,007,040` fp32 params
  - 8 slices: **16,056,320 params** (+3.2501% of base)
  - **Total active = 510,089,088 = 0.5101B** (≈ the requested "0.51B"; fp32 adapter state 64,250,883 bytes)
- **Inference with everything on:** `InternalFreeze.mode='sum'` adds `Σ_k B_k(A_k h)` at each tapped layer in **every** forward pass. No query-dependent routing, no gating, no external retrieval.
- **Data:** Exp24 synthetic novel-fact setup (fictional domains, 8 slices × 10 entities × 4 attributes = 320 facts; 12 train QA templates/fact = 480 pairs/slice, 3,840 total; 4 disjoint held-out question templates, 12 eval queries/slice = 96 held-out queries). `if_data.py` was extended with 8 additional fictional domains for future larger runs; this run uses the original 8.
- **Two ways of reaching "all trained, all active"**
  1. **`joint` arm (stronger reading, new):** all 8 adapters are attached, **all active (`sum`)** and trained jointly with AdamW on a shuffled mix of all 3,840 QA pairs (12 epochs, batch 8, lr 3e-4, wd 0.01, grad clip 1.0, answer-token-only CE). 5,760 optimizer steps. One shared additive 0.51B network.
  2. **`separate` arm (classic slicing-plus-merging):** each slice adapter is trained alone on its own 480 pairs (12 epochs, batch 8, lr 3e-4 — the Exp24 per-slice recipe at rank 224), then all 8 are switched on together (`sum`) for evaluation. This is Exp24's "merged-all" construction with an 8× wider rank/budget.

**Eval:**
- 96 held-out-template queries, all-active (`sum`) and single-slice oracle (`single`).
- 104 curated real known-QA questions (base answers 82/104); retention measured overall and on the 82 base-correct items.
- FineWeb-Edu held-out NLL on 64 windows × 128 tokens (8,128 target tokens), base vs all-active.
- Removal (adapters attached but inactive) and save/reload identity; base SHA-256 checksum before/after.
- Warmed interleaved latency check (`timing_check.py`, 24 queries, 6 alternating repeats, max 8 new tokens).

**Training details:** adapters initialized with `A ~ N(0, 0.01²)`, `B = 0`; base in fp16 eval for generation, adapters fp32; training forward `model.model(...)` with no KV cache and answer-only causal-shift CE (prompt labels `-100`, `max_len=160`). A pilot with lr 1e-3 produced NaN loss in the all-active joint setting; lr 3e-4 and 1e-4 were stable, so 3e-4 was used. Rank 224 was chosen so the 8-slice budget lands just above 0.51B; data-proportional sizing was not swept.

---

## 2. Headline results

| Metric | Base | Joint all-active (train together) | Separate then sum |
|---|---:|---:|---:|
| Added params (all active) | 0 | 16,056,320 | 16,056,320 |
| Total active params | 494,032,768 | **510,089,088 (0.5101B)** | **510,089,088 (0.5101B)** |
| Held-out novel facts, **all active** (n=96) | 1 (1.04%) | **82 (85.42%)** | **0 (0.00%)** |
| Held-out novel facts, single-slice oracle (n=96) | 1 (1.04%) | 15 (15.62%) | **96 (100.00%)** |
| Curated known QA, all active (n=104) | 82 (78.85%) | **1 (0.96%)** | **0 (0.00%)** |
| Known QA retained among 82 base-correct | 82/82 | **1/82 (1.22%)** | **0/82 (0.00%)** |
| FineWeb-Edu held-out NLL (64×128) | 3.16625 | **18.29644** | **9.65405** |
| ΔNLL vs base | — | **+15.13019** | **+6.48780** |
| Train time | — | 580.23 s (12 epochs) | 467.66 s (8 × ~58.5 s) |
| Adapter state | — | 64,250,883 B, SHA-256 `7b58b79e…f8ada` | 64,251,141 B, SHA-256 `bd180314…3f7c3` |

Paired contrasts (95% CI, McNemar a-only/b-only):
- Joint all-active − base on held-out: **+0.8438** [0.7708, 0.9062], 81/0 (p ≤ 0).
- Joint all-active − single-slice oracle: **+0.6979** [0.6042, 0.7812], 67/0.
- Joint known all-active − base: **−0.7788** [−0.8558, −0.6923], 0/81.
- Separate all-active − oracle: **−1.0000** [−1.0, −1.0], 0/96.
- Separate known all-active − base: **−0.7885** [−0.8654, −0.7019], 0/82.

---

## 3. Joint arm — training all slices while all are active

Per-epoch training and held-out all-active accuracy:

| Epoch | Mean train loss | Held-out all-active |
|---:|---:|---:|
| 1 | 1.1770 | — |
| 2 | 0.6498 | 48/96 (50.0%) |
| 3 | 0.3564 | — |
| 4 | 0.2741 | 74/96 (77.1%) |
| 5 | 0.2145 | — |
| 6 | 0.1761 | **86/96 (89.6%)** |
| 7 | 0.1680 | — |
| 8 | 0.1445 | **86/96 (89.6%)** |
| 9 | 0.1404 | — |
| 10 | 0.1237 | 85/96 (88.5%) |
| 11 | 0.1161 | — |
| 12 | 0.1057 | **82/96 (85.4%)** |

First optimizer batch loss 3.6033 → final optimizer batch loss 0.0050. Per-epoch wall time 46.9–48.4 s (~0.10 s/step). The model fits the mixed slice data without routing, and generalizes to unseen templates for most facts; held-out accuracy peaks at 86/96 around epochs 6–8 and slips slightly to 82/96 by epoch 12.

Per-slice all-active accuracy (joint):

| Slice | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All-active `sum` | 12/12 | 10/12 | 12/12 | 9/12 | 8/12 | 8/12 | 12/12 | 11/12 | **82/96** |
| Single-slice oracle | 2/12 | 6/12 | 2/12 | 1/12 | 0/12 | 2/12 | 2/12 | 0/12 | **15/96** |

The 8 adapters were trained as one additive function, so each adapter alone is **not** a working per-slice adapter (oracle 15/96): the slices co-adapted to each other. All 8 are required together to get 82/96, exactly the "one all-active 0.51B model" construction.

### 3.1 The cost: general ability collapses

- Known QA: **1/104** correct (vs base 82/104). Of the 82 questions the base got right, only **1** survived.
- FineWeb-Edu held-out NLL: **3.16625 → 18.29644** (+15.13 nats/token) — the model is badly distorted on ordinary text.
- This is not a small drift: it is catastrophic forgetting of the frozen base's prior behavior while the new slice-QA objective is optimized. Weight decay 0.01 on 16M adapter params was not enough to prevent it.

---

## 4. Separate-then-sum arm — slices trained alone, all switched on at inference

| | Base | Separate adapters, single-slice oracle | Separate adapters, all active `sum` |
|---|---:|---:|---:|
| Held-out (n=96) | 1 (1.04%) | **96 (100.0%)**; 12/12 on every slice | **0 (0.0%)**; 0/12 on every slice |
| Known QA (n=104) | 82 (78.85%) | not separately measured | **0 (0.0%)** |
| FineWeb-Edu NLL | 3.16625 | not separately measured | **9.65405** |

Each slice trains cleanly in isolation (480 pairs, 12 epochs, 56.8–59.1 s, loss 2.24–4.30 → ~0.0001; 96/96 oracle), reproducing Exp24's per-slice result at 7× the rank. Summing the independently trained adapters at inference fails completely on both novel facts (0/96) and known QA (0/104) and worsens NLL by +6.49 — the same failure Exp24 saw with rank-32 merged-all (1/96 novel, 0/42 known). Wider rank does not fix naive merging; interference is not a rank-budget artifact here.

---

## 5. Controls, storage, timing

- **Removal:** adapters attached but inactive (`mode='single', active_k=-1`) changed **0/8** answers vs base.
- **Reload:** after saving and reloading adapter state, **8/8** all-active answers were identical (both arms).
- **Base immutability:** base SHA-256 `9e9ceda1a6fe91389a6fb93463ad4213deee6f2bf5e6043415a7a41ce24cf70e` unchanged before/after; 0 trainable base params at start; all training updates live in the 16,056,320 adapter parameters.
- **Storage:** 64.25 MB fp32 per arm (16.06M × 4 bytes); could be halved in fp16.
- **Latency (interleaved, warmed, 24 queries, max 8 new tokens, 6 alternating repeats):** base mean 25.56 ms/query (0.6133 s / 24) vs all-active sum 17.69 ms/query (0.4245 s / 24). This is **not** a speedup claim: greedy generation stops early when the all-active model emits short stored answers plus EOS (e.g., `2.1`), whereas the base often uses all 8 tokens. Adapter overhead itself was not isolated. In-run timings (base first, sum later) showed the same order/early-EOS pattern (joint 27.12 → 15.89 ms/query; separate 30.68 → 13.02 ms/query) and should not be read as a latency win.

---

## 6. Interpretation — what this means for "0.5B base + extra slice params, all active = 0.51B"

1. **The parameter accounting works trivially.** Base 494,032,768 + 8 always-on rank-224 slice adapters (16,056,320) = 510,089,088 active parameters (0.5101B). Every added parameter participates in every forward pass at inference; no router/gate/retrieval selects a subset; base weights stay bit-identical.
2. **How the slices are trained decides whether it works.**
   - Train slices separately, then switch all adapters on (the usual "merge all slices" construction): **does not work** — 0/96 held-out facts, 0/104 known QA, NLL 9.65. Independent adapters interfere destructively when summed, at rank 224 just as at rank 32 in Exp24.
   - Train all adapters **jointly while all are active**: the single additive 0.51B network **can** learn the added knowledge without routing — 82/96 (85.4%) held-out-template facts, peaking at 86/96 (89.6%) at epoch 6, vs base 1/96. So the user's intuition that all-active can hold all slices is supported for the **new slice facts**, provided training itself is all-active and joint.
3. **But naive joint all-active training destroys the base model's general ability.** Known QA drops 82/104 → 1/104 (1/82 base-correct retained), FineWeb NLL 3.17 → 18.30, and individual slice adapters stop working alone (oracle 15/96) because the adapters co-adapt and make large shared shifts.
4. **This is a stability problem, not a parameter-budget problem.** 16.06M extra params (3.25% of base) are enough capacity to store 320 synthetic facts. Turning that into a usable general 0.51B model needs a preservation mechanism that was **not** in this experiment: KL/distillation to the frozen base on general text, replay of general batches, a stronger anchor/regularizer, early stopping/checkpoint selection (epoch 6 was 86/96), or protecting/limiting the shared drift across slices. Until such an arm is run, routed per-slice adapters (Exp24: 96/96 held-out and base general knowledge untouched) remain the stronger design; the all-active 0.51B model here is a research prototype that knows its 8 slices but is no longer a general-purpose 0.5B model.

---

## 7. Limits and honest caveats

- Single seed (0), single model (Qwen2.5-0.5B-Instruct), synthetic fictional facts with templated questions and 4 disjoint held-out templates; not real web/pretraining data and not a pretraining-scale test.
- 8 slices × 40 facts (320 facts), 16.06M extra params chosen to land at ~0.51B; no sweep over rank, slice count, or data-proportional parameter allocation. Extra = +3.25% of base, not exactly +0.01B (to hit 510,000,000 exactly one would need +9,967,232 params, e.g., rank ~139). 510,089,088 rounds to 0.51B.
- The joint arm is unregularized: no KL/replay/base-protection term, no early-stop checkpoint saved (only epoch-12 state; epoch-6 held-out was 86/96 but known-QA/NLL at epoch 6 were not measured). The general-ability collapse is therefore a property of this naive recipe, not proof that no all-active scheme can preserve general ability.
- Known QA = 104 curated questions; FineWeb NLL = 64 held-out windows × 128 tokens; held-out facts are template-level unseen, not open paraphrase.
- Timing is confounded by early EOS/short outputs; no isolated adapter-overhead measurement.
- Single joint model's "oracle" number (15/96) is not a fair per-slice adapter quality estimate — adapters were never trained to work alone in that arm.

---

## 8. Artifacts and reproduction

Under `experiments/exp27_active_all_slices/`:
- `scripts/if_data.py` (Exp24 data + 8 new fictional domains), `scripts/if_lib.py` (Exp24 `InternalFreeze` + `generate_batch`), `scripts/if_eval.py`, `scripts/s16_active_all.py` (both arms), `scripts/bench_step.py`, `scripts/bench_lr.py`, `scripts/timing_check.py` (pilot/timing scripts on Colab).
- `results/active_all_seed0_joint.json` — full metrics, per-slice results, answers, training history, contrasts, removal/reload.
- `results/active_all_seed0_separate.json` — same for the separate-then-sum arm.
- `results/active_all_seed0_joint_adapters.pt` — 64,250,883 B, SHA-256 `7b58b79e15d2278c5ca07d2d0cfb460acc776baed29ad939cc86de13320f8ada`.
- `results/active_all_seed0_separate_adapters.pt` — 64,251,141 B, SHA-256 `bd180314fe340056911d5918a39f7b2c5fba2913af549fb2faab007ebfd3f7c3`.
- `results/joint.log`, `results/separate.log`, `results/timing_interleaved.json`.

Commands (Colab T4, from `/content/freeze_v11/code`):
```bash
python -u s16_active_all.py --arm joint    --epochs 12 --lr 0.0003 --rank 224 --n-slices 8
python -u s16_active_all.py --arm separate --epochs 12 --lr 0.0003 --rank 224 --n-slices 8
```
(Defaults: `--model Qwen/Qwen2.5-0.5B-Instruct --cache-dir /content/freeze_v11/cache --out-dir /content/freeze_v11/results --tag active_all_seed0 --n-entities 10 --n-eval-per-slice 12 --layers 8,12,16,20,23 --weight-decay 0.01 --train-batch 8 --max-new-tokens 8 --eval-every 2`.)
