# Exp25 — Latency-Free / Idle-Time Defrost on Internal Freeze (Qwen2.5-0.5B-Instruct, T4)

**Question:** Can internal Freeze defrost (add + train new in-model params) in the background
without blocking incoming queries — and come out **faster than RAG on latency**?

**Short honest verdict:**
- **Non-blocking background defrost works.** A preemptible worker thread trains slice adapters
  only between queries (one micro-step per GPU-lock acquisition, queries get priority). During
  the interference test 48/48 probes were served while defrost training was active; query
  latency did not increase (control 106.9 ms vs active 96.0 ms mean, difference −10.8 ms is
  noise), and query GPU-lock wait was mean 44.1 ms / p95 73.4 ms / max 132.7 ms — i.e. bounded
  by one training step (~70 ms), **not zero**.
- **Accuracy after idle defrost is 96/96** (gate + router + adapter end-to-end), base 1/96;
  active params grew by 2,293,760 (+0.464%); base SHA-256 unchanged; removal check 12/12
  identical.
- **Latency vs RAG: requirement NOT met.** With `max_new_tokens=32`, `freeze_fast` averages
  **128.9 ms** vs `rag_minilm_gpu_top4` **125.7 ms** (paired Δ +3.2 ms, 95% CI −1.1…+8.1),
  `rag_minilm_cpu_top4` **136.6 ms** (Δ −7.7 ms, faster), and `rag_internal_vec_top4`
  **120.1 ms** (Δ +8.8 ms, slower). Under a forced-32-token control the apparent gain
  disappears completely: freeze 1033.9 ms is the **slowest** (base 938.1, MiniLM-GPU 988.3,
  MiniLM-CPU 959.3). The small natural-EOS mean advantage over base comes from shorter answers
  (2.67 vs 4.54 tokens), not from a faster forward pass; per-query, internal Freeze is
  at best **on par** with MiniLM-GPU RAG and slightly behind RAG using the model's own
  embedding-layer retrieval.

---

## 1. What "fast-training component" actually was (honest attribution)

Checked before building (see `experiments/exp12_final/INNOVATION_AUDIT.md` §1.6):

| Candidate | Status |
|---|---|
| `experiments/exp9_omega/anthra_opt.py` — `AnthraOpt` (Lion+Adam hybrid, "90% faster than AdamW") | **Toy-only, never validated at scale** (audited as such in Exp12). Not used here. |
| Root `token_packing_experiment.py`, `fast_token_capacity.py`, `smart_capacity_finder.py` | Toy token-capacity studies, not training-speed methods. Not used. |
| `experiments/exp14_scale/run_train_fast.py`, `SMART_TRAINING_METHOD.md` | Config launcher / design-only doc, not a fast trainer. Not used. |
| **Validated fast path (Exp5/Exp22 `s8_freeze_v4.py::train_freeze_v4`, Exp24 `train_slice_adapter`)** | **Frozen base + tiny adapters trained on cached/pre-tokenized hidden states or pre-tokenized batches, answer-token-only loss, only adapter params in the optimizer, vectorized large batches** (Exp22 batch 2048; Exp24 ~56 s per slice). This is what Exp25 extends. |

So Exp25 does **not** resurrect the "90% faster optimizer" claim. It reuses the frozen-base,
adapter-only, pre-tokenized-batch recipe from Exp22/Exp24 and adds preemptibility
(micro-batch gradient accumulation) plus an optional fp16 `lm_head` loss path.

## 2. What was built

`scripts/s14_idle_lib.py`:
- `embed_in_mean_fast(model, tok, texts)` — token-embedding-layer masked mean + L2 norm,
  **no transformer forward**. Replicates `if_lib.embed_texts(kinds=('in_mean',))`; measured max
  abs difference **1.49e-8**. This is the legitimate inference fast path for the gate/router
  (Exp24's calibration-selected gate was `probe_in_mean`; router primary `in_mean`).
- `fit_in_mean_probe` / `fast_gate_route` — same probe recipe as Exp24 (StandardScaler +
  LogisticRegression, CV by balanced accuracy), returning gate probability + slice route from
  one embedding.
- `SliceTrainer` — Exp24 `train_slice_adapter` recipe (system prompt, `q + ' Answer with only
  the value.'`, answer-token-only CE, max_len 160, AdamW lr 1e-3 wd 0.01, 12 epochs, batch 8,
  identical RNG order) split into micro-batches with exact batch-mean token weighting
  (`CE reduction='sum' / total_answer_tokens`), gradient accumulation, clip 1.0, and optional
  fp16 `lm_head` matmul with fp32 CE.
- `IdleDefrostWorker` — background thread + `threading.Condition`; GPU shared via
  `worker.request_slot()` context manager. A query increments `busy_queries` **before**
  waiting for the lock; the worker acquires the lock non-blocking for **one micro-step**,
  re-checks `busy_queries == 0`, resets `freeze.active_k = -1` after every chunk, and never
  holds the GPU across chunks. `idle_grace_s > 0` adds a strict idle-window mode (not needed
  in the run; preemptible mode already gave 0 priority inversions). Adapters are saved to
  `<out>/adapters/<tag>_slice{k}.pt`.

`scripts/s14_idle_defrost.py` stages: setup → micro-step timing → interference test →
real-time stream simulation → post-defrost eval → paired latency benchmark vs RAG + forced
length control → removal check. CLI flags documented in the script header
(`--micro-batch` default 8 = train batch, i.e. one optimizer step per chunk).

## 3. Run configuration (`s14_full_seed0`, new Colab T4, torch 2.14.1+cu130)

Qwen2.5-0.5B-Instruct fp16, 494,032,768 params, hidden 896, 24 layers. Internal Freeze exactly
as Exp24: rank-32 adapters `h ← h + B_k(A_k h)` on post-block hidden states of layers
8,12,16,20,23 → **286,720 params/slice**. 8 fictional slices × (10 entities, 480 train pairs,
12 held-out eval queries = 96 unknown test queries); 104 curated known questions (82 base
correct); gate calibration 40 known-correct + 40 calibration-unknown; 320 RAG chunks. Stream:
116 queries (96 unknown + 20 known), exponential gaps mean 0.55 s, `max_new_tokens=8`.
Speed: 24 stratified queries × 3 repeats (72 samples/method), `max_new_tokens=32`, randomized
paired order. Forced-length control: 8 queries × 2 reps, `min_new_tokens=max_new_tokens=32`.
Total wall time 586.4 s.

## 4. Results

### 4.1 Setup / gate / router

| Metric | Result |
|---|---|
| Base model, unknown eval (96) | 1/96 = 1.04% (CI 0–3.1%) |
| `in_mean` fast embedding vs `if_lib` | max abs diff 1.49e-8 |
| Gate (`probe_in_mean_fast`, CV C=0.01) | CV balanced acc 1.000; test 138 queries acc 1.000, bal 1.000, AUROC 1.000, TPR 1.0, TNR 1.0 |
| Router (`in_mean`) | 100% per-slice (8/8 at 1.0) |
| RAG index | 320 chunks, 49.2 KB fp32 MiniLM embeddings, 22.7 M-param MiniLM, build+load 3.0 s |

### 4.2 Micro-step timing (scratch slice, T4, ms per micro-step)

| micro_batch | fp16 loss mean / median / max | fp32 loss mean / median / max (smoke run) |
|---:|---|---|
| 1 | 75.9 / 59.4 / 191.3 | 86.8 / 89.0 / 111.1 |
| 2 | 69.7 / 68.5 / 79.3 | 89.3 / 85.7 / 117.0 |
| 4 | 70.5 / 69.0 / 79.6 | 94.5 / 93.5 / 119.9 |
| 8 | 69.2 / 70.3 / 72.2 | 74.1 / 72.3 / 81.3 |

Each micro-step of size 1–4 costs almost the same wall time as size 8 (fixed per-call
overhead), so micro-batching **reduces preemption granularity only at a large training-time
cost** (4×–8× more chunks). Hence the run uses `micro_batch=8` (one optimizer step per chunk,
~70 ms preemption window); fp16 loss is modestly faster at full batch.

### 4.3 Interference test — queries while slice-0 defrost runs

Slice-0 job: 480 examples, 12 epochs, 720 batches / 720 micro-batches, train 55.64 s, loss
2.2439 → 0.0001.

| | Control (no training) | During background defrost |
|---|---:|---:|
| Probe latency mean (ms) | 106.86 | 96.01 |
| median (ms) | 108.4 | 89.8 |
| p95 (ms) | 140.9 | 126.6 |
| GPU-lock wait mean (ms) | 0.001 | **44.14** |
| lock wait p95 / max (ms) | 0.001 / 0.002 | **73.42 / 132.71** |
| Probes served while training active | — | **48 / 48** |

Latency delta mean **−10.85 ms** (within noise; no slowdown measured). Lock-wait distribution
is the real cost of preemption: ~45 ms mean, ~73 ms p95, ~133 ms max — bounded by one training
step.

### 4.4 Real-time stream simulation (116 queries in 52.56 s)

Unknown slice 0 was already defrosted in the interference stage; slices 1–7 were enqueued when
first seen (7 enqueue events, all correct routes, 0 gate misses, 0 extra defrosts).

| Metric | Result |
|---|---|
| Served / stream length | 116 in 52.56 s (mean gap 0.55 s, `max_new_tokens=8`) |
| Serve latency mean / p50 / p95 (ms) | 157.0 / 145.4 / 278.6 (gate mean 2.85, gen mean 125.0) |
| GPU-lock wait mean / p50 / p95 / max (ms) | 29.1 / 24.9 / **71.4 / 132.7** (29/116 > 50 ms, 1/116 > 100 ms) |
| Queries arriving late (previous query not finished) | 29 / 116, max 0.273 s |
| Unknown queries served with adapter ready | 12 (all slice 0) → **12/12 = 100%** |
| Unknown queries served before slice ready | 84 → **1/84 = 1.19%** (served by base, never blocked on defrost) |
| Known queries left to base | 20/20 = 100% |
| All unknown (mixed) | 13/96 = 13.5% |
| Time stream start → all 8 adapted | **385.67 s** (333.11 s after stream ended) |
| Total defrost training time | **439.7 s** (8 × 51.7–66.1 s; 5760 micro-batches, chunk mean 71.3 ms, p95 92.8 ms, max 164.4 ms) |
| Active params | 494,032,768 → 496,326,528 (**+0.46429%**) |

Interpretation: queries are never blocked by defrost (they wait at most one training chunk), and
defrost completes in idle gaps and continues after the stream. With a 0.55 s mean gap and
~55 s/slice training, a slice needs ~50–120 s to become ready, so early queries in a new slice
are answered by the base model (1/84 correct) — the expected cold-start trade-off. Queries per
second during the stream exceeded the arrival rate, so the worker got limited idle time during
the stream and most training happened after the stream (333 s of 440 s). Steady-state
throughput of the worker would be higher only with sparser traffic.

### 4.5 Post-defrost evaluation

| Metric | Result |
|---|---|
| Ready slices | 8 / 8 |
| Oracle-route + adapter accuracy | **96/96 = 100%** (CI 100–100) |
| E2E gate + router + adapter accuracy | **96/96 = 100%** (base 1/96 = 1.04%) |
| Gate TPR on eval / router accuracy | 1.000 / 1.000 |
| Active params | 496,326,528 (+2,293,760 = +0.46429%) |
| Trainable params at start | 0 |
| Base SHA-256 before vs after defrost | `9e9ceda1…cf70e` identical |

### 4.6 Latency benchmark vs RAG (per query, paired, randomized; ms)

`max_new_tokens=32`, 24 queries × 3 repeats. Answer accuracy here is the speed-check subset only.

| Method | Total mean | median | p50 | p95 | Pre mean | Gen mean | Ans tokens | Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_plain` | 174.67 | 129.57 | 129.57 | 459.79 | 0.0 | 174.67 | 4.54 | 0.000 |
| **`freeze_fast`** | **128.94** | 130.16 | 130.16 | 195.12 | 2.91 | 126.03 | 2.67 | **1.000** |
| `rag_minilm_gpu_top4` | **125.71** | 124.95 | 124.95 | 188.10 | 8.14 | 117.56 | 2.58 | 0.833 |
| `rag_minilm_cpu_top4` | 136.61 | 138.52 | 138.52 | 203.30 | 19.82 | 116.79 | 2.58 | 0.833 |
| `rag_internal_vec_top4` | **120.09** | 118.69 | 118.69 | 192.04 | 0.83 | 119.26 | 2.58 | 0.875 |

RAG contexts averaged 117.5 tokens (MiniLM) / 119.4 (internal-vec).

Paired bootstrap (freeze_fast − other, Δ total mean ms, 95% CI):

| Pair | Δ mean | 95% CI | Read |
|---|---:|---|---|
| − `base_plain` | −45.74 | [−92.71, −8.13] | faster (but accuracy 0 → 1.0) |
| − `rag_minilm_gpu_top4` | **+3.23** | [−1.11, +8.13] | **not faster** (tie/slightly slower) |
| − `rag_minilm_cpu_top4` | −7.67 | [−12.80, −2.51] | faster than CPU MiniLM RAG |
| − `rag_internal_vec_top4` | **+8.85** | [+5.07, +12.49] | **slower** |

**Forced-length control** (`min_new_tokens=max_new_tokens=32`, 8 queries × 2 reps, ms):

| Method | Total mean | Pre mean | Gen mean | vs freeze |
|---|---:|---:|---:|---|
| `base_plain` | 938.15 | 0.0 | 938.15 | freeze +95.8 [9.6, 181.4] |
| **`freeze_fast`** | **1033.91** | 2.98 | 1030.93 | — |
| `rag_minilm_gpu_top4` | 988.26 | 7.68 | 980.58 | freeze +45.7 [−29.5, 126.8] |
| `rag_minilm_cpu_top4` | 959.32 | 20.02 | 939.31 | freeze +74.6 [+1.2, 142.5] |

When output length is fixed, `freeze_fast` is the **slowest** of the four. The natural
mean advantage over `base_plain` is mostly fewer generated tokens (2.67 vs 4.54) and the
built-in adapter's conciseness; RAG's context prefill (117 tokens) is only ~7–8 ms on T4,
while the 5-layer adapter hook adds ~10 extra small matmuls per layer per token and the
gate costs ~2–3 ms, more than cancelling the context prefill saving.

### 4.7 Removal check

Clear all adapters → retrainable params 0, 12/12 sampled queries revert to identical base
answers, base SHA-256 unchanged (`9e9ceda1…cf70e`).

## 5. Honest limitations

- **Requirement "faster than RAG" is not satisfied** in this setup. Freeze ties/slightly loses
  to MiniLM-GPU RAG (125.7 vs 128.9 ms), loses to RAG using the model's own embedding vectors
  (120.1 ms), beats only CPU MiniLM RAG, and loses all comparisons under fixed output length.
  Exp24 reached the same conclusion (121.4 vs 118.0–119.5 ms); Exp25's embedding-only gate
  path cuts pre-processing to 2.9 ms but the generation-time adapter overhead remains.
- **"Latency-free" means non-blocking, not zero-cost**: preemption granularity is one training
  chunk (~70 ms at `micro_batch=8`). Query tail latency rose: lock wait p95 71–73 ms, max
  133 ms, 29/116 stream queries > 50 ms. Smaller micro-batches reduce the window but make
  training 4–8× slower on T4. This is a real trade-off, not free.
- **Single seed, synthetic templated facts, 0.5B model.** Gate 100% relies on fictional-name
  cues (Exp24 Stage 2 already showed real-TriviaQA hidden-probe gating is only moderate,
  AUROC ~0.70, and confidence-only was better). No real-QA or reasoning/coding runs in Exp25.
- **Cold start:** queries for a new slice that arrive before its ~55 s defrost finishes are
  answered by the base model (1/84 correct here). Only after idle training completes does the
  slice reach 12/12.
- **RAG accuracy in the speed subset** (83–88%) is lower than Freeze's 100%, but the speed
  subset is 24 of 96 queries and the Exp24 full-set RAG accuracy was 89.6% top-4 (internal-vec
  87.5%), so the accuracy gap is real but modest.
- **Interference latency delta (−10.8 ms)** is noise, not a speed-up; the honest claim is "no
  measurable slowdown on 24 control vs 48 active probes".
- **Background thread + Python GIL / CUDA stream sharing** is simple preemption, not true
  concurrent execution; the design deliberately serializes on one GPU lock.
- Forced-length n=16 (8 queries × 2) is small; direction is consistent with base vs adapter
  overhead but CIs are wide.

## 6. Files

- `scripts/s14_idle_lib.py` — fast embedding-only gate/router path, `SliceTrainer`,
  `IdleDefrostWorker`.
- `scripts/s14_idle_defrost.py` — full pipeline (`s14_idle_defrost.py --help`).
- `scripts/if_lib.py`, `if_data.py`, `if_eval.py` — copied from Exp24 (if_lib patched with
  optional `min_new_tokens` for the forced-length control).
- `results/s14_full_seed0.json` (+ partial), `results/s14_full_seed0.log`,
  `results/adapters/full_seed0_slice{0..7}.pt`.

## 7. Reproduction

```bash
python -u s14_idle_defrost.py \
  --cache-dir /content/freeze_v9/cache --out-dir /content/freeze_v9/results \
  --tag full_seed0 --n-slices 8 --n-entities 10 --n-eval-per-slice 12 \
  --layers 8,12,16,20,23 --rank 32 --epochs 12 --lr 0.001 \
  --train-batch 8 --micro-batch 8 --loss-fp16 1 --idle-grace 0.0 \
  --interf-queries 12 --interf-tokens 8 --interf-repeats 4 \
  --stream-gap 0.55 --stream-max-new-tokens 8 \
  --speed-queries 24 --speed-repeats 3 --speed-max-new-tokens 32 \
  --forced-len 32 --forced-queries 8 --forced-reps 2
```
