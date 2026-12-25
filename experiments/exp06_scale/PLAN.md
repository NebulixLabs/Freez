# Experiment 6 — Anthracite v3: scaling study, benchmarks, and Freeze v3

Status: **executed as CPU-lite** (2026-12-19). Full profile (Section 3, GPU, 16k vocab,
1.5B tokens) was **not** run: Colab T4 allocation returned HTTP 503 / timed out throughout,
L4/A100 were not entitled, TPU returned 503, and compute-unit balance was 0.00. What was
actually executed is recorded in the Addendum at the bottom; that addendum is the binding
protocol for the reported results. Criteria C1–C10 are unchanged in wording and are frozen
in `PREREGISTRATION.json` before any test-split (Freeze/RAG/benchmark) evaluation.

## 0. Honest scope (read this first)

This experiment **cannot** prove that a 5M–30M-parameter model will beat Claude, GPT,
Gemini or any frontier model, and no honest small-scale experiment can. Frontier models
are trained on trillions of tokens with thousands of GPUs and large teams; architecture
tricks do not replace that compute. What this experiment *can* do is:

1. Fix the concrete weaknesses found in Exp5.
2. Test whether Anthracite v3 is competitive with **parameter-matched open models** on
   standard benchmarks, and whether it beats its own base / routers / controls.
3. Fit an empirical scaling law to several small runs and report **projections with
   uncertainty** — not proofs — for larger parameter and token budgets.
4. Compare Freeze v3 against a real basic RAG baseline under a leak-free protocol.

Claude benchmark scores are cited only as external context. They are not run here and
are not directly comparable to 5M–30M models.

## 1. Research questions

- **RQ1 (mechanism):** Does Freeze v3 + top-k gated defreeze improve held-out BPB over
  (a) the frozen base, (b) entropy routing, (c) always-on slices, (d) matched random
  routing, and (e) wrong/shuffled/random-cluster controls, on both in-corpus `test_mem`
  and out-of-corpus `test_gen`?
- **RQ2 (architecture):** At matched parameter count and matched training tokens, does
  the looped shared-block Anthracite v3 beat a standard transformer baseline on BPB and
  downstream benchmarks?
- **RQ3 (scaling):** Do the runs follow a Chinchilla-style law
  `L(N,D) = E + A/N^α + B/D^β`? What does the fit predict (with CIs) at 10× and 100×
  the largest run, and how quickly do the prediction intervals widen?
- **RQ4 (RAG):** Under a leak-free retrieval protocol, does Freeze v3 beat real sparse
  TF-IDF RAG on NLL, speed and storage on identical queries?

## 2. Fixes to Exp5

| Exp5 issue | Exp6 fix |
|---|---|
| Router precision ~30%; captures only ~11–12% of oracle gain | Top-k (k=4) soft gating over candidate slices plus a "none" action, trained directly on NLL; report oracle-top-k headroom |
| "Generation" measured by exact-match of greedy tokens (near-zero for any LM) | Continuation BPB/NLL + repetition rate + distinct-1/2 + self-BLEU; no exact-match criterion |
| PPL not comparable across tokenizers | Report **bits-per-byte (BPB)** as the primary metric; PPL secondary |
| `test_mem` queries are inside the RAG index → copy/blend leak | Disjoint RAG index (`freeze_fit` only) for `test_mem`; full-index numbers labelled diagnostic; leave-one-out variant |
| RAG retrieval called per query on CPU → unfair batch throughput | Batched sparse matmul (`Q @ X.T` in chunks) + batched top-k; report both batch and single-query |
| `router_models.pkl` tied to scikit-learn 1.6.1 | Pin scikit-learn==1.6.1 in `requirements-exp6.txt`; export gate weights to `.npz`/JSON; verify unpickle on both environments |
| Single seed only | 2 seeds at the 5M and 20M scales; 1 seed at 10M/30M (compute-limited); report seed spread |
| Small absolute gains at 1M params | Scale to 30M params / 600M tokens; rank-8 slices + shared global slice; top-k gating |
| In-corpus `test_mem` reported without emphasis | Keep as memory test, label clearly; `test_gen` is the out-of-corpus test; RAG uses a disjoint index |
| Only NLL/PPL, no standard benchmarks | WikiText-103 BPB, LAMBADA, PIQA, HellaSwag, ARC-easy, WinoGrande, OpenBookQA, BLiMP subset |

## 3. Architecture: Anthracite v3

A looped decoder with one shared block applied `n_loops` times:

- Token embedding, tied with `lm_head` (no positional parameters; RoPE).
- Shared block: pre-RMSNorm causal MHA with RoPE + **QK-RMSNorm**, pre-RMSNorm SwiGLU.
- Per-loop iteration embedding, per-loop residual scale, optional input injection.
- Residual output projections initialized with `1/sqrt(2*n_loops)` scaling for stability.
- Final RMSNorm → hidden `h`; Freeze hook applies slice corrections to `h`; logits via
  tied embedding.
- Freeze query: `q(h) = L2_normalize(h)`.

Configurations (vocab 16,384; seq 1,024 except tiny):

| Name | d_model | heads | loops | d_ff | seq | Params |
|---|---|---|---|---|---|---|
| v3_tiny | 256 | 8 | 4 | 768 | 512 | ~5.05M |
| v3_small | 448 | 8 | 4 | 1152 | 1024 | ~9.69M |
| v3_medium | 768 | 12 | 6 | 2048 | 1024 | ~19.67M |
| v3_large | 1024 | 16 | 8 | 2816 | 1024 | ~29.63M |

Training budget: Chinchilla-style 20 tokens/parameter for the scaling points
(101M, 194M, 393M, 593M tokens; total 1.28B token-passes), plus a 40×-tokens run at
v3_large (1.19B) if compute allows. A parameter-matched standard transformer baseline is
trained at the v3_medium scale on the same data and token budget to isolate the looped
architecture from parameter count.

## 4. Data

FineWeb `sample-10BT`, streamed and tokenized with a byte-level BPE vocabulary of
16,384 (trained on 50,000 documents). Target 1.5B tokens in uint16 `tokens.bin` (3 GB).

| Split | Tokens | Purpose |
|---|---|---|
| train | 990M | base training |
| val | 10M | training-time validation only (never used for router/gate fitting) |
| freeze_fit | 300M | k-means, slice fitting, gate training features |
| calib_mem | 30M | router/gate calibration (memory) |
| test_mem | 60M | in-corpus memory test |
| calib_gen | 30M | router/gate calibration (general) |
| test_gen | 80M | out-of-corpus test |

Freeze corpus = `freeze_fit` + `calib_mem` + `test_mem` = 390M tokens.
`test_gen` is outside the Freeze corpus and outside any RAG index built for the
leak-free comparison.

CPU-lite fallback (if no GPU): 1M–5M params, 100M–200M tokens, same code path and
splits scaled down; reported as a separate, clearly labelled profile.

## 5. Freeze v3

- **Codes:** residual vector quantization, 2 stages × 128 centroids = 14 bits/token
  (2 bytes stored per position). First-stage centroid defines the slice cluster;
  the reconstructed key `normalize(c1 + c2)` is used for similarity.
- **Slices:** per-cluster rank-8 residual MLP `h' = h + W_out·GELU(W_in·h)` plus one
  shared global rank-8 slice; K=128. Slice params ≈ 2.1M at d=1024 (7% of base).
- **Sampling:** 2M positions from `freeze_fit` for k-means and slice fitting; full
  corpus encoded forward-only to codes.
- **Gate:** 2-layer MLP over ~24 features (base entropy, top-1 prob, margin, sim1..4,
  sim gaps, h-norm, log-entropy, candidate acceptance deltas) → softmax over
  {none, top-4 slices}; trained on `calib_mem`/`calib_gen` to minimize NLL; early stop
  on a held-out calibration split. Inference: one weighted hidden correction, one
  `lm_head` call.
- **Controls:** wrong cluster, shuffled keys, random cluster, global adapter,
  matched-random routing, entropy routing, always-on, oracle-top-k.
- **Integrity:** re-encode a sample and verify code assignment; report exact match.

## 6. Benchmarks and baselines

Tasks (standard protocols; per-token length-normalized log-likelihood for multiple
choice; last-word accuracy for LAMBADA; sliding-window BPB for WikiText-103):

- WikiText-103 (BPB)
- LAMBADA (accuracy)
- PIQA, HellaSwag, ARC-easy, WinoGrande, OpenBookQA (accuracy)
- BLiMP subset (grammar accuracy), if time permits

Baselines:
- Anthracite v3 at 5M/10M/20M/30M (own scaling points).
- Parameter-matched standard transformer trained on the same data/tokens.
- Pretrained open models for external reference: Pythia-70M, Pythia-160M, GPT-2 124M,
  SmolLM-135M. These saw different data/token budgets; label the comparison as
  reference-only, not a controlled win.
- Frontier context (scores cited from primary published sources only, never run here):
  Claude Opus / Sonnet / Haiku families, plus any verified "Mythos"/"Fable" models;
  OpenAI GPT-6 Astra / Astra series / GPT-5.x / o-series. Any model name that cannot be
  verified from a primary source is marked "unverified / not found" rather than given
  invented numbers. These are **not** comparable to 5M–30M models and are included only
  to answer "where does the frontier sit?"

## 7. Scaling-law math (what "prove with math" means here)

Fit on held-out BPB `L(N,D)` from the scaling runs:

`L(N,D) = E + A / N^α + B / D^β`

- Fit with `scipy.optimize.least_squares` in log-loss space, bounds `E≥0`, `A,B>0`,
  `α,β>0`.
- Report parameter estimates, covariance from the Jacobian, residual RMSE, and
  leave-one-run-out prediction error.
- Bootstrap residuals (1,000 resamples) for 95% intervals on `E, A, α, B, β` and on
  predictions at 10× and 100× the largest run.
- Fit benchmark accuracy vs `log10(N)` with a linear/saturating curve and report CIs;
  do not extrapolate benchmark scores beyond 10×.
- **What this proves:** only that the observed runs are consistent with the fitted law
  and that the projections are the best empirical guess under that functional form.
  It does **not** prove architecture superiority at frontier scale; the exponents may
  change, and data quality/tokenizer/optimizer changes are not captured.

## 8. Pre-registered acceptance criteria (draft; freeze before FULL)

1. All scaling runs complete; final train loss < final val loss; no NaNs.
2. Held-out BPB decreases monotonically with N and with D.
3. Scaling-law fit R² ≥ 0.98 on observed points; leave-one-run-out RMSE ≤ 0.03 BPB.
4. Freeze v3 gate improves `test_mem` BPB by ≥1% relative vs base, with paired
   bootstrap 95% CI > 0.
5. Gate beats entropy, always-on, single-best, and matched-random routing on `test_mem`
   (paired bootstrap CI > 0), and does not harm `test_gen` by >1% relative.
6. Wrong-cluster, shuffled-key and random-cluster controls are all worse than the gate.
7. Index integrity ≥ 0.999 on a 50k-position re-encode sample.
8. Leak-free RAG: Freeze gate beats primary `rag_prompt_top4` on `test_gen` NLL with
   95% CI > 0, and is faster and smaller; `test_mem` uses the disjoint index.
9. At least one downstream benchmark improves with scale (monotone trend or positive
   slope with CI > 0); all benchmark numbers are reported, including failures.
10. Artifacts: base checkpoints, codes, centroids, slices, gate weights, logs, JSON
    results, and a SHA-256 manifest are saved; pre-registration hashes match.

## 9. Compute plan

- Primary: Colab T4 (via `colab` CLI). T4 allocation is currently returning HTTP 503;
  retry until available.
- Fallback: Colab CPU (2 vCPU, 13.6 GB RAM) with the CPU-lite profile; local CPU is a
  2-core i3 and is used only for code tests, not headline runs.
- No Kaggle.

## 10. Artifacts and reporting

- `experiments/exp6_scale/` code and configs.
- `experiments/exp6_scale/results/` checkpoints, codes, metrics, plots, manifest.
- `logs/exp6_*.log`.
- Docs: README §14, `RESULTS_GUIDE.md`, `ARCHITECTURE_DECISIONS.md` ADR-014/015,
  `logs/experiment_log.md` Step 30+.
- Final report in Hinglish, honest about what was and was not shown.

---

## Addendum A — Executed CPU-lite protocol (binding for reported results)

Reason for deviation: the planned Colab T4 GPU could not be allocated at any point
(HTTP 503 / timeout); L4 and A100 were not entitled; TPU returned 503; compute-unit
balance was 0.00. The full 16k-vocab, 5M–30M-parameter, 1.5B-token protocol in
Sections 3–5 was therefore **not executed**. The protocol below is the experiment that
was actually run. It is labelled **CPU-lite** everywhere and its numbers must never be
presented as full-scale results. Sections 8 criteria C1–C10 are unchanged in intent;
their operational definitions are frozen in `PREREGISTRATION.json` before any test-split
(Freeze/RAG/benchmark) evaluation.

### A1. Compute and data

- Colab CPU session (`anthracite-cpu`, 2 vCPU, torch 2.14.1+cpu), each training process
  pinned to `OMP_NUM_THREADS=1`; 4 training jobs run concurrently.
- FineWeb `sample-10BT` streaming subset (first 50,000 documents), byte-level BPE
  tokenizer vocab 2048 (special tokens `[PAD]`=0, `[EOS]`=1), stored as uint16
  `tokens.bin` (~58.09M tokens).
- Training/eval profile `cpu_micro` (`exp6/data_cpu/splits.json`): train 40,000,000;
  val 2,000,000; freeze_fit 8,000,000; calib_mem 2,000,000; test_mem 2,000,000;
  calib_gen 2,000,000; test_gen 2,000,000.
- Freeze/RAG profile `cpu_freeze_lite` (`exp6/data_cpu_freeze/splits.json`, same
  `tokens.bin`): train 40,000,000; val 2,000,000; **freeze_fit 2,000,000;
  calib_mem 500,000; test_mem 500,000; calib_gen 500,000; test_gen 1,000,000**.
  All splits are disjoint and contiguous, in that order after train+val.
  Freeze corpus = `freeze_fit` + `calib_mem` + `test_mem` = contiguous 3,000,000
  tokens (offsets 42,000,000–45,000,000). `test_gen` starts at offset 52,000,000,
  outside the Freeze corpus. The RAG index is built **only** from `freeze_fit`
  (offsets 42,000,000–44,000,000), so it is disjoint from both `test_mem` and
  `test_gen`.

### A2. Scaling runs and baseline

Four Anthracite v3 configurations, all trained on `data_cpu` train split for 4,000,000
tokens (976 steps × 4096 tokens/step; batch 8 × seq 512), AdamW lr 3e-3, warmup 100,
cosine to 10% lr, wd 0.1, grad clip 1.0, seed 0, eval every 100 steps on 64 val windows
(seq 512), log every 50 steps, final eval at step 976.

| Run | Config | d_model | heads | loops | d_ff | Params | Tokens |
|---|---|---|---|---|---|---|---|
| pico | v3_pico | 96 | 3 | 4 | 288 | 317,160 | 3,997,696 |
| nano | v3_nano | 128 | 4 | 4 | 384 | 476,104 | 3,997,696 |
| micro | v3_micro | 192 | 6 | 4 | 512 | 837,000 | 3,997,696 |
| small_n | v3_small_n | 256 | 8 | 4 | 768 | 1,378,120 | 3,997,696 |

Matched-parameter standard-transformer baseline (same block internals, separate layers,
no loop sharing): `standard_nano` (d 112, 4 heads, 2 layers, d_ff 272, vocab 2048;
**513,184 params**, +7.8% vs v3_nano) trained with the identical data, tokens,
optimizer and seed. This is the RQ2 reference pair (`nano` vs `standard_nano`); it is
reference-only and **excluded** from the scaling-law fit and from the C9 trend.
Note: 4M tokens is 12.6 tokens/param for pico but only 2.9 tokens/param for small_n;
none of the runs is Chinchilla-optimal (20 tokens/param), so the fitted exponents and
projections are tightly coupled to this very small compute regime.

### A3. Freeze v3 (CPU-lite), primary model = `v3_nano`

- Stage-1 and stage-2 spherical k-means: `k1=64`, `k2=64` (12 bits/token, stored as two
  uint8 codes = 2 bytes/token), `kmeans_iters=12`.
- Sample: `samples=131072` cap, `sample_prob=1.0` (one random position per 64-token
  chunk of the 2,000,000-token `freeze_fit`, so ~31,250 positions; average ~488 per
  stage-1 cluster).
- Slices (fit on **raw** frozen hidden states; global slice is a separate control):
  `rank=8`, `slice_steps=120`, `slice_batch=128`, `slice_lr=0.01`, `slice_wd=1e-4`,
  `slice_eval_every=20`, `min_slice_samples=200`, `max_slice_samples=1500`, seed 0.
  Slices with <200 samples are left empty (reported).
- Full corpus (3,000,000 positions) encoded forward-only, windows anchored at corpus
  start (`seq=512`, `batch_windows=16`), stored as `codes1.npy`/`codes2.npy`.
- Index integrity: re-encode 50,000 positions in corpus-aligned windows overlapping
  `test_mem`, compare both stages with stored codes; C7 threshold 0.999.
- Gate: 36 label-free features -> MLP hidden 32 -> softmax over {none, top-4 clusters},
  output bias initialized to favor `none` (2.0). Trained on `calib_mem` +
  `calib_gen` (64 windows each, seq 512 = 65,536 rows), 80/20 window-level split
  (seeded) for train/early-stop, `steps=400`, `batch=1024`, `lr=3e-3`, `wd=1e-4`,
  `eval_every=25`, seed 0; best validation-NLL state retained.
- Test evaluation: 96 windows each from `test_mem` and `test_gen` (seq 512), never used
  for fitting or early stopping. Entropy-router threshold chosen on the 20% calibration
  validation windows. Block bootstrap (1000 resamples over windows) for all CIs.
- Controls: base, global (slice fitted on all sampled positions), global+gate, top1
  (always-on first candidate), uniform top-4, entropy router, matched-random routing,
  wrong-cluster, shuffled-key, oracle-top-4.

### A4. Leak-free RAG comparison

- `exp6_rag.py`: unigram TF-IDF over token IDs, chunk length 44, top-4 chunks from the
  `freeze_fit`-only index prepended (each followed by EOS), context 256 tokens, target
  64 tokens, 128 evenly spaced queries per split, batch 8, seed 0.
- Primary comparison split = `test_gen` (outside the Freeze corpus and outside the
  index); `test_mem` is reported as an additional disjoint-index check.
- Latency = batched CPU wall-clock per query (`batch=8`): Freeze total = base forward
  + gate cost; RAG total = retrieval + RAG forward. Reported, not tuned.
- Size = Freeze: 2 code bytes × 3M corpus positions + centroids + slices + `gate.pt`;
  RAG: sparse matrix data/indices/indptr + chunk IDs + IDF vector.
- C8 passes iff on `test_gen`: Freeze-gate NLL < RAG NLL with paired-bootstrap 95% CI
  of (RAG − Freeze) > 0, AND Freeze latency < RAG latency, AND Freeze size < RAG size.

### A5. Downstream benchmarks

- `exp6_bench.py` (manual, transparent protocols, no `lm_eval`); Hugging Face
  namespaced datasets: `Salesforce/wikitext` (`wikitext-103-raw-v1` test),
  `EleutherAI/lambada_openai` test, `lighteval/piqa` validation, `Rowan/hellaswag`
  validation, `allenai/ai2_arc` (`ARC-Easy` test), `allenai/winogrande`
  (`winogrande_xl` validation), `allenai/openbookqa` (`main` test).
- Limits (CPU-lite): `--limit 200` examples per task; WikiText = first 100,000
  tokens of the concatenated non-empty test lines (EOS between lines). Note the
  2048-token vocabulary is not the GPT-2 tokenizer, so BPB is tokenizer-specific.
- Protocols: WikiText-103 bits-per-byte (sliding windows, stride `seq-1`); LAMBADA
  last whitespace-delimited word, strict teacher-forced greedy exact match of all
  continuation tokens + first-token accuracy; multiple-choice = length-normalized
  log-likelihood of " "+choice given prompt, max_seq 512 with left truncation.
- Run for v3_pico, v3_nano, v3_micro, v3_small_n (same limits) and separately for
  `standard_nano` into `results/bench_std_nano/` (reference only, excluded from C9).
- C9 evaluates trends across the four v3 models only; a task counts as improved if
  at least 3 models are present and the trend is monotone in the improving direction
  or the OLS slope on log10(params) has a 95% CI excluding zero in the improving
  direction. All benchmark numbers, including errors/failures, are reported.

### A6. Scaling-law math

- Fit `bpt = E + A/N^α + B/D^β` in log space by multi-start `scipy.optimize.least_squares`
  on all held-out validation points from the 4 runs (eval every 100 steps + final;
  each run has 10 points at identical D grid; 40 points total).
- Report parameter estimates, Jacobian covariance SEs, R² (log and linear), RMSE in
  BPB/bits-per-token, leave-one-run-out RMSE, 1000-sample residual bootstrap 95% CIs
  for parameters and for 10×/100× projections at max observed N and D (and jointly).
- C2 requires all 4 final points at the same D with BPB strictly decreasing in N, and
  each run's eval BPB strictly decreasing in D. C1 requires complete runs, finite
  losses, last train NLL < final val NLL, ≥1 validation eval. C3 requires log-space
  R² ≥ 0.98 and max LORO RMSE ≤ 0.03 BPB.
- These projections are empirical extrapolations only (and 100× is far outside the
  observed 0.32M–1.38M params / 4M tokens range). They are **not** a proof of
  superiority over any frontier model.

### A7. Criterion-to-artifact map (frozen; evaluated by `exp6_finalize.py`)

- C1–C3: `results/scaling/scaling_results.json` + `runs/scaling/*/train_summary.json`.
- C4–C7: `results/freeze_eval/freeze_eval_results.json` +
  `results/freeze_nano/{centroids.pt,experts.pt,codes1.npy,codes2.npy,freeze_meta.json}`.
- C8: `results/rag/rag_results.json`.
- C9: `results/bench/{pico,nano,micro,small_n}/bench_results.json`.
- C10: all artifacts present + `PREREGISTRATION.json` hashes match current files.
- Development smoke runs (`data_mini`, `data_synth2`, `runs/smoke2*`) are diagnostics
  only and are excluded from all criteria and headline numbers.

### A8. What is explicitly NOT claimed

- No claim that Anthracite v3 beats Claude, GPT-6 Astra, or any frontier model.
- No claim of "100% perfect" architecture; C1–C10 can fail and failures will be
  reported as-is.
- No claim that CPU-lite results (0.3M–1.4M params, 4M tokens, 2048 vocab) transfer
  unchanged to 16k-vocab / 5M–30M-param / 1.5B-token / GPU scale; the scaling fit is
  the only bridge and it comes with explicit uncertainty and regime caveats.
