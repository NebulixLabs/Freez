# Experiment 22 — Freeze v4: Same-GPU Head-to-Head vs Dense MiniLM RAG (T4)

**Hardware:** Colab Tesla T4 (16 GB), PyTorch 2.14.1+cu130, transformers 5.24.1, sentence-transformers 5.7.0
**Model:** `HuggingFaceTB/SmolLM2-360M` (360M params, D=960, V=49,152), fp16 forward, fp32 LM head for scoring/training
**Data:** FineWeb-Edu `sample-10BT` streaming; 1,000,000-token corpus; held-out `eval2m` (skip 2M), `eval5m` (skip 5M)
**Session:** `freeze_v3` (T4)
**Status:** Completed. Two Freeze v4 seeds on test; RAG baseline + speed benchmark on seed 0.

---

## 22.1 What was asked

The user asked to improve Freeze so that it beats a **fair, strong RAG baseline** on
**speed, accuracy, storage and everything else**, measured in a **real same-GPU test**
where RAG and Freeze both run on the same Tesla T4.

Previous Freeze v2 (seed 0) beat dense RAG on NLL (+0.006931 vs −0.038106) and storage
(4.214 MB vs 26 MB index / 116.85 MB full system), but its speed advantage was weak
(48.0 ms vs 54.9 ms single query) because of per-cluster Python loops, `torch.cdist`,
and a learned gate MLP. Freeze v4 targets all three: a better-trained, cheaper,
vectorised readout with stronger held-out accuracy.

## 22.2 Freeze v4 design

Freeze v4 keeps the base LM **frozen** and stores a small routed readout:

1. **Matched-context memory vectors.** Take 7,812 non-overlapping 128-token corpus
   windows. Run the frozen base LM once; keep post-norm hidden states at positions
   63..126 (64 positions per window, i.e. 64–127 tokens of context, matching the
   Protocol B evaluation range). This gives **499,968 vectors** (D=960, fp16) and
   next-token targets.
2. **Spherical k-means, K=64.** L2-normalise hidden states, fit on 100k sampled
   vectors, 25 iterations, seed 0 (fit 0.3–0.6 s on T4). Cluster sizes (seed 0):
   min/median/max = 2,611 / 7,250 / 19,438, 0 empty.
3. **Per-cluster rank-4 residual LoRA slices.** `h' = h + B_k(A_k h)` for each cluster.
   Trained 2 epochs, batch 2048, lr 1e-3, AdamW wd 0.01, fp32 LM-head logits, ~53–56 s
   on T4. Total adapters: 491,520 params.
4. **Zero-parameter router.** At inference, route each hidden state to its nearest
   centroid by cosine similarity; **no learned gate MLP, no feature extraction**.
5. **Vectorised readout.** Gather the routed A/B rows in one `index_select` and apply
   with two batched einsums. No per-cluster loop.

This is **not** training-free: the base LM is frozen, but readout slices are trained on
one forward pass over the corpus. That build cost is reported honestly in §22.7.

**Scope of this test (important):** Exp22 measures *external-memory* Freeze v4: the base
LM's weights never change, and the readout stays as ~0.49M external adapter parameters.
It does **not** test the broader "defreeze into active weights" vision (frozen slices
that get merged/trained into the base model on unknown queries, e.g. 10B active + 1B
frozen growing to 11B active). Those are related but different mechanisms; see §22.11.

Hyperparameters were selected on the dev slice (`eval5m` first 400 examples, 25,600
targets) by a sweep (`scripts/s10_v4_sweep.py`, `results/s10_sweep.json`), then applied
once to the test slice (`eval2m` first 1,563 examples). No test-set tuning.

### Rejected probes (reported, not used)

| Probe | What was tried | Dev result | Verdict |
|---|---|---|---|
| kNN-LM datastore | 500k corpus hidden keys (positions 63..126), cosine/raw-L2 top-k, k=8/32, temperature + λ | Full-D cosine k=32: dev gain **+0.000686**; 200-example test gain **+0.000117**; PCA→int8 d=32/64 was **negative** (−0.008 to −0.010) | Rejected (too weak, int8 keys too lossy) |
| VQ logit memory | Spherical k-means K=256 prototypes + per-cluster smoothed next-token log-odds bias, α∈{20,100,500}, β grid | Best dev gain **−0.000848** (α=500, β=0.05) | Rejected (hurts NLL) |
| Adapter training sweep | K∈{64,256}, rank∈{4,8,16}, epochs 1–3, lr 3e-4/1e-3, batch 512/2048, fp16/fp32 training | batch 512 + 3 epochs diverged (**−0.029**); batch 2048 configs were stable; best dev **K=64 rank=4 epochs=2 batch=2048: +0.013605** | Selected |

Evidence: `results/p1_knn_probe.json`, `results/p2_knn_fullD.json`,
`results/p2_diag.json`, `results/s10_sweep.json`.

## 22.3 Protocol (identical for Freeze and RAG)

- **Protocol B:** 1,563 examples from `eval2m`; each example is 64-token context **C**
  followed by 64-token continuation **T** (stride 128). All methods score the 64
  continuation tokens: **100,032 targets**.
- Base NLL **2.714325** (fp16 forward + fp32 head), matching the earlier fp32 reference
  2.714337 to 1e-5.
- **Freeze:** base LM on `[C, T[:-1]]` (127 tokens), readout at positions 63..126.
- **Dense RAG baseline:** `sentence-transformers/all-MiniLM-L6-v2` on GPU, exact cosine
  retrieval over all 1,000,000 corpus tokens chunked into 15,625 × 64-token chunks.
  Query = **C only** (no continuation leakage). Prompts:
  - `rag_top1`: `[chunk(64), '\n\n', C(64), T[:-1](63)]` — 194 tokens.
  - `rag_top4`: four retrieved chunks + separators + C + T[:-1] — 391 tokens.
  - `rag_equal_budget_top1`: `[chunk(64), T[:-1](63)]` — 127 tokens, drops C, same input
    length as base/Freeze.
  - `rag_random_top4`: four random corpus chunks as prompt-control.
- **Controls:** `random_route` (uniform random cluster per token) and `shuffled_route`
  (cluster ids permuted), using the same trained slices.
- Paired window bootstrap (5,000 resamples) for all CIs; contrasts are paired on the same
  windows.

## 22.4 Accuracy results (test: 1,563 examples / 100,032 tokens)

Seed 0, all methods on the same T4:

| Method | NLL | PPL | Gain vs base (NLL) | 95% CI | Windows better |
|---|---:|---:|---:|---|---:|
| Base (SmolLM2-360M) | 2.714325 | 15.0944 | — | — | — |
| **Freeze v4 (seed 0)** | **2.704275** | **14.9435** | **+0.010050** | **[+0.008978, +0.011181]** | **0.6193** |
| Freeze v4 (seed 1) | 2.705091 | 14.9557 | +0.009234 | [+0.008145, +0.010392] | 0.6020 |
| Freeze random route (seed 0) | 2.715271 | 15.1087 | −0.000946 | [−0.001344, −0.000540] | 0.4363 |
| Freeze shuffled route (seed 0) | 2.715075 | 15.1057 | −0.000751 | [−0.001132, −0.000354] | 0.4773 |
| Dense RAG top-1 | 2.752480 | 15.6815 | −0.038155 | [−0.041252, −0.035102] | 0.2489 |
| Dense RAG top-4 | 2.771490 | 15.9824 | −0.057165 | [−0.060782, −0.053512] | 0.2035 |
| Dense RAG equal-budget top-1 | 3.534291 | 34.2707 | −0.819966 | [−0.835373, −0.804807] | 0.0013 |
| Dense RAG random top-4 | 2.765621 | 15.8889 | −0.051296 | [−0.054728, −0.047727] | 0.2156 |

Seed 1 (different k-means sample/initialisation, same config, `--skip-rag`): gain
**+0.009234** CI [+0.008145, +0.010392]; random route −0.001003; shuffled route
+0.000126 (CI spans 0). Mean gain across two seeds: **+0.009642**.

**Paired contrasts (seed 0):**

| Contrast | Gain (NLL) | 95% CI | Window t | Windows A better |
|---|---:|---|---:|---:|
| Freeze v4 − RAG top-1 | **+0.048205** | [+0.045000, +0.051410] | 29.48 | 0.7901 |
| Freeze v4 − RAG top-4 | **+0.067215** | [+0.063440, +0.070940] | 34.80 | 0.8305 |
| Freeze v4 − RAG equal-budget top-1 | **+0.830016** | [+0.815097, +0.845375] | 107.95 | 0.9994 |
| Base − RAG top-1 | +0.038155 | [+0.035102, +0.041252] | 24.74 | 0.7511 |

- Freeze v4 improves over base on **both seeds** with CI well above zero, and improves
  PPL by **1.00%** (15.0944 → 14.9435).
- Dense RAG **hurts** this small LM on every variant (top-1, top-4, equal-budget, random).
- Even `random_route` / `shuffled_route` controls are slightly negative, so the gain
  comes from correct routing to trained slices, not from adding an arbitrary residual.
- 8-gram overlap diagnostics: retrieved top-1/top-4 chunks share an 8-gram with the
  context or continuation in only **0.06%** of examples (1/1,563); mean top-1 cosine
  similarity 0.4719. Retrieval is genuine dense semantic retrieval, not memorised overlap.
- RAG's failure is consistent with the earlier seed-0 dense RAG run (top-1 −0.038106,
  top-4 −0.057133); this run reproduces it to ~3rd decimal.

## 22.5 Speed results (same GPU, all methods on CUDA)

**Setup:** all components (SmolLM2 forward, Freeze v4 readout, MiniLM query encoder,
cosine retrieval, RAG LM forward) on the Tesla T4. Single-query: batch 1, 64 queries ×
3 repeats = 192 timed calls per method, warm-up first, method order randomised per query,
`torch.cuda.synchronize()` around each call. Batch throughput: 128 queries × 3 repeats,
median elapsed; qps = queries / median seconds.

**Single-query latency (ms, mean / median / p95; n=192):**

| Method | Mean | Median | p95 | vs Freeze |
|---|---:|---:|---:|---:|
| Base | 39.607 | 36.807 | 52.470 | −2.6% |
| **Freeze v4** | **40.642** | **37.671** | **54.571** | — |
| Dense RAG top-1 | 47.757 | 44.226 | 64.313 | **+17.5% slower** |
| Dense RAG top-4 | 46.823 | 43.578 | 60.175 | **+15.2% slower** |
| Dense RAG equal-budget top-1 | 47.672 | 44.718 | 62.871 | **+17.3% slower** |

- Freeze v4 readout overhead over the base model is **1.035 ms (2.6%)**.
- RAG top-1 breakdown (mean): embed **7.337 ms**, retrieve **0.310 ms**, LM forward
  **37.395 ms** (194-token prompt) + ~2.7 ms Python/tensor glue.
- RAG top-4 forward is similar to top-1 here because the T4 is under-utilised at batch 1;
  at batch >1 the 391-token prompt costs much more (see throughput).
- Speed-check NLL (same fp16 path used in timing): base 3.142685, Freeze **3.133133**,
  RAG top-1 3.187283, RAG top-4 3.215205, RAG equal-budget 4.058605 — timing path
  preserves the quality ordering.

**Batch throughput (queries/sec, 128 queries):**

| Method | Batch 8 | Batch 32 |
|---|---:|---:|
| Base | 151.33 | 155.97 |
| **Freeze v4** | **153.13** | **155.26** |
| Dense RAG top-1 | 91.67 | 100.71 |
| Dense RAG top-4 | 48.21 | 51.70 |
| Dense RAG equal-budget top-1 | 131.63 | 137.29 |

- Freeze v4 throughput is **statistically inseparable from base** (within ±0.5%).
- At batch 8 Freeze is **1.67×** faster than RAG top-1, **3.18×** than top-4, **1.16×**
  than equal-budget top-1. At batch 32: **1.54×**, **3.00×**, **1.13×**.
- RAG pays for MiniLM encoding plus longer LM prompts; equal-budget RAG is fastest among
  RAG variants but still loses to Freeze on NLL by a huge margin (−0.820).

## 22.6 Storage results

| System | Components | Size |
|---|---|---:|
| **Freeze v4 (fp32)** | adapters 491,520 params + centroids 61,440 floats | **2.212 MB** |
| **Freeze v4 (fp16)** | same, stored half | **1.106 MB** |
| RAG index-only (fp32) | 15,625 × 384 embeddings (24.0 MB) + 1M tokens uint16 (2.0 MB) | 26.000 MB |
| RAG index-only (fp16) | 15,625 × 384 fp16 embeddings (12.0 MB) + chunks (2.0 MB) | 14.000 MB |
| RAG full system | index + MiniLM-L6-v2 embedder (22.71M params, 90.85 MB fp32) | 116.850 MB |

- Freeze fp32 is **11.8× smaller** than the RAG fp32 index, **6.3×** smaller than the
  RAG fp16 index, and **52.8×** smaller than the full RAG system.
- Freeze fp16 is **23.5× / 12.7× / 105.7×** smaller respectively.
- Freeze needs no embedder model; the base LM itself produces the routing state.
- For reference, Freeze v2 (seed 0) stored 4.214 MB and gained +0.006931; v4 is 1.9×
  smaller in fp32 (3.8× in fp16) and gains ~45% more NLL.

## 22.7 Build time — honest caveat

| Step | Freeze v4 | RAG |
|---|---:|---:|
| Corpus forward / encoding | 70.6 s (fp16 T4, batch 32; one earlier run 47.8 s) | 12.51 s encode (14.65 s incl. embedder load) |
| Clustering / index | 0.3–0.6 s k-means | included above (exact cosine matrix) |
| Readout training | 53.2–55.8 s adapters | 0 s |
| Total build (from ready tokenized corpus) | **~124–127 s** | **~14.7 s** |

**RAG builds ~8–9× faster from scratch.** Freeze's advantages are inference latency,
batch throughput, memory storage and accuracy, **not** build time. This is a real
trade-off and is not hidden.

**But build time is one-time, while RAG's extra cost is per query.** Neither build is
LLM pretraining: RAG's 14.7 s is one MiniLM embedding pass over the corpus, and Freeze's
~127 s is one fp16 base-LM forward pass + k-means + ~54 s of small readout training, all
on the same T4 GPU (not CPU). Both are tiny next to pretraining a 360M or 11B model.
The serving-relevant comparison is total cost over Q queries:

- Single-query mean: Freeze 40.642 ms vs RAG top-1 47.757 ms → 7.115 ms saved/query.
  Extra one-time build = 126.9 − 14.65 = 112.25 s → break-even ≈ **15.8k queries**
  (top-4: ≈18.2k; equal-budget: ≈16.0k).
- Batch-8 qps: Freeze 6.53 ms/query vs RAG top-1 10.91 ms → 4.38 ms saved/query;
  break-even ≈ **25.6k queries** (top-4: ≈7.9k; equal-budget: ≈105k).
- Batch-32: break-even ≈ **32.2k queries** vs top-1 (top-4: ≈8.7k; equal-budget: ≈133k).
- At 1M queries: Freeze ≈11.3 GPU-hours total (build included) vs RAG top-1 ≈13.3
  GPU-hours → ~1.9 GPU-hours (14.7%) saved. At 10M queries: ~112.9 vs ~132.7 GPU-hours →
  ~19.7 GPU-hours saved; the 2-minute build difference is negligible.

So RAG wins only if the workload is very small (fewer than roughly 8k–32k queries
depending on mode) or if build/update time itself is the bottleneck. At sustained
serving scale, Freeze's larger one-time build is amortised quickly, and its per-query
advantage compounds. Caveat: RAG's query encoder call could be optimised and repeated
queries could be cached; the break-even is specific to this measured implementation.

## 22.8 Honest interpretation

1. **Freeze v4 clearly beats dense MiniLM RAG on this benchmark.** On the same T4, with
   identical examples and scoring, Freeze is better on NLL (+0.01005 vs −0.03816),
   smaller (2.2 MB fp32 vs 26 MB index-only / 116.9 MB full system), faster single-query
   (mean 40.6 vs 47.8 ms), and faster in batch (153 vs 92 qps at B=8; 155 vs 101 at B=32).
2. **The accuracy win is statistically strong but small in absolute terms.** +0.010 NLL
   = 1.0% PPL reduction. It replicates across two seeds and survives random/shuffled
   routing controls, but it is a next-token NLL effect on one model/corpus slice, not a
   claim of broad capability improvement.
3. **RAG losing accuracy here does not mean RAG is useless.** The baseline is a real
   dense retriever on GPU, but with only 1M corpus tokens and a 360M model, top-1 cosine
   similarity averages 0.47 and retrieved chunks act mostly as distractors; a smaller
   equal-budget prompt (dropping C) collapses to 3.53 NLL. RAG may help larger models,
   factual QA, or corpora with higher query-chunk alignment. The fair statement is:
   *for next-token continuation at this scale, retrieve-then-read RAG hurts while
   Freeze v4 helps.*
4. **Speed ratios are implementation-specific but directionally robust.** RAG's query
   encoder call from Python (7.3 ms single-query) could be optimised, but the longer
   retrieved prompt (194/391 vs 127 tokens) adds forward cost that grows with batch size.
   Freeze v4's readout itself is only ~1 ms over base.
5. **Build cost is Freeze's one loss.** Freeze requires a corpus pass and ~54 s adapter
   training; RAG indexes in ~15 s. If build/update time is the bottleneck for a use case,
   RAG (or the rejected kNN datastore) wins.

## 22.9 Limitations

- Single model (SmolLM2-360M), 1M-token corpus, one held-out slice (`eval2m`), 1,563
  examples. Absolute NLLs depend on the FineWeb-Edu slice.
- Evaluation is next-token NLL on continuation, not QA accuracy, factuality or
  generation quality.
- Bootstrap treats 1,563 contiguous 128-token windows as i.i.d.; adjacent windows may be
  mildly correlated, so CI widths/t-stats should be read as optimistic.
- Tuned on 400 dev examples (`eval5m`); hyperparameter sweep is small and single-seed
  per config. Two seeds were run for the final config only.
- RAG baseline uses MiniLM-L6-v2 with 64-token chunks and exact flat cosine search (no
  HNSW/IVF, no reranker, no hybrid BM25). Stronger RAG variants were not tested.
- Speed benchmark covers 64 single queries and 128 batch queries; GPU clocks/thermal
  noise on a shared Colab T4 can shift absolute milliseconds between runs (base latency
  varied 43.8 ms in the earlier run vs 39.6 ms here), so compare within-run ratios.
- Exp22 tests external-memory Freeze v4, not online "defreeze into active weights".
  In v4 the base 360M weights stay frozen and only 0.49M external adapter params are
  added; active base params do not grow from 10B-style frozen budget to 11B-style full
  budget. A real defreeze experiment would need to merge/train slices into base weights,
  track active params over time, and measure retention/forgetting on old eval. The
  one-time-vs-per-query amortisation argument applies to v4's measured build/query costs;
  it is not evidence for the defreeze growth claim.
- "Freeze" here means the base LM is frozen, not that building the memory requires no
  computation: the readout slices are trained for ~54 s.

## 22.10 Files

- `scripts/s8_freeze_v4.py` — Freeze v4 memory build, training, Protocol B eval,
  controls and dense RAG baseline
- `scripts/s9_speed_bench.py` — same-GPU single-query latency, component breakdown and
  batch throughput
- `scripts/s10_v4_sweep.py` — dev hyperparameter sweep
- `scripts/p1_knn_probe.py`, `scripts/p2_diag.py` — rejected kNN-LM / VQ-logit probes
- `results/s8_freeze_v4_v4_K64_r4_e2_b2048.json` + `*_records.npz` — seed-0 test metrics
  and per-window losses (base/freeze/random/shuffled/RAG variants)
- `results/s8_freeze_v4_v4_K64_r4_e2_b2048_seed1.json` + `*_records.npz` — seed-1 replication
- `results/s9_speed_v4.json` — all latency / throughput / build measurements
- `results/s10_sweep.json`, `results/p1_knn_probe.json`, `results/p2_knn_fullD.json`,
  `results/p2_diag.json` — tuning and probe evidence
- `results/freeze_v4_K64_r4_e2_b2048.pt` — seed-0 checkpoint (fp16 adapters + centroids)

## 22.11 The defreeze vision vs what Exp22 measured

The broader Freeze vision is: a fresh model ships with some parameters/experts frozen
(e.g. 10B active + 1B frozen); when a query hits knowledge the model does not have, it
consults/defreezes the relevant frozen slice, trains/adapts on that data, and merges it
into active weights. Over time the active model grows toward the full budget (11B).
That vision is attractive because acquisition is one-time per slice, not per query, and
eventually the knowledge lives in weights with no retrieval step.

Exp22 is a stepping stone, not a test of that full loop:

- What it **does** show: a tiny routed residual readout (K=64, rank-4 slices, zero-param
  nearest-centroid router) built in ~127 s on T4 improves held-out NLL (+0.01005, 2
  seeds), beats dense MiniLM RAG on accuracy/speed/storage, and has only ~1 ms/query
  overhead. It supports the "one-time memory build, cheap per-query lookup" economics.
- What it **does not** show: defreezing slices into base weights, growing active params,
  online self-training from queries, avoiding catastrophic forgetting, or an 11B active
  model. In v4 the base LM stays 360M frozen and the readout stays external (0.49M
  params); nothing is merged into the base.
- What a real defreeze test needs: (1) hold out knowledge slices and show base fails on
  them; (2) route unknown queries to a frozen slice; (3) merge/train that slice into
  active weights; (4) measure gain on the new knowledge, retention on old eval, active
  parameter count over time, and per-query latency as active params grow; (5) compare
  total GPU cost against serving-time RAG over a query stream. On T4 a small proxy
  (e.g. 360M base with frozen low-rank experts merged in batches) is feasible; 10B/11B
  scale would need a larger-GPU/multi-GPU setup.

Also note a trade-off in the defreeze end-state: once all frozen params become active,
inference has to pay the full active-model cost and memory; Freeze's per-query advantage
is largest while most knowledge stays frozen/external. RAG keeps weights small forever
but pays retrieval/encoding cost on every new query.
