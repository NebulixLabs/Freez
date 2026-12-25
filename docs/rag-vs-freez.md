# RAG vs Freez: what the experiments actually show

This document answers three practical questions from the recorded experiments:

1. How accurate is Freez compared with RAG?
2. How fast is Freez compared with RAG?
3. How storage-efficient is Freez compared with RAG?

The primary source is **Experiment 22**, the stable Freeze v4 release. Later sections cover what other experiments say, including results where RAG wins.

## 1. The primary comparison at a glance

| Question | Result in Exp22 | Verdict |
|---|---|---|
| Accuracy | Freeze v4 NLL 2.7043 vs base 2.7143 vs dense RAG top-1 2.7525 | **Freez wins**, by a small but statistically supported margin |
| Speed, single query | Freeze 40.64 ms vs RAG top-1 47.76 ms | **Freez wins**, 17.5% lower latency |
| Speed, batch 8 | Freeze 153.13 qps vs RAG top-1 91.67 qps | **Freez wins**, 1.67x throughput |
| Storage | Freeze 2.21 MB vs RAG index 26.00 MB vs full RAG 116.85 MB | **Freez wins**, 11.8x to 52.8x smaller |
| Build time | Freeze 126.9 s vs RAG 14.7 s | **RAG wins**, about 8.6x faster to build |
| Update model | Add a slice vs add or re-index chunks | Different trade-offs; RAG is simpler to refresh |

**Scope warning:** this is next-token NLL on 1,563 held-out windows from 1M tokens of FineWeb-Edu, with `SmolLM2-360M` on a Tesla T4. It is not a general assistant benchmark. The result should be replicated across more models, corpora, and retrievers before broad claims are made.

## 2. How was the comparison run?

Both methods used the same base model, tokenized corpus, test windows, and GPU.

- **Base model:** `HuggingFaceTB/SmolLM2-360M`, 360M parameters, hidden size 960, vocabulary 49,152.
- **Freeze v4:** 499,968 hidden vectors from 1M tokens; 64 spherical k-means clusters; rank-4 residual slices; 2 epochs; batch 2048; zero-parameter cosine nearest-centroid router.
- **Dense RAG:** `sentence-transformers/all-MiniLM-L6-v2` query and chunk embeddings; 15,625 chunks; exact cosine retrieval; top-1 (194-token prompt) and top-4 (391-token prompt) variants; plus an equal-budget top-1 control and random-chunk control.
- **Evaluation:** 1,563 examples, 100,032 target tokens; NLL is lower-is-better.
- **Hardware:** same Tesla T4 for both methods; all timed components on CUDA.

The RAG baseline is a real dense retriever, not a TF-IDF toy. Retrieval overlap was checked: the top-1/top-4 chunk shared an 8-gram with the context or continuation in only 0.06% of examples (1 of 1,563); mean top-1 cosine similarity was 0.4719. The retrieval was genuine semantic retrieval, not memorised overlap.

## 3. Accuracy

### 3.1 Main held-out result

Test set: 1,563 examples / 100,032 tokens. Seed 0 unless stated.

| Method | NLL | PPL | Gain vs base | 95% CI for gain | Fraction of windows better |
|---|---:|---:|---:|---|---:|
| Base | 2.714325 | 15.0944 | - | - | - |
| **Freeze v4 (seed 0)** | **2.704275** | **14.9435** | **+0.010050** | [+0.008978, +0.011181] | 0.6193 |
| Freeze v4 (seed 1) | 2.705091 | 14.9557 | +0.009234 | [+0.008145, +0.010392] | 0.6020 |
| Freeze random route | 2.715271 | 15.1087 | -0.000946 | [-0.001344, -0.000540] | 0.4363 |
| Freeze shuffled route | 2.715075 | 15.1057 | -0.000751 | [-0.001132, -0.000354] | 0.4773 |
| Dense RAG top-1 | 2.752480 | 15.6815 | -0.038155 | [-0.041252, -0.035102] | 0.2489 |
| Dense RAG top-4 | 2.771490 | 15.9824 | -0.057165 | [-0.060782, -0.053512] | 0.2035 |
| Dense RAG equal-budget top-1 | 3.534291 | 34.2707 | -0.819966 | [-0.835373, -0.804807] | 0.0013 |
| Dense RAG random top-4 | 2.765621 | 15.8889 | -0.051296 | [-0.054728, -0.047727] | 0.2156 |

### 3.2 Direct paired contrasts

| Contrast | NLL difference favouring first method | 95% CI | Window t | Fraction of windows where first is better |
|---|---:|---|---:|---:|
| Freeze v4 - RAG top-1 | +0.048205 | [+0.045000, +0.051410] | 29.48 | 0.7901 |
| Freeze v4 - RAG top-4 | +0.067215 | [+0.063440, +0.070940] | 34.80 | 0.8305 |
| Freeze v4 - RAG equal-budget top-1 | +0.830016 | [+0.815097, +0.845375] | 107.95 | 0.9994 |
| Base - RAG top-1 | +0.038155 | [+0.035102, +0.041252] | 24.74 | 0.7511 |

### 3.3 Reading the accuracy result correctly

- Freeze improves over base on **both seeds**; mean gain is +0.009642 NLL. The confidence intervals are above zero.
- Dense RAG **hurt** this small language model on every tested variant, including random chunks. That is a property of this model/corpus/prompt setup, not proof that RAG is inherently harmful.
- Freeze's random-route and shuffled-route controls are slightly negative, so the gain comes from routing to trained slices rather than from adding an arbitrary residual.
- The score is NLL, not answer accuracy. Lower NLL can improve while exact short-answer reliability remains poor. Later experiments (Exp24, Exp32, Exp35) show exactly that pattern.
- The absolute improvement is small: perplexity falls from 15.0944 to 14.9435, about 1.0%.

## 4. Speed

### 4.1 Single-query latency

Mean milliseconds per query, batch size 1, 64 queries x 3 repeats = 192 timed calls per method, order randomised, synchronised on CUDA.

| Method | Mean | Median | p95 | Relative to Freeze |
|---|---:|---:|---:|---:|
| Base | 39.607 | 36.807 | 52.470 | 2.6% lower |
| **Freeze v4** | **40.642** | **37.671** | **54.571** | - |
| Dense RAG top-1 | 47.757 | 44.226 | 64.313 | 17.5% slower |
| Dense RAG top-4 | 46.823 | 43.578 | 60.175 | 15.2% slower |
| Dense RAG equal-budget top-1 | 47.672 | 44.718 | 62.871 | 17.3% slower |

Freeze v4 adds only **1.035 ms (2.6%)** over the base model. RAG top-1 spends a mean of **7.337 ms** encoding the query, **0.310 ms** retrieving, and **37.395 ms** in the longer LM forward pass. The longer prompt is why RAG pays repeatedly at serving time.

### 4.2 Batch throughput

Queries per second, 128 queries x 3 repeats, median elapsed time.

| Method | Batch 8 | Batch 32 |
|---|---:|---:|
| Base | 151.33 | 155.97 |
| **Freeze v4** | **153.13** | **155.26** |
| Dense RAG top-1 | 91.67 | 100.71 |
| Dense RAG top-4 | 48.21 | 51.70 |
| Dense RAG equal-budget top-1 | 131.63 | 137.29 |

Freeze v4 is statistically indistinguishable from the base model's throughput. At batch 8 it is **1.67x faster than RAG top-1**, **3.18x faster than top-4**, and **1.16x faster than the equal-budget variant**. At batch 32 the ratios are **1.54x**, **3.00x**, and **1.13x**.

### 4.3 Speed caveats

- The RAG query encoder could be optimised further, batched differently, or cached for repeated queries.
- These ratios are implementation-specific and measured on a T4. They are evidence for this implementation, not a universal speed law.
- In Exp25, an internal-vector RAG variant had lower latency than Freeze. The speed win is not universal across all RAG designs.

## 5. Storage

This is the measurement that corrects the brief's assumption about RAG being tiny in storage.

| System | Components | Size |
|---|---|---:|
| **Freeze v4, fp32** | 491,520 adapter parameters + 61,440 centroid floats | **2.212 MB** |
| **Freeze v4, fp16** | Same tensors stored at half precision | **1.106 MB** |
| RAG index-only, fp32 | 15,625 x 384 embeddings (24.0 MB) + 1M tokens as uint16 (2.0 MB) | 26.000 MB |
| RAG index-only, fp16 | 15,625 x 384 half-precision embeddings (12.0 MB) + chunks (2.0 MB) | 14.000 MB |
| RAG full system | fp32 index + MiniLM-L6-v2 embedder (22.71M parameters, 90.85 MB fp32) | 116.850 MB |

- Freeze v4 fp32 is **11.8x smaller** than the RAG fp32 index, **6.3x smaller** than the fp16 index, and **52.8x smaller** than the full RAG system.
- Freeze v4 fp16 is **23.5x**, **12.7x**, and **105.7x** smaller respectively.
- Freeze v4 needs no separate query embedder; the base model produces the routing state.

**Important:** the ant/lion illustration in the README follows the requested metaphor (RAG as small ant, Freez as lion), but it is **not** a storage chart. On the measured numbers, Freez is much smaller than the RAG index. RAG's real advantage is build speed and ease of updating, not a smaller stored footprint in this benchmark.

## 6. Build time: the honest RAG win

| Step | Freeze v4 | Dense RAG |
|---|---:|---:|
| Corpus forward / encoding | 70.6 s (fp16 T4, batch 32; one earlier run 47.8 s) | 12.51 s encode (14.65 s with embedder load) |
| Clustering / index | 0.3-0.6 s k-means | Included above |
| Readout training | 53.2-55.8 s | 0 s |
| Total build from ready tokenized corpus | **about 124-127 s** | **about 14.7 s** |

RAG builds roughly **8-9x faster** from scratch. Its cost is paid once at index construction, but its query-encoder cost is paid per query (unless cached). Freeze pays a larger one-time build cost and then nearly disappears into the base model's per-query cost.

Break-even from Exp22, counting the extra build time of roughly 112.25 s:

| Serving mode | Break-even against | Approximate queries |
|---|---|---:|
| Single query | RAG top-1 | 15.8k |
| Single query | RAG top-4 | 18.2k |
| Single query | RAG equal-budget | 16.0k |
| Batch 8 | RAG top-1 | 25.6k |
| Batch 8 | RAG top-4 | 7.9k |
| Batch 8 | RAG equal-budget | 105k |
| Batch 32 | RAG top-1 | 32.2k |
| Batch 32 | RAG top-4 | 8.7k |
| Batch 32 | RAG equal-budget | 133k |

At one million queries, the report estimates Freeze at about **11.3 GPU-hours total** (build included) versus **13.3 GPU-hours** for RAG top-1, saving about 1.9 GPU-hours (14.7%). For small workloads, including fewer than roughly 8k-32k queries, RAG's faster build can win overall.

## 7. What later experiments add

The Exp22 result is the strongest Freeze-vs-RAG head-to-head, but it is not the whole story. Later experiments are more mixed and must be read alongside it.

| Experiment | What was compared | Outcome |
|---|---|---|
| Exp05 (v2) | Freeze memory vs **toy TF-IDF** RAG | 8/8 criteria passed; Freeze index 100 MB vs RAG 862 MB; caveat: not modern dense RAG |
| Exp06 (v3) | Freeze gate vs **toy TF-IDF** RAG | Some criteria pass; routing gain 0.00%; speed split-dependent; caveat: not dense RAG |
| Exp15 | Looped model vs standard at 10M scale | Freeze evidence from this line is limited; looped variant did not consistently beat standard |
| Exp22 (v4) | Freeze v4 vs **dense MiniLM** RAG | Freeze wins NLL, latency, throughput, storage; RAG wins build time |
| Exp23 | Defreeze proxy vs dense RAG | Synthetic slice-specific gain works; natural IID slices have no specificity; router weak |
| Exp24 | Internal Freeze on Qwen2.5-0.5B vs RAG top-2 | Synthetic routing 96/96; real QA gate AUROC 0.757; MBPP adapter +5.7 pts vs RAG +14.3; HumanEval adapter -20 pts; RAG often matches or beats adapters |
| Exp25 | Idle-time defrost vs internal-vector RAG | Mechanically works (96/96 post-defrost); Freeze 128.9 ms vs RAG 120.1 ms, so no latency win |
| Exp26 | Topic-slot Freeze vs MiniLM RAG | NLL slightly worse; 50.0 -> 51.25% cloze; MiniLM-RAG 91.88%; gains came from retrieval, not internalisation |
| Exp27 | All slices always active on 0.51B | Catastrophic forgetting: known QA 82/96 -> 1/104, NLL +15.13 |
| Exp35 | Knowledge-Freeze slices, CPU pilot | Validation NLL improves; strict QA 7.35% -> 1.57%, a regression; not stable |

The pattern is consistent: **routing and safe activation matter as much as storage capacity.** A small, well-routed external adapter can win on one well-controlled next-token benchmark; a large internal memory without reliable routing or enough training can damage the base model.

## 8. Bottom line

- **Accuracy:** Freez v4 is more accurate than the base model and the dense RAG baseline on the Exp22 next-token benchmark. The margin is real but small (+0.010 NLL). It is not evidence of general reasoning superiority.
- **Speed:** Freez v4 is faster than RAG top-1 for single queries (17.5%) and much faster at batch throughput (1.67x at batch 8), because RAG pays an encoder and longer-prompt cost on every query.
- **Storage:** Freez v4 is dramatically smaller than the measured RAG system (2.21 MB vs 26.00 MB index-only or 116.85 MB full). This contradicts the "RAG is tiny in storage" assumption in the brief.
- **Build time:** RAG is about 8-9x faster to build and simpler to refresh. For low-query or rapidly changing workloads, RAG can be the better engineering choice.
- **Overall:** on this benchmark, at sustained serving scale, Freez v4 wins four of five measured dimensions. Across all experiments, RAG remains a strong and often better baseline for real tasks and larger models.

## 9. Source files

- [`experiments/exp22_freeze_v4/EXP22_REPORT.md`](../experiments/exp22_freeze_v4/EXP22_REPORT.md): full protocol, tables, controls, confidence intervals, caveats.
- [`experiments/exp22_freeze_v4/results/s9_speed_v4.json`](../experiments/exp22_freeze_v4/results/s9_speed_v4.json): raw timing and throughput numbers.
- [`experiments/exp22_freeze_v4/results/s8_freeze_v4_v4_K64_r4_e2_b2048.json`](../experiments/exp22_freeze_v4/results/s8_freeze_v4_v4_K64_r4_e2_b2048.json): accuracy and storage run output.
- [`experiments/exp22_freeze_v4/results/s8_freeze_v4_v4_K64_r4_e2_b2048_seed1.json`](../experiments/exp22_freeze_v4/results/s8_freeze_v4_v4_K64_r4_e2_b2048_seed1.json): seed 1 control.
- [`experiments/exp24_internal_freeze/EXP24_REPORT.md`](../experiments/exp24_internal_freeze/EXP24_REPORT.md), [`exp25_idle_defrost/EXP25_REPORT.md`](../experiments/exp25_idle_defrost/EXP25_REPORT.md), [`exp26_slot_freeze/EXP26_REPORT.md`](../experiments/exp26_slot_freeze/EXP26_REPORT.md), [`exp27_active_all_slices/EXP27_REPORT.md`](../experiments/exp27_active_all_slices/EXP27_REPORT.md), [`exp35_freeze_kb/EXP35_REPORT.md`](../experiments/exp35_freeze_kb/EXP35_REPORT.md): later evidence and negative results.
