# Experiment 24 — Internal Freeze on Qwen2.5-0.5B-Instruct: In-Model Frozen Slices, Inference-Time Defrost, Real QA Gate, Reasoning & Coding (T4)

> Model: `Qwen/Qwen2.5-0.5B-Instruct` (fp16 base, 494,032,768 params, hidden_size 896, 24 layers, tied embeddings)
> Hardware: single Colab Tesla T4 (15,360 MiB), PyTorch 2.14.1+cu130, transformers 5.24.1
> Stage 1 (this section, `s12_full_seed0`): 8 internal frozen slices, lazy one-time defrost during inference, gate + router, controls, shared-weight forgetting, data-removal check, speed/storage/cost.
> Stage 2 (`s13_prod_seed0`): production-style evals — TriviaQA real-QA gate, GSM8K reasoning, MBPP + HumanEval coding, 3-way routing, retention/forgetting.

---

## 1. What "internal Freeze" means here

Unlike Exp22/Exp23 (where frozen knowledge was an external readout / external adapter bank indexed by a separate embedder), here the frozen knowledge **lives inside the base model's own computation graph**:

- **Storage form:** each slice `k` is a tiny learned residual update `h ← h + B_k(A_k h)` applied by forward hooks on the base model's decoder layers `8, 12, 16, 20, 23` (post-block hidden state, rank `r=32` for the synthetic slices, `r=16` for the skill slices). Base weights are **frozen** (`requires_grad=False` for all 494,032,768 base params; `trainable_before = 0`).
- **Slice params:** `5 layers × 2 × 32 × 896 = 286,720` fp32 params per synthetic slice (0.058% of the base); `143,360` per rank-16 skill slice.
- **Keys:** vectors computed by the model's **own** embedding layer / hidden states (`in_mean`, `l12_mean`, `l12_last`, `final_mean`, `final_last`). Gate and router are logistic / nearest-prototype probes over those vectors, chosen by calibration CV.
- **No external access at inference:** after defrost, the slice adapter is part of the model's active weights; the raw Freeze data, chunk texts and frozen key vectors are not needed to answer.
- **Lazy one-time defrost:** model starts with 0 slices active. During a shuffled stream of user queries, the gate decides *"base doesn't know → consult Freeze"*, the router picks the slice, and if that slice was never defrosted the model **trains the adapter once at inference time** (AdamW through the frozen transformer tail, answer-only causal-shift CE), then answers with the updated internal weights. Later queries to the same slice skip training.

### 1.1 Stage-1 data

- 8 novel fictional knowledge domains (`Zorblax` compound, `Quenric` star system, `Veltrix` organism, `Seldra` …, etc.), 10 entities × 4 attributes = 40 facts per slice, **12 train QA templates** (480 train pairs/slice) and **4 disjoint held-out eval templates** (12 eval queries/slice = 96 unknown test queries).
- Calibration unknown domains (`Nexor`, `Fyra`, 40 queries) are disjoint from the test-unknown domains; gate threshold and probe regularization are chosen on calibration CV only.
- Known pool: 104 curated real QA questions; base answers 82/104 correctly → those 82/104 are split into 40 calibration-known and 42 test-known for gate evaluation.
- Base accuracy on the 96 unknown eval queries: **1/96 = 1.04%** (95% CI [0, 3.1%]) — the base model genuinely does not know the held-out facts. Base accuracy on the 104 curated known questions: **82/104 = 78.9%**.

---

## 2. Stage 1 results — synthetic internal Freeze (`s12_full_seed0`)

Artifacts: `results/s12_full_seed0.json`, `results/s12_full_seed0_records.npz`, `results/s12_full_seed0_state.pt`, `results/s12_full_seed0.log`.

### 2.1 Accuracy: base vs internal Freeze

| Condition | n | Correct | Accuracy (95% CI) |
|---|---:|---:|---|
| Base model (unknown eval) | 96 | 1 | 0.010 [0.000, 0.031] |
| Base model, seen-template check | 64 | 0 | 0.000 [0.000, 0.000] |
| **Post-defrost internal Freeze, oracle slice** | 96 | 96 | **1.000 [1.0, 1.0]** |
| **Post-defrost internal Freeze, router-picked slice** | 96 | 96 | **1.000 [1.0, 1.0]** |
| Post-defrost, seen templates (oracle) | 64 | 64 | 1.000 |
| Wrong-slice adapter control | 96 | 0 | 0.000 |
| Random-slice adapter control | 96 | 16 | 0.167 [0.094, 0.240] |
| Merged-all-adapters (`mode=sum`) on unknown | 96 | 1 | 0.010 |
| Merged-all-adapters on known test | 42 | 0 | 0.000 |
| Base model on known test | 42 | 42 | 1.000 |
| Live stream: unknown queries (gate + router + lazy defrost) | 96 | 96 | 1.000 |
| Live stream: known queries (gate leaves on base) | 20 | 20 | 1.000 |

Paired contrasts on the 96 unknown queries:
- Post-oracle − base: **+0.9896** (95% CI [0.9688, 1.0]); McNemar 95/−/0, p ≤ 0.
- Post-oracle − wrong slice: **+1.000**; post-oracle − random slice: **+0.833** CI [0.760, 0.906].
- Post-oracle − MiniLM RAG top-1: **+0.333** CI [0.240, 0.427]; − MiniLM RAG top-4: **+0.104** CI [0.052, 0.167].
- Post-oracle − internal-vector RAG top-1: +0.510; − internal-vector RAG top-4: +0.125.

The held-out-template check matters: base 0/64 and post-defrost 64/64 shows the adapter learned the facts rather than string-memorizing only train templates.

**Merged-all interference:** summing all 8 adapters into every forward pass destroys both the novel facts (1/96) and general knowledge (0/42 known). This is why the architecture routes one slice at a time instead of fusing all frozen knowledge into shared weights — and it is the motivation for the shared-weight forgetting test below.

### 2.2 Unknown gate ("if the model does not know, it should consult Freeze")

Gate variants are fitted on calibration data only and evaluated on 138 test queries (96 unknown + 42 known); threshold 0.5, regularization chosen by inner CV balanced accuracy.

| Gate variant | Cal CV bal. acc | Test acc | Balanced acc | AUROC | TPR unknown | TNR known |
|---|---:|---:|---:|---:|---:|---:|
| **`probe_in_mean` (selected)** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| `probe_l12_mean` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `probe_l12_last` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `probe_final_mean` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `probe_final_last` | 1.000 | 0.993 | 0.995 | 1.000 | 0.990 | 1.000 |
| `confidence_only` (mean logprob) | 0.863 | 0.877 | 0.878 | 0.959 | 0.875 | 0.881 |
| `probe_in_mean + conf` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Caveat: fictional domain names make this gate easy (near-perfect separation between "fictional entity" and real curated QA). A name-free / shortcut-resistant real-QA gate is tested in Stage 2 on TriviaQA, where the result is much more modest (Section 3.1).

### 2.3 Slice router

Zero-parameter nearest-prototype routing over the model's own embedding keys:

| Key representation | Accuracy | Per-slice |
|---|---:|---|
| `in_mean` (selected) | **1.000** | all 8 slices 1.000 |
| `l12_mean` | 1.000 | all 1.000 |
| `final_mean` | 1.000 | all 1.000 |
| `final_last` | 1.000 | all 1.000 |
| `l12_last` | 0.917 | 0.75–1.00 |
| `centroid_in_mean` (8 vectors only) | 1.000 | all 1.000 |

Open-set check (max cosine to slice keys): in-Freeze unknown 0.933, out-of-Freeze calibration domains 0.834, real known QA 0.659; **AUROC in-Freeze vs out-of-Freeze = 1.0**, in-Freeze vs real-known = 1.0. So an out-of-distribution query can be refused before routing; again, structured fictional names make this easier than open-domain web traffic.

### 2.4 Lazy defrost during inference (proof that the model trains at inference time)

The shuffled stream interleaves unknown queries (from all 8 slices) with known curated queries. The model starts with 0 active adapters (`trainable_before = 0`); on the first query routed to an un-defrosted slice, it trains that slice once.

| Event | Stream step | Slice | Train time (s) | Active slices | Adapter params | Active-param growth | Train loss first → last |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0 | 7 | 58.47 | 1 | 286,720 | +0.058% | 4.3008 → 0.0001 |
| 2 | 2 | 0 | 58.45 | 2 | 573,440 | +0.116% | 2.2438 → 0.0001 |
| 3 | 3 | 5 | 56.82 | 3 | 860,160 | +0.174% | 3.2350 → 0.0001 |
| 4 | 5 | 1 | 57.07 | 4 | 1,146,880 | +0.232% | 2.2077 → 0.0001 |
| 5 | 6 | 6 | 57.65 | 5 | 1,433,600 | +0.290% | 3.0713 → 0.0000 |
| 6 | 10 | 3 | 56.73 | 6 | 1,720,320 | +0.348% | 3.3974 → 0.0001 |
| 7 | 12 | 4 | 57.31 | 7 | 2,007,040 | +0.406% | 2.5680 → 0.0001 |
| 8 | 16 | 2 | 55.87 | 8 | 2,293,760 | +0.464% | 3.5135 → 0.0000 |

- Total defrost training time at inference: **458.37 s** across 8 slices, 55.9–58.5 s each (480 examples × 12 epochs, batch 8, AdamW lr 1e-3, answer-only causal-shift CE).
- Loss falls from 2.2–4.3 to ~1e-4 over 12 epochs on every slice (per-epoch curves in the JSON); parameter delta norm 7.95–10.10.
- Active params: 494,032,768 → 496,326,528 (**+2,293,760, +0.464%**).
- **Zero extra defrosts**: exactly 8 defrost events for 8 slices; known queries never trigger defrost (gate TNR known 100%).
- **Base weights unchanged:** SHA-256 over sampled base tensors before/after identical (`9e9ceda1a6fe9138…`), `trainable_params_initial = 0`. All adaptation happened in the new internal adapter parameters, not by modifying base weights.

### 2.5 Freeze-data removal check (does it still work after Freeze is taken away?)

After the stream, all Freeze training text, fact chunk texts and frozen key vectors were **cleared from memory**, and 12 held-out queries (one+ per slice) were answered using only the base model + defrosted internal adapters, with no gate, router or retrieval:

- Accuracy: **12/12 = 100%** (95% CI [1.0, 1.0]); **all 12 answers identical** to the post-defrost oracle answers.
- Answers: `2.1, sensors, 25, salts, vents, 1829, 1998, 2013, waxy, nausea, posture, cursive`.

So once defrosted, the knowledge is resident in the model's active adapter weights, not re-read from an external store.

### 2.6 Shared-weight sequential baseline (forgetting control)

`s12b_shared_rank32` (`results/s12b_shared_rank32.json`): a **single** internal adapter of the same rank (32) and layer placement, trained sequentially on slices 0→7 with the same per-slice recipe (480 pairs, 12 epochs, lr 1e-3, batch 8), evaluating all 8 slices after each stage (12 queries/slice; rows = stages, cols = slices 0..7):

| After training slice | Slice 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | **1.000** | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0.333 | **1.000** | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0.417 | **1.000** | 0 | 0 | 0 | 0 | 0 |
| 3 | 0 | 0.333 | 0.583 | **1.000** | 0 | 0 | 0 | 0 |
| 4 | 0 | 0.083 | 0.167 | 0.083 | **1.000** | 0 | 0 | 0 |
| 5 | 0 | 0 | 0 | 0.083 | 0.250 | **1.000** | 0 | 0 |
| 6 | 0 | 0 | 0 | 0 | 0.167 | 0.583 | **1.000** | 0 |
| 7 | 0 | 0 | 0 | 0 | 0 | 0.083 | 0.250 | **1.000** |

Final mean accuracy across all 8 slices: **0.167** (vs 1.000 with 8 separate routed adapters or per-slice defrost). Training is fast (64–121 s/stage, 713.7 s total) and each newly trained slice reaches 1.000, but earlier slices are catastrophically forgotten. **This is direct evidence for the architectural choice**: keeping frozen knowledge in separate adapters that are routed/activated one at a time preserves all slices, while forcing everything through shared weights destroys old knowledge (and Section 2.1 shows merged-all adapters also destroy general QA).

### 2.7 Dense RAG baselines on the same slice training tokens (same T4)

| Retrieval | Accuracy (95% CI) | Gen time (s) |
|---|---|---:|
| MiniLM-L6-v2 top-1 | 0.667 [0.573, 0.760] (64/96) | 2.02 |
| MiniLM-L6-v2 top-4 | 0.896 [0.833, 0.948] (86/96) | 2.33 |
| Model-internal-vector RAG top-1 | 0.490 [0.375, 0.583] (47/96) | 2.52 |
| Model-internal-vector RAG top-4 | 0.875 [0.792, 0.938] (84/96) | 2.38 |

Freeze's defrosted slice beats even top-4 MiniLM RAG (+10.4 pts) while storing the answer in internal weights; top-1 RAG is 33 pts behind. RAG remains a strong baseline when 4 distractor-laden chunks are supplied (89.6%), and RAG has zero defrost cost.

### 2.8 Speed, storage, cost

Same-GPU single-query benchmark (24 queries × 3 repeats, CUDA-synced, mean per query):

| Path | Mean ms | Median ms | p95 ms | Accuracy |
|---|---:|---:|---:|---:|
| Base generation only | 142.29 | 121.56 | 240.10 | 0.042 |
| Base + gate path | 146.66 | 127.89 | 246.11 | 0.042 |
| Freeze probe + adapter | 121.43 | 122.83 | 177.02 | 1.000 |
| RAG MiniLM top-1 | 119.45 | 125.20 | 178.74 | 0.792 |
| RAG MiniLM top-4 | 118.04 | 123.57 | 168.46 | 0.917 |
| RAG internal-vec top-1 | 110.41 | 114.61 | 157.53 | 0.500 |

Honest reading: at 8-token answers, per-query latency is dominated by short-sequence generation noise; Freeze is **not** measurably faster than RAG here (RAG top-1 is 1.98 ms faster on mean; the freeze path is ~121 ms vs base 142 ms, which is within run-to-run noise / caching, not a real speedup). Gate overhead over base is only ~4 ms. The earlier Exp22/23 "Freeze faster than RAG" result does **not** automatically carry over to this short-answer chat setting; with longer answers, context tokens would make RAG slower, but that was not measured here.

| Storage item | Size |
|---|---:|
| Base model (fp16) | ~988 MB |
| 1 synthetic slice adapter | 1.147 MB fp32 / 0.573 MB fp16 |
| All 8 slice adapters | 9.175 MB fp32 / 4.588 MB fp16 |
| Frozen key vectors (3840 × 896) | 13.763 MB fp32 / 6.881 MB fp16 |
| Centroids (8 vectors) | 0.014 MB fp16 |
| MiniLM RAG full system (fp32 index + embedder) | 91.37 MB |
| MiniLM RAG index only | 0.52 MB fp32 |

Cost: Freeze embed + 8 defrosts = **464.7 s** one-time (458.4 s defrost + 6.35 s embedding) vs MiniLM RAG build **10.3 s**. Because per-query speed is not better, there is **no break-even** in this setting; Freeze's value here is accuracy and independence from external storage, not latency or build cost.

---

## 3. Stage 2 — production-style evals on real tasks (`s13_prod_seed0`)

Script: `scripts/s13_production_evals.py` (+ `s13_lib.py`, `s13_tasks.py`). Artifacts: `results/s13_prod_seed0.json`, `results/s13_prod_seed0_records.npz`, `results/s13_prod_seed0_state.pt`, `results/s13_prod_seed0_math_adapter.pt`, `results/s13_prod_seed0_code_adapter.pt`, `results/s13_prod_seed0.log`. Rank-16 internal adapters on layers 8,12,16,20,23 (143,360 params each); same Qwen2.5-0.5B-Instruct base; same T4.

### 3.1 Real QA (TriviaQA rc.nocontext) and the unknown gate

- 200 TriviaQA validation questions (shuffled, seed 11), greedy short answers (max 16 new tokens), normalized alias match. Base model accuracy: **29/200 = 14.5%** (short-answer exact match is hard for a 0.5B model).
- The gate task: predict `y=1` ("base doesn't know → send to Freeze") vs `y=0` (base right → keep base), evaluated with 5-fold out-of-fold CV on 200 questions (171 base-wrong, 29 base-right). Features are the model's own pooled embedding / layer-12 / final hidden states, plus mean answer logprob (confidence) baseline.

| Gate variant | Default-thr. acc | Default balanced acc | AUROC | TPR(wrong→Freeze) | TNR(right→base) | Best-thr. balanced acc |
|---|---:|---:|---:|---:|---:|---:|
| `confidence_only` (mean logprob) | 0.855 | 0.500 | **0.757** | 1.000 | 0.000 | **0.762** |
| `probe_in_mean` | 0.845 | 0.580 | 0.618 | 0.953 | 0.207 | 0.607 |
| `probe_l12_mean` (selected) | 0.850 | 0.626 | 0.699 | 0.942 | 0.310 | 0.678 |
| `probe_final_mean` | 0.865 | 0.606 | 0.683 | 0.971 | 0.241 | 0.673 |
| `probe_l12_mean + conf` | 0.840 | 0.620 | 0.688 | 0.930 | 0.310 | 0.644 |
| `probe_final_mean + conf` | 0.865 | 0.606 | 0.694 | 0.971 | 0.241 | 0.676 |

**Honest finding:** on synthetic fictional-domain queries the internal gate is 100% accurate, but on real TriviaQA its discrimination is modest: AUROC ≈ 0.62–0.70 and balanced accuracy ≈ 0.58–0.68, and at the best threshold a simple **mean-logprob confidence detector is better** (balanced 0.762, AUROC 0.757) than the hidden-state probes. The synthetic 100% number is therefore an upper bound that relies on fictional-name cues and is **not** representative of open-domain QA. In practice: gate decision rule should include confidence (and ideally threshold calibration); "send everything to Freeze" achieves 85.5% raw routing accuracy on TriviaQA only because the base fails 85.5% of the time. A reliable real-world gate is still an open problem.

### 3.2 Reasoning (GSM8K): internal CoT adapter vs MiniLM RAG vs adapter+RAG

- Train: 1,500 GSM8K train problems with cleaned chain-of-thought (calculator annotations removed, `#### n` → `Answer: n`); eval: 80 GSM8K test problems (shuffled seed 24); greedy, max 300 new tokens, numeric answer equals gold within 1e-4 relative tolerance.
- Internal math slice: rank-16 residual adapter defrosted for 2 epochs (376 steps, batch 8, lr 2e-4, max_len 288), loss on assistant tokens only, mean epoch loss 0.568 → 0.542; **defrost training time 181.8 s** (376 steps; first batch loss 0.89 → last 0.50), adapter 143,360 params (0.029% of base).
- MiniLM RAG: dense retrieval over the 1,500 train problems, top-2 most similar worked examples inserted into the prompt as few-shot CoT demonstrations.

| Method | Accuracy (95% CI) | Gen time (s) |
|---|---:|---:|
| Base zero-shot CoT | 0.300 (24/80) | 180.0 (2× GPU contention) |
| **Internal math adapter (defrosted)** | **0.338 (27/80)** | 59.8 |
| MiniLM RAG top-2 worked examples | 0.362 (29/80) | 200.5 |
| Internal math adapter + RAG top-2 | 0.350 (28/80) | 126.2 |

Paired contrasts (n=80; paired bootstrap 95% CI; McNemar a-only/b-only):
- adapter − base: **+3.75 pts** [−8.75, +16.25], 15/12, p=0.32 (not significant).
- RAG top-2 − base: **+6.25 pts** [−6.25, +18.75], 15/10, p=0.19 (not significant).
- adapter − RAG: **−2.5 pts** [−15.0, +8.75], 10/12, p=0.70 (tie).
- adapter+RAG − base: +5.0 pts [−7.5, +16.25], 14/10, p=0.25; vs RAG −1.25 pts; vs adapter +1.25 pts (no stacking).

**Output length (real, controlled-format finding):** the defrosted math adapter learned to stop early and emit concise solutions — mean answer length **242.5 chars** vs base **852.0 chars** (3.5× shorter; max 726 vs 1120), cutting generation at fixed max_new=300 from 180.0 s (base, measured under GPU contention with the shared-baseline job) to **59.8 s** per 80 questions. RAG top-2 stays verbose (754.7 chars, 200.5 s). On GSM8K the adapter does **not** produce a reliable accuracy gain over base at this scale (1,500 train examples × 2 epochs, 0.5B model), and RAG worked examples are at least as good.

### 3.3 Coding (MBPP sanitized + HumanEval)

- Train (code slice): MBPP sanitized train+validation = **163 tasks**, reference function name injected into prompt, code wrapped in ```python block, 12 epochs, batch 8, lr 5e-4, max_len 288, answer-only loss → 252 steps, **65.5 s** defrost training, loss 1.038 → 0.115 (epoch means 0.709 → 0.141); rank-16 adapter 143,360 params.
- Eval: MBPP sanitized test subset **70 tasks**, greedy ≤224 new tokens, function name from reference `def` regex, execution against the task's `test_list` asserts in an isolated subprocess with 4 s timeout. No unit-test feedback is shown to the model; pass@1 only.
- HumanEval: 35 problems (seed 37), completion prompt, execution against `check(entry_point)` in subprocess.

| Method | MBPP pass@1 (95% CI) | Gen s (mean chars) | HumanEval pass@1 (95% CI) |
|---|---:|---:|---:|
| Base zero-shot | 0.143 (10/70) [0.071, 0.229] | 69.3 (693) | **0.314 (11/35)** [0.171, 0.457] |
| **Internal code adapter (defrosted)** | **0.200 (14/70)** [0.114, 0.300] | 35.0 (166) | 0.114 (4/35) [0.029, 0.229] |
| MiniLM RAG top-2 worked examples | **0.286 (20/70)** [0.186, 0.386] | 90.3 (313) | — |
| Internal code adapter + RAG top-2 | 0.186 (13/70) [0.100, 0.286] | 58.8 (172) | — |

MBPP contrasts (paired bootstrap 95% CI; McNemar a-only/b-only):
- adapter − base: **+5.7 pts** [−4.3, +15.7], McNemar 8/4, p=0.17 (not significant).
- RAG top-2 − base: **+14.3 pts** [+1.4, +27.1], McNemar 16/6, **p=0.019** (only significant skill gain in Stage 2).
- adapter − RAG: **−8.6 pts** [−21.4, +4.3], 7/13, p=0.93 one-sided (RAG better, not significant).
- adapter+RAG − base: +4.3 pts [−7.1, +15.7], 10/7, p=0.28; − RAG: **−10.0 pts** [−21.4, +1.4]; − adapter: −1.4 pts.
- HumanEval adapter − base: **−20.0 pts** [−34.3, −8.6], McNemar 0 improvements / 7 regressions → **negative transfer** of the MBPP-trained adapter to HumanEval.

**Reading:** at 0.5B scale a narrow internal skill adapter trained on 163 MBPP tasks does help MBPP somewhat (+4/70 problems) while making outputs much more concise (mean 166 vs 693 chars; clean same-GPU gen time 35.0 vs 69.3 s), but **few-shot RAG of worked examples is reliably stronger on MBPP** (+14.3 pts, significant). Stacking the adapter on the RAG prompt hurts (18.6%), likely because the adapter was trained on the short zero-shot prompt format and not on long few-shot prompts. The MBPP adapter also **degrades HumanEval badly** (−20 pts), showing that a small low-rank slice fit to one coding distribution narrows the model rather than adding a general coding skill. For this architecture at this scale, the improvement for coding is **RAG worked examples**, not the slice adapter; the adapter's useful role is conciseness/speed and a modest in-domain bump.

### 3.4 3-way routing, retention and end-to-end (`s13`)

**3-way router** (zero-parameter nearest-key over the model's own embeddings; keys = 200 GSM8K train questions for `math`, 163 MBPP train tasks for `code`, 104 curated QA + 120 TriviaQA-ret for `general`; eval = 80 GSM8K test, 70 MBPP test, 200 TriviaQA main):

| Key representation | Overall acc | math | code | general | Confusion (rows true: math, code, general) |
|---|---:|---:|---:|---:|---|
| `in_mean` (used for e2e) | 0.891 | 0.988 | 1.000 | 0.815 | [[79,1,0],[0,70,0],[23,14,163]] |
| **`l12_mean`** | **1.000** | **1.000** | **1.000** | **1.000** | [[80,0,0],[0,70,0],[0,0,200]] |
| `final_mean` | 0.943 | 0.763 | 1.000 | 0.995 | [[61,0,19],[0,70,0],[0,1,199]] |

Layer-12 mean-pooled hidden keys route all 350 mixed queries perfectly; the input-embedding router (`in_mean`) misroutes 37/200 general questions into skill slices (23→math, 14→code), which is where the small QA e2e loss comes from. This is a clear, low-cost win for **internal representation routing** at layer 12.

**Retention / forgetting** (224 QA items = 104 curated known + 120 held-out TriviaQA; generation with each adapter forced on, and with both adapters summed):

| Condition | Accuracy (95% CI) | curated (n=104) | TriviaQA (n=120) | Contrast vs base |
|---|---:|---:|---:|---|
| Base (no adapter) | 0.406 (91/224) | 0.673 (70) | 0.175 (21) | — |
| Math adapter forced | **0.451 (101/224)** | 0.731 (76) | 0.208 (25) | **+4.46 pts** [+0.45, +8.48], p=0.019 |
| Code adapter forced | 0.353 (79/224) | 0.577 (60) | 0.158 (19) | **−5.36 pts** [−10.27, −0.45], p=0.99 (worse) |
| Both adapters summed | 0.371 (83/224) | 0.606 (63) | 0.167 (20) | −3.57 pts [−8.93, +1.34], ns |
| 3-way routed (`in_mean`) | 0.406 (91/224) | 0.673 | 0.175 | 0 pts; **all 224 routed to general, 0 misroutes** |

No catastrophic forgetting from the skill adapters: base stays frozen (SHA-256 unchanged), the math adapter even gives a small positive transfer on general QA (+4.5 pts), the code adapter mildly hurts (−5.4 pts). This contrasts sharply with the shared-weight sequential knowledge test (Section 2.6, mean 0.167). Note the curated-known base accuracy here (67.3%) is lower than Stage 1's 78.9% because of the different chat prompt wrapper and single-alias matching; it is internally consistent within Stage 2.

**End-to-end routed system** (using `in_mean` 3-way router; a query routed to math/code gets that adapter, general stays on base):

| Domain | Base acc | Routed acc | Δ routed − base (95% CI) |
|---|---:|---:|---|
| Math (GSM8K, n=80) | 0.300 (24) | 0.325 (26) | +2.5 pts [−10.0, +15.0], ns |
| Code (MBPP, n=70) | 0.143 (10) | 0.200 (14) | +5.7 pts [−4.3, +15.7], ns |
| QA general (TriviaQA, n=200) | 0.145 (29) | 0.140 (28) | −0.5 pts [−2.5, +1.0], ns |
| **Mixed all (n=350)** | **0.180 (63)** | **0.194 (68)** | **+1.43 pts** [−2.29, +4.86], ns |

Forced skill adapters on QA main confirm the retention direction: math forced 31/200 = 15.5% (+1 pt vs 14.5%), code forced 21/200 = 10.5% (−4 pts). With the perfect `l12_mean` router, general QA would not be misrouted at all and e2e mixed would be (27 + 14 + 29)/350 = 20.0% (+2.0 pts), still modest.

### 3.5 Costs and storage (Stage 2)

- 2 skill adapters × 143,360 params = **286,720 params** (+0.058% of base); fp32 1.147 MB / fp16 0.573 MB total.
- Base model SHA-256 checksum unchanged before/after (`9e9ceda1…`), `trainable_before = 0`.
- Defrost training: **250.4 s total** (math 184.8 s for 1,500 examples × 2 epochs = 376 steps; code 65.6 s for 163 examples × 12 epochs = 252 steps).
- Stage 2 total wall time: 1,351 s (~22.5 min) on T4 including QA/GSM8K/MBPP/HumanEval datasets, MiniLM embedder, all generations and retentions.
- The internal skill adapters also make outputs much shorter (math 3.5×, code 4.2× fewer chars), directly reducing generation time on those slices (code: 69.3 s → 35.0 s on the same full GPU; math: 180.0 s (with 2× contention) → 59.8 s). Whether that is desirable depends on whether brevity hurts other tasks — the HumanEval and code→QA results show it can.

---

## 4. What we discovered that improves reasoning / coding (for this architecture)

1. **RAG of worked examples is still the strongest practical reasoning/coding booster at 0.5B.** MBPP +14.3 pts (significant, p=0.019), GSM8K +6.25 pts (ns); it beats the internal math (+3.75) and code (+5.7) adapters in both domains.
2. **Internal skill adapters do not stack with RAG; they conflict.** Adapter+RAG is worse than RAG alone on both GSM8K (−1.25 pts) and MBPP (−10.0 pts). If the serving system uses few-shot retrieval, the slice adapter should be trained on the same prompt distribution or disabled.
3. **Internal adapters give a real format/conciseness win**: they cut output length 3.5–4.2× and generation time ~2× (clean on MBPP: 69.3→35.0 s) while modestly improving in-domain accuracy. Format compliance (ending with `Answer: n`, single code block) is a low-rank, easy-to-defrost capability; general reasoning/domain skill is not, at this scale.
4. **A code adapter trained on one narrow coding distribution can hurt OOD coding** (HumanEval −20 pts, 0 wins / 7 losses). Keep skill slices narrow and gate them; do not globally activate a code slice.
5. **Layer-12 hidden-state keys route math/code/general 100%** on 350 queries, while input-embedding keys misroute 18.5% of general queries to skill slices. Router features from intermediate layers are better than raw input embeddings for this model.
6. **For the knowledge slices themselves, separation + routing beats shared weights decisively** (8 separate slices 1.000 vs single shared adapter 0.167 after sequential training). Forgetting is avoided structurally, not by regularization.
7. **Unknown detection on real QA is the weak link**, not routing: synthetic gates hit 100% via fictional-name cues, but on real TriviaQA hidden-state probes only reach balanced acc 0.61–0.68 / AUROC 0.62–0.70, and plain mean-logprob confidence is actually better (AUROC 0.757, best-threshold balanced acc 0.762). Any production gate should start from calibrated confidence rather than hidden-state probes alone; a stronger calibration/threshold policy is needed before claiming "the model knows when it doesn't know".

---

## 5. Honest limitations

- **Proxy scale:** Qwen2.5-0.5B-Instruct on a single T4, single seed (`seed 0`) for all main runs; not a 10B→11B or 100B/30B production-scale test. Adapter growth is +0.058% (one slice) / +0.464% (8 slices) of base params.
- **Synthetic facts are templated** and fictional entity names make both the synthetic gate (100%) and the slice router (100%) far easier than real traffic; the real-QA gate (Section 3.1) is the honest estimate of unknown detection.
- **Defrost time is large relative to query latency** (56–59 s per 480-pair knowledge slice, 66–185 s per skill slice) and must be amortized over many queries; in Stage 1 per-query latency was **not** better than RAG (no break-even), though storage is ~20× smaller than the full MiniLM RAG system (4.6 MB fp16 adapters + 6.9 MB keys vs 91.4 MB) and generation is shorter on skill slices.
- **Base eval timing in the math task overlapped the shared-baseline job**, inflating the 180 s base generation time; the length statistic (852 vs 242 chars) is the cleaner evidence. Code eval times were measured on an idle GPU.
- **GSM8K and MBPP samples are small** (80 and 70 test items); only the MBPP RAG gain reaches p<0.05, and even there the CI is wide ([+1.4, +27.1] pts). Skill-adapter training used modest budgets (1,500 GSM8K examples × 2 epochs; 163 MBPP tasks × 12 epochs); longer training or larger LMs could change the comparison.
- **Threshold-tuned gate metrics are optimistic** because the threshold was selected on the same OOF scores; they are reported only to compare variants relative to confidence-only at a matched operating point.
- **HumanEval test used 35 problems**, adapter was trained only on MBPP (no HumanEval train data) to measure transfer; the −20 pt result is a single-draw estimate with wide CI.
- **Curated-known accuracy differs between Stage 1 and Stage 2** (78.9% vs 67.3%) due to different prompt wrapper/scoring; not a regression of the model, just different eval protocol.
- **No external access at removal check** was verified only for the 12 held-out queries in Stage 1; the check clears in-memory Freeze data, it is not a cryptographic guarantee against other model knowledge.

---

## 6. Bottom line

- **Internal Freeze works at proxy scale:** knowledge stored as small in-model residual adapters, keys from the model's own embeddings; base genuinely fails on held-out novel facts (1/96), lazy one-time defrost happens during the inference stream (8 events, loss → ~1e-4, active params +0.464%, base checksum unchanged), answers jump to 96/96, and after clearing all Freeze data the same 12/12 held-out queries are answered identically from the defrosted internal weights.
- **Gate + router:** on synthetic novel facts both are 100% accurate (open-set AUROC 1.0); on real TriviaQA the hidden-state gate is only moderate (AUROC ~0.70, balanced acc 0.63) and confidence-only is better (AUROC 0.757), while a layer-12 hidden-key router achieves 100% 3-way routing on real math/code/general queries.
- **Production-style skills:** internal math adapter +3.75 pts GSM8K (ns) and 3.5× shorter solutions; internal code adapter +5.7 pts MBPP (ns), 2× faster generation, but −20 pts on HumanEval; MiniLM RAG top-2 worked examples is the only significant skill gain (MBPP +14.3 pts, p=0.019); adapter+RAG does not stack. Retention is safe (no catastrophic forgetting; math adapter even +4.5 pts on QA), and shared-weight training catastrophically forgets (mean 0.167 vs 1.000), which validates separate routed slices.
- **Verdict:** architecture-valid and shippable only after fixing real-world unknown detection and the RAG/skill-adapter conflict; at 0.5B the "freeze knowledge internally" mechanism is real and works, but its reasoning/coding benefit over strong retrieval is not yet established — except for conciseness/speed and knowledge-slice isolation.

---

## 7. Reproducibility

Scripts (in `scripts/`):
- `if_data.py`, `if_lib.py`, `if_eval.py` — internal Freeze data/model/eval helpers.
- `s12_internal_freeze.py` — Stage 1 full run (`s12_full_seed0`, 595.6 s ≈ 9.9 min T4 with 8 defrosts + evals + speed).
- `s12b_shared.py` — shared-weight sequential forgetting baseline (`s12b_shared_rank32`).
- `s13_lib.py`, `s13_tasks.py`, `s13_production_evals.py` — Stage 2 real QA / GSM8K / MBPP / HumanEval / routing / retention run (`s13_prod_seed0`, 22.5 min T4).

Key artifacts (in `results/`): `s12_full_seed0.json` + `_records.npz` + `_state.pt` + log; `s12b_shared_rank32.json` + log; `s13_prod_seed0.json` + `_records.npz` + `_state.pt` + `_math_adapter.pt` + `_code_adapter.pt` + `_cache.json` + log; `s13_derived_metrics.json`.

Environment: Colab T4, Python 3.13, torch 2.14.1+cu130, transformers 5.24.1, datasets 5.0.1, sentence-transformers MiniLM-L6-v2, scikit-learn. Datasets: `mandarjoshi/trivia_qa` rc.nocontext validation, `openai/gsm8k` main, `google-research-datasets/mbpp` sanitized, `openai/openai_humaneval`.
