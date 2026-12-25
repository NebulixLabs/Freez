# Experiment index

This repository mirrors the curated `Freez/` archive: original experiment scripts, reports, logs, result JSONs, plots, small proof arrays, and one stable checkpoint. Experiments are listed with their real outcomes, including failures. Numbers below come from the included reports and result files; follow the links for the full evidence.

Status labels used on this page are descriptive, not a formal grading scheme:

- **Stable release** - complete proof package selected for publication (Freeze v4, Exp22).
- **Pass** - met its stated criteria within the tested scope.
- **Mixed / partial** - some criteria met, others failed or were not tested.
- **Null / fail / not recommended** - did not work as intended or is retained as a warning.
- **Pilot / research artifact** - real results at a small or narrow scale, not a release.

## Quick index

| Exp | Folder | Design / role | Main recorded result | Status |
|---|---|---|---|---|
| 01 | [`exp01_alphabet`](../experiments/exp01_alphabet) | Early logit-freeze prototype; A-Y -> Z | P(Z)=0.9779 at scale 10; Z not generated at scales 1, 2, 5 | Pass at scale 10 |
| 02 | [`exp02_webtext`](../experiments/exp02_webtext) | Early logit-freeze on synthetic web text | Freeze recall 0%; gate mean around 0.51 (chance-like) | Null / fail |
| 03 | [`exp03_capitals`](../experiments/exp03_capitals) | Logit-freeze + delta value + MASK placeholder | India -> NewDelhi appears only with Freeze; 3/3 seeds pass; controls correct | Pass 3/3 |
| 04 | [`exp04_defreeze`](../experiments/exp04_defreeze) | Growable v0: 35 residual slices, active params grow on defrost | 100k base 3/3 PASS; 1M base 2/3 PASS (seed 0 FAIL) | Partial / pass |
| 05 | [`exp05_fineweb`](../experiments/exp05_fineweb) | Freeze v2: 100M-token VQ memory | 14/14 criteria; 8/8 vs toy TF-IDF RAG; index 100.04 MB vs RAG 862.4 MB | Pass, with caveat |
| 06 | [`exp06_scale`](../experiments/exp06_scale) | Freeze v3: residual VQ + GateMLP | 5/11 criteria; routing gain 0.00%; toy TF-IDF RAG baseline | Mixed |
| 07 | [`exp07_ratio`](../experiments/exp07_ratio) | Chinchilla ratio + architecture + Freeze scale | Ratio study informative; Freeze at tiny scale not proven | Not proven |
| 10 | [`exp10_anthracite11`](../experiments/exp10_anthracite11) | FreezeGuard scripts | Scripts only; no recorded result in the archive | No result |
| 12 | [`exp12_final`](../experiments/exp12_final) | Disabled speed estimate | Script raises `SystemExit(1)`; not valid evidence | Do not cite |
| 14 | [`exp14_scale`](../experiments/exp14_scale) | Freeze at real scale on Horizon-10M | Base NLL 3.7171 -> Freeze 3.7157 (+0.0014); gate captures 61% of oracle | First real-scale proof, tiny gain |
| **22** | [`exp22_freeze_v4`](../experiments/exp22_freeze_v4) | **Freeze v4: matched-context residual slices** | **Beats dense MiniLM RAG on NLL, latency, throughput, storage (two Freeze seeds); RAG builds faster** | **Stable release** |
| 23 | [`exp23_defreeze`](../experiments/exp23_defreeze) | Defreeze proxy on the v4 mechanism | Mechanism works with oracle slice IDs; slice specificity only on synthetic data; router weak | Mechanism works; routing weak |
| 24 | [`exp24_internal_freeze`](../experiments/exp24_internal_freeze) | Internal Freeze on Qwen2.5-0.5B | Synthetic unknown QA 1/96 -> 96/96; real QA gate AUROC 0.757; coding/math mixed; RAG often better | Mixed |
| 25 | [`exp25_idle_defrost`](../experiments/exp25_idle_defrost) | Idle-time / latency-free defrost | 96/96 after defrost; latency 128.9 ms vs internal-vector RAG 120.1 ms; not faster | Mechanism works; speed goal not met |
| 26 | [`exp26_slot_freeze`](../experiments/exp26_slot_freeze) | Topic-slot Freeze on raw FineWeb-Edu text | Held-out NLL 2.8349 vs base 2.8331 (slightly worse); cloze 51.25% vs MiniLM RAG 91.88% | Fail as internalised Freeze |
| 27 | [`exp27_active_all_slices`](../experiments/exp27_active_all_slices) | All slices always active on 0.51B | Known QA 82/104 -> 1/104; FineWeb NLL +15.13 | Catastrophic forgetting warning |
| 32 | [`exp32_progressive_freeze`](../experiments/exp32_progressive_freeze) | Progressive-Freeze `pf_11m` (11M params, 300M tokens) | Macro NLL 9.76985 -> 2.15982; seen-fact recall 96.0%; held-out facts 1.7%; code 0/10; GSM8K 1% | Research artifact, narrow scope |
| 35 | [`exp35_freeze_kb`](../experiments/exp35_freeze_kb) | Knowledge-Freeze slices on `soup_12` | CPU pilot trained about 5% of corpus; strict QA regressed 7.35% -> 1.57% | Pilot only; not stable |

Additional folders:

| Folder | Contents |
|---|---|
| [`experiments/extra_ablations`](../experiments/extra_ablations) | Planned ablations (loop depth, Freeze-size scaling, distractors, memory update without retraining); config and script only, no result files |
| [`experiments/result_mirrors`](../experiments/result_mirrors) | Mirror of the Exp02 result JSON (`exp2/exp2_results.json`) |
| [`legacy/freez-v1`](../legacy/freez-v1) | Early root on-demand LoRA scripts, tokenizer data, and the 1,344-fact `freeze_data.json` dataset |
| [`evidence`](../evidence) | Exp01 scale-demo summary, smoke-test summary, original full-archive manifest, preserved Hinglish README and original reports |

Experiments that exist in the wider Open Anthracite workspace but were not part of the curated `Freez/` archive are not included here.

---

## Detailed notes

### Exp01 - A-to-Y -> Z (first alphabet experiment)

- **Source:** [`exp1_run.py`](../experiments/exp01_alphabet/exp1_run.py), [`config.json`](../experiments/exp01_alphabet/config.json).
- **Result summary:** [`evidence/exp01_alphabet_scale_demo_results.json`](../evidence/exp01_alphabet_scale_demo_results.json).
- **What happens:** sequences cover letters A-Y; Z never appears in training text. Z is stored as a frozen value (the token embedding), and a post-head logit correction adds `gate * retrieved @ tok_emb.T`. The model is trained to predict the stored value at the end of the sequence.
- **Key numbers:** at scale 10.0, P(Z) = 0.977906 and greedy generation returns Z (top tokens Z 0.979, EOS 0.014, A 0.007). At scale 5.0, P(Z) = 0.103547 and Z is not generated. At 2.0, P(Z) = 0.001496; at 1.0, P(Z) = 0.000408; Z is not generated at either scale.
- **Caveat:** the effect is scale-dependent. The script header calls the architecture "v2 logit-freeze"; this is an early prototype label, not Freeze v2 (Exp05).
- **Dependencies:** `exp1_run.py` imports `anthracite_core.Anthracite1`, which is not vendored in this repository. The script and the result summary are included as the original proof; the external model class is not included.

### Exp02 - Synthetic web text

- **Source:** [`exp2_run.py`](../experiments/exp02_webtext/exp2_run.py), [`config.json`](../experiments/exp02_webtext/config.json).
- **Results:** [`result_mirrors/exp2/exp2_results.json`](../experiments/result_mirrors/exp2/exp2_results.json) (all three seeds).
- **What was tested:** a roughly 100k-parameter model trained on synthetic web-like text, with 30 facts in text, 20 facts held in Freeze, and 10 held out.
- **Outcome:** fact recall in text and in Freeze is 0.0 in the recorded seeds; the gate mean is about 0.51, close to chance. Retained as a null result.
- **Dependencies:** also imports `anthracite_core` from the original environment.

### Exp03 - Capitals

- **Source:** [`exp3_run.py`](../experiments/exp03_capitals/exp3_run.py), [`config.json`](../experiments/exp03_capitals/config.json).
- **Results:** [`exp3_capitals_results.json`](../experiments/exp03_capitals/results/exp3_capitals_results.json) and [`exp3_capitals_v3_scale20_plainvalue.json`](../experiments/exp03_capitals/results/exp3_capitals_v3_scale20_plainvalue.json).
- **What was tested:** 19 country-capital pairs are trained normally; India -> NewDelhi is held out and stored only in Freeze as a delta value. The model learns to output `<MASK>` for India, which Freeze overrides.
- **Outcome:** all three seeds pass. P(NewDelhi) with Freeze is 0.999972 (seed 0), 0.991107 (seed 1), and 0.999999 (seed 2); baseline P(NewDelhi) is about 5e-6. Empty-memory and random-memory controls do not produce NewDelhi; the wrong-memory control follows the wrong stored capital; the five known training capitals remain correct.
- **Caveat:** this is a tiny word-level task with 45 tokens and a `logit_freeze_scale` of 20. It proves the post-head memory mechanism can override a placeholder, not general factual recall.

### Exp04 - Defreeze / growable slices

- **Source:** [`defreeze_core.py`](../experiments/exp04_defreeze/defreeze_core.py), [`exp4_run.py`](../experiments/exp04_defreeze/exp4_run.py), [`make_data.py`](../experiments/exp04_defreeze/make_data.py), [`plot_exp4.py`](../experiments/exp04_defreeze/plot_exp4.py), [`config.json`](../experiments/exp04_defreeze/config.json), and `data/`.
- **Results:** [`exp4_100k_results.json`](../experiments/exp04_defreeze/results/exp4_100k_results.json), [`exp4_1m_results.json`](../experiments/exp04_defreeze/results/exp4_1m_results.json), their logs, and [`plots_exp4.png`](../experiments/exp04_defreeze/results/plots_exp4.png).
- **What was tested:** base model trained normally; facts live in a Freeze vector index; an entropy-triggered router chooses which of 35 rank-8 expert slices to defrost and train. Active parameters grow as slices are defrosted (seed 0: 35 defrosted, 135,104 active at the end of the 100k run).
- **Outcome:** 100k base: 3/3 seeds PASS (`all_pass=true`). 1M base: 2/3 seeds PASS; seed 0 fails (`all_pass=false`). Treat this as partial evidence for the growable mechanism at small scale.
- **Note:** per-seed verdicts are the original `PASS`/`FAIL` strings from the result JSON.

### Exp05 - Freeze v2 on FineWeb

- **Source:** [`config.json`](../experiments/exp05_fineweb/config.json), `exp5_core.py`, `exp5_eval.py`, `exp5_freeze.py`, `exp5_plots.py`, `exp5_rag_compare.py`, `exp5_rag_plots.py`, `exp5_run.py`.
- **Results:** [`results/results.json`](../experiments/exp05_fineweb/results/results.json), [`results/rag_compare_results.json`](../experiments/exp05_fineweb/results/rag_compare_results.json), logs, metadata, plots, two small evaluation record `.npz` files, tokenizer, and split metadata.
- **Design:** 100M-token VQ memory: 20M training tokens plus 90M Freeze-fit tokens; 100,000,000 codes stored as uint8 with 8.003 bits per token. 64 rank-8 experts, 57 trained in the recorded run. The selected router is the HGB gain regressor over query features (`router.best = hgb_reg` in `results.json`).
- **Outcome:** all 14 pre-registered criteria pass in `results.json` (`verdict: PASS`); all 8 RAG-vs-Freeze checks pass in `rag_compare_results.json` (`verdict: PASS`). Freeze index is 100,040,960 bytes (about 100.04 MB, 8.003 bits/token) versus a TF-IDF RAG index of 862,392,692 bytes (about 862.4 MB). The RAG baseline here is a sparse TF-IDF unigram retriever, not a modern dense retriever.
- **Caveat:** do not present Exp05 as a comparison against modern dense RAG. Exp22 is the dense-RAG head-to-head.

### Exp06 - Freeze v3 and scaling

- **Source:** scripts, configs, `PREREGISTRATION.json`, `PLAN.md`, `FRONTIER_CONTEXT.md`, `EXP6_FINAL_REPORT.md` (English translation of the original report; original preserved in `evidence/original_hinglish_reports/`).
- **Results:** `results/criteria_results.json`, `results/freeze_eval/freeze_eval_results.json`, `results/rag/rag_results.json`, `results/scaling/scaling_results.json`, benchmark JSONs, logs, and `runs/`.
- **Design:** Anthracite v3 looped shared-block models from 317k to 1.38M parameters, 4M training tokens, vocab 2048; two-stage residual VQ (k1=64, k2=64) with rank-8 LoRA slices; GateMLP over top-4 clusters.
- **Outcome:** 5/11 criteria pass (C5b, C6, C7, C8, C9); C1/C2/C3 (scaling runs/fit), C4/C5 (gate gain, controls), and C10 (artifact hash) fail. The report records routing gain 0.00% and an oracle gain of −1.10% NLL (the gate does not capture it). The RAG comparison uses a toy TF-IDF unigram top-4 retriever; the report explicitly warns not to quote the "43% faster" figure without the split. On the two splits: Freeze is faster on `test_gen` (1.11 vs 1.95 ms/query) and slower on `test_mem` (3.88 vs 2.09 ms/query); storage is 6.6 MB vs 18.3 MB.
- **Note:** `EXP6_FINAL_REPORT.md` is an English translation. The original Hinglish report is at `evidence/original_hinglish_reports/EXP6_FINAL_REPORT.original.md`. Other original source files are preserved verbatim.

### Exp07 - Chinchilla ratio, architecture, and Freeze scaling

- **Source:** `exp7_core.py`, `exp7_train.py`, `exp7_ratio.py`, `exp7_freeze_scale.py`, `exp7_analysis.py`, `exp7_master.py`, `show_results.py`, `PLAN_EXP7.md`, and `EXP7_FINAL_REPORT.md` (English translation; original in `evidence/original_hinglish_reports/`).
- **Results:** `results/exp7_analysis.json`, `results/ratio_study/ratio_results.json`, `results/freeze_scale/freeze_scale_results.json`, and per-model benchmark JSONs.
- **Outcome:** the ratio study shows same-model improvement with more data (NLL 4.9962 at D/N=4.2 -> 3.9833 at D/N=42); at D/N=42 `v3_nano` (476k params) beats `standard_nano` (796k params, 10M tokens) on NLL (3.9833 vs 4.0383). Freeze at tiny scale with 80-step adapter training gives about 0% oracle gain; this is diagnostic only. The Exp6 results are authoritative for Freeze.
- **Note:** English translation; original preserved.

### Exp10 - FreezeGuard (scripts only)

- **Source:** `freeze_guard.py`, `freeze_guard_demo.py`.
- **Status:** no result JSON is included in the archive, so no outcome is claimed. The demo references `anthracite11_core`, which is not in this repository.

### Exp12 - Disabled speed test

- **Source:** [`freeze_speed_test.py`](../experiments/exp12_final/freeze_speed_test.py).
- **Status:** intentionally disabled; running it prints an error and raises `SystemExit(1)`. The original estimate was synthetic and flawed, never valid evidence. Do not cite it for Freeze speed. `EXP12_FINAL_REPORT.md`, referenced by other reports, is not part of the curated `Freez/` archive.

### Exp14 - Freeze at real scale (Horizon-10M) and architecture ablations

- **Source:** `freeze_horizon.py`, `agi2v2_core.py`, `run_complete.py`, `run_master.py`, `run_train_all.py`, `run_train_fast.py`, `train_ablation.py`, `EXP14_REPORT.md`, `SMART_TRAINING_METHOD.md` (design note; one Hinglish sentence translated, original preserved).
- **Results:** `results/freeze_result.json`, summaries for `agi2v2_full`, `agi2v2_minimal`, `agi2v2_no_gate`, `agi2v2_no_memory`, `std_2m`; logs.
- **Outcome:** on the 10,059,840-parameter Horizon-10M model, base NLL is 3.7171 and Freeze NLL is 3.7157, a gain of +0.0014; the gate captures 61% of the oracle. This is the first Freeze result beyond toy scale, and the gain is tiny. The architecture ablation is negative for the extra components: `std_2m` 4.315 NLL, `agi2v2_minimal` 4.458, `no_memory` 4.593, `no_gate` 4.839, `full` 4.931.
- **Design note caveat:** `SMART_TRAINING_METHOD.md` is a design document, not a results report. Its section 7 records mixed-to-negative empirical status for most proposed components.

### Exp22 - Freeze v4 (stable release)

- **Source:** `scripts/s8_freeze_v4.py`, `scripts/s9_speed_bench.py`, `scripts/s10_v4_sweep.py`, `scripts/p1_knn_probe.py`, `scripts/p2_diag.py`.
- **Report:** [`EXP22_REPORT.md`](../experiments/exp22_freeze_v4/EXP22_REPORT.md).
- **Results:** seed-0 and seed-1 JSONs with per-window `.npz` records, `s9_speed_v4.json`, `s10_sweep.json`, `p1_knn_probe.json`, `p2_diag.json`, `p2_knn_fullD.json`, and the checkpoint `freeze_v4_K64_r4_e2_b2048.pt`.
- **Outcome:** see [README](../README.md), [docs/rag-vs-freez.md](rag-vs-freez.md), and [docs/versions.md](versions.md). Summarised: NLL 2.7043 vs base 2.7143 (+0.01005) and dense MiniLM RAG top-1 2.7525; single-query latency 40.64 ms vs RAG top-1 47.76 ms; batch-8 throughput 153.13 vs 91.67 qps; storage 2.212 MB fp32 vs RAG index 26.000 MB or full RAG 116.850 MB; build time about 126.9 s vs RAG about 14.7 s.
- **Caveats:** one model, one corpus slice, next-token NLL, one RAG configuration; absolute gain is small; build time favours RAG. See the report's limitations section.

### Exp23 - Defreeze proxy (v4 mechanism)

- **Source:** `scripts/s11_defreeze.py`; `EXP23_REPORT.md`; results for synthetic and natural modes (JSON + `.npz` + logs).
- **Design:** 8 frozen residual slices on SmolLM2-360M; start with zero active slices; route each query by cosine nearest centroid; defrost (train once) a slice when first selected. Evaluation uses 32 examples per slice (256 total, 16,384 target tokens), single seed per mode.
- **Outcome:** the defrost mechanism works and can show a cost advantage when the correct slice is identified and slices contain distinct knowledge. On synthetic data the zero-parameter router reaches 57.4% slice accuracy; routed gain (+0.077) is well below oracle (+0.233). On natural FineWeb slices the centroid router reaches 18.0%, and wrong/random slice adapters match the correct adapter (contrast CIs span zero): the slices have no specificity on IID text. Defreeze is about 17% faster than RAG top-1 in this proxy, but this is not a 10B/11B test.
- **Verdict:** mechanism demonstration; routing/unknown detection and shared-weight forgetting remain open problems.

### Exp24 - Internal Freeze on Qwen2.5-0.5B-Instruct

- **Source:** `scripts/if_data.py`, `if_lib.py`, `if_eval.py`, `s12_internal_freeze.py`, `s12b_shared.py`, `s13_lib.py`, `s13_tasks.py`, `s13_production_evals.py`; `EXP24_REPORT.md`; result JSONs, logs, records, and derived metrics.
- **Design:** residual LoRA updates inside the model at decoder layers 8, 12, 16, 20, 23; base frozen; gate and router use the model's own embeddings / hidden states; lazy one-time defrost during inference.
- **Stage 1 (synthetic):** base 1/96 on unknown fictional-domain questions; post-defrost oracle and routed slices both 96/96; wrong-slice control 0/96; random-slice 16/96; merged-all adapters 1/96 unknown and 0/42 known. On synthetic data the gate and router are near-perfect (fictional names make this easy).
- **Stage 2 (real tasks):** real QA gate on TriviaQA is much weaker than synthetic: confidence-only AUROC 0.757, best balanced accuracy 0.762, vs hidden-state gates around 0.62-0.70 balanced accuracy. 3-way layer-12 routing reaches 100% on 350 mixed math/code/general queries; input-embedding routing misroutes 37/200 general questions.
  - MBPP pass@1: base 14.3% (10/70), internal code adapter 20.0% (14/70, +5.7 pts, not significant), MiniLM RAG top-2 28.6% (20/70, +14.3 pts, p=0.019), adapter+RAG 18.6%.
  - HumanEval: base 31.4% (11/35), code adapter 11.4% (4/35), a −20.0 pt regression (negative transfer).
  - GSM8K: base 30.0% (24/80), math adapter 33.8% (27/80, +3.75 pts, not significant), MiniLM RAG top-2 36.2% (29/80, +6.25 pts, not significant); the math adapter emits much shorter solutions (mean 242.5 vs 852.0 chars). No reliable accuracy gain at this scale.
  - Retention: math adapter +4.46 pts on QA (p=0.019); code adapter −5.36 pts (worse); base weights unchanged.
- **Verdict:** strong synthetic mechanism proof; real-world unknown detection and reasoning/coding gains over RAG are not established. Validity depends on richer gates and RAG/skill-adapter integration.

### Exp25 - Idle-time / latency-free defrost

- **Source:** `scripts/s14_idle_defrost.py`, `s14_idle_lib.py`, plus shared `if_*.py` files; `EXP25_REPORT.md`; `s14_full_seed0.json`, `s14_full_seed0_partial.json`, log.
- **Outcome:** accuracy after idle defrost is 96/96 (base 1/96); the defrost/background mechanism works. The latency requirement is **not** met: with `max_new_tokens=32`, `freeze_fast` averages 128.9 ms vs MiniLM GPU top-4 RAG 125.7 ms, MiniLM CPU top-4 136.6 ms, and internal-vector RAG top-4 120.1 ms. So Freeze is slower than two of these RAG variants (though faster than the CPU-MiniLM variant). The report explicitly does not resurrect the "90% faster optimizer" claim.

### Exp26 - Topic-slot Freeze on raw web text

- **Source:** `scripts/s15_slot_freeze.py`, `s15_slot_lib.py`, `s15_stress.py`, shared `if_*.py`; `EXP26_REPORT.md`; result JSONs, registry, logs, train stats.
- **Design:** 16 topic slots built from 10,000 streamed FineWeb-Edu documents (63,320 sentences); each slot is a rank-32 residual adapter trained on raw-text next-token prediction (no QA pairs). 131,072 tokens per slot, 2 epochs.
- **Outcome:** slot routing accuracy is low at this scale (28.1% in the test summary; the report also notes routing falls to 74.4% under degraded short queries). Held-out NLL: base 2.83313, oracle slot adapter 2.83490 (a small regression of −0.00178). Multiple-choice cloze: base 50.00%, oracle and routed adapters 51.25%, MiniLM RAG top-4 91.88%. The live gate's gains came from retrieval/repair, not from internalised Freeze knowledge.
- **Verdict:** fails as an internalised Freeze on raw web prose. Useful negative result: RAG is far stronger for sentence-level cloze when the knowledge is web text.

### Exp27 - All slices always active (0.51B)

- **Source:** `scripts/s16_active_all.py`, `timing_check.py`, `bench_lr.py`, `bench_step.py`, shared `if_*.py`; `EXP27_REPORT.md`; result JSONs and logs.
- **Design:** 8 residual rank-224 slices added to Qwen2.5-0.5B (16,056,320 adapter params; total active 510,089,088), all active in every forward pass and trained jointly ("joint" arm), versus separately trained and summed ("separate" arm).
- **Outcome:** joint all-active training learns the new synthetic facts (82/96 held-out-template queries, peaking at 86/96 around epochs 6-8) but destroys general ability: known QA falls from 82/104 to 1/104 (1 of the 82 base-correct answers survives), FineWeb-Edu held-out NLL rises from 3.16625 to 18.29644 (+15.13 nats/token), and individual adapters co-adapt so oracle single-slice accuracy falls to 15/96.
- **Verdict:** a clear catastrophic-forgetting warning against fusing all slices into every forward pass without routing. This is not a proposed release.

### Exp32 - Progressive-Freeze `pf_11m`

- **Source:** `scripts/exp32_core.py`, `freeze_builder.py`, `build_exp32_data.py`, `train_exp32.py`, `eval_exp32.py`, `test20_exp32.py`, `synth_sources.py`, `knowledge_data.py`; `PLAN.md`, `EXP32_REPORT.md`; `data_src/`, `data/` metadata and tokenizer, `results/` JSONs and logs.
- **Design:** 11,017,156-parameter model = 10,034,116 active base + 983,040 frozen capacity in 8 slices (122,880 each), trained from scratch on 300M tokens; slices defrosted one at a time on a fixed schedule so active params grow from 10.03M to 11.02M by step 12,375 (198M tokens).
- **Outcome:** macro held-out NLL 9.76985 -> 2.15982; seen-fact recall 96.0% (192/200); held-out fact recall 1.7% (2/117); arithmetic probe 30.3%; multi-step reasoning 73.0%; format end-token 90.6%; executable code 0/10; GSM8K 1%. A separate 20-question manual test scored about 11/20, with curated fact recall but failures in open-ended knowledge, physics transfer, and code syntax.
- **Verdict:** a solid tiny knowledge/QA model and a successful schedule demonstration, but narrow and not a general assistant. The trained checkpoint is not published in this repository.

### Exp35 - Knowledge-Freeze slices on `soup_12`

- **Source:** `scripts/freeze_kb.py`, `kb_sources.py`, `build_kb_data.py`, `train_kb_pilot.py`, `eval_kb.py`, `auto_defrost_demo.py`, `_bench_kb.py`, `exp32_core.py`; `EXP35_REPORT.md`; `data_src/` JSONLs, `data/tokenizer.json`, and results (`eval_kb.json`, `kb_cpu_pilot_train.json`, `kb_meta.json`, `auto_defrost_demo.json`).
- **Design:** 8 KB slices of 2,560 x rank params (1,000,960 params) added to the 11M `soup_12` base, total 12,018,116. Slices start frozen and identity; `defrost(k)` activates and trains only slice k; then re-freeze. Corpus: 50M tokens across science, India, geography, history, maths, safety, general, reserve.
- **Outcome:** the CPU pilot trained only about 2.6M of 50M tokens (about 5%) in about 56 minutes; slices 0-5 trained, general and reserve untrained. Validation NLL improved, but strict exact-match QA regressed from 7.35% base to 1.57% KB. Router accuracy on eval queries was 0.924 (381 items; 0.95 on test in the report). Safety binary accuracy 0.10 -> 0.20 (unsafe accuracy remains 0.0). The auto-defrost demo fired for every untrained slice and some answers became correct after 10 steps, but many outputs remained wrong.
- **Verdict:** pilot only. Do not cite as a stable Freeze release or as evidence that KB slices improve QA. The base checkpoint `soup_12.pt` is not included.

---

## Legacy `freez-v1` scripts

[`legacy/freez-v1`](../legacy/freez-v1) contains the early root on-demand LoRA line: `freeze_core.py`, `finetune_with_freeze.py`, `build_freeze_data.py`, `build_finetune_data.py`, `finetune_cpu_optimized.py`, `kaggle_notebook.py`, the 1,344-fact `freeze_data.json` dataset (9 categories), tokenizer data files, and metadata. These scripts depend on the original `anthracite.model` / `release/anthracite-15m-base` environment, which is not part of this repository. They are included for lineage, not as a currently runnable package.

## Files that are deliberately excluded

The original archive contains large `.pt`, `.bin`, `.npy`, and `.npz` artifacts (about 3.0 GB). They are excluded. See [docs/proofs-and-verification.md](proofs-and-verification.md) for the exact inclusion policy.
