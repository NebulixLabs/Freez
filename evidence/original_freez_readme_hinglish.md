# Freez — Anthracite "Freeze" Family: Complete Scripts, Results & Version Guide

> **Ye folder kya hai:** Is project (`C:\Users\I\OpenAnthracite`) me jitne bhi **Freeze / Defreeze / Defrost** se related runnable scripts (`.py`), results, reports, checkpoints aur datasets hain, un sab ko ek jagah `Freez/` folder me copy kiya gaya hai.
>
> **"exe" ka matlab:** Is project me koi compiled `.exe` binary nahi hai. Yahan "exe files" ka matlab **executable experiment scripts (`.py`)** hai. Is README me har script ka naam, uska kaam, kis experiment/version me aaya, kya result nikla aur kya upgrade hua — sab detail me diya gaya hai.
>
> - **Folder banaya:** 2026-12-25
> - **Source:** `C:\Users\I\OpenAnthracite\experiments\...` + root ke freeze scripts
> - **Size:** 406 copied files (~3.07 GB / 2.99 GiB) + `README.md` = 407 files; full file list + SHA-256 `MANIFEST.sha256.txt` me hai
> - **Python scripts:** 105 `.py` files (sab neeche listed hain)
> - **Original jagah:** Ye ek copy hai. Original `experiments/` aur root files waise hi bache hue hain; kuch bhi delete ya move nahi kiya gaya.

---

## Table of Contents

1. [Ek Nazar Me (TL;DR)](#1-ek-nazar-me-tldr)
2. [Folder Structure Map](#2-folder-structure-map)
3. [Root Freeze Scripts (v1 lineage + on-demand LoRA variant)](#3-root-freeze-scripts-v1-lineage--on-demand-lora-variant)
4. [Saare Experiments — Master Table](#4-saare-experiments--master-table)
5. [Experiment-wise Detail (scripts + results + verdict)](#5-experiment-wise-detail-scripts--results--verdict)
6. [Version / Upgrade Timeline](#6-version--upgrade-timeline)
7. [Negative / Failed / Rejected Results (Honesty Section)](#7-negative--failed--rejected-results-honesty-section)
8. [Key Results Files Index](#8-key-results-files-index)
9. [Kaise Run Karein (Reproduce)](#9-kaise-run-karein-reproduce)
10. [Related Lekin Include Nahi Kiye Gaye Experiments](#10-related-lekin-include-nahi-kiye-gaye-experiments)
11. [Manifest & Verification](#11-manifest--verification)
12. [Glossary](#12-glossary)

---

## 1. Ek Nazar Me (TL;DR)

**Freeze = model ke andar ya bahar ek "frozen parameter memory".** Base model ke weights freeze rehte hain; naye facts/knowledge ko chhote-chhote **frozen slices (LoRA / residual adapters)** me store kiya jata hai. Ek **gate/router** decide karta hai ki query ke liye kaunsa slice uthana hai. Jab slice pehli baar use hota hai to usko **defrost / defreeze** karke active kiya jata hai (ya on-demand train kiya jata hai). Isse base model ko retrain kiye bina naya knowledge add hota hai.

### Version safar (short me)

| # | Version / Naam | Exp | Kya bada upgrade | Verdict |
|---|---|---|---|---|
| 1 | Freeze v1 (toy, logit correction) | Exp1–3 + Extra | Frozen external dot-product KV memory + gate; `logit_freeze=True, tie_weights=False`, value = token embedding / delta embedding | Exp1 ✅ (Z generated, P=97.8%), Exp2 ❌ null (toy gates 0.51: recall 0%), Exp3 ✅ 3/3 PASS |
| 2 | Growable / Defreeze v0 | Exp4 | Pehli baar **active params inference pe badhe**: 35 frozen rank-8 residual MLP slices, entropy router, one-time defreeze | 100K 3/3 ✅, 1M 2/3 ⚠️ (seed 0 generation 76.6% < 80%) |
| 3 | Freeze v2 (100M tokens) | Exp5 | 100M-token VQ freeze memory (K=64 spherical k-means, uint8 codes = 8.003 bits/token), 64 rank-8 experts, router (6 candidates, HGB best), RAG vs Freeze | 14/14 criteria ✅, RAG-vs-Freeze 8/8 ✅ (toy TF-IDF RAG; caveats) |
| 4 | Freeze v3 (scaled, two-stage VQ) | Exp6 (+ Exp7 scaling, Exp10 guard, Exp12 stub) | 2-stage residual VQ (k1=64, k2=64), 64 rank-8 slices, GateMLP (36→32→5) over top-4 retrieved | 5/11 criteria ⚠️; gate gain 0.00%, oracle −1.10% (routing fail); C8 vs toy TF-IDF only |
| 5 | Freeze @ Real Scale (Horizon-10M) | Exp14 | Freeze 5M tokens on Horizon-10M, K=128 clusters, rank-8; independent of v3 gate | Base NLL 3.7171 → 3.7157 (**+0.0014**), oracle 3.7149, gate 61% oracle; ✅ first real-scale proof (tiny gain) |
| 6 | Freeze v4 (matched-context residual slices) | Exp22 | SmolLM2-360M par 1M-token FineWeb-Edu; K=64 spherical k-means, rank-4 slices (2 epochs, batch 2048), **zero-param cosine nearest-centroid router**; beats dense MiniLM RAG top-1 | NLL 2.714325 → **2.704275 (+0.010050)**; seed1 +0.009234; lat/storage bhi better; ✅ (small gain, external memory only) |
| 7 | Defreeze proxy (v4 mechanism) | Exp23 | 8 frozen slice adapters; 0 active → first selection pe one-time defrost; synthetic vs natural FineWeb slices | Synthetic strongly slice-specific (oracle +0.233352); natural IID **no specificity** (+0.006881 vs wrong +0.00802); router weak (57.4%/18.0%) |
| 8 | Internal Freeze v5 | Exp24 | Adapters **model ke andar** (transformer hidden layers 8,12,16,20,23) — rank-32 knowledge + rank-16 skill; LM-embedding gate/router; lazy one-time defrost | Synthetic 96/96 oracle/router ✅; real QA gate AUROC 0.757 modest; GSM8K 30.0→33.8%, MBPP 14.3→20.0% adapter / 28.6% RAG; HumanEval **regress** 31.4→11.4%; reasoning/coding me RAG jyada |
| 9 | Idle-time Defrost | Exp25 | Embedding-only gate (`embed_in_mean_fast`, max diff 1.49e-8), `SliceTrainer` micro-batch, **`IdleDefrostWorker`** background thread (preemptible) — queries serve hote hue slices train | Mechanically sound ✅ (96/96 post-defrost, +0.464% active); latency me RAG se **faster nahi** (freeze 128.9 ms vs internal RAG 120.1, base 174.7); forced 32 tok me freeze 1033.9 vs base 938.1 |
| 10 | Topic-Slot Freeze | Exp26 | Raw FineWeb-Edu prose (no QA pairs), 16 KMeans topic slots, per-slot rank-32 adapter (57,344 params) + sentence hybrid retrieval index | FAIL as Freeze: held-out NLL 2.83313 → 2.83490 (worse); MC cloze 50.0→51.25% (adapter) vs MiniLM-RAG 91.88% → gains retrieval se, internalize nahi; live gate 7/128 active; "production-grade RAG-fallback-free Freeze" **not achieved** |
| 11 | All-Slices-Active 0.51B | Exp27 | Qwen2.5-0.5B par 8 adapters rank 224, **2,007,040 params/slice**, sab always-on (`mode='sum'`) | Held-out all-active 82/96 (85.42%) par known QA 82→1/104, FineWeb-Edu NLL 3.16625→**18.29644** (+15.13) → **catastrophic forgetting**; separate-then-sum 0/96 ❌ |
| 12 | Progressive-Freeze 11M (`pf_11m`) | Exp32 | Naya 11M `ProgressiveFrontierLM` (`FrontierLM` + 8 rank-48 Freeze slice adapters, 122,880 params/slice); 50M-token subagent-authored world-knowledge freeze corpus + 255M mixed tokens, 300M training input, defrost schedule 8 events fired | Macro held-out NLL 9.76985 → **2.15982**; seen-fact recall 96.0%, held-out facts 1.7%; arithmetic 30.3%, reasoning 73.0%, format 90.6%, **executable code 0/10, GSM8K 1%** → solid tiny knowledge/QA+format model, not general assistant |
| 13 | Knowledge-Freeze (KB) slices | Exp35 | `soup_12` (pf_11m) + 8 KB slices (`FreezeKBSlices`, ~1M params, ranks 49/48), 7 domain map (science, india, geography, history, maths, safety, general, reserve), auto-defrost demo + ask_kb | CPU pilot sirf ~2.6M/50M tokens (~5%); router test acc 0.95; safety 0.10→0.20; **strict exact-match QA base 7.35% → KB 1.57% (regressed)**; slices 6–7 untrained; GPU/full-50M run pending |

### Sabse important 5 baatein

1. **Mechanism proof strong hai:** Exp3 (3/3), Exp4 (defreeze se active params badhte hain), Exp22 (v4 real dense RAG se better), Exp32 (11M model ne 50M-token freeze corpus se seekha, NLL 9.77 → 2.16).
2. **Routing hi weak link hai:** Exp6 gate gain 0.00% (oracle −1.10%), Exp23 natural router 18%, Exp24 real-QA gate AUROC 0.757, Exp26 live gate sirf 7/128.
3. **"RAG se faster" claim proven nahi:** Exp6 sirf toy TF-IDF RAG ke against tha; Exp25 me internal-vec RAG (120.1 ms) freeze_fast (128.9 ms) se faster tha.
4. **Internalized knowledge abhi limited hai:** Exp27 all-active catastrophic forgetting; Exp35 strict QA regress; Exp24 reasoning/coding gains mostly RAG se aaye, adapter se nahi.
5. **Version naming official nahi hai:** `v1..v5`, `v4`, `KB` jaise labels is README me lineage samjhane ke liye use kiye gaye hain; original reports me "Exp22 Freeze v4", "Internal Freeze v5 (Exp24)" etc. likha hai. Isliye har jagah **Exp number + report** ko source of truth maano.

---

## 2. Folder Structure Map

```
Freez/
├── README.md                      <- ye file
├── MANIFEST.sha256.txt            <- har file ka SHA-256 + size (verify ke liye)
├── root/                          <- project root se copy kiye freeze-related scripts + data (12 files)
│   ├── freeze_core.py             FreezeSlice / FreezeMemory / FreezeModel / train_freeze_slice / on_demand_freeze_train
│   ├── build_freeze_data.py       freeze_data.json banata hai (1344 facts, 9 categories)
│   ├── finetune_with_freeze.py    15M base ko fine-tune + Freeze on-demand slice training
│   ├── build_finetune_data.py     base model ki generation capability se matched short Q/A dataset
│   ├── finetune_cpu_optimized.py  CPU-optimized fine-tuning with Freeze (freeze_core import karta hai)
│   ├── kaggle_notebook.py         self-contained Anthracite-1 notebook (Exp1–3 + extra, apna FreezeMemory)
│   ├── freeze_data.json           1344 fact Q/A (v1.0)
│   ├── finetune_data_meta.json    finetune dataset meta (108 train / 11 val)
│   └── finetune_data_{train,val}_{ids,mask}.bin   tokenized fine-tune data
└── experiments/                   <- original `experiments/` ka freeze-related mirror
    ├── exp1_alphabet/             exp1_run.py + config.json   (Freeze v1, Z test)
    ├── exp2_webtext/              exp2_run.py + config.json   (synthetic web-text, null result)
    ├── exp3_capitals/             exp3_run.py + config.json + results/  (3/3 PASS)
    ├── extra/                     extra_experiments.py + config.json   (loop depth, size scaling, distractors, update)
    ├── exp4_defreeze/             make_data.py, defreeze_core.py, exp4_run.py, plot_exp4.py, data/, results/
    ├── exp5_fineweb/              exp5_*.py (7), config.json, results/ (844 MB incl. eval .npz)
    ├── exp6_scale/                exp6_*.py + tests (18), configs/, data_mini/, data_synth*/, runs/, results/, reports
    ├── exp7_ratio/                exp7_*.py + show_results.py (7), results/, EXP7_FINAL_REPORT.md
    ├── exp10_anthracite11/        freeze_guard.py, freeze_guard_demo.py   (sirf 2 freeze scripts)
    ├── exp12_final/               freeze_speed_test.py                   (DISABLED flawed stub)
    ├── exp14_scale/               freeze_horizon.py + 6 support scripts, results/freeze_result.json, EXP14_REPORT.md
    ├── exp22_freeze_v4/           scripts/ (5), results/ (incl. freeze_v4_K64_r4_e2_b2048.pt), EXP22_REPORT.md
    ├── exp23_defreeze/            scripts/ (1), results/ (synth + natural), EXP23_REPORT.md
    ├── exp24_internal_freeze/     scripts/ (8), results/ (incl. 11.5 MB state), EXP24_REPORT.md
    ├── exp25_idle_defrost/        scripts/ (5), results/ + adapters/ (8), EXP25_REPORT.md
    ├── exp26_slot_freeze/         scripts/ (6), results/ + adapters/ (16) + train_stats/, EXP26_REPORT.md
    ├── exp27_active_all_slices/   scripts/ (7), results/ (2 × ~64 MB adapters), EXP27_REPORT.md
    ├── exp32_progressive_freeze/  scripts/ (8), data/, data_src/, ckpts/ (647 MB), results/, EXP32_REPORT.md
    ├── exp35_freeze_kb/           scripts/ (9), ckpts/ (92 MB), data/, data_src/, results/, EXP35_REPORT.md
    └── _exp_results/exp2/         exp2_results.json (original `experiments/results/exp2/` se)
```

**Kya exclude kiya gaya:** `__pycache__/`, `.venv/`, `.pytest_cache/` jaise junk (source me bhi copy nahi kiya). Koi bhi meaningful freeze file chhodi nahi gayi.

**Folder sizes (approx):**

| Folder | Files | Size |
|---|---:|---:|
| `root/` | 12 | 0.27 MB |
| `exp1_alphabet` | 2 | 0.01 MB |
| `exp2_webtext` | 2 | 0.02 MB |
| `exp3_capitals` | 4 | 0.02 MB |
| `extra` | 2 | 0.01 MB |
| `exp4_defreeze` | 21 | 16.92 MB |
| `exp5_fineweb` | 32 | 844.32 MB |
| `exp6_scale` | 87 | 240.42 MB |
| `exp7_ratio` | 18 | 0.11 MB |
| `exp10_anthracite11` | 2 | 0.02 MB |
| `exp12_final` | 1 | <0.01 MB |
| `exp14_scale` | 17 | 0.08 MB |
| `exp22_freeze_v4` | 16 | 1.25 MB |
| `exp23_defreeze` | 8 | 0.88 MB |
| `exp24_internal_freeze` | 23 | 14.09 MB |
| `exp25_idle_defrost` | 17 | 9.07 MB |
| `exp26_slot_freeze` | 47 | 3.95 MB |
| `exp27_active_all_slices` | 15 | 122.67 MB |
| `exp32_progressive_freeze` | 55 | 1,719.30 MB |
| `exp35_freeze_kb` | 24 | 93.44 MB |
| **Total** | **408 incl. README + MANIFEST** | **~3.07 GB** |

> **Note:** `experiments/exp6_scale/runs/smoke*` aur `data_synth*` bhi copy kiye gaye hain (total ~240 MB) taaki original experiment folder faithful rahe. Agar space bachana ho to `Freez/experiments/exp5_fineweb/results/eval/*.npz` (742 MB), `exp6_scale/runs/` (~234 MB), `exp32_progressive_freeze/data/` (585 MB) aur `ckpts/` (647 MB) safely hata sakte ho — scripts/results JSON/reports tab bhi kaam karenge.

---

## 3. Root Freeze Scripts (v1 lineage + on-demand LoRA variant)

Ye scripts project root me the. Inme se `freeze_core.py` / `finetune_with_freeze.py` **v1 toy architecture se alag** hain — ye Anthracite 15M base model ke liye **internal LoRA-slice on-demand training** wala practical variant hain (baad ke Exp24 "Internal Freeze v5" se related idea, par alag implementation).

| Script | Kya karta hai | Version / Upgrade | Result / Status |
|---|---|---|---|
| `build_freeze_data.py` | Fact-rich Q/A dataset banata hai; 9 categories (geography, science, history, technology, mathematics, literature, biology, astronomy, arithmetic); output `freeze_data.json` | v1 data builder | `freeze_data.json` = version 1.0, **1344 facts**, 9 categories ✅ |
| `freeze_core.py` | Core library: `FreezeSlice` (per-layer LoRA pair, `freeze()`/`unfreeze()`, param count), `FreezeMemory` (facts load + category→slice routing, default allocation: geography 2, science 2, history 1, technology 1, mathematics 1, literature 1, biology 1, astronomy 1, arithmetic 1; default num_slices=8, rank=16), `FreezeModel` (`use_freeze=True/False`, adapters ko forward me apply karta hai), `train_freeze_slice` (slice ko uske facts par train karta hai), `on_demand_freeze_train` (query route karo → jo slice untrained hai use 30 steps on-demand train karo) | Root on-demand LoRA variant (v1 lineage se alag, 30-step on-demand) | Code complete; `anthracite.model` (`release/anthracite-15m-base`) par depend karta hai |
| `finetune_with_freeze.py` | 15M base model load karke finetune data par fine-tune karta hai + FreezeMemory/FreezeModel wrap karta hai; initial eval (bina Freeze), fine-tune loop, test eval, final eval "Without Freeze" vs "With Freeze (on-demand training)" | Fine-tune + on-demand Freeze integration | End-to-end script; `--steps 2000`, `--batch 8`, `--seq 128`, `--lr 3e-4`, `--freeze-lr 1e-3`, `--freeze-rank 16`, `--num-freeze-slices 8` defaults; base default `release/anthracite-15m-base` |
| `build_finetune_data.py` | Base model ki capability se matched short Q/A dataset: question 3–6 tokens, answer 6–10 tokens (base ~15–20 tokens coherent generate karta hai); `freeze_data.json` se consistency; tokenized `finetune_data_{train,val}_{ids,mask}.bin` + meta banata hai | Fine-tune data builder | Meta: **108 train / 11 val samples**, 2316 train tokens / 251 val tokens, format `<\|user\|>\n{q}\n<\|assistant\|>\n{a}<\|end\|>`, mask=1 on answer+end ✅ |
| `finetune_cpu_optimized.py` | CPU-optimized fine-tuning with Freeze (same `freeze_core` classes import karta hai); default base `release/anthracite-15m-base`, default out `release/anthracite-15m-freeze-cpu` | CPU-tuned variant of `finetune_with_freeze.py` | Extra root script; is README ke liye saath me copy kiya |
| `kaggle_notebook.py` | Self-contained "Anthracite 1" Kaggle notebook — Exp1 Alphabet, Exp2 Web-Text, Extra ablations; apna `FreezeMemory` class (n_freeze_entries, top_k=4, freeze_every_loop) with git-style `logit_freeze`; Kaggle kernel ID 152989749 | v1 toy (self-contained version) | Reference/legacy; main freeze lineage `exp1_run.py`/`exp3_run.py` me hai |

**Kya upgrade hua (root scripts vs Exp1–3):** Exp1–3 me Freeze ek **external KV memory + logit correction** thi (koi gradient se train hone wale adapter nahi). Root scripts me Freeze ko **LoRA slices with on-demand gradient training** bana diya gaya — 1344 facts ko 8–11 category slices me route karke untrained slice ko query aane par 30 steps train karna. Ye idea baad me Exp24 ke "internal" adapters (model ke andar hidden layers me) se conceptually milta hai, par Exp24 ne LM-embedding gate/router aur layer-internal adapters use kiye.

---

## 4. Saare Experiments — Master Table

| Exp | Folder | Freeze Version / Role | Headline (1 line) | Verdict |
|---|---|---|---|---|
| Exp1 | `exp1_alphabet` | Freeze v1 (logit correction) | A–Y par train, Z sirf Freeze me; `freeze_logit_scale=10` → P(Z)=97.8%, greedy Z | ✅ PASS (scale>=10 par) |
| Exp2 | `exp2_webtext` | Freeze v1 on synthetic web text | ~77K params, synthetic web text; Freeze recall ~0% (seed1 me 1/20), gate ~0.51 = chance | ❌ NULL / fail (v1 toy limit) |
| Exp3 | `exp3_capitals` | Freeze v1 + delta value + `<MASK>` curriculum | 19 capitals weights me, India→NewDelhi sirf Freeze me; P(ND) 0.992–0.999999, controls fail (empty/random/wrong nahi dete ND) | ✅ **3/3 PASS** |
| Extra | `extra` | Freeze v1 ablations | Loop depth {1,2,4,8}, Freeze size scaling {4..128} (~70 tokens/frozen param hypothesis), distractors {0,4,16,64}, memory update without retraining | Script + config copied; `results/extra/extra_results.json` original repo me missing tha, isliye numeric result yahan record nahi hai |
| Exp4 | `exp4_defreeze` | Growable / Defreeze v0 | BASE 200 tokens par train; 1400-token unseen doc 35 rank-8 residual slices me; entropy router; defreeze se active params badhte hain | ✅ 100K 3/3; ⚠️ 1M 2/3 (seed0 gen 76.6%) |
| Exp5 | `exp5_fineweb` | Freeze v2 (100M-token VQ memory) | GrowableAnthracite ~999K base; 100M FineWeb tokens → K=64 spherical k-means, uint8 codes (8.003 bits/token), 64 rank-8 experts; router candidates (HGB best) | ✅ 14/14 criteria; RAG-vs-Freeze 8/8 (toy TF-IDF RAG) |
| Exp6 | `exp6_scale` | Freeze v3 | Anthracite v3 317K–1.38M, 4M tokens; 2-stage residual VQ k1=64,k2=64; 64 rank-8 LoRA slices; GateMLP 36→32→5 over top-4 | ⚠️ 5/11; gate gain 0.00% (oracle −1.10%); C8 sirf toy RAG ke against |
| Exp7 | `exp7_ratio` | Scaling + Freeze scaling (v3) | Chinchilla token/param ratio study + v4 MoLE core + `exp7_freeze_scale.py` (K=9–32, 80 steps) | Ratio study useful; Freeze oracle tiny scale par **not proven** (`freeze_scale_results.json` empty) |
| Exp10 | `exp10_anthracite11` | FreezeGuard (v3 fixes) | Balanced KMeans + contrastive gate se cluster assignment/routing improve karna | Sirf scripts; koi recorded result nahi |
| Exp12 | `exp12_final` | (disabled) | `freeze_speed_test.py` — flawed speed estimate | ❌ DISABLED stub (`SystemExit(1)`), data nahi |
| Exp14 | `exp14_scale` | Freeze @ real scale (Horizon-10M) | 5M FineWeb-Edu freeze tokens, K=128, rank 8; base 3.7171 → freeze 3.7157 (+0.0014), oracle 3.7149, gate 61% oracle | ✅ first real-scale proof (gain tiny) |
| Exp22 | `exp22_freeze_v4` | Freeze v4 | SmolLM2-360M, 1M FineWeb-Edu; 499,968 hidden vecs; K=64; rank-4 slices; zero-param cosine centroid router; dense MiniLM RAG head-to-head | ✅ NLL +0.010050 (CI [0.00898,0.01118]); beats RAG top-1 (+0.048205); seed1 +0.009234 |
| Exp23 | `exp23_defreeze` | Defreeze proxy | 8 frozen slice adapters, first-selection defrost; synthetic vs natural FineWeb slices | ✅ mechanism works (synthetic slice-specific); natural IID **no specificity**; router weak |
| Exp24 | `exp24_internal_freeze` | Internal Freeze v5 | Qwen2.5-0.5B-Instruct; internal residual LoRA slices (rank 32 knowledge / 16 skill) at hidden layers 8,12,16,20,23; LM-embedding gate/router; lazy defrost | ✅ synthetic oracle/router 96/96, gate 100/100; real prod: QA gate modest, GSM8K +3.8, MBPP adapter +5.7 / RAG +14.3, HumanEval −20 pts; RAG mostly beats/tie |
| Exp25 | `exp25_idle_defrost` | Idle-time defrost | `embed_in_mean_fast` gate, `SliceTrainer` micro-batch, `IdleDefrostWorker` background thread; queries serve hote hue defrost | ✅ mechanic sound (96/96, +0.464%); ❌ latency me RAG se faster nahi; forced 32-token me freeze slowest |
| Exp26 | `exp26_slot_freeze` | Topic-Slot Freeze | Raw FineWeb-Edu 10K docs, 16 topic slots, rank-32 adapter/slot + sentence hybrid index; no QA pairs | ❌ NLL worse (2.83490 vs 2.83313); cloze gain retrieval se; "no-RAG-fallback Freeze" not achieved |
| Exp27 | `exp27_active_all_slices` | All-slices-active | Qwen2.5-0.5B + 8 adapters rank 224 → 16,056,320 extra params (+0.5101B total), always-on sum | ❌ held-out 82/96 par known QA 82→1/104, FineWeb NLL 3.166→18.296 (catastrophic forgetting); separate-then-sum 0/96 |
| Exp32 | `exp32_progressive_freeze` | Progressive-Freeze (11M) | `pf_11m` = `ProgressiveFrontierLM` + 8 rank-48 Freeze slices (983,040 frozen params; 10,034,116 active base; total 11,017,156); 50M freeze + 255M mixed, 300M input, 18,750 steps × 16K; 8 defrost events | ✅ tiny knowledge/QA+format: macro NLL 9.77→2.16, seen recall 96.0%, ICL k=8 1.000, reasoning 73.0%, format 90.6%; ❌ code 0/10, GSM8K 1%, held-out facts 1.7% |
| Exp35 | `exp35_freeze_kb` | Knowledge-Freeze (KB) slices | `soup_12` + `FreezeKBSlices` 8 slices ~1M params; 50M tokens 7 domains; CPU pilot ~2.6M tokens (~5%); router 0.95 test / 0.924 eval; auto-defrost demo | ⚠️ pilot only; safety 0.10→0.20; strict QA 7.35%→1.57% (regressed); needs GPU + full 50M run |

---

## 5. Experiment-wise Detail (scripts + results + verdict)

> Har experiment section me pehle **scripts table** hai (script → kya karta hai → version/upgrade), phir **key results**, phir **verdict + caveats**. Saare numbers original reports/JSON se liye gaye hain; jahan report nahi thi wahan source file ka naam diya hai.

### 5.1 Exp1 — Alphabet Test (`exp1_alphabet/`, Freeze v1)

**Version:** Freeze v1 (logit correction). **Source:** `README.md` §5, `exp1_alphabet/config.json`, ADR-008.

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `exp1_run.py` | ~820K param looped `Anthracite1` ko A–Y alphabet sequences par train karta hai (Z text/input me kabhi nahi); Freeze me `tok_emb[Z]` store karke **logit correction AFTER LM head** apply karta hai (`logit_freeze=True, tie_weights=False`, `freeze_logit_scale`); controls: empty/random/wrong memory, loop depth, 3 seeds | v2 logit-freeze (v1 tied-weights + hidden-state blend fail hua kyunki CE loss ne LM-head Z row ko ~0 kar diya — ADR-008) |

**Setup:** vocab 29 (`<PAD><BOS><EOS>` + A–Z), `d_model=256`, 4 heads, `d_ff=1024`, loops [1,4], `d_memory=128`, `n_freeze_entries=128`, `top_k=4`, seeds [0,1,2]; training letters A–Y, freeze-trained letters E,J,O,T,Y, fully held-out **Z**.

**Key results (README):**
- Smoke v3 (d=128, 20 epochs): v1 tied → P(Z) 0.000121→0.000734 (6×), Z generate nahi; v2 untied+logit → 0.000051→0.000181 (3.5×), Z generate nahi jab tak `freeze_logit_scale < 4`.
- `scale_demo.py` ablation: scale 1.0 → P(Z)=0.0004 (No); 2.0 → 0.0015 (No); 5.0 → 0.104 (No); **10.0 → P(Z)=0.978, Z top-1 → YES**.
- Wrong memory control: P(A) 0.823 → correction path sahi kaam karta hai.
- Full-scale run ka results JSON original repo me `results/exp1/` me missing tha (folder empty); config me setup saved hai.

**Verdict:** ✅ Mechanism proven — frozen external memory se held-out token generate ho sakta hai, **agar** logit scale threshold (≥10) ho aur target embedding stable input embedding se aaye.

**Files:** `experiments/exp1_alphabet/exp1_run.py`, `config.json`.

---

### 5.2 Exp2 — Synthetic Web-Text (`exp2_webtext/`, Freeze v1)

**Version:** Freeze v1 on synthetic web-like text. **Source:** `README.md` §6, `experiments/results/exp2/exp2_results.json` (copy: `experiments/_exp_results/exp2/exp2_results.json`).

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `exp2_run.py` | ~72–77K param character-level model (vocab 99, d=64, 4 loops) synthetic web-text par train karta hai; 30 facts text me, 20 facts Freeze-only, 10 fully held out (fictional entities Zendaria/Dr. Voss/Vexium); Model A w/ Freeze, B no Freeze, C baked upper bound; metrics recall + val PPL + gate differential | v1 Freeze, zyada realistic (web-like) data par test |

**Key results (3 seeds):**

| Seed | A val PPL | A freeze recall | Held-out recall | B val PPL | Gate mean |
|---|---|---|---|---|---|
| 0 | 1.2999 | 0.0% | 0.0% | 1.3078 | ~0.505 (chance) |
| 1 | 1.3190 | 5.0% (1/20) | 20.0% (2/10) | 1.3271 | ~0.508 |
| 2 | 1.3079 | 0.0% | 0.0% | — | ~0.353–0.368 |

- In-text facts recall bhi **0%** (synthetic language khud learn nahi hua), Freeze recall ~0%, gate ~0.5 = random.
- Trainable params 77,185; frozen buffers 4,160.

**Verdict:** ❌ **NULL** — v1 Freeze synthetic web-like text par kaam nahi kiya (na language model fit hua, na gate discriminate kar paaya). Isse pata chala ki toy character-level hidden-state memory scale nahi karegi → Exp3 delta-value fix aur baad me growable/LoRA slices ki zaroorat.

**Files:** `experiments/exp2_webtext/exp2_run.py`, `config.json`, `experiments/_exp_results/exp2/exp2_results.json`.

---

### 5.3 Exp3 — Capitals Test (`exp3_capitals/`, Freeze v1 + delta value)

**Version:** Freeze v1 final (v4 iteration). **Source:** `README.md` §7, `exp3_capitals/results/exp3_capitals_results.json`, ADR-010.

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `exp3_run.py` | 45-token word-level vocab; 19 country→capital pairs weights me, India→NewDelhi sirf Freeze me; training me India→`<MASK>` placeholder (80/epoch); Freeze key = forward-pass `h_last` ka `query_proj` (4 variants), value = `emb[NewDelhi] − emb[<MASK>]` **delta override**; `logit_freeze=True`, scale 20, `sim_threshold=0.75`; controls: baseline, empty/random/wrong memory, known capitals, gate diff; 3 seeds | 4 iterations: v1 plain keys + emb[ND] (1/3) → v2 `<MASK>` curriculum + forward keys (0/3) → v3 scale 20 + sim 0.75 (2/3) → **v4 delta value (3/3 PASS)** |

**Key results (local CPU, 60 epochs, ~250 s/seed, val PPL 2.116):**

| Seed | Baseline (no Freeze) | With Freeze | P(NewDelhi) | Empty | Random | Wrong (India→Paris) | Known caps | Gate diff | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0 | `<MASK>` | **NewDelhi** | 0.999972 | `<MASK>` | `<MASK>` | Paris (P(ND)=0.021) | 5/5→5/5 | +0.0737 | PASS |
| 1 | `<MASK>` | **NewDelhi** | 0.991107 | `<MASK>` | `<MASK>` | Paris (P(ND)=0.070) | 5/5→5/5 | +0.0321 | PASS |
| 2 | `<MASK>` | **NewDelhi** | 0.999999 | `<MASK>` | Moscow (P(ND)=0.0002) | Paris (P(ND)=0.0001) | 5/5→5/5 | +0.0649 | PASS |

**Findings (ADR-010):** held-out entity ke liye placeholder target chahiye; keys model ke apne forward-pass hidden state se bane; logit correction `<MASK>` logit (~10.7) se bada ho (scale 20); override ke liye delta value seed-independent hai.

**Verdict:** ✅ **3/3 PASS** — Freeze v1 ka sabse clean proof: ek held-out fact ko sirf memory me daal kar model se correct output nikalwa diya, base weights untouched.

**Files:** `experiments/exp3_capitals/exp3_run.py`, `config.json`, `results/exp3_capitals_results.json`, `results/exp3_capitals_v3_scale20_plainvalue.json`.

---

### 5.4 Extra Experiments (`extra/`, Freeze v1 ablations)

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `extra_experiments.py` | Exp1 `Anthracite1` + helpers reuse karke 4 extras: (1) loop depth ablation n_loops {1,2,4,8}; (2) Freeze size scaling n_freeze_entries {4,8,16,32,64,128} — 70 tokens/frozen param hypothesis; (3) distractor entries {0,4,16,64}; (4) memory update without retraining (train empty → add Z → clear) | Freeze v1 ablations + deployment property test |

**Result note:** Is copy me script + `config.json` hain. Original repo me `results/extra/extra_results.json` expected tha par present nahi mila (README me bhi sirf description hai, numbers nahi). Isliye yahan koi numeric claim nahi.

**Files:** `experiments/extra/extra_experiments.py`, `config.json`.

---

### 5.5 Exp4 — Growable Model: Freeze Index + Defreeze (`exp4_defreeze/`, Defreeze v0)

**Version:** Growable / Defreeze v0 (active params inference par badhte hain). **Source:** `README.md` §8, `exp4_defreeze/results/exp4_100k_results.json`, `exp4_1m_results.json`, ADR-011.

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `make_data.py` | Do clean original web-style prose docs banata hai: `train_200` (exactly 200 tokens, water cycle) aur `freeze_1400` (exactly 1400 tokens, printing press history); dono par byte-level BPE tokenizer (vocab 640) train karta hai; ASCII-only deterministic data + tokenizer files `data/` me | Data/tokenizer prep |
| `defreeze_core.py` | Growable Anthracite core: BASE (embeddings + looped block + ln_f + lm_head + query_proj) aur POOL (35 frozen low-rank expert slices; residual MLP `h + W_out·GELU(W_in·h)`, rank 8); entropy gate, cosine vector index, owner slice one-time **defreeze** (active params me add), router logic | Defreeze v0 architecture |
| `exp4_run.py` | Per seed per scale (`100k` / `1m`) full protocol: BASE ko sirf train_200 par train karo → freeze_1400 BASE se encode karke vector index banao (key `normalize(query_proj(h))`, value `h`, owner = 40-token chunk, next token) → har slice cached hidden states par 400 Adam steps fit karo → threshold calibrate (train entropy max) → router/oracle/controls/generation eval → results JSON | Main experiment runner (3 seeds × 2 scales) |
| `plot_exp4.py` | Results JSON (100k + 1m) se figures banata hai (`plots_exp4.png`) | Plotting |

**Setup:** vocab 640, seq 64, tied tok_emb/lm_head, chunk 40, rank 8, `slice_lr=1e-2`.
- 100K: d=64, 4 heads, d_ff=256, 4 loops → BASE 99,264; slice 1,024; pool 35,840; total 135,104 (+36.1% active).
- 1M: d=256, 8 heads, d_ff=1024, 4 loops → BASE 986,880; slice 4,096; pool 143,360; total 1,130,240 (+14.5%).
- 10M pilot CPU par 200 tokens pe converge nahi hua (loss ~4.4–4.5 = unigram); isliye 100K/1M use kiya.

**Key results:**
- **100K (3/3 seeds PASS):** BASE on freeze: PPL 13.6K–30.5K, acc 1.1–1.8%; Router PPL **1.343–1.726**, acc 96.3–98.1%, routed 91.5–98.2% positions; Oracle PPL 1.036–1.043, acc 99.9–100%; random/wrong controls PPL cap (~4.85e8) tak fail; greedy gen BASE 0–3/184 → Router **171–184/184**; train_200 par 0/199 positions route hote hain (Freeze untouched); retrieval owner 99.6–99.7% correct.
- **1M (2/3 seeds PASS):** Router PPL 2.493–3.749, acc 91.4–94.1%; Oracle PPL 1.002–1.004; gen 141/184 (76.6%), 160/184 (87.0%), 161/184 (87.5%) → seed 0 pre-registered ≥80% criterion miss (criterion relax nahi kiya) → **2/3**; BASE on freeze PPL 53K–104K.
- Active params grow slice-by-slice: 99,264 → 135,104 (100K), 986,880 → 1,130,240 (1M).
- Threshold calibration matter karta hai: 1M base OOD par overconfident hai, entropy-only routing weak (calibrated θ ≈ 0.043–0.046; θ=1.0 par router fail).

**Verdict:** ✅ Mechanism (entropy gate → freezes vector index → defreeze slice → active params grow → output quality jump) proven; ⚠️ 1M seed 0 gen criterion fail; single dataset pair; retrieval exact-match (sim 1.000), semantic/paraphrase generalization nahi; slices same corpus positions par fit (memorization).

**Files:** `make_data.py`, `defreeze_core.py`, `exp4_run.py`, `plot_exp4.py`, `config.json`, `data/` (5 files), `results/` (JSON + plots + checkpoints_100k/1m ~14 MB).

---

### 5.6 Exp5 — FineWeb 1M + 100M-token Freeze + RAG vs Freeze (`exp5_fineweb/`, Freeze v2)

**Version:** **Freeze v2** — 100M-token vector-quantized Freeze memory + 64 rank-8 residual experts + router. **Source:** `README.md` §9, `exp5_fineweb/results/results.json`, `rag_compare_results.json`, ADR-015.

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `exp5_core.py` | `GrowableAnthracite` ("Anthracite v2"): looped decoder, tied embeddings + lm_head, RoPE (no positional params), pre-RMSNorm, per-loop iteration embeddings, residual expert slices; ~998,880 params (base) | v2 model core (100M-token scale ke liye) |
| `exp5_freeze.py` | Freeze stage: frozen base se `freeze_fit` encode karo → K=64 spherical k-means centroids → uint8 **codes** (100M codes, 8.003 bits/token) → 64 experts me se har ek rank-8 residual slice fit karo (400 steps, batch 512, lr 0.01); `base_model.pt`, `centroids.pt`, `codes.npy`, `experts.pt`, `freeze_meta.json` save; index integrity verify | Freeze v2 (VQ + per-cluster slices) |
| `exp5_eval.py` | Train / freeze (memory) / held-out (general) splits par base + retrieved-expert slices evaluate karta hai; routers calibrate (entropy, sim, query-only LR, acceptance-feature LR, HGB regression, etc. — 6 candidates) → best `hgb_reg`; 14 criteria + controls (always-on, random, global adapter, entropy router, etc.); `results.json` + `eval/*.npz` | Eval + router calibration |
| `exp5_run.py` | End-to-end orchestrator: data → train (~20M tokens) → freeze (100M tokens) → eval → RAG compare → plots; `python exp5_run.py <stage>` | Runner |
| `exp5_rag_compare.py` | Basic RAG baseline vs Freeze on identical queries: 100M-token corpus ke har 64-token chunk par real TF-IDF (L2-normalized sparse CSC) index; 862.4 MB index vs Freeze 100.04 MB codes; accuracy + latency comparison; `rag_compare_results.json` | RAG comparison (toy-scale sparse TF-IDF) |
| `exp5_plots.py` | `results.json` + `train_log.json` → `plots_exp5.png` | Plotting |
| `exp5_rag_plots.py` | `rag_compare_results.json` → `plots_rag_compare.png` | Plotting |

**Key results:**
- **14/14 criteria PASS** (verdict "PASS"): base sanity, router improves memory, beats entropy/always/random/global adapter, no harm on general, oracle upper bound, controls worse, index integrity, active params grow, train not harmed, best router calibrated on val.
- Freeze storage: `codes.npy` 100,000,000 B + centroids 40,960 B = 100,040,960 B = **8.003 bits/token**; slices+router ke saath 101,687,411 B (~1.017 bytes/token).
- RAG index: 862,392,692 B (862.4 MB, 8.624 bytes/corpus token, 1,562,500 chunks, nnz 82,794,990) → RAG Freeze index se **8.62×** bada (8.48× slices+router ke saath).
- **RAG-vs-Freeze 8/8 PASS** — par RAG baseline **toy sparse TF-IDF** hai, modern dense embedding RAG nahi; comparison corpus sirf 1M-token FineWeb (see Exp12 caveat & ADR-015); generation quality dono me weak.
- Router: 6 candidates me `hgb_reg` best (val par calibrated).

**Verdict:** ✅ PASS with caveats: 100M-token frozen memory practical storage (8 bits/token) par kaam karti hai aur toy RAG se better; ❌ general/frontier RAG claim nahi; generation weak; RAG baseline outdated.

**Files:** 7 scripts, `config.json`, `results/` (14 files: `results.json`, `rag_compare_results.json`, `codes.npy` 100 MB, `centroids.pt`, `experts.pt` 676 KB, `base_model.pt` 4 MB, `router_models.pkl` 991 KB, `freeze_meta.json`, `train_log.json`, `fit_logs.json`, `manifest_sha256.json`, plots, `eval/` 6 `.npz` = 742 MB, `rag_eval/`, `data/`).

---

### 5.7 Exp6 — Anthracite v3 Scale + Freeze v3 (`exp6_scale/`, Freeze v3)

**Version:** **Freeze v3** — 2-stage residual VQ + rank-8 LoRA slices + GateMLP over top-4. **Source:** `EXP6_FINAL_REPORT.md`, `results/freeze_eval/freeze_eval_results.json`, `results/criteria_results.json`, `results/freeze_nano/freeze_meta.json`, ADR-015.

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `exp6_core.py` | Anthracite v3 core: looped shared-block decoder — tied embeddings+lm_head, RoPE, pre-RMSNorm MHA with QK-RMSNorm, SwiGLU, per-loop iteration embedding/residual scale, optional Freeze hook | v3 model core |
| `exp6_data.py` | Data pipeline: FineWeb streaming + byte-level BPE-16k + uint16 token store; profiles `full` (1.50B), `cpu_lite` (160M), `smoke` (8M), synthetic/random for tests | Data prep |
| `exp6_freeze.py` | **Freeze v3 index stage:** frozen base se `freeze_fit` encode karo → sparse position sample → stage-1 spherical k-means (K1=64) on L2-normalized queries → stage-2 spherical k-means (K2=64) on normalized residuals → 2-byte codes (14 bits) → shared global rank-8 slice + per-stage-1-cluster rank-8 slice (64 slices) → full Freeze re-encode + index integrity check | **v3 upgrade:** 1-level VQ (v2) se 2-stage residual VQ; per-cluster rank-8 slices |
| `exp6_gate.py` | Freeze v3 gate training + leak-free evaluation: 2-layer MLP `36→32→5` over label-free query + candidate features → softmax over `{none, top-4 retrieved slices}`; calib_mem+calib_gen par train, held-out 20% early stop; test_mem/test_gen kabhi fit me nahi; controls: base, global, global+gate, top1, uniform-top4, entropy-router, matched-random, oracle | **v3 upgrade:** learned gate (v2 me HGB regression router tha) |
| `exp6_train.py` | Causal LM training for Anthracite v3 + standard transformer baseline (resume, eval, save checkpoints; `--tokens`, `--batch`, `--seq`, etc.) | Trainer |
| `exp6_scaling.py` | Scaling-law fit `L(N,D)=E+A/N^α+B/D^β` on held-out val bpt; parameters, Jacobian covariance, R², leave-one-run-out, bootstrap CIs, 10×/100× projections | Scaling analysis |
| `exp6_bench.py` | Zero-shot downstream benchmark evaluator (manual, transparent): WikiText-103 BPB, LAMBADA NLL + strict greedy exact-match, PIQA, HellaSwag, ARC-Easy, WinoGrande, OpenBookQA (length-normalized log-likelihood) | Benchmarks |
| `exp6_rag.py` | Leak-free RAG prompt baseline vs Freeze v3 gate on same test windows: TF-IDF unigram sparse index over freeze_fit chunks (44 tokens), top-4 chunks prepend (EOS each), score same target tokens | RAG baseline (toy TF-IDF) |
| `exp6_finalize.py` | Artifacts read-only aggregation into pre-registered criteria C1–C10; missing component = FAIL with explicit reason | Criteria aggregator |
| `build_prereg.py` | Pre-registration JSON builder: Kaggle registration info + SHA-256 hashes (reads `C:\Users\I\colab-work\registration_info_raw.txt`) | Pre-registration (`PREREGISTRATION.json`) |
| `diag_gate.py` | Gate behaviour diagnostics on cached hidden states (dev/smoke only) | Diagnostics |
| `test_freeze_raw.py` | Freeze raw components test (index/codes/slices sanity) | Test |
| `test_freeze_rest.py` | Freeze rest-of-pipeline test (gate/eval helpers) | Test |
| `test_core.py` | Core model unit test | Test |
| `make_mini.py` | Chhota mini dataset/config banata hai (fast smoke) | Helper |
| `make_rand_ckpt.py` | Random-init checkpoint banata hai (`runs/rand_pico`) | Helper |
| `make_toy_tok.py` | Toy tokenizer (`tokenizers`) banata hai — local CPU tests ke liye | Helper |
| `probe_bench_local.py` | Local probe: datasets (`hellaswag`, `lambada_openai`, etc.) ke fields/format check | Probe |

**Setup:** Tesla T4, 2026-12-19, CPU-lite protocol; Anthracite v3 317K–1.38M params, 4M training tokens, vocab 2048; freeze corpus 2M tokens (final nano run), Freeze size 6.6 MB.

**Key results:**
- **5/11 pre-registered criteria PASS.** Passed: **C5b** (Freeze gate test_gen par harm nahi karta, <0.013%), **C6** (sab ablation controls gate se worse), **C7** (index integrity 100% / 99.998%, re-encode verified), **C8** (Freeze vs toy TF-IDF RAG: NLL, latency, storage), + ek additional criterion (`criteria_results.json` me exact list).
- **Gate gain 0.00%** — GateMLP ne slice routing se fayda nahi uthaya; **oracle gain −1.10% NLL** on test_mem (CI [+0.049, +0.054] from Exp7 report) matlab slices khud bhi test_mem par thoda nuksaan karte hain.
- **C8 details (sirf toy-scale TF-IDF ke against):** NLL **4.685 vs 4.688**; latency test_gen **1.11 ms vs 1.95 ms** (Freeze faster) par test_mem **3.88 ms vs 2.09 ms** (Freeze slower); storage **6.6 MB vs 18.3 MB**.
- **Exp12 caveat (report me add kiya):** RAG baseline "toy TF-IDF unigram retriever at 476k params" hai, modern dense/embedding RAG nahi; "43% faster" quote split ke bina mat karo.

**Verdict:** ⚠️ Partial — model/scaling/index infrastructure strong, par **Freeze v3 ka routing gain zero** aur oracle bhi negative; C8 ka RAG comparison weak baseline ke against hai. Isi wajah se Exp10 (FreezeGuard) aur baad me v4 (Exp22) aaya.

**Files:** 18 scripts, `configs/` (3), `data_mini/`, `data_synth/`, `data_synth2/`, `runs/` (41 files, ~234 MB incl. smoke checkpoints), `results/` (`criteria_results.json`, `freeze_eval/freeze_eval_results.json`, `freeze_nano/freeze_meta.json`, `rag/rag_results.json`, `scaling/`, `bench/*`, logs), `EXP6_FINAL_REPORT.md`, `PLAN.md`, `PREREGISTRATION.json`, `FRONTIER_CONTEXT.md`.

---

### 5.8 Exp7 — Chinchilla Ratio Study + Freeze Size Scaling (`exp7_ratio/`)

**Version:** Scaling study (v3) + Freeze scaling probe (v3→v4 precursors). **Source:** `EXP7_FINAL_REPORT.md`, `results/ratio_study/ratio_results.json`, `results/freeze_scale/freeze_scale_results.json`, `results/bench/*`.

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `exp7_ratio.py` | Chinchilla token/param ratio study: model sizes × training tokens (v3_nano, v3_micro, standard, v4_nano variants) train + eval (WikiText BPB + task scores) | Ratio experiment |
| `exp7_freeze_scale.py` | Freeze Intelligence scaling: `v3_nano_10M` checkpoint par K=9–32 clusters ke saath short (80 steps) adapters fit karke oracle gain measure karta hai | Freeze scaling probe |
| `exp7_core.py` | Anthracite v4 (MoLE — Mixture of Loop Experts) core + Exp7 configs | v4 precursor core |
| `exp7_train.py` | Exp6 trainer ka reuse (`exp6_train`-style causal LM training) | Trainer |
| `exp7_master.py` | Master launch script — sab Exp7 stages T4 par sequentially chalata hai | Orchestrator |
| `exp7_analysis.py` | Results aggregate + mathematical comparison + final analysis | Analysis |
| `show_results.py` | Saare result JSONs ko readable table form me print karta hai | Reporting helper |

**Key results (from report):**
- **More training data = better WikiText BPB:** 2.963 → 2.412 jaise D/N 4.2 → 42 jaata hai.
- Task scores is tiny scale par noisy; LAMBADA **0% across all models** (honest limitation — 50M+ tokens chahiye).
- **v3_micro best overall** (Chinchilla-optimal training; biggest model wins); standard transformer HellaSwag 28.5% best in class par 67% zyada params aur Chinchilla-optimal nahi.
- **Freeze scaling (80 steps, k1=9–32):** oracle gain ~**0%** — adapters 80 steps me converged nahi (Exp6 ke 120+ steps par bhi oracle −1.10%); `results/freeze_scale/freeze_scale_results.json` = `{"checkpoint":"v3_nano_10M","results":{}}` (empty). Tokens-per-param heuristic: Exp6 Freeze corpus 2M / ~1.65M param-equiv ≈ 1.21 tokens/param; "effective intelligence" ~2.13M total effective.
- **Takeaway:** chhote cluster count / 120+ steps chahiye; Freeze oracle at tiny scale **not proven**; scaling khud kaam karta hai.

**Verdict:** 📊 Scaling study useful; Freeze scaling ❌ inconclusive (unconverged adapters, empty results file).

**Files:** 7 scripts, `results/` (`ratio_study/ratio_results.json`, `freeze_scale/freeze_scale_results.json`, `bench/` per model), `EXP7_FINAL_REPORT.md`.

---

### 5.9 Exp10 — FreezeGuard (`exp10_anthracite11/`, freeze sub-scripts only)

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `freeze_guard.py` | "FreezeGuard" — Freeze v3 ke weak routing/cluster assignment ke liye proposed fix: **balanced KMeans** (cluster sizes balanced) + **contrastive gate** (positives = correct slice, negatives = hard wrong slices) | v3 routing upgrade proposal |
| `freeze_guard_demo.py` | Quick demo: cluster quality/routing comparison dikhata hai | Demo |

**Verdict / status:** Sirf 2 scripts copy kiye gaye (poora `exp10_anthracite11` experiment freeze-specific nahi tha). Repo me iska **koi recorded result/benchmark nahi** mila; expected routing gain realize hua aisa koi evidence nahi. Isliye ise "proposed, unproven" maano.

---

### 5.10 Exp12 — `freeze_speed_test.py` (DISABLED stub, `exp12_final/`)

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `freeze_speed_test.py` | Docstring: **"DISABLED — flawed/untested Freeze-vs-RAG speed estimate (never produced valid data)"**. Flawed estimate `t_base + t_freeze*0.1` deta tha aur hidden output misuse karta tha; run karne par `SystemExit(1)` raise karta hai | ❌ Disabled; koi upgrade nahi |

**Verdict:** ❌ **Is script ke numbers kahin cite mat karo.** Valid Freeze-vs-RAG speed numbers ke liye Exp5 (toy TF-IDF RAG), Exp6 (1.11 vs 1.95 ms test_gen; 3.88 vs 2.09 ms test_mem) aur Exp22/25 (real dense RAG/latency) dekho.

---

### 5.11 Exp14 — Component Ablation + Freeze at Real Scale (`exp14_scale/`)

**Version:** Freeze at real scale (Horizon-10M, independent of v3 gate). **Source:** `EXP14_REPORT.md`, `SMART_TRAINING_METHOD.md`, `results/freeze_result.json`, `results/freeze.log`, `README.md` §17.

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `freeze_horizon.py` | **Exp14 Part A:** Horizon-10M model par real-scale Freeze: 5M FineWeb-Edu freeze tokens, K=128 clusters, rank-8 LoRA slices; base NLL → freeze/oracle NLL, gate coverage/oracle capture, per-split (test_mem/test_gen) evaluation | **Real-scale Freeze proof** (100M-token v2 se alag, 10M model + 5M tokens) |
| `agi2v2_core.py` | Exp14 Part B: ThinkGate fix — Poisson depth sampling + early-exit auxiliary loss; AGI-2 v2 ablation config models | ThinkGate/AGI-2 v2 core |
| `train_ablation.py` | AGI-2 v2 ablation configs FineWeb-Edu par train karta hai (std baseline, minimal, no_memory, no_gate, full) | Ablation trainer |
| `run_train_all.py` | Ablation training master runner | Runner |
| `run_train_fast.py` | FAST ablation runner (`seq=32`, `batch=128`, 10M tokens per model) | Runner |
| `run_complete.py` | Exp14 COMPLETE runner: data → 5 ablation trains → Freeze on Horizon → benchmarks → report | Orchestrator |
| `run_master.py` | Exp14 master runner — sab parts sequentially T4 par | Orchestrator |

**Ablation results (10M FineWeb-Edu tokens):**

| Config | Params | NLL | Components |
|---|---:|---:|---|
| **std_2m** (baseline) | 2,562,464 | **4.315** | 6-layer standard |
| agi2v2_minimal | 1,854,288 | 4.458 | Shared block only |
| agi2v2_no_memory | 1,858,401 | 4.593 | + ThinkGate + Poisson |
| agi2v2_no_gate | 2,118,993 | 4.839 | + LoopMemory |
| agi2v2_full | 2,123,106 | 4.931 | Everything |

- **LoopMemory harmful** (+0.38 NLL, 265K wasted params); **ThinkGate not adaptive** (8/8 loops always, Poisson depth training ke baad bhi); standard transformer wins.

**Freeze on Horizon-10M — key results:**

| Metric | Value |
|---|---|
| Base NLL | 3.7171 |
| **Freeze NLL** | **3.7157 (gain +0.0014)** |
| Oracle NLL | 3.7149 (gain +0.0023) |
| Gate captures oracle | **61%** |
| Eval tokens | 100,096 |
| Clusters / rank | K=128 / r=8 |
| Freeze corpus | 5M FineWeb-Edu tokens |

**Verdict:** ✅ **First real-scale (10M) Freeze proof** — base retrain kiye bina NLL improve hua aur gate ne oracle ka 61% capture kiya; ⚠️ gain bahut chhota (+0.0014) aur LoopMemory/ThinkGate ablation fail.

**Files:** 7 scripts, `results/` (8 files incl. `freeze_result.json`, `freeze.log`), `EXP14_REPORT.md`, `SMART_TRAINING_METHOD.md`.

---

### 5.12 Exp22 — Freeze v4: Matched-Context Residual Slices + Dense RAG Head-to-Head (`exp22_freeze_v4/`)

**Version:** **Freeze v4** — external frozen memory, zero-param cosine nearest-centroid router, rank-4 residual slices. **Source:** `EXP22_REPORT.md`, `results/s8_freeze_v4_v4_K64_r4_e2_b2048.json`, `s8_..._seed1.json`, `s9_speed_v4.json`, `p1_knn_probe.json`, `p2_diag.json`, `s10_sweep.json`.

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `s8_freeze_v4.py` | **Main Freeze v4 experiment** on SmolLM2-360M (frozen, T4) + 1M-token FineWeb-Edu: 499,968 hidden vectors (D=960, fp16) `h` + target; spherical k-means **K=64**; unigram-code; per-cluster **rank-4 residual LoRA slice** (A 4×960 + B 960×4; 2 epochs, batch 2048, lr 1e-3, AdamW wd 0.01, fp32 head logits, ~53–56 s); zero-param router = cosine to nearest centroid; eval dev, seeds 0/1, plus dense MiniLM RAG top-1/top-4/equal-budget comparison | **v4 upgrade:** (1) matched-context residual slices instead of token-lookup, (2) zero-param cosine centroid router (no training), (3) proper dense RAG baseline |
| `s9_speed_bench.py` | Real same-GPU (T4) speed benchmark: base vs Freeze v4 vs dense RAG (MiniLM-GPU) — single-query latency (batch 1, 64 queries × 3 repeats, median) + batch throughput (128 queries × 3 repeats, batch 8 & 32) | Speed/latency benchmark |
| `s10_v4_sweep.py` | Hyperparameter sweep on dev slice (eval5m 400 examples): K∈{64,256}, rank∈{4,8,16}, epochs 1–3, lr 3e-4/1e-3, batch 512/2048, fp16/fp32 | Tuning (best: K=64, r=4, e=2, b=2048) |
| `p1_knn_probe.py` | Probe: Freeze-v4 candidate readouts (kNN-LM, VQ logit, etc.) on SmolLM2-360M dev slice | Rejected/explored alternatives |
| `p2_diag.py` | Diagnostics: full-D kNN-LM (cosine / raw L2) + VQ logit-bias memory on dev slice | Diagnostics |

**Key results (SmolLM2-360M, T4):**

| Arm | NLL | Δ vs base | 95% CI (paired) | win rate |
|---|---:|---:|---|---:|
| Base | 2.714325 | — | — | — |
| **Freeze v4 (seed 0)** | **2.704275** | **+0.010050** | [+0.008978, +0.011181] | 0.6193 |
| Freeze v4 (seed 1) | 2.705091 | +0.009234 | [+0.008145, +0.010392] | 0.6020 |
| Dense RAG top-1 (MiniLM) | 2.752480 | −0.038155 | [−0.041252, −0.035102] | 0.2489 |
| Dense RAG top-4 | 2.771490 | −0.057165 | [−0.060782, −0.053512] | 0.2035 |
| Dense RAG equal-budget top-1 | 3.534291 | −0.819966 | [−0.835373, −0.804807] | 0.0013 |

- **Freeze v4 − RAG top-1 = +0.048205**, CI [+0.045000, +0.051410], ~29.48σ, win 0.7901. Random route −0.001003; shuffled route bhi fail.
- **Rejected probes:** full-D kNN-LM, VQ logit-bias, rank-16 adapter (see `p1_knn_probe.json`, `p2_diag.json`, `s10_sweep.json`); batch 512 + 3 epochs diverge (−0.029).
- **Latency (single query, ms):** Freeze v4 **40.642** ms; dense RAG top-1 **47.757** ms (+17.5% slower); base ~39.6 ms. 7.115 ms saved/query.
- **Throughput (qps, 128 queries):** Freeze v4 **153.13** (batch 8) / **155.26** (batch 32) vs RAG top-1 91.67 / 100.71 → 1.67× / 1.54× faster; RAG top-4 3.18× / 3.00×; equal-budget 1.16× / 1.13×.
- **Storage:** Freeze v4 fp32 **2.212 MB** (491,520 adapter params + 61,440 centroid floats); RAG index-only 26.000 MB (15,625 × 384 emb fp32 + 1M tokens uint16); RAG full system **116.850 MB** (index + MiniLM-L6-v2 22.71M params / 90.85 MB).
- **Build time:** Freeze corpus forward 70.6 s (fp16 T4, batch 32; earlier run 47.8 s) + training ~54 s ≈ 126.9 s total; RAG encode 12.51 s (14.65 s incl. embedder load) → RAG **jaldi build hota hai**; one-time extra build 112.25 s → single-query **break-even ≈ 15.8k queries**.

**Verdict:** ✅ Freeze v4 **real dense RAG (MiniLM) ko same T4, same corpus par NLL, latency, throughput, storage sab me beat karta hai** (lekin build time me RAG jaldi); ⚠️ absolute gain small (+0.010 NLL), scope **external memory only**, single model/dataset/seed set, RAG retrieval baselines top-1/top-4 tak.

**Files:** `scripts/` (5), `results/` (10 files incl. `freeze_v4_K64_r4_e2_b2048.pt` 1.1 MB, records `.npz`), `EXP22_REPORT.md`.

---

### 5.13 Exp23 — Defreeze Proxy: Frozen Slices Grow Into Active Params (`exp23_defreeze/`)

**Version:** Defreeze v1 proxy (v4 mechanism validation). **Source:** `EXP23_REPORT.md`, `results/s11_defreeze_synth_seed0.json`, `s11_defreeze_natural_seed0.json`, logs.

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `s11_defreeze.py` | SmolLM2-360M (T4) par 8 **frozen slice adapters** (synthetic: rank 16, `2×r×D` = **30,720 params/slice**; natural: rank 8 = **15,360 params/slice**); initially 0 active; first selection par **one-time defrost** (slice active + gate/router; context-mixed windows); synthetic (novel facts) aur natural (fresh FineWeb-Edu slices) dono evaluate; baseline, oracle slice id, centroid router, wrong/random slice, dense RAG top-1/top-4 | Defreeze proxy: "frozen slices → active" measurable NLL + active-param accounting + defrost latency |

**Key results (single seed 0):**

| Setting | Arm | NLL | Gain | Win rate |
|---|---|---:|---:|---:|
| **Synthetic** (rank 16, 15,360 params/slice) | Base | 0.894874 | — | — |
| | **Defreeze (oracle slice id)** | **0.661522** | **+0.233352** CI [+0.216965,+0.249263] | 0.9922 |
| | Defreeze (centroid router, acc 0.574) | 0.817427 | +0.077446 | 0.5898 |
| | Wrong-slice adapter | 0.994842 | −0.099969 | 0.0938 |
| | Dense RAG top-1 | 0.854973 | +0.039900 | 0.5820 |
| | Dense RAG top-4 | 0.780864 | +0.114010 | 0.7305 |
| **Natural** (rank 8, 15,360 params/slice) | Base | 2.797304 | — | — |
| | Oracle slice id | 2.790423 | **+0.006881** | 0.5664 |
| | Centroid router (acc 0.180) | 2.788996 | +0.008307 | 0.6055 |
| | Wrong-slice adapter | 2.789283 | **+0.008021** | 0.5664 |
| | Random-slice adapter | 2.790858 | +0.006445 | 0.5625 |
| | Dense RAG top-1 | 2.821676 | −0.024372 | 0.3438 |

- **Active params:** 361,821,120 → synthetic 362,066,880 **+245,760 (+0.068%)**; natural → 361,944,000 **+122,880 (+0.034%)** (8 slices × respective slice params).
- **Defrost latency:** synthetic 8 slices in 4.06–4.19 s (total 32.95 s + 2.38 s centroids); natural 13.26–14.27 s/slice (total 110.04 s + 2.03 s centroids). Defrost first hit queries: 84, 50, 132, 253, 166, 207, 23, 123.
- **Router:** centroid router sirf **57.4%** synthetic slice accuracy (contexts mix multiple facts) aur **18.0%** natural.

**Verdict:** ✅ Mechanism works: oracle slice id ke saath synthetic facts par defrost bade gain (+0.233 NLL) deta hai, wrong/random slice nuksaan karte hain → slices **strongly slice-specific**; dense RAG top-4 (+0.114) oracle se kam. ❌ Natural IID slices me koi specificity nahi (oracle +0.0069 ≈ wrong +0.0080 ≈ random +0.0064); router weak; single seed.

**Files:** `scripts/` (1), `results/` (6 files, 0.82 MB), `EXP23_REPORT.md`.

---

### 5.14 Exp24 — Internal Freeze v5: Slices Inside the Base Model (`exp24_internal_freeze/`)

**Version:** **Internal Freeze v5** — adapters model ke andar (hidden layers 8,12,16,20,23) + LM-embedding gate/router + lazy one-time defrost. **Source:** `EXP24_REPORT.md`, `results/` (14 files, incl. `s12_full_seed0_state.pt` 11.5 MB).

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `if_lib.py` | Model helpers: internal residual **LoRA slices** (model ke andar, hidden layers par; Qwen2.5-0.5B-Instruct), batched generation, embeddings | v5 core helpers |
| `if_data.py` | Data: synthetic novel facts + known QA (Exp24 synthetic suite + retention) | Data |
| `if_eval.py` | Gate / metric / retrieval helpers (AUROC, balanced accuracy, best threshold, retrieval) | Eval helpers |
| `s12_internal_freeze.py` | **Main Exp24 experiment:** frozen base + 8 internal slices (rank-32 knowledge / rank-16 skill adapters) at layers 8,12,16,20,23; zero params active initially; **LM-embedding gate** (query → embedding → gate/router chooses slice; `confidence_only`, `l12_mean`, `l12_last` etc.); first selection par **lazy one-time defrost** (slice train + activate); eval oracle/router/gate, active params, removal check | **v5 upgrade:** external memory → **internal** adapters; gate input = LM embeddings; lazy defrost |
| `s12b_shared.py` | Shared-weight sequential baseline: ek hi internal adapter sequentially sab slices par train (catastrophic forgetting control) | Baseline |
| `s13_lib.py` | Stage-2 helpers: real QA (TriviaQA), reasoning (GSM8K), coding (MBPP / HumanEval) task runner helpers | Stage-2 helpers |
| `s13_tasks.py` | Stage-2 task runners: QA gate, math, code, routing, retention | Task runners |
| `s13_production_evals.py` | **Production-style evals** on Qwen2.5-0.5B-Instruct (T4): base vs adapter vs RAG top-2; TriviaQA, GSM8K, MBPP, HumanEval; latency | Production eval |

**Key results (Qwen2.5-0.5B-Instruct, T4, single seed):**
- **Synthetic suite:** oracle/router **96/96** vs base **1/96**; gate **100/100**; router AUROC **100%** (`l12_last` 0.917); active params **+2,293,760 (+0.464%)**; removal check: base restored **12/12 identical**.
- **Production / real tasks:**

| Task | Base | Internal adapter | RAG top-2 |
|---|---|---|---|
| TriviaQA | 29/200 | — | gate: `confidence_only` AUROC **0.757**, best-thr balanced acc 0.762 |
| GSM8K | 30.0% | **33.8%** | **36.3%** |
| MBPP | 14.3% | **20.0%** | **28.6%** (p=0.019) |
| HumanEval | 31.4% | **11.4% (negative transfer)** | — |

- 3-way router `l12_mean` **100%** (synthetic routing); per-query latency **121.4 ms** vs RAG **119.5 ms** (koi latency win nahi).

**Verdict:** ✅ Synthetic proxy strong (oracle 96/96, gate 100%, active +0.464%, clean removal); ❌ real tasks par adapter gains chhote/harsh: GSM8K +3.8 pts, MBPP +5.7 pts (RAG +14.3), HumanEval −20 pts negative transfer; real-QA gate modest (AUROC 0.757); RAG reasoning/coding me mostly better/tie; single 0.5B model, single seed, no per-query latency win.

**Files:** `scripts/` (8), `results/` (14 files, 13.92 MB), `EXP24_REPORT.md`.

---

### 5.15 Exp25 — Idle-Time Defrost on Internal Freeze (`exp25_idle_defrost/`)

**Version:** Internal Freeze v5 + **idle-time background defrost** (latency-free training). **Source:** `EXP25_REPORT.md`, `results/` (3 files + `adapters/` 8).

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `s14_idle_defrost.py` | **Main Exp25:** Exp24 internal slices par (Qwen2.5-0.5B-Instruct, T4) — (1) embedding-only fast gate path, (2) `IdleDefrostWorker` background thread jo query serve hote hue slice train karta hai (preemptible micro-batches), (3) interference test: slice-0 defrost ke dauraan queries serve karke latency compare, (4) 7 remaining slices idle-time defrost + post-defrost accuracy, (5) 5-arm latency protocol (base, freeze_fast, MiniLM GPU/CPU RAG, internal-vec RAG) + forced-32-token control | **v5+ upgrade:** heavy adapter defrost ko idle time me shift karna; gate ko embedding-only banana |
| `s14_idle_lib.py` | Helpers: `embed_in_mean_fast` embedding-only Freeze gate path; `SliceTrainer` micro-batch trainer; `IdleDefrostWorker` preemptible worker thread | Core mechanics |
| `if_data.py` | Exp24 data helpers (copied) | Shared |
| `if_eval.py` | Exp24 eval/gate/metric helpers (copied) | Shared |
| `if_lib.py` | Exp24 internal residual LoRA slice/model helpers (copied) | Shared |

**Key results:**
- **Gate equivalence:** embedding-only fast gate vs full `if_lib` gate → max abs diff **1.49e-8** ✅.
- **Micro-step:** 69–76 ms typical (per epoch: batch 2 → 69.7–79.3 ms train/89.3–117.0 eval; batch 8 → 69.2–72.2 ms / 74.1–81.3 ms).
- **Interference test:** slice-0 defrost 480 examples, 12 epochs, 720 micro-batches, 55.64 s; probe latency **106.86 ms (control) vs 96.01 ms (during active defrost)** → latency badhni nahi chahiye thi (difference −10.8 ms measurement noise); queries serve hote rahe ✅.
- **Full idle defrost:** 8 slices total **439.7 s** (each 51.7–66.1 s; 5760 micro-batches, chunk mean 71.3 ms, p95 92.8 ms, max 164.4 ms); active params 494,032,768 → 496,326,528 (**+2,293,760 = +0.46429%**); base SHA unchanged; removal check 12/12.
- **Post-defrost accuracy:** oracle-route + adapter **96/96 = 100%**; end-to-end gate+router+adapter **96/96** (base 1/96); gate+router synthetic 100%.
- **Latency table (mean ms, single query):** base **174.7**; `freeze_fast` **128.94**; `rag_minilm_gpu_top4` **125.71**; `rag_minilm_cpu_top4` **136.61**; `rag_internal_vec_top4` **120.1**.
- **Forced-32-token control:** freeze **1033.9 ms** sabse slow (base 938.1, MiniLM-GPU 988.3) → apparent gain early-EOS se aata tha, real speedup nahi.

**Verdict:** ✅ Idle-time defrost **mechanically sound**: queries serve hote hue slices train hote hain, latency spike nahi, 96/96 post-defrost, active +0.464%. ❌ **"RAG se faster" achieve nahi hua** — internal-vec RAG (120.1 ms) freeze_fast (128.9 ms) se faster; forced 32 tokens me freeze slowest; MiniLM-GPU RAG se bhi +3.2 ms slower.

**Files:** `scripts/` (5), `results/` (3 JSON/npz + `adapters/` 8 × ~1.1 MB), `EXP25_REPORT.md`.

---

### 5.16 Exp26 — Topic-Slot Freeze on Raw FineWeb-Edu (`exp26_slot_freeze/`)

**Version:** Topic-Slot Freeze (per-topic slot adapters + sentence index; **no QA pairs**). **Source:** `EXP26_REPORT.md`, `results/` (`slot_results`, `s15_stress`, `train_stats/` 16 files, `adapters/` 16 files).

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `s15_slot_freeze.py` | **Main Exp26:** Qwen2.5-0.5B-Instruct par raw FineWeb-Edu se 10,000 docs (10M tokens skip ke baad), 16 KMeans topic slots, 63,320 sentences (URL provenance ke saath); per-slot **rank-32 adapter = 57,344 params** + per-slot sentence hybrid retrieval index (dense MiniLM + TF-IDF, top-4); baseline = base / MiniLM-RAG top-4; eval held-out NLL (per-slot), 160-question MC cloze, live numeric gate 128 probes, latency | **No-QA internalization attempt:** raw prose se per-slot adapters + retrieval; "RAG-fallback-free Freeze" test |
| `s15_slot_lib.py` | Helpers: topic-slot Freeze on raw text (no QA pairs), slot sentence index, hybrid retrieval, slot adapter train/eval | Core helpers |
| `s15_stress.py` | Auxiliary stress test: retrieval + MC cloze accuracy under degraded queries (typos, truncation, short queries etc.) | Robustness test |
| `if_data.py` | Exp24 shared data helpers | Shared |
| `if_eval.py` | Exp24 shared eval helpers | Shared |
| `if_lib.py` | Exp24 internal LoRA helpers | Shared |

**Key results:**
- **Held-out NLL:** base **2.83313** → slot-adapter (oracle) **2.83490** → gain **−0.00178 (worse)**; slots 5 positive / 11 negative.
- **MC cloze (n=160):**

| Arm | Correct | Acc |
|---|---:|---:|
| base_plain | 80 | 50.00% |
| adapter_oracle | 82 | 51.25% |
| adapter_routed | 82 | 51.25% |
| adapter_wrong_slot | 83 | 51.88% |
| RAG MiniLM top-4 | 147 | 91.88% |
| slot hybrid RAG top-4 | 148 | **92.50%** |
| slot hybrid top-4 + routed adapter | 149 | **93.13%** |

- **Live numeric gate (128 probes):** base draft unsupported 29.69%; adapter_routed_draft 26.56%; adapter + live token gate **7.03% acc / 18.75% unsupported**; verified repair 10.94% / 12.50%; hedge **0%**; gate active on sirf **7/128** probes, 91 tokens blocked, 1 bypass.
- **Latency:** base_plain **184.7 ms**; slot_full (hybrid top-4 + routed adapter) **188.2 ms**; rag_minilm_top4 **170.5 ms**.

**Verdict:** ❌ **"Production-grade RAG-fallback-free Freeze" NOT achieved.** Adapters se NLL/cloze me koi khaas gain nahi (gain retrieval-injected prompt se aata hai: 92.5–93.1% MC); gate 7/128 par active; repair se unsupported claims girti hain par accuracy barely badhti; retrieval latency bhi MiniLM-RAG se slow. Research prototype only.

**Files:** `scripts/` (6), `results/` (8 files incl. `adapters/` 16, `train_stats/` 16), `EXP26_REPORT.md`.

---

### 5.17 Exp27 — All-Slices-Active 0.51B (`exp27_active_all_slices/`)

**Version:** Internal Freeze v5 ka extreme: **saare slices always ON** (`mode='sum'`), no router. **Source:** `EXP27_REPORT.md`, `results/` (`all_active_results.json`, adapters 2 × ~64 MB).

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `s16_active_all.py` | **Main Exp27:** Qwen2.5-0.5B-Instruct (base 494,032,768) + 8 adapters rank **224** at 5 layers → per slice `5×2×224×896 = 2,007,040` params; 8 slices = **16,056,320** extra (+3.2501%); total active **510,089,088 (0.5101B)**; do arms: **joint** (sab adapters ek saath all-active train, mixed slice data) aur **separate-then-sum** (har adapter alag train, inference par sum); eval held-out novel facts 96, known QA 104, FineWeb-Edu held-out NLL; base immutability check; timing | All-active "absolute internalization" stress test |
| `bench_lr.py` | Adapter LR micro-benchmark (sweep) | Benchmark helper |
| `bench_step.py` | Per-step timing benchmark | Benchmark helper |
| `timing_check.py` | Clean interleaved timing: frozen base vs all-active sum (joint adapters), warmed up | Timing control |
| `if_data.py`, `if_eval.py`, `if_lib.py` | Exp24 shared helpers (data, eval, internal LoRA) | Shared |

**Key results (joint all-active arm):**

| Metric | Base | Joint all-active | Separate-then-sum |
|---|---|---|---|
| Added params (all active) | 0 | 16,056,320 | 16,056,320 |
| Total active params | 494,032,768 | **510,089,088** | 510,089,088 |
| Held-out novel facts (n=96) | 1 (1.04%) | **82 (85.42%)** | **0 (0.00%)** |
| Known QA (n=104) | 82 | **1** | 0 |
| FineWeb-Edu held-out NLL | 3.16625 | **18.29644 (+15.13)** | 9.65405 |
| Adapter state | — | 64,250,883 B | 64,251,141 B |
| Per-epoch train time | — | 46.9–48.4 s (~0.10 s/step) | — |
| Train loss | — | 1.177 → 0.1057 (first batch 3.6033 → final 0.0050) | — |
| Per-slice oracle (alone) | — | **15/96** | — |

- **Timing:** base **25.56 ms/q** vs all-active sum **17.69 ms/q** — ye speedup claim **nahi** hai, kyunki all-active arm early EOS deta hai (kam tokens generate karta hai); same-output comparison nahi.
- **Base immutability:** base SHA-256 unchanged; saare 16,056,320 params adapter state me.
- **Independent training:** har slice alag train hone par clean fit (480 pairs, 12 epochs, 56.8–59.1 s, loss 2.24–4.30 → ~0.0001; 96/96 oracle) — Exp24 reproduce at 7× rank; par **sum karne par 0/96** (separate arm) → adapters co-adapt kiye bina kaam nahi karte.

**Verdict:** ❌ Joint all-active ne 82/96 novel facts internalize kar liye **bina router**, par **catastrophic forgetting**: known QA 82 → 1/104, general FineWeb-Edu NLL 3.17 → 18.30, train loss 1.177 → 0.1057 (overfit). Separate-then-sum bilkul fail (0/96). Blocker: **stability / preservation** (KL/replay/early stopping) — Exp28 (not included) me ye open follow-up hai.

**Files:** `scripts/` (7), `results/` (7 files, 122.6 MB incl. adapters), `EXP27_REPORT.md`.

---

### 5.18 Exp32 — Progressive-Freeze 11M Anthracite LM (`exp32_progressive_freeze/`)

**Version:** **Progressive-Freeze** — naya 11.02M-param `pf_11m` model + 8 Freeze slices, defrost schedule ke saath end-to-end train. **Source:** `EXP32_REPORT.md`, `PLAN.md`, `results/train.json`, `results/eval*.json`, `ckpts/`.

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `exp32_core.py` | Anthracite Frontier (Exp31) core: `FrontierLM` / `ProgressiveFrontierLM` (value_residual, short_conv k=4, RMSNorm, RoPE, SwiGLU, tied emb; d_model 320, 5 heads, 4 layers, d_ff 816, seq 128, vocab 16,418), `FreezeSlices` (8 rank-48 residual LoRA adapters, per layer A 48×320 + B 320×48; B zero-init = identity), AnthraOpt v2 optimizer helpers, ICL/eval helpers | **Progressive-Freeze architecture** (11M scale) |
| `freeze_builder.py` | 50M-token Freeze knowledge corpus assemble karta hai: subagent-authored JSONL validate, dedupe (2,893 raw → **2,880 unique**), 4% items per-domain held-out, cycle/wrap into exact token budgets, tokenize (`freeze_train.bin` 100 MB int32 = exactly 50,000,000 tokens; `val_freeze.bin` 80,000 tokens; `freeze_meta.json`, `freeze_facts.tsv`, `freeze_preview.txt`) | Data builder (knowledge corpus) |
| `knowledge_data.py` | Curated world-knowledge facts + procedural problems definitions/checks (used by builder) | Data source |
| `build_exp32_data.py` | Mixed LM corpus builder: `train.bin` 255M tokens (freeze 76M, FineWeb-Edu 64M, FineMath 20M, OpenWebMath 13M, CodeParrot 26M, TinyStories 20M, synth arith 14M, reasoning 12M, code 10M) + `val.bin`; parts `data/parts/train_part0..4.bin` | Mixed corpus builder |
| `synth_sources.py` | 8-source BPE corpus builder (vocab 16,384) for Frontier data (arith/reasoning/code/etc.) | Synthetic source builder |
| `train_exp32.py` | **Trainer:** `pf_11m` on T4, 18,750 steps × 16,000 tokens = **300,000,000 tokens**; input 85% uniform + 15% controlled-ICL; AnthraOpt v2 (ortho side lr 0.02, muon_wd 0.01, Adam side lr 0.006, ns_steps 5, cosine 2% warmup, min_lr_frac 0.05, clip 1.0, fp16 GradScaler); defrost steps **1500, 2812, 4125, 5625, 7125, 8750, 10500, 12375** (24M…198M tokens); checkpoints + defrost events log | **Progressive defrost schedule training** |
| `eval_exp32.py` | Eval suite: 8-source held-out NLL, controlled ICL, arithmetic, reasoning, format, curated facts, code, GSM8K; post-train final-ckpt eval | Eval |
| `test20_exp32.py` | Acceptance test: 20 world-knowledge prompts on GPU (maths, science, physics, ...) | Acceptance test |

**Architecture / params:** Active base **10,034,116**; frozen **983,040** = 8 slices × 122,880 (per slice: per-layer A `48×320` + B `320×48`); total **11,017,156**.

**Key results (Colab T4, 2026-12-23):**
- **Training:** 300M tokens, 18,750 steps; final train-time macro held-out NLL **2.15982** (from **9.76985** init); post-train eval final lean ckpt (`pf11m_300m_final.pt`, 44.1 MB, SHA-256 `e9ab6ef7c29fd39710ec9b4b4235c9ff2413f2ee830a4a7db5325a37e2939cb2`) → macro held-out NLL **2.14603** (9 sources).
- **All 8 defrost events fired** as scheduled; defrost events transient grad-norm spikes (~27,000 tak) dete hain par training recover karti hai.
- **Defrost schedule:** event # → step → tokens: 1→1500→24M, 2→2812→45M, 3→4125→66M, 4→5625→90M, 5→7125→114M, 6→8750→140M, 7→10500→168M, 8→12375→198M.
- **Final eval (all slices active):** Controlled ICL k=8 **1.000** (unseen-query control 0.015 vs chance 0.031); curated seen-fact recall **96.0%** (192/200, per-domain 88–100%); held-out facts **1.7%** (2/117, no generalization to unseen facts); arithmetic **30.3%** (linear 80%, percent 100%, div 28%, mul 4%, add/sub/missing 0%); multi-step reasoning **73.0%** (many 100%, linear2 60%, shop 28.6%, boxes 23.5%); format end-token rate **90.6%**; executable code **0/10**; GSM8K **1%**.

**Verdict:** ✅ Solid **tiny knowledge/QA + format model** aur progressive-freeze schedule trainable end-to-end prove hua; ❌ general assistant / code / math solver nahi; held-out facts par generalize nahi; Colab session pehle mid-run died, re-run karna pada.

**Files:** `scripts/` (8), `data_src/` (4 JSONL), `data/` (16 files, 585 MB), `ckpts/` (14 files, 647 MB: final, lean, last 105 MB, backup_lean_5625, step1875…18750), `results/` (6 files), `EXP32_REPORT.md`, `PLAN.md`.

---

### 5.19 Exp35 — Knowledge-Freeze (KB) Slices on `soup_12` (`exp35_freeze_kb/`)

**Version:** **KB Freeze** — pf_11m (`soup_12`) + 8 domain KB slices (~1M params) + auto-defrost demo. **Source:** `EXP35_REPORT.md`, `eval_kb.json`, `auto_defrost_demo.json`, `kb_cpu_pilot_train.json`, `kb_meta.json`, `ckpts/`.

| Script | Kya karta hai | Version / Upgrade |
|---|---|---|
| `freeze_kb.py` | `KBProgressiveLM` = `ProgressiveFrontierLM` + `FreezeKBSlices`: 8 slices, `KB_RANKS=[49,49,49,49,49,49,49,48]` × 2560 → **1,000,960 params**; slice map `0=science, 1=india, 2=geography, 3=history, 4=maths, 5=safety, 6=general, 7=reserve`; B zero-init; `defrost(k)` sirf slice k activate karta hai, `freeze_slice(k)` grads band, `trained` flag | **KB domain-slice architecture** |
| `kb_sources.py` | KB data sources: curated JSONL + procedural maths + templated tables (countries, periodic table, India states/UT, safety, etc.) | Data source |
| `build_kb_data.py` | KB corpus builder: **exactly 50,000,000 tokens across 7 domain slices** (budgets: science 9M, india 6M, geography 8M, history 3M, maths 20M, safety 2M, general 2M; sum 50M), 350,000 val tokens; `<\|user\|>...<\|assistant\|>...<\|end|>` format, short Q/A answers (~4–5 tokens); `data/kb_<domain>.bin`, `val_kb_<domain>.bin`, `kb_all.bin` (100 MB), `kb_meta.json`, `eval_qa.jsonl` (141 held-out) | Data builder |
| `train_kb_pilot.py` | **CPU pilot:** `pf_11m` (`soup_12`) par 1M frozen KB slices attach karke self-router + slices train karta hai; pilot me ~**2.6M / 50M tokens (~5%)**, ~**56 min** CPU; checkpoint `ckpts/kb_cpu_pilot_final.pt` (recommended), `kb_cpu_pilot_router.pt`; base weights untouched (diff == 0) | CPU pilot (full `--tokens 50000000` script bhi hai) |
| `eval_kb.py` | Base `soup_12.pt` vs `kb_cpu_pilot_final.pt`: 381 items (141 curated held-out + 240 fresh procedural maths), strict exact-match / `fact_correct`, router accuracy, safety binary accuracy, per-domain breakdown | Eval |
| `auto_defrost_demo.py` | Demo: model query ko KB slice par route karta hai; agar slice untrained (frozen) hai to **auto-defrost** → us domain ke shard par 10 steps train → re-freeze → answer | Auto-defrost behaviour demo |
| `ask_kb.py` | KB model se Hinglish/Hindi questions ka batch poochho (interactive/utility script) | Inference CLI |
| `exp32_core.py` | Exp32 core (FrontierLM, optimizer, helpers) — copy | Shared |
| `_bench_kb.py` | Timing/benchmark helper for KB path | Benchmark helper |

**Key results:**
- **Params:** base `soup_12` 11,017,156; KB slices 1,000,960; total **12,018,116**; `requires_grad=False`, `active=False` initially; identity delta == 0 before training; base weights unchanged after training (diff == 0).
- **Router self-routing:** test acc **0.95** (science 0.87, india 0.64, geography 0.93, history 0.88, maths 0.99, safety 0.96, general 0.80); eval acc **0.924** (381 items; maths 0.99, safety 0.96, science 0.87, history 0.88, general 0.80, geography 0.72, india 0.64).
- **Safety binary accuracy:** base **0.10** → KB **0.20**.
- **Training:** CPU pilot ~2.6M/50M tokens (~5%), ~56 min; val NLL bahut gira (domain distribution fit hui), par **strict exact-match QA: base 7.35% → KB 1.57% (regressed)** — 1M params se 50M tokens losslessly store nahi hote (~50× repetition); slices 6 (general) aur 7 (reserve) **untrained**.
- **Auto-defrost demo:** har untrained slice par fire hua; ~10 steps ke baad kuch answers correct ho gaye (newton, Tokyo, Au, Atlantic Ocean, 12), baaki garbled; `kb_trained_after = [T,T,T,T,T,T,T,F]`.

**Verdict:** ⚠️ **Pilot only** — architecture, router (0.95), auto-defrost demo aur safety gain sab kaam karte hain, par exact QA pilot me regress hui; GPU/full-50M training pending. Recommended future run: `train_kb_pilot.py --tokens 50000000` GPU par.

**Files:** `scripts/` (9), `ckpts/` (`kb_cpu_pilot_final.pt` 48.1 MB recommended + `kb_auto_demo.pt` 48.1 MB), `kb_cpu_pilot_router.pt` (11 KB, top-level), `data/tokenizer.json` (1.1 MB — original repo me `kb_*.bin` corpus files save nahi the, wo `build_kb_data.py` se regenerate hote hain), `data_src/` (6 curated JSONL), `results/` (empty; JSON outputs top-level me hain: `eval_kb.json`, `auto_defrost_demo.json`, `kb_cpu_pilot_train.json`, `kb_meta.json`), `EXP35_REPORT.md`.

---

### Quick cross-experiment script count check

| Location | Scripts |
|---|---:|
| `root/` | 6 |
| `experiments/exp1_alphabet` | 1 |
| `experiments/exp2_webtext` | 1 |
| `experiments/exp3_capitals` | 1 |
| `experiments/extra` | 1 |
| `experiments/exp4_defreeze` | 4 |
| `experiments/exp5_fineweb` | 7 |
| `experiments/exp6_scale` | 18 |
| `experiments/exp7_ratio` | 7 |
| `experiments/exp10_anthracite11` | 2 |
| `experiments/exp12_final` | 1 |
| `experiments/exp14_scale` | 7 |
| `experiments/exp22_freeze_v4` | 5 |
| `experiments/exp23_defreeze` | 1 |
| `experiments/exp24_internal_freeze` | 8 |
| `experiments/exp25_idle_defrost` | 5 |
| `experiments/exp26_slot_freeze` | 6 |
| `experiments/exp27_active_all_slices` | 7 |
| `experiments/exp32_progressive_freeze` | 8 |
| `experiments/exp35_freeze_kb` | 9 |
| **Total** | **105** |

---

## 6. Version / Upgrade Timeline

| Generation | Naam | Exp | Architecture / Mechanism | Kya upgrade hua (previous se) | Result / Verdict |
|---|---|---|---|---|---|
| G1 | Freeze v1 (toy) | Exp1, Exp2, Exp3, Extra, `kaggle_notebook.py` | External KV memory (keys model ke forward-pass hidden state se, values token embeddings), gate = sigmoid similarity, correction **LM head ke baad logit space me** (`logit_freeze=True, tie_weights=False`) | v1 tied-weight hidden-state blend fail (CE ne target row maar di) → v2 logit correction; Exp3 me `<MASK>` placeholder curriculum + delta value `emb[target] − emb[placeholder]` + scale 20 + sim threshold 0.75 | Exp1 ✅, Exp2 ❌ null, Exp3 ✅ **3/3**, Extra (scripts only) |
| G2 | Growable / Defreeze v0 | Exp4 | BASE (200 tokens par trained) + 35 **frozen rank-8 residual MLP slices** + cosine vector index + entropy gate; first use par slice **defreeze** → active params grow | Knowledge ko **trainable slices** me daala (v1 me sirf fixed embeddings the); active params inference par badhte hain; router "I don't know" (entropy) se decide karta hai | 100K 3/3 ✅, 1M 2/3 ⚠️ (gen criterion miss); retrieval exact-match only |
| G3 | Freeze v2 | Exp5 | 100M-token corpus → spherical k-means **K=64** → **uint8 codes** (8.003 bits/token) + 64 rank-8 residual experts + HGB router (6 candidates) | 1400-token toy se **100M tokens**; vector-quantized compressed index; per-cluster experts; RAG comparison (toy TF-IDF) | 14/14 ✅, RAG-vs-Freeze 8/8 ✅ (toy RAG; gen weak) |
| G4 | Freeze v3 | Exp6 (+ Exp7, Exp10, Exp12) | **2-stage residual VQ** (k1=64, k2=64) → 2-byte codes (14 bits); shared + per-cluster rank-8 LoRA slices; **GateMLP 36→32→5** over `{none, top-4}` features | Single-stage VQ → residual 2-stage; hand-calibrated/HGB router → learned neural gate; pre-registered criteria (C1–C10) + scaling laws + benchmarks | 5/11 ⚠️; gate gain 0.00%, oracle −1.10%; C8 vs toy TF-IDF only; Exp7 scaling me oracle unconverged; Exp10 FreezeGuard unproven; Exp12 disabled stub |
| G5 | Freeze @ Real Scale | Exp14 | Horizon-10M par 5M FineWeb-Edu freeze tokens, **K=128**, rank-8 | v3 gate ko chhod kar independent real-scale check (10M model, 5M tokens) | Base 3.7171 → freeze 3.7157 (+0.0014), oracle 3.7149, gate 61% oracle ✅ (gain tiny) |
| G6 | Freeze v4 | Exp22, Exp23 | SmolLM2-360M frozen base; 1M FineWeb-Edu tokens → 499,968 hidden vecs `h` + target; K=64 spherical k-means; **rank-4 residual slices** matched-context (2 epochs, batch 2048, ~54 s); **zero-param cosine nearest-centroid router**; dense MiniLM RAG baseline | Cluster router ko **training-free cosine centroid** banaya; slices ko token-lookup se **matched-context residual** banaya; proper **dense RAG** ke against head-to-head (NLL + latency + throughput + storage) | ✅ beats dense MiniLM RAG top-1 by **+0.048 NLL**, faster, smaller (2.21 MB vs 26 MB idx / 116.85 MB full), par RAG build faster (break-even 15.8k queries); gain small (+0.010 NLL) |
| G7 | Defreeze Proxy | Exp23 | 8 frozen slices; 0 active initially; first hit par **defrost** (active + trainable inference path) | "Frozen slices grow into active params" ko direct NLL + active-param accounting se prove kiya | Synthetic ✅ strong slice-specificity (oracle +0.233, wrong −0.100); natural ❌ no specificity; router 57.4%/18.0% weak |
| G8 | Internal Freeze v5 | Exp24 | Qwen2.5-0.5B-Instruct; adapters **model ke andar** hidden layers 8,12,16,20,23 (rank-32 knowledge + rank-16 skill); **LM-embedding gate/router**; lazy one-time defrost; zero params active initially | External memory/index → **internal LoRA slices**; gate input = LM embeddings; defrost inference ke waqt; production evals (TriviaQA, GSM8K, MBPP, HumanEval) + 3-way router | Synthetic ✅ 96/96, gate 100/100, active +0.464%, removal 12/12; real: QA gate AUROC 0.757, GSM8K +3.8, MBPP +5.7 (RAG 28.6%), HumanEval **−20 pts**, RAG mostly better; latency 121.4 vs 119.5 ms |
| G9 | Idle-Time Defrost | Exp25 | v5 + `embed_in_mean_fast` embedding-only gate path; `SliceTrainer` micro-batch; **`IdleDefrostWorker`** background thread (preemptible) | Defrost cost ko query latency se hata kar **idle time / background** me shift kiya; gate fast path (max diff 1.49e-8) | ✅ Mechanically sound: 439.7 s me 8 slices, queries serve hote rahe, post 96/96, +0.464%; ❌ "RAG se faster" nahi (freeze 128.94 vs internal RAG 120.1 ms; forced-32 me freeze 1033.9 slowest) |
| G10 | Topic-Slot Freeze | Exp26 | Raw FineWeb-Edu (no QA pairs), 16 KMeans topic slots, per-slot rank-32 adapter (57,344 params) + slot sentence **hybrid retrieval index** (dense+TF-IDF top-4) | QA pairs ke bina raw text se internalization attempt; retrieval-augmented slot evidence prompt ke saath | ❌ Adapter NLL −0.00178 (worse); MC cloze 50→51.25% (adapter) vs 91.88% MiniLM-RAG / 92.5% slot-RAG / 93.13% slot-RAG+adapter; live gate 7/128 active; repair 10.94% acc / 12.50% unsupported; latency 188.2 vs RAG 170.5 ms → **no RAG-free Freeze** |
| G11 | All-Slices-Active 0.51B | Exp27 | Qwen2.5-0.5B + 8 adapters rank 224 (2,007,040 params/slice; total +16,056,320; active 510,089,088), always-on `sum`; joint vs separate-then-sum | Router hata kar **sab slices always active** — kya model bina routing ke sab facts internalize kar sakta hai? | Joint: held-out facts 82/96 (85.42%) par known QA 82→1/104, FineWeb NLL 3.166→18.296, train loss 1.177→0.1057 → **catastrophic forgetting**; separate-then-sum 0/96; single-slice oracle 15/96; timing 25.56→17.69 ms (early EOS, speedup nahi) |
| G12 | Progressive-Freeze 11M | Exp32 | Naya `pf_11m`: `ProgressiveFrontierLM` (10,034,116 active) + 8 rank-48 `FreezeSlices` (983,040 frozen; total 11,017,156); 50M freeze knowledge (2,880 curated Q/A items, 17 domains) + 255M mixed; 300M input, 18,750 steps; **defrost schedule** 8 events (1500→12375) | Scratch-built 11M model jisme Freeze slices **progressive schedule** se defrost hote hain (24M…198M tokens); AnthraOpt v2; controlled ICL + mixed corpus | ✅ Macro held-out NLL 9.76985 → 2.15982 (final ckpt eval 2.14603); ICL k=8 1.000; seen recall 96.0%; arithmetic 30.3%, reasoning 73.0%, format 90.6%; ❌ held-out facts 1.7%, code 0/10, GSM8K 1% |
| G13 | Knowledge-Freeze (KB) | Exp35 | `soup_12` (pf_11m) + `FreezeKBSlices` 8 domain slices, 1,000,960 params (ranks 49/48), 50M tokens 7 domains (exact budgets), self-router, auto-defrost on untrained slice | Domain-partitioned **KB slices** (science/india/geography/history/maths/safety/general/reserve) + **auto-defrost** demo (route → untrained slice → 10-step train → answer) | Pilot (~2.6M/50M, ~56 min CPU): router 0.95 test / 0.924 eval ✅; safety 0.10→0.20; ❌ strict QA 7.35%→1.57% regressed; slices 6–7 untrained; full 50M GPU run pending |

**Upgrade pattern ek line me:** v1 fixed embeddings → v2 trainable slices (defreeze) → v3 compressed VQ index at 100M scale → v4 learned/2-stage VQ + gate (routing fail) → real-scale check (tiny gain) → v5 matched-context slices + zero-param dense-RAG-beating v4 → defrost proxy → internal slices + embedding router → idle-time defrost → raw-text topic slots (fail) → all-active forgetting test (fail) → scratch progressive-freeze 11M (knowledge/QA strong, reasoning/code weak) → domain KB slices + auto-defrost (pilot QA regressed).

---

## 7. Negative / Failed / Rejected Results (Honesty Section)

Inhe README me positive result ki tarah quote **mat** karo:

| Kya | Kahan | Result |
|---|---|---|
| Exp2 Freeze v1 on synthetic web text | `exp2_webtext` | Freeze recall ~0% (sirf seed1 1/20), gate ~0.5 chance, in-text facts 0% — language model hi fit nahi hua |
| Exp4 1M seed 0 generation | `exp4_defreeze` | 76.6% < 80% pre-registered criterion → 1M = 2/3 PASS (criterion relax nahi kiya) |
| Exp6 Freeze v3 gate/oracle | `exp6_scale` | Gate gain **0.00%**, oracle gain **−1.10%**; 5/11 criteria; C8 ka RAG baseline toy TF-IDF hai (Exp12 caveat) |
| Exp7 Freeze scaling | `exp7_ratio` | 80 steps me adapters unconverged → oracle ~0%; `freeze_scale_results.json` empty (`{"checkpoint":"v3_nano_10M","results":{}}`); LAMBADA 0% |
| Exp10 FreezeGuard | `exp10_anthracite11` | Sirf scripts; koi recorded gain nahi |
| Exp12 `freeze_speed_test.py` | `exp12_final` | Disabled flawed stub (`SystemExit(1)`); **koi data nahi** |
| Exp22 rejected probes | `exp22_freeze_v4` | kNN-LM, VQ logit-bias, rank-16 adapter reject; batch 512 + 3 epochs diverge; RAG build time faster; single-query break-even 15.8k queries |
| Exp23 natural slices | `exp23_defreeze` | Natural IID par oracle (+0.0069) ≈ wrong-slice (+0.0080) ≈ random (+0.0064) → **no slice specificity**; router 18.0% natural / 57.4% synthetic; single seed |
| Exp24 production evals | `exp24_internal_freeze` | HumanEval 31.4% → **11.4%**; real-QA gate AUROC 0.757; GSM8K adapter +3.8 vs RAG +6.3; MBPP adapter +5.7 vs RAG +14.3; latency 121.4 vs RAG 119.5 ms |
| Exp25 latency claim | `exp25_idle_defrost` | "faster than RAG" **not achieved**: freeze_fast 128.94 ms vs internal-vec RAG 120.1 ms, MiniLM-GPU 125.71 ms; forced-32-token me freeze 1033.9 ms slowest (early-EOS artifact) |
| Exp26 slot Freeze | `exp26_slot_freeze` | Held-out NLL worse (−0.00178); adapter MC cloze 51.25% ≈ chance; gains retrieval prompt se (92.5–93.13%); live gate only 7/128 active; no-RAG-fallback Freeze **not achieved** |
| Exp27 all-active | `exp27_active_all_slices` | Known QA 82→1/104; FineWeb-Edu NLL 3.166→18.296 (+15.13); separate-then-sum 0/96; train loss collapse 1.177→0.1057; timing not a speedup |
| Exp32 weak spots | `exp32_progressive_freeze` | Held-out facts 1.7% (2/117); executable code 0/10; GSM8K 1%; maths add/sub/missing 0%, mul 4%, div 28%; Colab session mid-run died (re-run) |
| Exp35 KB pilot | `exp35_freeze_kb` | Strict exact-match QA base 7.35% → KB 1.57% (regressed); slices 6–7 untrained; only ~5% corpus trained (CPU); safety 0.10→0.20 modest; auto-defrost 10 steps se sirf kuch answers sahi |

---

## 8. Key Results Files Index

| Experiment | Key files (Freez ke andar relative path) | Kya hai |
|---|---|---|
| Exp3 | `experiments/exp3_capitals/results/exp3_capitals_results.json` | 3 seeds full metrics + controls + verdicts |
| Exp4 | `experiments/exp4_defreeze/results/exp4_100k_results.json`, `exp4_1m_results.json`, `plots_exp4.png`, `checkpoints_100k/`, `checkpoints_1m/` | Router/oracle/controls/generation results + checkpoints |
| Exp5 | `experiments/exp5_fineweb/results/results.json`, `rag_compare_results.json`, `freeze_meta.json`, `codes.npy` (100 MB), `centroids.pt`, `experts.pt`, `base_model.pt`, `router_models.pkl`, `manifest_sha256.json`, `plots_exp5.png`, `plots_rag_compare.png`, `eval/*.npz` | 14 criteria, RAG comparison, memory artifacts, eval logits/NLL |
| Exp6 | `experiments/exp6_scale/results/criteria_results.json`, `freeze_eval/freeze_eval_results.json`, `freeze_nano/freeze_meta.json`, `rag/rag_results.json`, `scaling/scaling_results.json`, `scaling/scaling_fit.png`, `bench/*/bench_results.json`, logs; `EXP6_FINAL_REPORT.md` | Criteria C1–C10, gate eval, RAG, scaling fit, benchmarks |
| Exp7 | `experiments/exp7_ratio/results/ratio_study/ratio_results.json`, `freeze_scale/freeze_scale_results.json`, `bench/*/…`; `EXP7_FINAL_REPORT.md` | Ratio study, (empty) freeze scale, bench |
| Exp14 | `experiments/exp14_scale/results/freeze_result.json`, `results/freeze.log`, `EXP14_REPORT.md`, `SMART_TRAINING_METHOD.md` | Horizon-10M freeze result + logs |
| Exp22 | `experiments/exp22_freeze_v4/results/s8_freeze_v4_v4_K64_r4_e2_b2048.json`, `…_seed1.json`, `s9_speed_v4.json`, `s10_sweep.json`, `p1_knn_probe.json`, `p2_diag.json`, `p2_knn_fullD.json`, `freeze_v4_K64_r4_e2_b2048.pt`, `*_records.npz`; `EXP22_REPORT.md` | Main v4 result, speed, sweep, probes |
| Exp23 | `experiments/exp23_defreeze/results/s11_defreeze_synth_seed0.json`, `s11_defreeze_natural_seed0.json`, `*_records.npz`, logs; `EXP23_REPORT.md` | Defreeze proxy synthetic + natural |
| Exp24 | `experiments/exp24_internal_freeze/results/` (14 files, incl. `s12_full_seed0_state.pt` 11.5 MB, adapters); `EXP24_REPORT.md` | Synthetic, gate, production evals |
| Exp25 | `experiments/exp25_idle_defrost/results/` (3 files + `adapters/` 8); `EXP25_REPORT.md` | Idle defrost timing/accuracy/adapters |
| Exp26 | `experiments/exp26_slot_freeze/results/` (8 files + `adapters/` 16 + `train_stats/` 16); `EXP26_REPORT.md` | Slot NLL, cloze, live gate, latency |
| Exp27 | `experiments/exp27_active_all_slices/results/` (7 files, 2 adapters ~64 MB each); `EXP27_REPORT.md` | All-active joint/separate evals |
| Exp32 | `experiments/exp32_progressive_freeze/results/` (6 files), `ckpts/pf11m_300m_final.pt` (44.1 MB, SHA `e9ab6ef7…`), `ckpts/pf11m_300m_last.pt` (105 MB resume), step checkpoints; `EXP32_REPORT.md`, `PLAN.md` | Final model, defrost events, eval results |
| Exp35 | `experiments/exp35_freeze_kb/eval_kb.json`, `auto_defrost_demo.json`, `kb_cpu_pilot_train.json`, `kb_meta.json`, `kb_cpu_pilot_router.pt`, `ckpts/kb_cpu_pilot_final.pt`, `ckpts/kb_auto_demo.pt`; `EXP35_REPORT.md` | Pilot eval, auto-defrost demo, router, recommended ckpt |
| Root | `root/freeze_data.json`, `root/finetune_data_meta.json`, `root/finetune_data_*.bin` | 1344 facts + fine-tune dataset |

---

## 9. Kaise Run Karein (Reproduce)

> **Zaroori baat:** `Freez/` ek **copy/snapshot** hai. Original scripts project ke doosre modules par depend karte hain jo is folder me nahi hain:
> - `anthracite` / `anthracite.model` (root scripts `freeze_core.py`, `finetune_*` ke liye; base `release/anthracite-15m-base`)
> - `anthracite_core.py` (Exp1–3, Extra)
> - T4/Colab GPU + `datasets`, `tokenizers`, `scikit-learn`, `sentence-transformers`/MiniLM (Exp5, 6, 14, 22–27, 32, 35)
>
> Isliye **run karne ke liye original project root (`C:\Users\I\OpenAnthracite`) se chalao** (original `experiments/` abhi bhi wahi hai), ya `Freez/experiments/...` ko wapas `experiments/` me copy karke wahi commands use karo. Paths hard-coded `C:\Users\I\OpenAnthracite\...` hain.

### Root scripts (local CPU, 15M base)

```powershell
cd C:\Users\I\OpenAnthracite
python build_freeze_data.py          # freeze_data.json (1344 facts) — already built
python build_finetune_data.py        # finetune_data_* + meta — already built
python finetune_with_freeze.py --base-model release\anthracite-15m-base --device cpu
# ya CPU-optimized:
python finetune_cpu_optimized.py --base-model release\anthracite-15m-base --device cpu
```

### Exp1–4 (local CPU)

```powershell
$env:PYTHONUTF8=1
python experiments\exp1_alphabet\exp1_run.py
python experiments\exp2_webtext\exp2_run.py
python experiments\exp3_capitals\exp3_run.py          # ~3 x 250 s, JSON -> experiments\exp3_capitals\results\
python experiments\extra\extra_experiments.py
python experiments\exp4_defreeze\make_data.py          # data + tokenizer
python -u experiments\exp4_defreeze\exp4_run.py 100k   # ~7 min, 3 seeds
python -u experiments\exp4_defreeze\exp4_run.py 1m     # ~14 min, 3 seeds
python experiments\exp4_defreeze\plot_exp4.py
```

### Exp5, 6, 7, 14 (Colab T4)

```bash
# Exp5 (Colab T4): stages data/train/freeze/eval/rag/plots — README §9 dekho
python exp5_run.py all
# Exp6 (Colab T4): exp6_train/exp6_freeze/exp6_gate/exp6_rag/exp6_finalize etc. — EXP6_FINAL_REPORT.md
python exp6_train.py --config v3_nano --data ... --tokens ...
python exp6_freeze.py ...
python exp6_gate.py ...
python exp6_finalize.py ...
# Exp7
python exp7_master.py
# Exp14
python run_master.py        # ya run_complete.py (Part A + Part B)
```

### Exp22–27 (Colab T4, transformers + Qwen2.5-0.5B-Instruct / SmolLM2-360M)

```bash
python scripts/s8_freeze_v4.py        # Exp22 main
python scripts/s9_speed_bench.py      # Exp22 speed
python scripts/s11_defreeze.py        # Exp23
python scripts/s12_internal_freeze.py # Exp24 part 1
python scripts/s13_production_evals.py # Exp24 part 2
python scripts/s14_idle_defrost.py    # Exp25
python scripts/s15_slot_freeze.py     # Exp26
python scripts/s16_active_all.py      # Exp27
```

### Exp32, Exp35 (Colab T4 / CPU)

```bash
python scripts/build_exp32_data.py && python scripts/train_exp32.py && python scripts/eval_exp32.py   # Exp32 (T4)
python scripts/build_kb_data.py        # 50M KB corpus (data/kb_*.bin)
python scripts/train_kb_pilot.py       # CPU pilot (~56 min) / GPU full --tokens 50000000
python scripts/eval_kb.py && python scripts/auto_defrost_demo.py && python scripts/ask_kb.py
```

> Exact CLI flags har script ke `argparse` me hain; upar ke commands illustrative hain. GPU scripts Colab-specific paths (`/content/...`) use kar sakte hain — run se pehle script ke top me paths/config check karo.

---

## 10. Related Lekin Include Nahi Kiye Gaye Experiments

Ye experiments Freeze family se **jude hain** (unke models/results Freeze experiments me use hote hain) par khud freeze-focused nahi the, isliye `Freez/` me copy nahi kiye. Original repo me waise hi available hain:

| Experiment | Original path | Relation | Kyun include nahi |
|---|---|---|---|
| Exp28 Proof Campaign | `experiments/exp28_proof_campaign/` | Isme **U4 "Freeze all-active preservation"** (KL/replay) ek open follow-up ke roop me record hua, par test nahi hua | Freeze-specific run nahi tha; koi result nahi |
| Exp31 Frontier | `experiments/exp31_frontier/` | `FrontierLM` / `AnthraOpt` backbone ka precursor; `exp32_core.py` isi se aaya | Backbone research, freeze nahi; Exp32 ka `exp32_core.py` copy me hai |
| Exp33 Reward Post-Training | `experiments/exp33_reward_posttraining/` | `pf_11m` par reward-based post-training (DPO/GRPO/RFT type), ~126 MB ckpts | Freeze-specific nahi |
| Exp34 Math Upgrade | `experiments/exp34_math_upgrade/` | `pf_11m` par math SFT + model soup; recommended `soup_12.pt`; **Exp35 ka base** `soup_12` isi se hai (~545 MB ckpts) | Math upgrade hai, Freeze nahi; Exp35 isko base ki tarah use karta hai |

---

## 11. Manifest & Verification

- `MANIFEST.sha256.txt` — har file ka **SHA-256 + size + relative path** (README.md bhi included; manifest khud ko chhod kar). Format: `<sha256>\t<bytes>\t<relative-path>`.
- Total copied: **406 files (~3.07 GB / 2.99 GiB)** + `README.md` + `MANIFEST.sha256.txt`.
- Verify (PowerShell):

```powershell
cd C:\Users\I\OpenAnthracite\Freez
Get-Content MANIFEST.sha256.txt | ForEach-Object {
  $h,$s,$p = $_ -split "`t",3
  $f = Get-Item $p
  $ok = ($f.Length -eq [int64]$s) -and ((Get-FileHash $p -Algorithm SHA256).Hash -eq $h)
  if (-not $ok) { "MISMATCH: $p" }
}
"Verification complete"
```

- Original source se comparison: `Freez\experiments\<exp>` ka content size original `experiments\<exp>` (minus `__pycache__`, `.venv`) se match kiya gaya tha; kuch bhi edit nahi kiya gaya (sirf copy).

---

## 12. Glossary

| Term | Matlab |
|---|---|
| **Freeze** | Frozen parameter memory — base weights freeze, knowledge chhote slices/vectors me store hota hai |
| **Slice** | Ek chhota adapter (LoRA pair ya residual MLP) jo ek knowledge/topic chunk ko represent karta hai; `n_slices` = kitne slices |
| **Gate / Router** | Query dekh kar decide karta hai ki kaunsa slice use karna hai (ya koi nahi = `none`); v2 me HGB/tuned router, v3 me GateMLP, v4 me zero-param cosine centroid, v5 me LM-embedding gate |
| **Defrost / Defreeze** | Frozen slice ko active/trainable banana (one-time, lazy, ya background idle-time); active params badh jaate hain |
| **Codes / VQ** | Vector quantization — cluster centroid ka index (uint8/2-byte); 8.003 bits/token = 100M tokens 100 MB me |
| **Spherical k-means** | Cosine similarity based k-means (L2-normalized vectors par) |
| **Oracle** | Perfect routing/slice id (upper bound); real router isse compare hota hai |
| **NLL** | Negative log-likelihood (lower better); Gain = base NLL − method NLL (positive = better) |
| **RAG top-k** | Retrieval-Augmented Generation — top-k docs prompt me prepend karke LM chalana; top-1/top-4 variants |
| **ICL** | In-Context Learning (few-shot examples prompt me) |
| **Active / Frozen params** | Active = currently model me contributing parameters; frozen = stored but off until defrosted |
| **Catastrophic forgetting** | Naye data par overfit ho kar purani general ability/known QA kho dena (Exp27) |
| **Toy TF-IDF RAG** | Exp5/Exp6 ka sparse unigram retrieval baseline — modern dense embedding RAG nahi; isliye "beats RAG" claims ko caveat ke saath padho |
| **pf_11m** | Exp32 ka 11.02M Progressive-Freeze Anthracite LM (`ProgressiveFrontierLM` + `FreezeSlices`) |
| **KB** | Knowledge-Freeze (Exp35) — domain-wise KB slices `soup_12` par |

---

**Last updated:** 2026-12-25 · **Source of truth:** original reports (`EXP*_REPORT.md`), result JSONs, aur root `README.md` / `ARCHITECTURE_DECISIONS.md`. Is README me koi bhi number report se invent nahi kiya gaya; jahan data original repo me missing tha (Exp1 results JSON, Extra results JSON) wahan saaf likha gaya hai.
