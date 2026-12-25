# Freez

### Frozen parameter memory for small language models

**A research artifact on adding knowledge to a language model without retraining the base weights.**

[![Stable release](https://img.shields.io/badge/stable%20release-Freeze%20v4%20(Exp22)-D97706?style=flat-square)](#stable-release-freeze-v4)
[![Evidence](https://img.shields.io/badge/evidence-20%20experiment%20folders-1F2A37?style=flat-square)](#repository-map)
[![Scope](https://img.shields.io/badge/scope-research%20prototype%2C%20not%20a%20general%20assistant-B45309?style=flat-square)](#honest-limitations)

![RAG as a small ant facing Freez as a lion](assets/freez-vs-rag-ant-and-lion.png)

*Symbolic cover image: RAG is the ant; Freez is the lion. See the [fact check below](#the-ant-and-the-lion--a-fact-check) before reading anything into the scale.*

---

## What is Freez?

Freez is a **frozen parameter memory** mechanism. The base language model stays fixed. New domain knowledge is written into small, separate **slice adapters** (LoRA-style residual matrices). A **router** decides which slice a query needs. A slice can remain frozen, be **defrosted** for training, and then be re-frozen. In the growable variant, active parameters increase only when a slice is defrosted.

```text
frozen base LM  ->  hidden state  ->  router / gate  ->  one or more frozen slices
                                                 |
                                                 +--> small residual added before LM head
```

Freez is **not** a new foundation model, and this repository is **not** a general-purpose assistant release. It is a reproducible line of small-scale experiments, including failed and mixed results.

**Start here:** [Architecture in one picture](#architecture-in-one-picture) | [RAG vs Freez: measured results](docs/rag-vs-freez.md) | [Stable release](#stable-release-freeze-v4) | [Experiment index](docs/experiments.md) | [Proof and verification](docs/proofs-and-verification.md)

---

## Headline result: Freeze v4 vs dense RAG

Experiment 22 compares **Freeze v4** with a real dense embedding RAG baseline (`sentence-transformers/all-MiniLM-L6-v2`, top-1 and top-4) on the **same Tesla T4**, the same corpus, and the same held-out scoring windows. The base model is `SmolLM2-360M`; the corpus is 1M tokens of FineWeb-Edu.

| Metric (lower is better except gains) | Base LM | Dense RAG top-1 | **Freeze v4** | What it means |
|---|---:|---:|---:|---|
| Held-out NLL | 2.7143 | 2.7525 | **2.7043** | Freeze is the only method that improves on base |
| NLL gain vs base | - | -0.0382 | **+0.0101** | Freeze seed 0; seed 1 gain is +0.0092 |
| Perplexity | 15.094 | 15.682 | **14.944** | A 1.0% reduction from base |
| Single-query latency | 39.61 ms | 47.76 ms | **40.64 ms** | Freeze is 17.5% faster than RAG top-1 |
| Batch-8 throughput | 151.33 qps | 91.67 qps | **153.13 qps** | Freeze is 1.67x faster than RAG top-1 |
| Stored memory (fp32) | - | 26.00 MB index | **2.21 MB** | Freeze is 11.8x smaller than the RAG index |
| Full RAG system | - | 116.85 MB | **2.21 MB** | Index plus the 90.85 MB MiniLM embedder |
| One-time build time | - | **14.7 s** | 126.9 s | **RAG wins this metric by about 8.6x** |

![Measured comparison charts](assets/freez-v4-vs-rag-results.svg)

**Plain-language reading:** in this benchmark Freeze v4 is **more accurate, faster per query, and much smaller in memory** than the dense RAG setup. The accuracy gain is real but small in absolute terms (+0.010 NLL), and it is a next-token likelihood result on one model, one corpus, and one RAG baseline. The only clear RAG win here is **build time**.

The full argument, confidence intervals, controls, and caveats are in **[docs/rag-vs-freez.md](docs/rag-vs-freez.md)**.

---

## The ant and the lion: a fact check

The project brief asked for RAG to be drawn as a small ant because RAG uses very little storage, and for Freez to be drawn as a lion. The illustration follows that request symbolically. **The measured storage numbers say the opposite for this benchmark:**

| | RAG (the ant) | Freez (the lion) |
|---|---|---|
| Role in the image | Small, simple, easy to rebuild | Large capability, protected memory |
| Measured held-out NLL | 2.7525 | **2.7043** |
| Single-query latency | 47.76 ms | **40.64 ms** |
| Stored memory | 26.00 MB index; 116.85 MB full system | **2.21 MB** |
| Build time | **14.7 s** | 126.9 s |
| Update model | Re-index or append chunks | Write a new slice; base stays frozen |

**Where the ant really wins:** RAG builds roughly **8-9x faster**, is simpler to update when documents change, and remains useful for retrieval-heavy reasoning and coding tasks in the larger-model experiments (Exp24). RAG also does not need per-domain adapter training. The ant is not weak; it is a different engineering trade-off.

**Where the lion really wins:** at sustained serving scale on this benchmark, Freez is smaller, faster, and more accurate, and its one-time build cost is amortised after roughly **15.8k single queries** (about 8k-32k queries depending on batching and RAG variant).

> Do not cite the ant/lion image as a to-scale storage chart. Cite the table and [docs/rag-vs-freez.md](docs/rag-vs-freez.md).

---

## Architecture in one picture

![Freez architecture diagram](assets/freez-architecture.svg)

1. **Frozen base LM** produces a hidden state `h`. Base weights do not change during slice training.
2. **Router / gate** scores the available slices. Freeze v4 uses a zero-parameter cosine nearest-centroid router.
3. **Frozen slices** are small residual adapters. Their `B` matrices start at zero, so every new slice is an identity at initialization.
4. **Selected residual** is combined with the frozen model stream before the LM head.
5. **Lifecycle:** train only the selected slice on domain data -> re-freeze -> route future queries. An untrained slice can be defrosted on demand.

A longer explanation, including what changed between versions and what is actually proven, is in **[docs/architecture.md](docs/architecture.md)**.

---

## Stable release: Freeze v4

**Stable designation:** Freeze v4, Experiment 22. It is the Freeze mechanism with the strongest complete proof package: two seeds, same-GPU dense RAG baseline, controls, latency, throughput, storage, and all result JSONs.

| Item | Value |
|---|---|
| Release tag | `freeze-v4.0` |
| Checkpoint | [`experiments/exp22_freeze_v4/results/freeze_v4_K64_r4_e2_b2048.pt`](experiments/exp22_freeze_v4/results/freeze_v4_K64_r4_e2_b2048.pt) (1.06 MB) |
| Config | `K=64` spherical k-means clusters, rank-4 residual slices, 2 epochs, batch 2048 |
| Base model | `HuggingFaceTB/SmolLM2-360M` |
| Adapter parameters | 491,520 |
| Stored footprint | 2.212 MB fp32; 1.106 MB fp16 |
| Primary proof | [`EXP22_REPORT.md`](experiments/exp22_freeze_v4/EXP22_REPORT.md) |
| Raw results | [`results/`](experiments/exp22_freeze_v4/results) and [`s9_speed_v4.json`](experiments/exp22_freeze_v4/results/s9_speed_v4.json) |
| Related mechanism proof | [Exp23 defreeze proxy](experiments/exp23_defreeze/EXP23_REPORT.md) |

**Why this version is marked stable:** it has a clean, repeated, statistically supported head-to-head win over a modern dense RAG baseline. **Why "stable" is limited:** the absolute NLL gain is small (+0.010), the RAG baseline is measured on seed 0, and the mechanism is an external readout in this release. It is stable as a research artifact, not as a production assistant.

### What is in this repository

- All curated **scripts, reports, result JSONs, logs, and small proof arrays** for the Freeze-family experiments in `Freez/`.
- The **stable Freeze v4 checkpoint** and its complete reporting.
- The first **A-to-Y alphabet experiment** (Exp01), where `Z` is generated only when it exists in Freeze memory.
- Later research results (Exp23-Exp35) as **evidence**, including negative and mixed results. They are not all promoted to stable.
- This English documentation, diagrams, and verification manifests.

### What is not in Git

The source folder is about **3.07 GB**. GitHub rejects files over 100 MB and recommends repositories stay under 1 GB. The uploaded set is therefore a **roughly 14 MB curated evidence repository**: all text, source code, reports, result JSONs, plots, small proof arrays, and the single stable Freeze v4 checkpoint (1.06 MiB). Excluded are multi-hundred-megabyte token shards, evaluation arrays, other training checkpoints, and the offline `.venv`. The original `Freez/` folder and its full `MANIFEST.sha256.txt` remain the complete local archive. See [docs/proofs-and-verification.md](docs/proofs-and-verification.md) for the exact inclusion policy, translations, and hashes.

---

## First experiment: A to Y, predict Z

Experiment 01 is the cleanest demonstration of the core claim: a token can be produced because it is stored in Freeze memory, not because the base model learned it.

- Training sequences use letters **A-Y**; **Z is fully held out** from normal training.
- `Z` is written into Freeze memory as a frozen value and applied as a post-head logit correction.
- At freeze scale `10.0`, the model assigns **P(Z) = 0.9779** and generates `Z` as its top token.
- At scales `1.0`, `2.0`, and `5.0`, `Z` is not generated. This is a controlled scale-dependent result, not a universal one.

| Freeze scale | P(Z) | Greedy Z generated? |
|---:|---:|---|
| 1.0 | 0.0004 | No |
| 2.0 | 0.0015 | No |
| 5.0 | 0.1035 | No |
| **10.0** | **0.9779** | **Yes** |

Sources: [`exp01_alphabet/exp1_run.py`](experiments/exp01_alphabet/exp1_run.py), [`exp01_alphabet/config.json`](experiments/exp01_alphabet/config.json), and [`evidence/exp01_alphabet_scale_demo_results.json`](evidence/exp01_alphabet_scale_demo_results.json).

---

## Experiment highlights

| Exp | Freeze version / role | Main result | Verdict |
|---|---|---|---|
| Exp01 | Early logit-freeze prototype | A-Y training; Z generated only when stored in Freeze; P(Z)=97.8% at scale 10 | Pass at scale 10 |
| Exp02 | Early logit-freeze on synthetic web text | Freeze recall near 0%; gate near chance (~0.51) | Null / fail |
| Exp03 | Logit-freeze + delta value and MASK placeholder | India -> NewDelhi only in Freeze; 3/3 seeds pass; controls correct | **Pass 3/3** |
| Exp04 | Growable / Defreeze v0 | Active parameters grow as residual slices are defrosted; 100K base 3/3 pass; 1M base 2/3 | Partial / pass |
| Exp05 | v2: 100M-token VQ memory | 14/14 pre-registered criteria; beats toy TF-IDF RAG 8/8 | Pass, with caveat |
| Exp06 | v3: residual VQ, GateMLP | 5/11 criteria; routing gain 0.00%; RAG baseline is toy TF-IDF | Mixed |
| Exp07 | Scaling + Freeze scaling | Chinchilla ratio study useful; Freeze at tiny scale not proven | Not proven |
| Exp10 | FreezeGuard | Balanced k-means and contrastive gate scripts only | No recorded result |
| Exp12 | Disabled speed test | Flawed estimate; script raises SystemExit(1) | Do not cite |
| Exp14 | Freeze at real scale | Horizon-10M: base NLL 3.7171 -> 3.7157 (+0.0014); gate captures 61% of oracle | First real-scale proof, tiny gain |
| **Exp22** | **v4: matched-context residual slices** | **Beats dense MiniLM RAG on NLL, latency, throughput, storage; two seeds** | **Stable release** |
| Exp23 | Defreeze proxy on v4 mechanism | Strong on synthetic slice-specific facts; natural IID slices show no specificity; weak router | Mechanism works, routing weak |
| Exp24 | Internal Freeze on Qwen2.5-0.5B | Synthetic oracle/router 96/96; real QA gate AUROC 0.757; HumanEval regresses; RAG often better | Mixed |
| Exp25 | Idle-time defrost worker | Mechanism works (96/96 after defrost); not faster than RAG latency | Mechanically sound |
| Exp26 | Topic-slot Freeze on raw web prose | Held-out NLL slightly worse (2.8349 vs 2.8331); cloze gains come from retrieval | Fail as internalised Freeze |
| Exp27 | All slices always active on 0.51B | Known QA collapses 82/96 -> 1/104; NLL +15.13 | Catastrophic forgetting |
| Exp32 | Progressive-Freeze `pf_11m` (11M) | 300M tokens; macro NLL 9.77 -> 2.160; seen-fact recall 96%; code 0/10; GSM8K 1% | Strong tiny QA proof, narrow scope |
| Exp35 | Knowledge-Freeze slices on `soup_12` | CPU pilot ~5% of 50M tokens; val NLL improves, strict QA regresses 7.35% -> 1.57% | Pilot only; not stable |

The complete table with per-experiment notes, outcomes, and source links is in **[docs/experiments.md](docs/experiments.md)**.

---

## Honest limitations

- **Small absolute gains where it works.** The stable Freeze v4 NLL improvement is +0.010. It is statistically supported but small.
- **Routing is the bottleneck.** The Internal Freeze and KB experiments show that selecting the right slice, and avoiding harmful active slices, is harder than storing the slice.
- **More parameters do not automatically mean more reliable recall.** Exp32 recalls seen authored facts at 96% but held-out facts at only 1.7%, gets 0/10 executable code, and scores 1% on GSM8K. Exp35's CPU pilot improves validation NLL but reduces strict QA accuracy.
- **RAG is not obsolete.** RAG builds faster, is easier to refresh, and in larger-model production-style evaluations (Exp24) often matches or beats internal Freeze adapters, especially for reasoning and code.
- **One benchmark is not a universal law.** Exp22 is one base model, one 1M-token corpus slice, one dense embedding baseline, next-token NLL, and a single RAG seed. The result should be replicated across corpora, models, and retrievers before broad claims are made.
- **Stable designation is a research judgement.** Exp35 is newer but explicitly a pilot with a QA regression; newer is not automatically more stable. See [docs/versions.md](docs/versions.md).

---

## Repository map

```text
Freez/
├── README.md
├── CITATION.cff
├── assets/
│   ├── freez-vs-rag-ant-and-lion.png
│   ├── freez-architecture.svg
│   └── freez-v4-vs-rag-results.svg
├── docs/
│   ├── architecture.md
│   ├── rag-vs-freez.md
│   ├── experiments.md
│   ├── versions.md
│   ├── proofs-and-verification.md
│   └── reproducibility.md
├── evidence/
│   ├── exp01_alphabet_scale_demo_results.json
│   ├── core_smoke_test_results.json
│   ├── original_freez_full_manifest.sha256.txt
│   ├── original_freez_readme_hinglish.md   # replaced, preserved verbatim
│   └── original_hinglish_reports/          # originals of the translated/edited reports
├── experiments/
│   ├── exp01_alphabet/            # A-to-Y -> Z proof
│   ├── exp02_webtext/
│   ├── exp03_capitals/
│   ├── exp04_defreeze/
│   ├── exp05_fineweb/             # v2, 100M-token VQ memory
│   ├── exp06_scale/               # v3
│   ├── exp07_ratio/
│   ├── exp10_anthracite11/
│   ├── exp12_final/
│   ├── exp14_scale/
│   ├── exp22_freeze_v4/           # STABLE RELEASE
│   ├── exp23_defreeze/
│   ├── exp24_internal_freeze/
│   ├── exp25_idle_defrost/
│   ├── exp26_slot_freeze/
│   ├── exp27_active_all_slices/
│   ├── exp32_progressive_freeze/
│   ├── exp35_freeze_kb/
│   ├── extra_ablations/
│   └── result_mirrors/
├── legacy/
│   └── freez-v1/                  # early on-demand LoRA scripts and data
└── MANIFEST.sha256.txt            # SHA-256 and byte size for every uploaded file
```

---

## Verify the evidence

Every uploaded file is listed in [`MANIFEST.sha256.txt`](MANIFEST.sha256.txt) with its SHA-256 digest and byte size. To verify after cloning:

```powershell
Get-Content MANIFEST.sha256.txt | ForEach-Object {
  $h, $s, $p = $_ -split "`t", 3
  $f = Get-Item -LiteralPath $p
  $ok = ($f.Length -eq [int64]$s) -and ((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash -eq $h)
  if (-not $ok) { "MISMATCH: $p" }
}
"Verification complete"
```

The original full-archive manifest is preserved at [`evidence/original_freez_full_manifest.sha256.txt`](evidence/original_freez_full_manifest.sha256.txt). See [docs/proofs-and-verification.md](docs/proofs-and-verification.md) for the inclusion policy and scope notes.

---

## Citation

If you reference this work, cite the repository and the specific experiment report. A machine-readable entry is provided in [`CITATION.cff`](CITATION.cff).

```text
Nebulix Labs. (2026). Freez: Frozen Parameter Memory for Small Language Models
(Research Artifact, Freeze v4). GitHub repository:
https://github.com/NebulixLabs/Freez
```

No license is granted by this repository unless a LICENSE file is added by the owner. The reports and third-party datasets referenced inside individual experiments may carry their own terms.
