# Versions and release selection

This project went through several designs, not all of which worked. This page explains what the "stable release" label means, why **Freeze v4 (Experiment 22)** was selected, and why newer experiments are not automatically more stable.

## 1. What is marked stable

| Field | Value |
|---|---|
| Release name | **Freeze v4** |
| Release tag | `freeze-v4.0` |
| Source experiment | Experiment 22 (`experiments/exp22_freeze_v4`) |
| Checkpoint | [`experiments/exp22_freeze_v4/results/freeze_v4_K64_r4_e2_b2048.pt`](../experiments/exp22_freeze_v4/results/freeze_v4_K64_r4_e2_b2048.pt) (1,109,649 bytes) |
| Configuration | 64 spherical k-means centroids; rank-4 residual slices; 2 epochs; batch 2048 |
| Base model | `HuggingFaceTB/SmolLM2-360M` (frozen) |
| Adapter parameters | 491,520 (plus 61,440 centroid floats) |
| Stored footprint | 2.212 MB fp32; 1.106 MB fp16 |
| Primary report | [`EXP22_REPORT.md`](../experiments/exp22_freeze_v4/EXP22_REPORT.md) |

### Why v4 is the stable release

Selection was based on evidence completeness, not on version number or novelty:

1. **Two Freeze seeds on the held-out test set.** Seed 0 gains +0.010050 NLL (95% CI [+0.008978, +0.011181]); seed 1 gains +0.009234 (CI [+0.008145, +0.010392]).
2. **A strong, same-GPU baseline.** Dense `all-MiniLM-L6-v2` RAG top-1/top-4, an equal-budget control, a random-chunk control, and per-example retrieval overlap diagnostics all ran on the same Tesla T4.
3. **Mechanism controls.** Random routing and shuffled routing are both slightly negative, so the gain is attributable to the trained, routed slices.
4. **All measured dimensions are reported together.** Accuracy, latency, batch throughput, storage, and build time are in one report, including the dimension where RAG wins.
5. **The checkpoint and results are present.** The checkpoint is small enough to publish, and the JSON outputs include per-window records.

### What "stable" does and does not mean

- **Does:** the result was reproduced across two seeds, passed its own controls, and is documented completely enough to audit and re-run.
- **Does not:** mean production-ready, universal, or large in effect. The NLL gain is +0.010 (about 1.0% perplexity reduction). The test covers one base model, one corpus slice, one dense RAG configuration, and next-token NLL rather than answer correctness.
- **Does not:** mean "newest". Exp32 and Exp35 are newer and are not marked stable.

## 2. Version lineage

| Line | Experiments included here | What it stores | Status |
|---|---|---|---|
| Logit-freeze prototype | Exp01, Exp02, Exp03 | Frozen value vectors used as a post-head logit correction | Exp01 passes at scale 10; Exp02 null; Exp03 passes 3/3 |
| Growable v0 | Exp04 | 35 low-rank expert MLP slices; active params grow when defrosted | 100K base 3/3 PASS; 1M base 2/3 PASS |
| Freeze v2 | Exp05 | 100M-token VQ code memory (8.003 bits/token) | 14/14 pre-registered criteria; 8/8 vs toy TF-IDF RAG; caveat: baseline is sparse TF-IDF |
| Freeze v3 | Exp06 | Two-stage residual VQ + GateMLP | 5/11 criteria; routing gain 0.00%; not promoted |
| Scaling study | Exp07 | Chinchilla-ratio and Freeze-scale studies | Ratio study useful; Freeze at tiny scale not proven |
| FreezeGuard | Exp10 | Balanced k-means / contrastive gate scripts | Scripts only; no recorded result |
| Real-scale Freeze | Exp14 | Freeze gate on `Horizon-10M` | First real-scale proof; +0.0014 NLL; gate captures 61% of oracle |
| **Freeze v4** | **Exp22**, controls/probes in the same folder | **K=64 centroids + rank-4 residual slices, zero-parameter router** | **Stable release** |
| Defreeze proxy | Exp23 | Same v4-style slices, simulated defrosting | Mechanism works on slice-specific data; router weak; not a full defrost test |
| Internal Freeze | Exp24, Exp25, Exp26, Exp27 | Residual LoRA slices inside Qwen2.5-0.5B | Mixed; strong synthetic proof, weak real-task gains, forgetting when all slices are active |
| Progressive-Freeze | Exp32 | `pf_11m` 11M model with 8 defrosted slices | Research model; narrow scope; not stable |
| Knowledge-Freeze (KB) | Exp35 | 8 KB slices on `soup_12` | CPU pilot only; QA regression; not stable |

Note on names: the Exp01-03 script headers call their architecture "v2 logit-freeze". That is an early prototype-era label and is not the same as Freeze v2 (Exp05). From Exp05 onward, version numbers follow the experiment reports (v2, v3, v4).

## 3. Why newer work is not marked stable

### Experiment 32 - Progressive-Freeze `pf_11m`

- Trained an 11.02M-parameter model from scratch on 300M tokens with 8 slices defrosted on a fixed schedule.
- Strong narrow results: macro held-out NLL fell from 9.76985 to 2.15982; curated seen-fact recall 96.0% (192/200); multi-step reasoning probe 73.0%; format end-token 90.6%.
- Clear limits: held-out fact recall 1.7% (2/117), arithmetic probe 30.3%, executable code 0/10, GSM8K 1%.
- The model is a tiny knowledge/QA model, not a general assistant or code/math solver. Its gain does not transfer to Freeze v4's external-memory claim, so it is not the stable checkpoint.

### Experiment 35 - Knowledge-Freeze (KB)

- Adds 1,000,960 frozen parameters as 8 slices to the 11M `soup_12` base.
- The CPU pilot trained only about 2.6M of the 50M-token corpus (about 5%); two slices (general and reserve) were never trained.
- Validation NLL improved, but strict exact-match QA **regressed** from 7.35% to 1.57%.
- Router accuracy was 0.924 on 381 eval queries (test accuracy reported as 0.95 in the report).
- The auto-defrost demo proves the route -> defrost -> train -> answer loop works mechanically; many answers remained wrong after 10 steps.
- This is a useful pilot and a documented negative result on QA, not a stable release.

### Experiments 24-27 - Internal Freeze

- Exp24 moves slices inside Qwen2.5-0.5B: strong on synthetic fictional facts (96/96 unknowns correct after defrost), but the real-world unknown gate is only AUROC 0.757 (confidence-only), and task results are mixed. RAG top-2 worked examples beat the internal code adapter on MBPP (+14.3 pts vs +5.7 pts), and the code adapter loses 20 pts on HumanEval.
- Exp25 shows idle-time defrost works mechanically (96/96 post-defrost) but is **not faster** than the tested RAG variants (Freeze 128.9 ms vs internal-vector RAG 120.1 ms).
- Exp26's topic-slot design slightly worsens held-out NLL (2.8349 vs 2.8331) and does not establish internalised raw-text knowledge.
- Exp27 shows that keeping all 8 slices always active causes catastrophic forgetting: known QA falls from 82/104 to 1/104 and FineWeb NLL rises by +15.13. This is an important warning, not a candidate release.

### Why not include other checkpoints

- The curated `Freez/` archive held large training artifacts for several experiments (about 3.07 GB in total). Those were excluded to keep the repository reviewable and within GitHub limits.
- `soup_12.pt` (Exp34 base checkpoint, about 65 MB) is referenced by the Exp35 report but is not a Freeze v4 release artifact. It is not included.
- The only checkpoint published in this repository is the stable Freeze v4 checkpoint. All other included artifacts are source code, reports, logs, JSON results, small proof arrays, plots, and the original full-archive manifest.

## 4. Release notes: Freeze v4.0

**Added**

- Stable Freeze v4 checkpoint (`freeze_v4_K64_r4_e2_b2048.pt`, 1.06 MiB).
- Full Exp22 report, scripts, result JSONs, and per-window `.npz` records.
- Architecture, RAG-vs-Freez analysis, experiment index, versions, proof policy, and reproducibility notes in English.
- Generated ant/lion cover metaphor, architecture diagram, and results chart.
- Complete SHA-256 manifest for every uploaded file.

**Verified evidence**

- Held-out NLL 2.704275 vs base 2.714325 (+0.010050), seed 1 +0.009234.
- Freeze v4 vs dense RAG top-1: +0.048205 NLL, single-query 40.642 ms vs 47.757 ms, batch-8 153.13 vs 91.67 qps, storage 2.212 MB vs 26.000 MB index / 116.850 MB full system.
- RAG builds faster: about 14.7 s vs about 126.9 s.

**Known limits**

- One base model, one 1M-token corpus slice, one held-out slice, one RAG configuration.
- Absolute NLL gain is small.
- Routing, long-term retention with always-active slices, and exact-answer accuracy remain open problems.
- Build time favours RAG.

**Not included in this release**

- Large token shards, optimizer checkpoints, evaluation caches, and the local `.venv`.
- `soup_12.pt` and other base-model checkpoints from newer lines.
- No open-source license file; see the repository README and `CITATION.cff`.
