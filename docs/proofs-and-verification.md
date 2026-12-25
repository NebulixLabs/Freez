# Proof, inclusion policy, and verification

This repository is a curated evidence package, not a mirror of every training artifact. This page records what was included, what was excluded and why, and how to verify every uploaded file.

## 1. Source archive vs published repository

The local source folder `Freez/` is about 3.0 GB. Its original `MANIFEST.sha256.txt` lists 407 files totalling 3,216,035,999 bytes (about 2.995 GiB; Windows reports the folder as about 3.07 GB due to allocation overhead). That manifest is preserved unchanged at [`evidence/original_freez_full_manifest.sha256.txt`](../evidence/original_freez_full_manifest.sha256.txt).

| | Files | Size |
|---|---:|---:|
| Original `Freez/` manifest (including its Hinglish README) | 407 | 3,067.05 MiB |
| Carried into this repository from the original archive | 305 | 13.31 MiB |
| Excluded from the original archive | 102 | 3,053.74 MiB |

The published repository is larger than the carried-over set because it adds authored documentation, three figures (two SVG diagrams and one generated cover image), `CITATION.cff`, the two workspace result summaries in `evidence/`, the preserved originals of translated files, and the SHA-256 manifest. The exact final file count and size are in [`MANIFEST.sha256.txt`](../MANIFEST.sha256.txt).

## 2. Inclusion rule

**Included from the original archive**

- All `.py` source files: 105 files, 1.43 MB.
- All experiment `.md` reports, plans, and design notes: 16 files (three translated to English; see section 5).
- All `.json`, `.jsonl`, `.log`, `.txt`, `.tsv`, and `.png` files in the experiment and legacy folders.
- All small proof arrays: every `.npz` file not exceeding 1 MiB (15 of 21 files).
- The four small `.bin` tokenizer arrays under `legacy/freez-v1/`.
- Exactly one checkpoint: the stable Freeze v4 checkpoint `freeze_v4_K64_r4_e2_b2048.pt` (1,109,649 bytes).
- The early root scripts under `legacy/freez-v1/`.

**Excluded from the original archive**

| Type | Excluded files | Approx. size | Reason |
|---|---:|---:|---|
| `.pt` checkpoints | 68 | 1,138.43 MiB | Large model/optimizer artifacts; only the stable Freeze v4 checkpoint is published |
| `.bin` training/token shards | 19 | 1,075.84 MiB | Multi-hundred-megabyte corpus and training binaries |
| `.npz` proof arrays over 1 MiB | 6 | 742.05 MiB | Per-window loss arrays and evaluation caches too large for a reviewable repo |
| `.npy` arrays | 7 | 96.39 MiB | Precomputed embedding / evaluation arrays |
| `.pkl` file | 1 | 0.95 MiB | Pickled training/evaluation cache |
| Original `README.md` (Hinglish) | 1 | 0.09 MiB | Replaced by the authored English README; original preserved in `evidence/` |

**Never included:** `.venv/`, `__pycache__/`, dataset downloads, optimizer state, Colab session files, and anything outside the curated `Freez/` folder and the two result summaries in `results/`.

**Why these limits**

- GitHub rejects individual files over 100 MB and warns on repositories over 1 GB. A 3 GB archive would not be a usable repository.
- The stable release is the checkpoint that matters; other checkpoints belong to experiments that are documented as mixed, pilot, or untested.
- All numbers can be checked from the retained JSON/log files without downloading large arrays.

## 3. Evidence map for the stable release

| Claim | Evidence file(s) |
|---|---|
| Stable checkpoint exists and loads | `experiments/exp22_freeze_v4/results/freeze_v4_K64_r4_e2_b2048.pt` (hash in manifest) |
| Seed-0 NLL, controls, RAG comparisons | `experiments/exp22_freeze_v4/results/s8_freeze_v4_v4_K64_r4_e2_b2048.json` + per-window `..._records.npz` |
| Seed-1 Freeze replication | `experiments/exp22_freeze_v4/results/s8_freeze_v4_v4_K64_r4_e2_b2048_seed1.json` + `..._records.npz` |
| Single-query latency, batch throughput, RAG component breakdown | `experiments/exp22_freeze_v4/results/s9_speed_v4.json` |
| Hyperparameter selection and rejected probes | `s10_sweep.json`, `p1_knn_probe.json`, `p2_diag.json`, `p2_knn_fullD.json` |
| Method description, protocol, caveats, limitations | `experiments/exp22_freeze_v4/EXP22_REPORT.md` |
| First alphabet proof (A-Y -> Z) | `evidence/exp01_alphabet_scale_demo_results.json`, `experiments/exp01_alphabet/exp1_run.py`, `config.json` |
| Smoke-test summary | `evidence/core_smoke_test_results.json` |

The reports explain the numbers; the JSON files are the machine-readable source. If a report and a JSON ever disagree, prefer the JSON and note the discrepancy.

## 4. What "proof" means here

- **Primary evidence:** result JSONs, run logs, per-window `.npz` records, and the checkpoint file.
- **Secondary evidence:** the Markdown reports, which summarise and interpret primary evidence.
- **Drawing:** the SVGs and the ant/lion PNG are explanatory visuals, not measurements. The only AI-generated image is `assets/freez-vs-rag-ant-and-lion.png` (generated with FLUX.2 Klein via the ngrok image tool). The SVG architecture and results diagrams were authored from the reports.
- **Not proof:** comments in source code, README badges, and design notes such as `SMART_TRAINING_METHOD.md`. Design notes describe intentions, not results.

## 5. Changes made to original documentation

Three original reports contained Hinglish prose and were translated to English, preserving all numbers and tables. A fourth report (Exp24) was already in English except for one Hinglish-quoted heading, which was translated. The originals are preserved here:

| Published file | Original preserved at | Change |
|---|---|---|
| `experiments/exp06_scale/EXP6_FINAL_REPORT.md` | `evidence/original_hinglish_reports/EXP6_FINAL_REPORT.original.md` | Full English translation |
| `experiments/exp07_ratio/EXP7_FINAL_REPORT.md` | `evidence/original_hinglish_reports/EXP7_FINAL_REPORT.original.md` | Full English translation |
| `experiments/exp14_scale/SMART_TRAINING_METHOD.md` | `evidence/original_hinglish_reports/SMART_TRAINING_METHOD.original.md` | One sentence translated; translation note added |
| `experiments/exp24_internal_freeze/EXP24_REPORT.md` | `evidence/original_hinglish_reports/EXP24_REPORT.original.md` | One quoted Hinglish heading translated |

- The original repository README (Hinglish) was replaced by the English [`README.md`](../README.md) and preserved at `evidence/original_freez_readme_hinglish.md`. Its relative links point to the original archive layout and may not resolve from `evidence/`.
- Original `.py`, `.json`, `.log`, `.txt`, `.tsv`, `.jsonl`, `.png`, `.npz`, and `.bin` files are unchanged from the archive. Some source comments and old log messages are still in Hinglish or refer to Colab paths such as `/content/...`; they are kept verbatim as evidence.
- Because three reports were translated (and one heading edited), their SHA-256 hashes differ from the original manifest. Their originals are included so both versions can be verified.
- Two result summaries not listed in the original `Freez/` manifest are added from the workspace `results/` folder: `evidence/exp01_alphabet_scale_demo_results.json` (the scale-demo output for Exp01) and `evidence/core_smoke_test_results.json`.

## 6. Manifest format and verification

Every file in this repository except `MANIFEST.sha256.txt` itself is listed there as:

```text
<sha256-hex>\t<byte-size>\t<relative/path>
```

**PowerShell (from the repository root):**

```powershell
Get-Content MANIFEST.sha256.txt | ForEach-Object {
  $h, $s, $p = $_ -split "`t", 3
  $f = Get-Item -LiteralPath $p
  $ok = ($f.Length -eq [int64]$s) -and ((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash -eq $h)
  if (-not $ok) { "MISMATCH: $p" }
}
"Verification complete"
```

**Python (from the repository root):**

```python
import hashlib, pathlib
bad = 0
for line in pathlib.Path("MANIFEST.sha256.txt").read_text(encoding="utf-8").splitlines():
    digest, size, rel = line.split("\t", 2)
    data = pathlib.Path(rel).read_bytes()
    if len(data) != int(size) or hashlib.sha256(data).hexdigest() != digest:
        print("MISMATCH:", rel)
        bad += 1
print("Verification complete" if not bad else f"{bad} mismatches")
```

## 7. Limits of this proof package

- Results were produced on Colab Tesla T4 GPUs (or CPU where stated) in earlier sessions; this repository packaging did not re-run training.
- Several scripts contain original Colab default paths and external dependencies (`anthracite_core`, `anthracite.model`, packages, model downloads). See [reproducibility.md](reproducibility.md).
- The original soft/int8 training data for Exp22 is not included; only the tokenized corpus file is referenced by the original script. Reproduction requires rebuilding the corpus slice from FineWeb-Edu (`sample-10BT`) as described in the report.
- No licence file is included; the owner has not granted a licence beyond viewing the repository. Third-party models, datasets, and libraries keep their own terms.
