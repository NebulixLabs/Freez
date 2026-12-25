# Reproducibility notes

## Status of this package

This repository packages original Colab/CPU experiment artifacts. No training run was repeated while assembling it. The scripts, logs, result JSONs, and the stable checkpoint are included so the recorded results can be audited and re-run in a comparable environment.

The original scripts keep their original interfaces and defaults, including Colab paths such as `/content/freeze_v3/...` and `/content/freeze_v5/...`. They are not a single packaged command-line tool. Some import model classes or data that are not part of this repository. Expect to pass explicit paths and install dependencies before re-running.

## Environment recorded in the reports

| Component | Version / setting | Seen in |
|---|---|---|
| GPU | Single Colab Tesla T4 (16 GB) | Exp06, Exp07, Exp14, Exp22-Exp27, Exp32 |
| CPU pilot | Colab CPU, 2 vCPUs, about 13.6 GB RAM | Exp35 |
| Python | 3.13 (Exp24); other reports do not state it | Exp24 |
| PyTorch | 2.14.1+cu130 (GPU runs); 2.14.1+cpu (Exp35) | Exp22, Exp24, Exp35 |
| transformers | 5.24.1 | Exp22, Exp23, Exp24 |
| sentence-transformers | 5.7.0 | Exp22 |
| datasets | 5.0.1 | Exp24 |
| Other libraries | numpy, scikit-learn, tokenizers, tqdm | various |

Dependency versions are what the reports recorded; they were not re-validated for this package. Expect to adapt minor API changes if using a different stack.

## Models, datasets, and external inputs

| Experiment | Base / data needed | Availability |
|---|---|---|
| Exp01-Exp03 | Early `Anthracite1` and `anthracite_core.py` from the original workspace; alphabet/word-level synthetic data generated in scripts | `anthracite_core.py` is not in this repository |
| Exp04 | Self-contained `defreeze_core.py`; tiny synthetic data in `data/` | Data included |
| Exp05 | Generated FineWeb-style token data; `exp5_*.py`; 100M-token VQ memory | Scripts and small result records included; corpus not included |
| Exp06, Exp07 | Anthracite v3 training/tokenization scripts; prepared toy token shards and runs | Scripts, configs, scaling JSONs included; large `.bin`/`.pt` shards not included |
| Exp10 | `anthracite11_core` | Not included; scripts only, no result claimed |
| Exp14 | `Horizon-10M` base model and original Anthracite AGI-2 v2 training data | Not included; summary JSONs and scripts included |
| **Exp22** | `HuggingFaceTB/SmolLM2-360M`; `sentence-transformers/all-MiniLM-L6-v2`; 1,000,000-token FineWeb-Edu `sample-10BT` slice tokenized to `tokens_smol.npz`; test slice from `eval2m` (skip 2M) and dev from `eval5m` (skip 5M) | Models are public on Hugging Face; corpus/token file is not included and must be rebuilt from the dataset |
| Exp23-Exp27 | `HuggingFaceTB/SmolLM2-360M` (Exp23) or `Qwen/Qwen2.5-0.5B-Instruct` (Exp24-27); FineWeb-Edu; TriviaQA `rc.nocontext`; GSM8K `main`; MBPP sanitized; HumanEval | Public datasets/models; caches and adapters not included except small JSON/NPZ results |
| Exp32 | Self-contained `exp32_core.py`; authored JSONL sources in `data_src/`; tokenizer and metadata in `data/` | Sources and metadata included; binary token shards and checkpoints not included |
| Exp35 | `soup_12.pt` (Exp34 checkpoint, about 65 MB) on top of the same `ProgressiveFrontierLM` family; `freeze_kb.py`, `exp32_core.py`, `data_src/` | `soup_12.pt` is not included; sources and pilot result JSONs are included |

## Stable Freeze v4 checkpoint

The published file is `experiments/exp22_freeze_v4/results/freeze_v4_K64_r4_e2_b2048.pt` (1,109,649 bytes). `s8_freeze_v4.py` saves a dictionary with:

- `args`: the run arguments
- `K`: 64
- `rank`: 4
- `A`: adapter A matrices, fp16, shaped `(K, rank, D)` with `D = 960`
- `B`: adapter B matrices, fp16, shaped `(K, D, rank)`
- `cent`: centroid vectors, fp16, shaped `(K, D)`
- `cluster_counts`: training cluster counts

The speed benchmark (`s9_speed_bench.py`) loads this layout with `torch.load(path, map_location="cpu", weights_only=False)` and reads `K`, `rank`, `A`, `B`, `cent`. The checkpoint was not re-loaded during packaging; the load path is documented from the script source.

## Re-running Exp22 (outline)

On a CUDA GPU machine (the original used a T4):

1. Prepare a Python environment with PyTorch, transformers, sentence-transformers, numpy, and scikit-learn versions compatible with the original stack.
2. Tokenize a 1,000,000-token FineWeb-Edu slice into the `.npz` format expected by `s8_freeze_v4.py` (`--data`). The test windows are the first 1,563 examples of the `eval2m` slice; the dev slice is the first 400 examples of `eval5m` (the original input file is not archived here).
3. Run from the folder containing the downloaded `s8_freeze_v4.py`, `s9_speed_bench.py`, and probe scripts, for example:

```bash
python s8_freeze_v4.py \
  --model HuggingFaceTB/SmolLM2-360M \
  --data /path/to/tokens_smol.npz \
  --run-dir ./runs --out-dir ./results \
  --K 64 --rank 4 --epochs 2 --train-batch 2048 --tag v4_K64_r4_e2_b2048 --seed 0
```

The defaults in the archived script are from the sweep (`K=256`, `rank=8`, `epochs=3`, `tag=v4_K256_r16_e3`), so pass the explicit values above for the stable configuration. Seed 1 used the same config with a different seed and `--skip-rag`.

The speed benchmark expects a checkpoint produced by `s8_freeze_v4.py`; to time the archived stable checkpoint, pass its path with `--ckpt` and the same `.npz` corpus. The speed benchmark also uses MiniLM-L6-v2 through `sentence-transformers`, so GPU memory should be sufficient for both the base model and the embedder (the report used a 15,360 MiB T4).

## Re-running other experiments

- **Exp01-Exp03, legacy:** require the original `anthracite_core.py` / `anthracite.model` code and Python environment from the wider workspace. Use the scripts and result JSONs as the reference; full standalone re-execution is not possible from this repository alone.
- **Exp04:** `make_data.py` creates the synthetic data; `exp4_run.py` trains and evaluates; `plot_exp4.py` produces the plot. Review `exp4_run.py` for path arguments before running.
- **Exp05-Exp07:** original scripts assume prepared data and a specific working directory. Configs, split metadata, and reports describe the expected inputs. Treat these as research scripts rather than a packaged benchmark.
- **Exp22-Exp27:** self-contained script sets under `scripts/` inside each experiment folder. They download public model/dataset assets on first use. Adapter/cache files and token shards are not included, so re-running means retraining or regenerating them. Exp24-27 share helper files (`if_data.py`, `if_lib.py`, `if_eval.py`) copied into each folder.
- **Exp32 / Exp35:** scripts, sources, and metadata are included. Binary token files (`train.bin`, `freeze_train.bin`, `kb_*.bin`) and checkpoints are not. `build_exp32_data.py` / `build_kb_data.py` document how the corpora were assembled from `data_src/`.

## Quick audit without a GPU

From the repository root, with any Python 3:

```python
import json, pathlib

root = pathlib.Path("experiments/exp22_freeze_v4/results")
seed0 = json.loads((root / "s8_freeze_v4_v4_K64_r4_e2_b2048.json").read_text())
seed1 = json.loads((root / "s8_freeze_v4_v4_K64_r4_e2_b2048_seed1.json").read_text())
speed = json.loads((root / "s9_speed_v4.json").read_text())

print("seed0 keys:", sorted(seed0)[:8])
print("seed1 keys:", sorted(seed1)[:8])
print("speed single-query means:", {k: v["mean"] for k, v in speed["single_query"].items() if isinstance(v, dict) and "mean" in v})
```

The exact nested structure is visible in the JSON files themselves. For the manifest checks, see [proofs-and-verification.md](proofs-and-verification.md).

## Reproduction caveats

- Some scripts default to older hyperparameter values, so copy the configuration recorded in the report or result JSON rather than relying on defaults.
- Training times, latency, and throughput depend on GPU clocks, Colab contention, and library versions. The reports themselves note that absolute millisecond values shift between runs; compare within-run ratios.
- Exp22's RAG baseline and speed numbers are implementation-specific (MiniLM-L6-v2, 64-token chunks, exact flat search, Python query encoding). Exp25 shows that a different RAG design can be faster than Freeze.
- No clean-room install has been validated for the full matrix. If a script fails due to a missing import or path, the original report and result JSON remain the authoritative record.
