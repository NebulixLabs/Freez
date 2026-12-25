# Exp32 — 11M Progressive-Freeze Anthracite LM

## Goal
Train a quality 11M-parameter small LM on a Colab T4: **10.03M active base + 983k
progressive Freeze params = 11.02M total**, on ~300M mixed tokens with AnthraOpt v2.

## Model (`MODEL_SPECS["pf_11m"]`)
- `ProgressiveFrontierLM`: validated Exp31 frontier decoder (`value_residual=True`,
  `short_conv=True`, `conv_k=4`, RMSNorm, RoPE, SwiGLU, tied embeddings, vocab 16,418 incl.
  ICL tokens), `d_model=320`, `n_heads=5`, `n_layers=4`, `d_ff=816`, `seq_len=128`.
- `FreezeSlices`: 8 residual slice adapters (A 48×320 + B 320×48 per layer), each 122,880
  params. `B` is zero-init so each slice starts as an exact identity. Slices start frozen
  (`requires_grad=False`, inactive) and defrost one at a time on a fixed schedule; earlier
  slices stay active, so active capacity grows monotonically.
- Parameter counts verified on GPU: total **11,017,156** = active base 10,034,116 +
  freeze 983,040 (per slice 122,880). Defrost delta verified 0.0 at init.

## Defrost schedule (18,750 steps × 16,000 tokens/step = 300M tokens)
Slices defrost at steps 1500, 2812, 4125, 5625, 7125, 8750, 10500, 12375
(≈24M, 45M, 66M, 90M, 114M, 140M, 168M, 198M tokens). Final active = full 11,017,156.

## Optimizer
AnthraOpt v2 (Ortho-Adam): Muon/ortho side `lr=0.02`, `muon_wd=0.01`, Adam side
`adam_lr=0.006`, `adam_wd=0`, `ns_steps=5`, cosine decay with 2% warmup, min_lr_frac 0.05,
grad clip 1.0, fp16 autocast + GradScaler. Same recipe as GOLD-passing Exp31 runs.

## Data
- `freeze_train.bin`: **exactly 50,000,000 tokens** built from a curated world-knowledge QA
  corpus **authored by subagents** (4 JSONL files, 2,880 unique items after dedup; maths,
  physics, chemistry, biology, astronomy, earth science, psychology, history, geography,
  technology, economics, civics, literature, art/music, language, health, environment).
  Python only validates, wraps, cycles and tokenizes the authored items; 4% of items are
  held out entirely from Freeze training for an unseen-fact probe.
- Mixed LM corpus `train.bin` = **255M tokens**: freeze 76M (50M corpus + 26M repeat),
  FineWeb-Edu 64M, FineMath-3+ 20M, OpenWebMath 13M, CodeParrot-clean 26M,
  TinyStories 20M, synthetic arith 14M, reasoning 12M, code 10M.
- 300M training input tokens = 85% uniform random windows over `train.bin` + 15%
  controlled-ICL episodes (from `make_icl_batch`).
- Held-out validation windows per source (val bins) + V2 suite (ICL k=0..8, arithmetic,
  reasoning, format, executable code, GSM8K) + subagent-authored curated-fact recall
  (seen facts with unseen prefix, and held-out facts).

## Evaluation & deliverables
- Eval at 10%, 20%, ..., 100% of training (T4 GPU), checkpoints saved at every eval and final.
- 20-prompt GPU acceptance test saved to `results/test20_outputs.json/.txt`.
- Full V2 eval suite on final checkpoint → `results/eval_final.json`.
- Download all results/checkpoints/meta to the PC, write `EXP32_REPORT.md`, then stop the
  Colab session.
