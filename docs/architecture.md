# Architecture: Freez in plain English

Freez is a **frozen parameter memory** for a language model. The base model is not retrained when new knowledge arrives. Instead, knowledge is stored in small, separate adapter slices, and a router selects which slice should contribute to a query.

The canonical diagram is [`assets/freez-architecture.svg`](../assets/freez-architecture.svg).

## 1. The basic idea

A normal dense language model stores facts and skills in the same weights it uses to reason. Updating a fact usually means fine-tuning those weights, which risks changing other behaviour. Freez separates two things:

| Concern | Where it lives in Freez |
|---|---|
| General language ability | Frozen base model weights |
| Domain knowledge or a new skill | One or more small frozen slices |
| Which slice to use | Router / gate |
| Whether a slice is currently trainable | Active / frozen state |

In the growable formulation, the number of **active** parameters grows when a slice is defrosted. The total stored memory can also grow by adding slices, but the original base weights remain fixed.

## 2. Inference path

1. **Frozen base LM** processes the input and produces hidden states `h`.
2. **Router** scores the available slices against the query state. Different versions use different routers:
   - Early logit-freeze prototypes (Exp01-03): learned similarity gates.
   - Freeze v2-v3 (Exp05-06): learned routers, including a GateMLP over retrieved top-k clusters.
   - Freeze v4 (Exp22): a zero-parameter cosine nearest-centroid router.
   - Internal Freeze (Exp24-27): logistic and nearest-prototype probes over the model's own embeddings.
   - KB (Exp35): an embedding router over mean-pooled token embeddings.
3. **Selected slices** produce a small residual update.
4. **Combine** the residual with the frozen stream before the language-model head.
5. **Frozen LM head** produces next-token logits.

In Freeze v4 the residual is a rank-4 LoRA-style adapter attached to each of the 64 k-means centroids. The adapter matrices are small, the centroids are small, and the router adds no trained parameters.

## 3. Why zero-initialised slices matter

Each residual adapter has an `A` matrix and a `B` matrix. `B` is initialised to zero, so a newly created slice contributes exactly zero before training. This gives three useful properties:

- Adding a slice does not change the base model at initialisation.
- Training one slice can be isolated to that slice's parameters.
- Removing or freezing a slice gives a clean ablation / control condition.

This is a design property, not a claim that arbitrary slices never interfere. Exp23 shows that slices can be strongly slice-specific on synthetic facts; Exp26 and Exp27 show that natural-data routing and always-active slices can fail badly.

## 4. Lifecycle: write, freeze, route, defrost

```text
new domain data
      |
      v
[ select or create slice k ]
      |
      v
[ train only slice k ]  <-- base weights frozen
      |
      v
[ re-freeze slice k ]
      |
query -> [ router picks slice ] -> [ slice adds residual ] -> answer / next-token distribution
      |
      +--> if needed: defrost slice -> train -> re-freeze
```

The "auto-defrost" idea is demonstrated mechanically in Exp35: route a query, find that the target slice is untrained, activate it, train a few steps, re-freeze, and answer. The demo proves the control-flow loop works. It does **not** prove that ten steps produce reliable answers; many outputs remained wrong in that pilot.

## 5. Version-by-version differences

Version labels from Freeze v2 onward follow the numbering used in the experiment reports. The "v2 logit-freeze" name inside the Exp01-03 script headers is an earlier, prototype-era architecture label and is not the same thing as Freeze v2 (Exp05).

| Version | Experiment | Storage object | Router | Main change |
|---|---|---|---|---|
| Logit-freeze prototype | Exp01-03 | Frozen value vectors; post-head logit correction | Similarity / gate | First proof that a held-out token can be produced from memory only |
| Growable v0 | Exp04 | 35 residual MLP slices, rank 8 | Entropy-based router | Active parameters grow on defrost |
| v2 | Exp05 | 100M-token VQ codes, 64 rank-8 experts | Learned HGB router | 8-bit-per-token compressed memory; toy TF-IDF RAG baseline |
| v3 | Exp06 | Two-stage residual VQ, 64 rank-8 LoRA slices | GateMLP over top-4 | More frontier-aligned backbone; routing gain was zero |
| Real-scale | Exp14 | 5M tokens, K=128 clusters, rank 8 | Gate | First real-scale proof on Horizon-10M; tiny gain |
| **v4** | **Exp22** | **K=64 centroids, rank-4 residual slices** | **Zero-parameter cosine centroid** | **Stable release; beats dense MiniLM RAG head-to-head** |
| Internal Freeze | Exp24-27 | Residual LoRA at internal layers 8,12,16,20,23 | Embedding probes / prototype router | Moves memory inside the model; strong synthetic proof, mixed real-task results, catastrophic forgetting when all slices stay active |
| Topic-slot | Exp26 | Per-topic rank-32 adapters | Topic router + hybrid index | Raw web prose; not successful as internalised Freeze |
| Progressive-Freeze | Exp32 | 8 rank-48 slices on an 11M model | Slice router with scheduled defrosts | Trains a tiny model with a 50M-token authored knowledge corpus |
| KB | Exp35 | 8 domain slices, about 1M parameters | Embedding router | CPU pilot on top of `soup_12`; val NLL improves, strict QA regresses |

## 6. What is actually proven

**Well supported within the tested scope**

- A frozen memory can supply a fact or token that is absent from normal training signal (Exp01, Exp03).
- Slices can be defrosted so that active parameter count increases (Exp04, Exp05).
- On one small model and corpus, Freeze v4 beats a dense MiniLM RAG baseline on NLL, latency, throughput, and storage (Exp22, two Freeze seeds).
- The zero-parameter cosine router is sufficient for the v4 gain; random and shuffled routing do not reproduce it (Exp22 controls).

**Not proven / known weak points**

- That Freez is generally better than RAG. Exp24's real tasks often favour RAG; Exp25's internal RAG had lower latency than Freeze.
- That routing is solved. Exp06's gate gain was zero; Exp23's natural-data router was weak; Exp26's live gate activated very few useful slices.
- That internalised knowledge generalises. Exp32 gets 96% on seen authored facts but only 1.7% on held-out facts, 0/10 on executable code, and 1% on GSM8K.
- That always-active slices are safe. Exp27 caused catastrophic forgetting (known QA 82/96 to 1/104).
- That more training automatically improves exact answers. Exp35 improved domain validation NLL while strict QA fell from 7.35% to 1.57% in the CPU pilot.

## 7. Where to read the original evidence

- Stable mechanism: [`experiments/exp22_freeze_v4/EXP22_REPORT.md`](../experiments/exp22_freeze_v4/EXP22_REPORT.md)
- Defrost mechanism: [`experiments/exp22_freeze_v4/EXP22_REPORT.md`](../experiments/exp22_freeze_v4/EXP22_REPORT.md)
- First proof: [`experiments/exp01_alphabet/exp1_run.py`](../experiments/exp01_alphabet/exp1_run.py) and [`evidence/exp01_alphabet_scale_demo_results.json`](../evidence/exp01_alphabet_scale_demo_results.json)
- Later failures and mixed results: [`docs/experiments.md`](experiments.md)
