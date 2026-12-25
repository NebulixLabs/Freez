# Experiment 23 — Defreeze Proxy: Frozen Slices Growing into Active Params (T4)

**Hardware:** Colab Tesla T4 (16 GB), PyTorch 2.14.1+cu130, transformers 5.24.1
**Model:** `HuggingFaceTB/SmolLM2-360M` (361,821,120 params, D=960, V=49,152), fp16 forward, fp32 LM head
**Session:** `freeze_v4` (T4), two runs, single seed each
**Status:** Completed. Mechanism works with oracle slice IDs; end-to-end router is the weak link; honest scope in §23.7.

---

## 23.1 What was asked

The broader Freeze vision (not tested in Exp22): a fresh model ships with **frozen knowledge
slices** in its parameter budget (e.g., 10B active + 1B frozen). When a query hits knowledge
the active model does not have, the model finds the matching slice, **defreezes it** (trains
on / activates the frozen data), and the active parameter budget grows. When all frozen
data has been consumed, the full budget is active (e.g., 11B). Freeze pays one-time compute
to prepare slices; RAG pays retrieval/encoding compute on every query.

Exp23 tests a small T4 proxy of this loop on SmolLM2-360M. It is **not** a 10B/11B run.

## 23.2 Proxy design

- **Slices:** 8 frozen knowledge slices. Each slice is a residual rank-r LoRA on the
  post-norm hidden state: `h' = h + B_k(A_k h)`.
- **Fresh state:** base LM frozen; pool of 8 frozen slices; **0 slices active** at start.
  Active params = base params + `(# defrosted slices) × slice_params`; no adapter params
  are active until a slice is defrosted.
- **Query stream:** evaluation examples (32 per slice, 256 total, 16,384 target tokens)
  arrive in shuffled order.
- **Defrost trigger:** for each query, a zero-parameter centroid router picks a slice using
  the hidden state after the 64-token context. If that slice is not active, it is
  **defrosted = trained once** on its frozen slice training tokens (one-time cost),
  then added to the active set. Later queries reuse the active adapter.
- **Scoring:** base LM forward + active slice adapter, cross-entropy over the 64-token
  continuation. Synthetic and natural modes use the same code path.

### Two data modes

| Mode | Slices | Train per slice | Eval per slice | Purpose |
|---|---|---:|---:|---|
| **Synthetic** | 8 fictional knowledge packs (40 entities × 4 facts each; unique entity names, domains, values; held-out eval templates) | 32,768 tokens | 32 × 128 (4,096) | True unknown knowledge; slice identity matters |
| **Natural** | 8 fresh FineWeb-Edu slices (skip 10M tokens) | 126,976 tokens | 32 × 128 (4,096) | Realistic corpus; matches Exp22 style |

Synthetic config: rank 16, epochs 3, batch 2048, lr 1e-3.
Natural config: rank 8, epochs 2, batch 2048, lr 1e-3.

### Controls

- **wrong_slice_adapter:** apply slice `(k+1) mod 8` adapter to slice k queries.
- **random_slice_adapter:** random slice adapter per query.
- **defreeze_router_route:** end-to-end centroid router instead of oracle slice id.
- **RAG top-1 / top-4:** `sentence-transformers/all-MiniLM-L6-v2` on GPU; exact cosine
  retrieval over the same slice training tokens chunked into 64-token chunks; query = C
  only; prompt = retrieved chunk(s) + `\n\n` + C + T[:-1]; all on the same T4.

For the natural mode RAG index is 15,872 chunks (1,015,808 train tokens); for synthetic it
is 4,096 chunks (262,144 train tokens).

## 23.3 Accuracy results

### Synthetic — novel fictional knowledge (256 examples / 16,384 targets)

| Method | NLL | PPL | Gain vs base | 95% CI | Windows better |
|---|---:|---:|---:|---|---:|
| Base | 0.894874 | 2.447 | — | — | — |
| **Defreeze (oracle slice id)** | **0.661522** | **1.938** | **+0.233352** | [+0.216965, +0.249263] | **0.9922** |
| Defreeze (centroid router, acc 0.574) | 0.817427 | 2.265 | +0.077446 | [+0.049912, +0.105735] | 0.5898 |
| Wrong-slice adapter | 0.994842 | 2.704 | −0.099969 | [−0.115464, −0.085399] | 0.0938 |
| Random-slice adapter | 0.950011 | 2.586 | −0.055137 | [−0.071002, −0.038593] | 0.2227 |
| Dense RAG top-1 | 0.854973 | 2.351 | +0.039900 | [+0.026759, +0.053464] | 0.5820 |
| Dense RAG top-4 | 0.780864 | 2.183 | +0.114010 | [+0.091725, +0.137518] | 0.7305 |

Per-slice oracle defreeze gains were positive on all 8 slices: **+0.0916 to +0.3324** NLL.

Paired contrasts:
- Defreeze − RAG top-1: **+0.193451** CI [+0.173920, +0.213281], t=19.38.
- Defreeze − RAG top-4: **+0.119342** CI [+0.094008, +0.144630], t=9.25.
- Defreeze − wrong slice: **+0.333321** CI [+0.307971, +0.359010].
- Defreeze − random slice: **+0.288489** CI [+0.264682, +0.311962].

**Reading:** on genuinely novel slice-specific facts, defrosting the correct slice gives a
large, slice-specific gain; wrong/random slices hurt. RAG also helps here (unlike natural
FineWeb), but defreeze is substantially better. **However**, the zero-parameter centroid
router only gets 57.4% slice accuracy (contexts mix multiple facts), so end-to-end routed
defreeze is weaker (+0.077) than oracle routing (+0.233) — routing/unknown detection is the
bottleneck.

### Natural — fresh FineWeb-Edu slices (256 examples / 16,384 targets)

| Method | NLL | PPL | Gain vs base | 95% CI | Windows better |
|---|---:|---:|---:|---|---:|
| Base | 2.797304 | 16.400 | — | — | — |
| Defreeze (oracle slice id) | 2.790423 | 16.288 | +0.006881 | [+0.003617, +0.010316] | 0.5664 |
| Defreeze (centroid router, acc 0.180) | 2.788996 | 16.265 | +0.008307 | [+0.005309, +0.011455] | 0.6055 |
| Wrong-slice adapter | 2.789283 | 16.271 | +0.008021 | [+0.005027, +0.011313] | 0.5664 |
| Random-slice adapter | 2.790858 | 16.291 | +0.006445 | [+0.003572, +0.009462] | 0.5625 |
| Dense RAG top-1 | 2.821676 | 16.805 | −0.024372 | [−0.032938, −0.015962] | 0.3438 |
| Dense RAG top-4 | 2.831297 | 16.867 | −0.033993 | [−0.045331, −0.022773] | 0.2891 |

Paired contrasts:
- Defreeze − RAG top-1: **+0.031253** CI [+0.021922, +0.040510], t=6.54.
- Defreeze − RAG top-4: **+0.040874** CI [+0.029317, +0.052346], t=6.96.
- Defreeze − wrong slice: **−0.001140** CI [−0.004042, +0.001826] (spans 0).
- Defreeze − random slice: +0.000435 CI [−0.002042, +0.002928] (spans 0).

**Reading:** on homogeneous natural FineWeb slices, defreeze still helps slightly and beats
dense RAG, but **slice specificity is not demonstrated**: a wrong or random slice adapter
helps just as much. FineWeb slices share a distribution, so any slice adapter learns generic
domain adaptation rather than slice-specific knowledge. Slice identity only matters when
slices contain distinct knowledge (synthetic mode). This is an important limitation, not a
hidden result.

## 23.4 Active parameter growth, latency and retention

**Defrost sequence (oracle stream, shuffled query order):**

| Mode | Defrost events | Per-slice defrost time | Total defrost training | Active params start → end | Growth |
|---|---:|---|---:|---|---:|
| Synthetic | 8 (one per slice, first hit at queries 84, 50, 132, 253, 166, 207, 23, 123) | 4.06–4.19 s | 32.95 s (+ 2.38 s centroids) | 361,821,120 → 362,066,880 | +245,760 (+0.068%) |
| Natural | 8 (same shuffled order) | 13.26–14.27 s | 110.04 s (+ 2.03 s centroids) | 361,821,120 → 361,944,000 | +122,880 (+0.034%) |

- Each defrost adds exactly `2 × rank × D` parameters (synthetic rank 16: 30,720/slice;
  natural rank 8: 15,360/slice). The JSON records the full cumulative active-param curve
  after every defrost.
- **Same-GPU single-query latency** (64 queries × 3 repeats, randomized method order,
  CUDA-synchronized, warmup first):

| Mode | Base mean | Defreeze mean | RAG top-1 mean | Defreeze overhead | RAG overhead | Speed-check NLL (base / defreeze / RAG) |
|---|---:|---:|---:|---:|---:|---|
| Synthetic | 38.931 ms | 38.938 ms | 47.143 ms | +0.007 ms | +8.212 ms | 0.7241 / 0.5547 / 0.7142 |
| Natural | 38.373 ms | 38.474 ms | 46.370 ms | +0.101 ms | +7.997 ms | 3.1115 / 3.1012 / 3.1235 |

Defreeze is ~17% faster than RAG top-1 in single-query mean latency, and its readout
overhead over base is ~0.0–0.1 ms. Latency stays flat as slices defrost because only the
routed slice's adapter is applied per query (active *memory/parameter count* grows, not
per-token compute). If active slices were densely merged into every forward pass, cost
would grow with active params; that variant was not measured.
- **Retention:** no forgetting is possible in this proxy by construction — the base LM is
  frozen and defrosted slices are separate routed adapters. Every slice's NLL after all
  defrosts is <= its base NLL (synthetic gains +0.092…+0.332; natural +0.001…+0.016).
  This does **not** test catastrophic forgetting from merging into shared weights or
  fine-tuning shared layers; that remains untested.

## 23.5 Storage

| Mode | Frozen raw slice tokens (uint16) | Centroids (fp32) | All adapters after defrost (fp32 / fp16) | RAG index fp32 / fp16 | RAG full system (incl. MiniLM embedder) |
|---|---:|---:|---:|---:|---:|
| Synthetic | 0.524 MB | 0.031 MB | 0.983 / 0.492 MB | 6.816 / 3.670 MB | 97.669 MB |
| Natural | 2.032 MB | 0.031 MB | 0.492 / 0.246 MB | 26.411 / 14.221 MB | 117.264 MB |

- In the proxy, frozen slices are stored as raw tokens and distilled at defrost; in a real
  10B+1B system the frozen 1B would be stored as model parameters (e.g., 2 GB fp16), not
  raw text. Ratios here are therefore indicative, not directly transferable.
- If frozen tokens are discarded after defrost, active storage is only adapters:
  synthetic 0.49 MB fp16 (13.9× smaller than RAG fp32 index, 198× smaller than full RAG);
  natural 0.25 MB fp16 (107× smaller than RAG fp32 index, 477× smaller than full RAG).
- Counting frozen raw tokens + centroids + all fp16 adapters: synthetic 1.05 MB (6.5× /
  3.5× / 93× smaller than RAG fp32 index / fp16 index / full system); natural 2.31 MB
  (11.4× / 6.2× / 51× smaller).

## 23.6 Cost: one-time defrost vs per-query RAG

Defrost cost is paid once per slice, not per query. Using the measured same-GPU
single-query latencies:

| Mode | Defreeze build (centroids + all defrost training) | RAG build (load + encode) | Extra one-time cost | Per-query saving vs RAG top-1 | Break-even queries | Total GPU-hours @ 1M queries |
|---|---:|---:|---:|---:|---:|---|
| Synthetic | 35.33 s | 2.85 s | +32.48 s | 8.205 ms | **~3,960** | 10.83 vs 13.10 (saves 2.27 h) |
| Natural | 112.07 s | 14.88 s | +97.19 s | 7.896 ms | **~12,309** | 10.72 vs 12.88 (saves 2.17 h) |

At 10M queries the saving grows to ~22.8 GPU-hours (synthetic) / ~21.9 GPU-hours
(natural). RAG wins only for small workloads below roughly 4k–12k queries or when build /
update time itself is the bottleneck. Caveat: RAG query encoding could be optimized and
repeated queries cached; break-even is specific to this measured implementation (MiniLM
query encode via Python on GPU + 194-token prompt).

## 23.7 Honest interpretation — what this proves and does not prove

**Proved (on this proxy):**
1. The defreeze loop works mechanically: frozen slices start inactive, unknown/new-slice
   queries trigger one-time slice defrost training, active parameter count grows after each
   defrost, and the correct slice's adapter improves held-out continuation NLL.
2. With genuinely novel, slice-specific knowledge (synthetic packs), defreeze is strongly
   slice-specific: +0.233 NLL oracle vs −0.100 wrong slice / −0.055 random slice, and it
   beats dense MiniLM RAG top-1 (+0.193) and top-4 (+0.119). RAG itself helps on these
   synthetic facts, so the baseline is not a strawman.
3. One-time defrost training amortises quickly at serving scale: positive break-even at
   ~4k queries (synthetic) / ~12k queries (natural), and ~17% lower single-query latency
   than RAG with only ~0.0–0.1 ms overhead over base.

**Not proved / limitations:**
1. **Scale:** active params grew only +0.03% to +0.07% (8 small adapters, 15k–31k params
   each) on a 362M model. The real vision is 10B active + 1B frozen → 11B active (+10%);
   our proxy does not test that scale, and per-slice growth/latency/memory at 1B-param
   slices is not measured. Extrapolated cost of dense 11B inference is not tested.
2. **Routing / unknown detection is the weak link:** the zero-parameter centroid router
   got only 57.4% slice accuracy on synthetic windows and 18.0% on natural slices; routed
   synthetic gain (+0.077) is far below oracle (+0.233). A real system needs a much better
   "I don't know → which slice" detector/router; oracle slice IDs are an upper bound.
3. **Slice specificity only on heterogeneous data:** on natural FineWeb slices, wrong and
   random slice adapters matched the correct adapter (contrast CI spans 0). Defreeze's
   advantage depends on slices containing distinct knowledge, not IID chunks of one corpus.
4. **Retention/forgetting not tested:** base is frozen and slices are separate routed
   adapters, so old slices cannot be forgotten by construction. Defreezing that merges
   slices into shared active weights (and could overwrite/catastrophically forget old
   knowledge) is untested.
5. **Model of frozen storage:** raw slice tokens distilled at defrost, not 1B pretrained
   parameters. Storage ratios are indicative only.
6. **Evaluation scope:** next-token NLL on 256 windows / 16,384 targets per mode, single
   seed each; not QA, factuality, generation quality, or long-term knowledge retention.
   Synthetic facts are templated and structured; base NLL is already low (0.89), though
   the relative gain is large.
7. **RAG baseline:** one dense embedder (MiniLM-L6-v2), flat exact cosine search, 64-token
   chunks, no reranker/hybrid search/optimized query encoding. Stronger RAG could change
   the margin.

**Verdict:** defreeze is a **working mechanism with a real cost advantage** on this T4
proxy when the correct slice is identified and slices hold distinct knowledge. It is not
yet evidence for the 10B→11B vision, and the router/unknown detector and shared-weight
forgetting behaviour are the main open problems before scaling.

## 23.8 Files

- `scripts/s11_defreeze.py` — both synthetic and natural defreeze proxy runs (lazy
  defrost training, stream simulation, controls, RAG baseline, speed benchmark, storage and
  cost model)
- `results/s11_defreeze_synth_seed0.json` + `*_records.npz` — synthetic run metrics and
  per-example losses/adapters
- `results/s11_defreeze_natural_seed0.json` + `*_records.npz` — natural FineWeb-Edu run
- `results/s11_synth.log`, `results/s11_natural.log` — full run logs
- Remote artifacts (Colab session stopped after download): session `freeze_v4`

**Artifact note:** the synthetic JSON was produced by a pre-patch script version whose
`stream.oracle_stream_elapsed_s` (58.9 s) adds a redundant per-query scoring pass over the
32.9 s of defrost training. After the patch (used for the natural run and saved in
`scripts/s11_defreeze.py`) that redundant pass was removed and stream losses reuse the
cached per-example losses. Accuracy values are identical either way, and no reported
accuracy, latency, storage or cost number uses `oracle_stream_elapsed_s` (cost uses
`freeze_build_s = centroid_build + defrost_train_total`).
