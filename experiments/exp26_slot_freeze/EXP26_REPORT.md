# Exp26 — Topic-Slot Freeze on Raw FineWeb-Edu Text (No QA Pairs) + Live Evidence Gate/Repair (T4)

**Date:** 2026-12-22
**Model:** `Qwen/Qwen2.5-0.5B-Instruct` (494,032,768 base params, D=896, frozen)
**Data:** `HuggingFaceFW/fineweb-edu` `sample-10BT` streaming raw text — **no QA pairs in training**
**Run:** `s15_slot_seed0` (T4; first full pass: data/topic/index 128.5 s + adapter training 157.8 s + hidden extraction 105.9 s; cached replay + eval/latency/removal run 130.4 s)

---

## 1. What was asked and what was actually tested

User request: replace Exp24/25's synthetic QA-pair slices with **topic-wise slots** over
**FineWeb-style raw web text without QA pairs**; keep every sentence under its topic slot via
**sentence-level indexing**; add what RAG has and Freeze lacks; aim for a **RAG-fallback-free,
production-grade, real-scale** Freeze; add a **live per-token answer verifier** that checks the
answer against the slot and tells the model when it is wrong (so it can correct / "excuse" in its
own style); test whether raw web text gives the model its own style and better reasoning.

What was built and measured (scope, honestly):

- A **16-slot topic index** from 10,000 streamed FineWeb-Edu documents (after skipping 10M tokens):
  **63,320 sentences** kept under their topic slot with URL provenance; each slot is both a
  residual adapter (rank 32, 57,344 params) and a sentence-level retrieval index.
- **Raw-text adapter training only** (next-token CE on FineWeb-Edu text, positions 32..127 of
  128-token windows; 131,072 tokens/slot, 2 epochs). No QA pairs, no templates, no synthetic
  supervision of any kind.
- Eval on **unseen FineWeb-Edu documents of the same topic** (held-out NLL), plus 160 auto-built
  multiple-choice cloze probes from raw sentences (eval only), open-ended answer drafts with a
  **live numeric token gate + claim check + correction turn**, a paired latency benchmark vs RAG,
  a removal/reload check, a registry with SHA-256 checksums, and an auxiliary **degraded-query
  stress test**.
- Honest scale statement: "real-scale" here means **10,000 real web docs / ~18.2M streamed tokens /
  2.10M train-window tokens / 131k held-out tokens / 63,320 indexed sentences / 16 slots / 0.5B
  model / single T4 / single seed**. It is real web data at a meaningful proxy scale (larger than
  Exp23's 1M natural-slice tokens), but it is **not** internet scale, not multi-seed, and not a
  production serving deployment.

---

## 2. What was built

| File | Contents |
|---|---|
| `scripts/s15_slot_lib.py` | `SlotFreeze` (in-model residual adapter on the post-norm hidden state `h ← h + B_k(A_k h)`, inside the base model before `lm_head`), atomic adapter save/load + SHA-256, `embed_in_mean_batch` (embedding-layer only, no transformer forward), `SlotRetriever` (sentence-level dense `in_mean` + TF-IDF hybrid, optional MiniLM baseline), cached-hidden raw-text adapter trainer, NLL scoring with/without RAG context, `numeric_gate_allows` + `generate_with_token_gate`, probe builder (raw-sentence MC cloze, eval only), `unsupported_claims` numeric/entity span checker |
| `scripts/s15_slot_freeze.py` | Full pipeline: data + KMeans topic slots + sentence index → raw-text slot adapters → held-out NLL (base/oracle/routed/wrong/RAG) → MC cloze probes (7 methods) → open draft / live token gate / claim repair → paired latency benchmark → removal/reload + registry |
| `scripts/s15_stress.py` | Auxiliary stress test: retrieval + MC accuracy under full, 40%-word-dropped and 8-word-window queries (checks whether the main 100% recall is trivial) |
| `scripts/if_lib.py`, `if_data.py`, `if_eval.py` | Exp24/25 model helpers (copied unchanged) |
| `results/s15_slot_seed0.json`, `..._registry.json` | Full metrics, per-probe records, registry/checksums |
| `results/s15_stress_queries.json` | Degraded-query retrieval/MC stress results |
| `results/slot_seed0_index_preview.json` | Provenance sample + index artifact checksum/size |
| `results/adapters/slot_seed0_slot{0..15}.pt` | 16 slot adapters (57,344 params each) |
| `results/debug_train.json` | lr/rank/epoch tuning diagnostic on slot 0 (why lr=1e-4, 2 epochs chosen) |
| `results/slot_seed0_data_train.log`, `slot_seed0_final.log`, `stress.log` | Run logs |

**Slot index artifact (Colab):** `/content/freeze_v10/results/slot_seed0_slot_index.npz`,
171,153,039 bytes, SHA-256 `51d40f549624015e517fc9ba4e75181e91931ffa0f9ae771d5303a3ec7ec66ba`
(not downloaded locally; preview + checksum recorded). Keys: `sentences` (63,320), `slot` (63,320),
`in_mean` (63,320×896 fp16), `minilm` (63,320×384 fp16, baseline only), `urls` (63,320 non-empty),
`dates` (all empty — `sample-10BT` does not ship a date field).

**Provenance honesty:** sentence-level URL provenance is present for every sentence; **no dates**
(dataset lacks them) and the artifact does not store per-sentence doc id / `int_score` (only URL);
the registry stores topic, counts and three sample URLs per slot.

---

## 3. Data, topic slots, and the sentence index

- Streaming `HuggingFaceFW/fineweb-edu` `sample-10BT`: skipped 10,000,277 tokens, pooled 10,000
  docs (8,213,916 pooled tokens, doc cap 2,200); the data + TF-IDF/SVD/KMeans topic stage +
  sentence-index build took 128.5 s (`data.meta.elapsed_s`).
- Topics: TF-IDF (30k features, 1–2 grams) → TruncatedSVD 64 → KMeans K=16 on doc prefixes;
  auto-labelled by top TF-IDF terms. Topics are broad and partly noisy/overlapping
  ("city, area, river, built" vs "used, water, energy, materials"; "like, make, people, words"),
  not a curated ontology.
- Sentence split: regex sentence boundaries, 40–320 chars, 6–60 words, dedup by normalized text
  (dedup across all docs), **63,320 sentences indexed**, 3,633–4,503 per slot.

| Slot | Auto topic | Train / eval docs | Train tok (windowed) | Eval tok | Sentences | Held-out NLL base → adapter (gain) |
|---:|---|---:|---:|---:|---:|---:|
| 0 | students, learning, school, teachers | 164 / 5 | 131,072 | 9,997 | 3,892 | 2.89583 → 2.88621 (**+0.00962**) |
| 1 | government, rights, law, people | 97 / 4 | 131,072 | 8,800 | 3,861 | 2.74624 → 2.75840 (−0.01216) |
| 2 | study, health, researchers, research | 111 / 4 | 131,072 | 8,800 | 3,633 | 2.75174 → 2.75578 (−0.00403) |
| 3 | children, child, parents, kids | 106 / 6 | 131,072 | 8,660 | 4,229 | 2.81499 → 2.80749 (+0.00750) |
| 4 | city, area, river, built | 98 / 4 | 131,072 | 8,800 | 3,816 | 3.17183 → 3.18323 (−0.01139) |
| 5 | climate, change, water, global | 117 / 4 | 131,072 | 8,800 | 3,669 | 2.69287 → 2.69480 (−0.00193) |
| 6 | history, century, book, world | 100 / 4 | 131,072 | 8,800 | 3,761 | 3.03876 → 3.05404 (−0.01528) |
| 7 | data, computer, software, use | 102 / 4 | 131,072 | 8,798 | 4,021 | 2.59426 → 2.60192 (−0.00765) |
| 8 | diet, foods, food, healthy | 81 / 6 | 131,072 | 8,473 | 4,099 | 2.68378 → 2.68398 (−0.00020) |
| 9 | god, jesus, church, christ | 68 / 5 | 131,072 | 8,884 | 3,748 | 2.88396 → 2.88537 (−0.00141) |
| 10 | earth, space, nasa, moon | 129 / 8 | 131,072 | 8,402 | 3,759 | 2.87068 → 2.86530 (+0.00537) |
| 11 | species, plants, plant, tree | 112 / 4 | 131,072 | 8,800 | 4,187 | 2.86635 → 2.87281 (−0.00645) |
| 12 | used, water, energy, materials | 117 / 24 | 131,072 | 8,419 | 4,175 | 2.86057 → 2.84551 (**+0.01506**) |
| 13 | war, military, united, world | 102 / 4 | 131,072 | 8,800 | 3,776 | 2.57393 → 2.57932 (−0.00539) |
| 14 | like, make, people, words | 127 / 4 | 131,072 | 8,800 | 4,191 | 2.96479 → 2.96469 (+0.00010) |
| 15 | symptoms, pain, body, cause | 121 / 4 | 131,072 | 8,800 | 4,503 | 2.91943 → 2.91960 (−0.00017) |

Index details: `in_mean` dense vectors (base model's own embedding layer, mean-pooled,
L2-normalized, fp16 storage; max abs diff vs `if_lib.embed_texts` 5.78e-5 due to fp16 storage /
batched pooling), TF-IDF `max_features=150000` (vocab 50,881), hybrid score 0.5·dense + 0.5·tfidf,
top-k = 4, MiniLM (`all-MiniLM-L6-v2`) kept only as an external RAG baseline. Slot router =
`argmax_k max_{sentence in slot k} dense_score(query, sentence)` (embedding-layer only).

---

## 4. Adapter training (raw text only) and a tuning diagnostic

First full attempt used rank 64, lr 1e-3, 3 epochs. It **overfit**: training loss fell
3.01 → 2.91 but held-out NLL was **worse than base by 0.07–0.14** across slots. A slot-0
diagnostic (`debug_train.json`, base eval NLL 2.89583, base train NLL 3.02099) showed the cause is
lr/epochs, not a coding bug:

| rank | lr | epochs | eval NLL gain vs base per epoch |
|---:|---:|---:|---|
| 64 | 1e-3 | 3 | −0.00542; −0.00113, −0.03357, −0.07172 |
| 64 | 3e-4 | 3 | +0.00473; −0.00131, −0.01432 |
| 64 | 1e-4 | 3 | +0.00653; +0.00663, −0.00190 |
| 16 | 1e-4 | 3 | +0.00290; +0.00723, +0.00709 |
| 8 | 3e-4 | 3 | +0.00767; +0.00694, −0.00060 |

Final recipe: **rank 32, lr 1e-4, weight decay 0.01, 2 epochs, batch 8 windows, loss on
positions 32..127**, trained on cached base post-norm hidden states. The gain ceiling on slot 0 is
only ~+0.007 NLL regardless of rank/lr — a first hint that raw-text NLL adaptation is weak here.

Training totals: 16 slots, 2,097,152 window tokens (2,110,397 doc tokens across slot doc sets),
adapter training 157.79 s + hidden extraction 105.87 s (≈16.5 s/slot total); 57,344 params/slot,
917,504 total = **+0.18572%** of base (active params 494,950,272); base SHA-256
`9e9ceda1a6fe91389a6fb93463ad4213deee6f2bf5e6043415a7a41ce24cf70e` unchanged; 0 trainable base params.

---

## 5. Results

### 5.1 Held-out raw-text NLL — no gain

- **Full held-out set:** 16 slots × 64 windows × 128 tokens = 1,024 windows (65,536 target tokens):
  base NLL **2.83313**, slot-adapter (oracle) NLL **2.83490**, gain **−0.00178**
  (paired adapter − base = +0.0020, CI [0.000, 0.003] → slightly worse). Per slot: 5 positive
  (+0.00010 … +0.01506), 11 negative (−0.01528 … −0.00017).
- **64-window subset with context methods:**

| Method | NLL |
|---|---:|
| base | 2.75141 |
| slot adapter (oracle slot) | 2.75893 |
| slot adapter (routed slot, routing acc 28.1%) | 2.75324 |
| slot adapter (**wrong** slot) | 2.75475 |
| RAG: MiniLM top-4 | 2.82513 |
| RAG: slot hybrid top-4 | 2.85268 |
| slot hybrid top-4 + routed adapter | 2.84338 |

  Three findings: (a) raw-text slot adapters do not lower held-out NLL; (b) **wrong-slot ≈
  routed ≈ oracle** → the tiny shift is non-specific, not topic knowledge; (c) prepending
  retrieved sentences from other documents **hurts** raw-continuation NLL (the continuation is
  unrelated to the retrieved context), so NLL is the wrong metric for the value of retrieval.

### 5.2 Factual multiple-choice cloze (160 probes: entity 125, num 29, year 6)

Probes are auto-built from raw train sentences (one number/year/entity masked, 3 same-slot
distractors, shuffled options), used **only for evaluation**. `invalid_outputs = 0` for every
method (format compliance intact).

| Method | Correct / 160 | Accuracy (95% CI) |
|---|---:|---:|
| base_plain | 80 | 50.00% [41.9, 57.5] |
| adapter_oracle | 82 | 51.25% [43.1, 58.8] |
| adapter_routed | 82 | 51.25% [43.1, 58.8] |
| adapter_wrong_slot | 83 | 51.88% [44.4, 59.4] |
| RAG MiniLM top-4 | 147 | 91.88% [87.5, 95.6] |
| slot hybrid RAG top-4 | 148 | **92.50%** [88.1, 96.3] |
| slot hybrid top-4 + routed adapter | 149 | **93.13%** [88.8, 96.9] |

By span type: base entity 67/125, num 11/29, year 2/6; slot_full entity 117/125, num 26/29,
year 6/6. All 11 slot_full errors answered letter **D** even with the gold sentence in top-4
(option/format bias, not retrieval miss); 0 probes were base-correct & slot-correct-context-wrong;
context fixed 69 base errors. The adapter adds 1 probe over slot RAG (noise; CI overlaps), and the
wrong-slot adapter scores the same as oracle → **the retrieval index supplies the factual gain,
the slot adapter does not**.

### 5.3 Retrieval is easy on near-verbatim probes — stress test quantifies it

Main-probe query = the masked source sentence itself, and that original sentence is in the index:
recall@4 = **1.000** for dense/tfidf/hybrid/MiniLM and routing accuracy = **1.000**. This is an
upper bound, not realistic query difficulty. `s15_stress.py` re-ran retrieval and MC answering on
degraded versions of the same queries:

| Query variant | Mean words | Recall@4 dense / tfidf / hybrid / MiniLM | Slot routing | MC acc with hybrid top-4 |
|---|---:|---|---:|---:|
| full masked sentence | 22.7 | 1.000 / 1.000 / 1.000 / 1.000 | 1.000 | 92.50% (148/160) |
| drop 40% of non-blank words | 14.2 | 0.950 / 0.969 / 0.981 / 0.919 | 0.925 | 84.38% (135/160) |
| 4 words before/after blank (~8 words) | 7.9 | 0.781 / 0.931 / 0.969 / 0.706 | 0.744 | 91.25% (146/160) |

Hybrid retrieval stays high mainly because TF-IDF matches the exact remaining source words;
dense `in_mean` and MiniLM degrade sharply on short queries, and **slot routing falls to 74.4%**
on short queries. The ~92% MC number is therefore a high-lexical-overlap result, not evidence of
general question answering. (Truly open questions / paraphrases / multi-hop are untested.)

### 5.4 Open-ended draft + live per-token gate + claim repair (128 probes, 8/slot)

Live verifier has two layers: (1) **token gate** during greedy decoding — a number may only
start/extend if it is a prefix of an evidence number, and a number may close only if it is an
exact evidence number (`numeric_gate_allows`); blocked candidates are skipped; (2) **claim check**
after the draft — numeric and capitalized-entity spans not in top-4 evidence trigger one
correction turn ("It conflicts with the slot evidence. Give the corrected short answer using only
the evidence, or say you are not sure.").

| Method | Open acc (128) | Unsupported claim rate | Hedge rate |
|---|---:|---:|---:|
| base_draft (no context, no adapter) | 5.47% (7/128) | 29.69% | 0.00% |
| adapter_routed_draft | 6.25% (8/128) | 26.56% | 0.00% |
| **adapter + live token gate** | 7.03% (9/128) | **18.75%** | 0.00% |
| slot hybrid top-4 context (RAG) | 63.28% (81/128) | 7.81% | 0.00% |
| slot hybrid top-4 + routed adapter | 62.50% (80/128) | 7.81% | 0.00% |
| **verified repair from gated draft** | 10.94% (14/128) | **12.50%** | **0.00%** |

By span type (correct): base num 0/23, year 0/4, entity 7/101; routed adapter num 1/23,
entity 7/101; gated num 3/23, entity 6/101; context num 13/23, year 2/4, entity 65/101;
repaired num 4/23, entity 10/101.

- Gate activity: active on **7/128** probes, **91 tokens blocked**, 1 bypass (candidate pool
  exhausted), 25.3 s total for 128 probes (~0.20 s/probe at max 8 tokens; full forward per token,
  no KV cache). Unsupported claims dropped 26.56% → 18.75% but accuracy barely moved.
- Concrete gate win (`probe_id=6`, gold `200`): draft "Duolingo (10 million users" → gate blocks
  "10", emits "Duolingo (200 million" (supported by evidence, **correct**). Repair still triggered
  because the entity "Duolingo" was not in the retrieved top-4, and the final text stayed
  "Duolingo (200 million users, crowdsourced" — correct value, unsupported entity still present.
- Repair: triggered on 24/128; raised accuracy 7.03% → 10.94% and lowered unsupported claims
  18.75% → 12.50%; **0 hedges** ever produced, no apology/"excuse" behavior. Example (`probe_id=11`,
  gold `Supreme Court`): gated "US officials, particularly members of Congress," → repaired
  "US officials, particularly members of the Senate," (still wrong, still unsupported).
- Honest interpretation: the numeric gate works as a hard prefix-tree constraint and can force a
  correct number when the evidence contains it; it **cannot** verify arbitrary words/entities
  token-by-token, and when the model is told it conflicts it mostly rewrites prose or ignores the
  hint rather than correcting or hedging. "Model excuses in its own style" is **not observed** at
  0.5B with this prompt; self-correction is weak and not a reliability mechanism.

### 5.5 Latency vs RAG (16 queries × 2 repeats = 32 paired samples, batch 1, max_new_tokens=8)

| Method | Total ms (mean) | p50 / p95 | Pre ms | Gen ms | Ans tokens | Context tokens | Acc on speed queries |
|---|---:|---:|---:|---:|---:|---:|---:|
| base_plain | 184.7 | 223.9 / 302.5 | 0.0 | 184.7 | 5.56 | — | 0.000 |
| slot_adapter_only | 194.1 | 223.2 / 297.3 | 4.0 | 190.1 | 5.56 | — | 0.000 |
| slot_full (hybrid top-4 + routed adapter) | 188.2 | 180.6 / 286.2 | 11.0 | 177.2 | 5.19 | 128.6 | 0.625 |
| slot_rag_top4 | 185.4 | 184.5 / 266.9 | 10.9 | 174.5 | 5.19 | 128.6 | 0.625 |
| rag_minilm_top4 | 170.5 | 166.1 / 242.5 | 10.6 | 159.9 | 4.19 | 106.2 | 0.5625 |

Paired differences (bootstrap 95% CI, n=32): slot_adapter_only − base **+9.39 ms [1.51, 18.14]**;
slot_full − base +3.48 [−28.21, 38.07]; slot_full − slot_rag +2.80 [−2.65, 8.99];
slot_full − MiniLM RAG **+17.67 ms [0.73, 36.88]** (slot_full slower; also longer context);
MiniLM RAG − base −14.19 [−43.41, 16.32]. Token-gate decode (8 queries, max 8 tokens) mean
160.5 ms, p50 145.9, p95 236.9. Embedding-only routing over 63,320 sentences costs only
~4 ms (dense) and ~11 ms including TF-IDF; **no latency advantage from slot adapters**; on this
small sample slot_full is slower than MiniLM RAG (context length confound).

### 5.6 Removal / reload / integrity

Slot-0 removal check (8 probes): 1/8 correct before, 1/8 after removal (0 answers changed —
consistent with adapters having no measurable effect), **8/8 identical after reload**, base SHA-256
unchanged, 0 trainable base parameters, registry + per-adapter SHA-256 recorded. Atomic adapter
save (`tmp` + `os.replace`) and index artifact checksum verified against registry.

---

## 6. Direct answers to the user's hypotheses

1. **"Topic-wise slots instead of slices, raw web text without QA pairs" — built and tested, but
   it does not internalize facts.** Automatic topic slots + 63k-sentence index work mechanically,
   yet raw-text NLL slot adapters (rank 32, +0.19% params, 131k tokens/slot, 2 epochs) give
   **−0.0018 held-out NLL**, **+1.25 pts MC (ns, wrong-slot same)**, **+0.8 pts open (ns)**.
   A raw web-text adapter trained only with next-token CE learns a tiny non-specific shift, not
   slot facts. More epochs at lr 1e-3 overfit (held-out NLL −0.07…−0.14).

2. **"Add everything RAG has so no RAG fallback is needed" — RAG-like capability was added to the
   slot system, but the result is retrieval, not internalized Freeze.** The sentence index +
   base-model `in_mean` hybrid retrieval + provenance (URLs) + registry/reload/removal now gives
   92.5–93.1% MC / 63.3% open **when retrieved evidence is injected into the prompt** — matching
   (slightly above, on near-verbatim probes) MiniLM RAG. Without prompt context, Freeze-only is
   5.5–7% open / ~51% MC / ~5% base draft. **No-fallback production-grade Freeze is NOT achieved**:
   the slot index is effectively a RAG store, and the adapter contributes nothing measurable on
   top of it. Honest framing: Exp26 shows raw-text Freeze = weak internal adapter + genuine
   in-project RAG index; it does not eliminate the need for evidence injection or fallback.

3. **"Live per-token verifier against the slot, tell the model when wrong, it can excuse in its
   own style" — partial mechanism works, the strong claim does not.** The hard numeric gate is
   real (91 tokens blocked, one clean correction 10→200; unsupported 26.6→18.8%) but only numbers
   can be checked exactly per token; entity/word-level claims are only checked post-draft. Being
   told "you conflict with the evidence" improved 24/128 drafts slightly (7.0→10.9% acc,
   unsupported 18.8→12.5%) but produced **zero hedges/apologies**, and remaining unsupported
   claims stayed at 12.5%. At 0.5B it does not reliably self-correct or "excuse"; the verifier is
   also bounded by top-4 retrieval quality and adds token-by-token decode cost (~160 ms for 8
   tokens without cache).

4. **"Does raw web text give style / better reasoning?" — not supported by this experiment.**
   Held-out NLL did not improve; MC and open accuracy did not improve; format validity stayed
   100% (no regression either); answer length changed only 24.8→25.4 chars; no hedges appeared.
   Raw web text was valuable as **retrieval corpus/provenance**, not as a reasoning/style teacher
   for tiny adapters. No GSM8K/reasoning benchmark was run here, so this is evidence against the
   claim in this setup, not a universal impossibility proof.

5. **Production-grade scorecard:** what exists now — atomic adapter/index artifacts with SHA-256,
   registry with hyperparameters, base-immutability check, reload and removal check, sentence
   provenance (URL), hybrid self-contained retrieval (no external embedder required), cheap
   routing (~4 ms). What is missing — multi-seed, larger base, harder/open QA queries, multi-hop
   and reranker, real serving concurrency/observability/fallback policy, timestamps (dataset has
   none), poisoning/licensing/quality filtering, non-numeric verification, KV-cache gate, and
   adapter training that actually learns facts without QA pairs. This remains a research
   prototype, not production-ready.

---

## 7. Limitations

- Single seed, single 0.5B model, single T4; 10k docs / 2.1M train tokens is a proxy scale.
- MC/open probes are auto-built from raw train sentences; the query is close to the indexed
  sentence (recall@4 100%), so main accuracy is an upper bound; degraded-query stress test drops
  routing to 74% and shows dense/MiniLM weakness, while hybrid stays high via lexical overlap.
- KMeans topics are noisy/overlapping; no manual topic labels, no hierarchical slots.
- No true question-paraphrase or multi-hop evaluation; no reasoning benchmark; no QA pairs anywhere
  in training (by request), so the comparison with Exp24's QA-trained synthetic Freeze is across
  different tasks (Exp24 facts were synthetic templates; Exp26 facts are raw web sentences).
- `dates` field is empty in FineWeb-Edu `sample-10BT`; index provenance is URL-only.
- Token gate covers numeric spans only; repair prompt is fixed; 0.5B self-correction and hedging
  are weak; latency sample is small (32 paired samples).
- Run notes: the first full pass crashed at repair mapping (list-index bug, fixed and smoke-tested
  before the final run); the numeric gate was strengthened from prefix-only to prefix + exact
  closure on number boundary before the final numbers (v1 numbers are not used in this report).
  `slot_seed0_final.log` reuses cached data/adapters, so data/training lines are in
  `slot_seed0_data_train.log`; `debug_train.json` documents the overfit diagnosis.

---

## 8. Bottom line

Exp26 built the requested real-web, no-QA-pairs, topic-slot Freeze with sentence-level slot
indexing, provenance, RAG-style hybrid retrieval, registry/checksums, and a live evidence-gated
decoder with correction turn. It answers the core question honestly and negatively for the
internal-adapter premise: **raw-text next-token training of tiny slot adapters does not produce
measurable factual recall or reasoning/style gains at this scale (held-out NLL −0.0018, MC +1.25
pts ns, open +0.8 pts ns, wrong-slot adapter equally good); the gains come from the sentence index
feeding evidence into the prompt (92.5–93.1% MC / 63.3% open on easy near-verbatim probes), which
is RAG-like retrieval, not internalized Freeze.** The live numeric token gate is a real working
piece but narrow, and telling the model it is wrong yields only small, unreliable self-correction
with zero hedging. No-fallback production-grade Freeze is not reached; the next honest step is
either (a) stronger internalization supervision (derived QA/cloze training, larger model/budget,
multi-seed) or (b) explicitly ship Freeze as an adapter-augmented retrieval system with measured
fallback rate, not as a RAG replacement.
