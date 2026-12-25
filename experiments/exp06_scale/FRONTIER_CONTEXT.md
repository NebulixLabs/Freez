# Frontier benchmark context (verified 2026-12-19)

This file is **context only**. Exp6's design targets 5M–30M-parameter models; the
CPU-lite execution actually run here trains 0.3M–1.4M-parameter models. Nothing here is
a like-for-like comparison. Frontier scores are included to answer "where is the frontier?"
and to keep the final report honest about the gap.

## Method

- Primary sources first: OpenAI model pages, Anthropic model pages/system cards.
- Independent leaderboards (Artificial Analysis, Vals, etc.) are used only as
  cross-checks and are labelled.
- No invented numbers. A model/score that cannot be verified is marked **unverified**.
- Scores from different developers use different harnesses, tools, effort settings and
  dates; small gaps are not meaningful.

## OpenAI (verified from OpenAI pages)

| Model | Release | GPQA Diamond | Other headline scores | Context | Source |
|---|---|---|---|---|---|
| GPT-6 Astra | 2026-09-03 | 96.0% (OpenAI); 96.3% (AA independent) | FrontierMath T4 v2 97.6%; HLE w/ tools 57.2%; Terminal-Bench 4.0 57.9%; ARC-AGI-3 99.9%; ExploitBench 100% | 1.05M | openai.com/index/gpt-6-astra |
| GPT-6.2 Astra | 2026-11-17 | 97.0% (OpenAI/DataCamp) | Agents' Last Exam +5.2 pts vs GPT-6 Astra; GPQA 97.0% | 1.05M | openai.com/index/introducing-gpt-6-2-astra-sol |
| GPT-6.3 Astra | 2026-12-11 | — | Vals Code Migration v1.1 89.6% | 1.05M | openai.com/index/introducing-gpt-6-3-astra |
| GPT-6.1 Sol | 2026-09-29 | — | Relative gains only on the model page | — | openai.com/index/introducing-gpt-6-1-sol |
| GPT-6 Sol / Luna | 2026-09-22 | — | Family expansion; no complete public table in the pages fetched | — | openai.com/index/introducing-gpt-6-sol-and-luna |
| GPT-5.6 Sol | 2026-07-09 | 94.6% | SWE-Bench Pro 64.6% | 1.05M | openai.com/index/gpt-5-6 |
| GPT-5.5 | 2026 | 93.6% | — | 1.05M | openai.com/index/gpt-5-6 (table) |
| GPT-5.4 | 2026-03-05 | 92.8% | — | 1.05M | openai.com/index/introducing-gpt-5-4 |
| GPT-5 | 2025-08-07 | 85.7% (no tools) | SWE-bench Verified 74.9%; AIME 2025 94.6%; MultiChallenge 69.6% | 400K | openai.com/index/introducing-gpt-5-for-developers |
| o3 | 2025-04 | 83.3% | SWE-bench Verified 69.1% | 200K | openai.com/index/introducing-gpt-5-for-developers |
| o4-mini | 2025-04 | — | AIME 2025 92.7% | — | same |
| o1 | 2024-12-17 | 75.7% | MMLU 91.8%; MATH 96.4%; SWE-bench Verified 48.9% | — | openai.com/index/o1-and-new-tools-for-developers |

**Not published (primary) for GPT-6.x:** MMLU, MMLU-Pro, HumanEval, GSM8K, IFEval were
not present on the 2026 OpenAI pages fetched. The GPT-5 MMLU-Pro 87.1% figure is
third-party only; do not cite it as OpenAI's.

## Claude (Anthropic primary sources, verified 2026-12-19)

Anthropic's current lineup has three capability tiers — **Opus**, **Sonnet**, **Haiku** —
plus **Fable** (generally available frontier tier) and **Mythos** (the same underlying
model as Fable with fewer safeguards, available only through trusted-access programs).
Fable/Mythos therefore are two safeguard configurations of one model, not two different
capability tiers.

### Launch-table verification (Anthropic announcement page, fetched verbatim)

The [Claude Fable 5.1 & Mythos 5.1 announcement](https://www.anthropic.com/claude-fable-and-mythos-5-1)
(Sep 2026) states Fable and Mythos are the same model with different safeguards and reports:

| Benchmark | Fable 5.1 | Fable 5 | Opus 5 |
|---|---|---|---|
| Terminal-Bench-Science 0.1 | 52.6% | 24.7% | 29.0% |
| Terminal-Bench 4.0 | 55.8% (60.9% Mythos 5.1) | 42.0% | 52.3% |
| GDPval-AA v2 | 1853 | 1723 | 1824 |
| OSWorld 2.0 (partial / strict) | 77.9% / 41.7% | 72.9% / 36.1% | 75.4% / 39.6% |
| Humanity's Last Exam (no tools / tools) | 60.9% / 65.0% | 57.8% / 63.8% | 56.6% / 63.6% |
| AutomationBench | 31.4% | 17.1% | 26.9% |
| CursorBench 3.2.0 | 73.4% | 70.5% | 70.0% |

### Anthropic system-card rows (primary URLs; PDF values collected by research agent)

| Model | Release | Verified primary scores | Source |
|---|---|---|---|
| Claude Fable 5.2 / Mythos 5.2 | 2026-11-09 | SWE-bench Pro 93.0%; FrontierSWE v2 69.9%; HLE (tools) 74.2%; GMMLU 96.0%; GDPval-AA v2.1 1831; TB-Science 0.1 74.6% Fable / 75.3% Mythos | [system card](https://www.anthropic.com/claude-fable-5-2-mythos-5-2-system-card) |
| Claude Fable 5.1 / Mythos 5.1 | 2026-09 | SWE-bench Pro 81.2%; FrontierSWE 56.3%; HLE (tools) 65.0%; TB 4.0 55.8% / 60.9% Mythos; GDPval-AA v2 1853 | [announcement](https://www.anthropic.com/claude-fable-and-mythos-5-1) |
| Claude Fable 5 / Mythos 5 | 2026-06-09 | Exists; launch page gives TB 4.0 42.0%, HLE (tools) 63.8%, GDPval-AA v2 1723. Full card values not consolidated here | [card](https://www.anthropic.com/claude-fable-5-mythos-5-system-card) |
| Claude Opus 5.5 | 2026-09-22 | SWE-bench Pro 89.9%; FrontierCode 1.1 54.4%; TB 4.0 66.4%; HLE (tools) 67.7%; GDPval-AA v2.1 1846 | [card](https://www.anthropic.com/claude-opus-5-5-system-card) |
| Claude Opus 5 | 2026-07-24 | SWE-bench Verified 96.0%; SWE-bench Pro 79.2%; ARC-AGI-2 90.4%; HLE (tools) 63.6–64.7% depending on table/harness; GDPval-AA v2 1824 | [card](https://www.anthropic.com/claude-opus-5-system-card) |
| Claude Opus 4.8 | 2026-05-28 | SWE-bench Verified 88.6%; SWE-bench Pro 69.2%; TB 2.1 74.6%; GPQA Diamond 93.6%; HLE (tools) 57.9%; OSWorld-Verified 83.4% | [card](https://www.anthropic.com/claude-opus-4-8-system-card) |
| Claude Opus 4.7 | 2026-04-16 | SWE-bench Verified 87.6%; SWE-bench Pro 64.3%; GPQA Diamond 94.2%; MMMLU 91.5%; HLE (tools) 54.7%; OSWorld 78.0% | [card](https://www.anthropic.com/claude-opus-4-7-system-card) |
| Claude Opus 4.6 | 2026-02-05 | SWE-bench Verified 80.8%; GPQA Diamond 91.3%; MMMLU 91.1%; AIME 2025 (no tools) 99.79%; TB 2.0 65.4%; OSWorld 72.7% | [card](https://www.anthropic.com/claude-opus-4-6-system-card) |
| Claude Opus 4.5 | 2025-11-24 | SWE-bench Verified 80.9%; GPQA Diamond 87.0%; MMMLU 90.8%; AIME 2025 (no tools) 92.77%; TB 2.0 59.3%; OSWorld 66.3% | [card](https://www.anthropic.com/claude-opus-4-5-system-card) |
| Claude Opus 4.1 | 2025-08-05 | SWE-bench Verified 74.5% | [announcement](https://www.anthropic.com/news/claude-opus-4-1) |
| Claude Opus 4 / Sonnet 4 | 2025-05-22 | SWE-bench Verified 72.5% (Opus 4) / 72.7% (Sonnet 4) | [announcement](https://www.anthropic.com/news/claude-4) |
| Claude Sonnet 5.5 | 2026-09-28 | SWE-bench Pro 81.3%; HLE (tools) 64.5%; OSWorld 2.1 80.1%; GDPval-AA v2.1 1844; AutomationBench 44.7% | [card](https://www.anthropic.com/claude-sonnet-5-5-system-card) |
| Claude Sonnet 5 | 2026-06-30 | SWE-bench Pro 63.2%; Terminal-Bench 2.1 80.4%; HLE (tools) 57.4%; OSWorld-Verified 81.2%; GDPval-AA v2 1618 | [card](https://www.anthropic.com/claude-sonnet-5-system-card) |
| Claude Sonnet 4.6 | 2026-02-17 | SWE-bench Verified 79.6%; GPQA Diamond 89.9%; MMMLU 89.3%; AIME 2025 (no tools) 95.6%; TB 2.0 59.1%; OSWorld-Verified 72.5% | [card](https://www.anthropic.com/claude-sonnet-4-6-system-card) |
| Claude Sonnet 4.5 | 2025-09-29 | SWE-bench Verified 77.2%; GPQA Diamond 83.4%; MMMLU 89.1%; TB 2.0 50.0%; OSWorld 61.4% | [card](https://www.anthropic.com/claude-sonnet-4-5-system-card) |
| Claude Sonnet 3.7 | 2025-02-24 | SWE-bench Verified 70.3% with scaffold / 63.7% without | [announcement](https://www.anthropic.com/news/claude-3-7-sonnet) |
| Claude Haiku 5.5 | 2026-10-07 | SWE-bench Pro 64.8%; HLE (tools) 57.4%; OSWorld 2.1 72.4%; GDPval-AA v2.1 1620; TB 4.0 39.2% | [card](https://www.anthropic.com/claude-haiku-5-5-system-card) |
| Claude Haiku 4.5 | 2025-10-15 | SWE-bench Verified 73.3%; Terminal-Bench 40.21% (no thinking) / 41.75% (32K thinking) | [announcement](https://www.anthropic.com/news/claude-haiku-4-5) |

**Not verified / absent (do not invent):**
- **Claude Haiku 4** (non-.5): no primary Anthropic record found; Anthropic docs list
  Haiku 4.5 as legacy and Haiku 5.5 as current.
- **Claude 3 / 3.5 family** (3 Opus/Sonnet/Haiku, 3.5 Sonnet/Haiku): system cards exist,
  but their exact scores were not consolidated in this pass.
- **Classic MMLU / HumanEval / MATH / GSM8K / IFEval** on the newest models are largely
  not reported on Anthropic cards; aggregator values are unverified.

### OpenAI GPT-6 Astra comparison table (OpenAI-run/copied; cross-check only)

The GPT-6 Astra page (OpenAI, 2026-09-03) compares Claude Fable 5.1, Fable 5 and
Opus 5. Those are **OpenAI-run or OpenAI-copied** numbers, not Anthropic primary scores;
the Anthropic primary table above supersedes them where both exist. Selected rows:
GPQA Diamond 93.7% / 92.6% / 93.7%; HLE w/ tools 65.0% / 63.8% / 63.6%;
FrontierMath Tier 4 v2 87.8% / 90.2% / 73.2%; Terminal-Bench 4.0 55.8% / 44.5% / 52.6%;
ARC-AGI-2 90.0% / 89.2% / 90.4%. Footnote: ScreenSpot-Pro and ExploitGym Fable scores
come from **Mythos**, described as "Fable with fewer safeguards" — matching Anthropic's
own disclosure.

## What this means for Exp6

- Frontier models sit above 90% on GPQA Diamond, above 90% on ARC-AGI-2, and above 55% on
  Terminal-Bench 4.0. A 0.3M–1.4M model trained on a few million tokens will be near chance
  on most such benchmarks; that is expected, not a bug in the architecture.
- The honest comparison set for Exp6 is **parameter-matched models** (Pythia-70M/160M,
  GPT-2 124M, SmolLM-135M) plus a same-data standard-transformer baseline. Those remain
  reference-only because their training data/token budgets differ.
- Scaling-law projections can show whether the trend is healthy; they cannot close a
  ~100,000× parameter/compute gap, and this document says so explicitly.
- Claude/GPT-6 scores are included only so the final report can state the frontier
  context without pretending the small models are competitive with it.
