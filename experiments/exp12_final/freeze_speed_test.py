"""DISABLED — flawed/untested Freeze-vs-RAG speed estimate (never produced valid data).

Why disabled: the original script computed `t_base + t_freeze * 0.1` (a synthetic
estimate, not a measurement), misused `forward_hidden` output as if it were
logits for the gate, and never wrote a valid result file. It must NOT be cited
as evidence for Freeze speed or Freeze-vs-RAG superiority.

Only valid measured Freeze-vs-RAG numbers are from Exp6:
  experiments/exp6_scale/results/rag/rag_results.json
  - toy 476k-param v3_nano vs TF-IDF unigram top-4, batch 8 CPU, 128 q/split
  - NLL gain (Freeze - RAG): test_mem +0.00459 CI [0.00265, 0.00652];
    test_gen +0.00337 CI [0.00129, 0.00570]
  - latency: test_mem Freeze 3.88 ms/q vs RAG 2.09 ms/q (Freeze slower);
    test_gen Freeze 1.11 ms/q vs RAG 1.95 ms/q (Freeze faster)
  - size: Freeze 6,606,961 B vs RAG 18,260,708 B

No matched Exp12 Freeze-vs-dense-Embedding-RAG benchmark was run.
"""
import sys

if __name__ == "__main__":
    sys.stderr.write(
        "freeze_speed_test.py is disabled: it was a flawed synthetic estimate, "
        "not a valid measurement. See EXP12_FINAL_REPORT.md section 6.\n"
    )
    raise SystemExit(1)
