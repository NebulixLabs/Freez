"""Exp7: Aggregate results, compute mathematical comparison, produce final analysis.

Answers:
  1. Optimal D/N ratio for Anthracite v3 architecture
  2. v4 MoLE vs v3 vs Standard transformer at Chinchilla-optimal training
  3. Freeze intelligence: tokens/param efficiency curve
  4. Benchmark comparison (from exp6_bench.py output)
  5. Mathematical projection to frontier-model territory
"""
import json, math, os, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, ROOT)


def load_json(p):
    if os.path.exists(p):
        return json.load(open(p))
    return None


def nats_to_bpb(nll):
    return nll / math.log(2)


def main():
    out = {}

    # ---- 1. Chinchilla ratio study ----
    ratio = load_json(os.path.join(RESULTS, "ratio_study", "ratio_results.json"))
    if ratio:
        rows = ratio.get("rows", [])
        # Find optimal D/N for v3_nano
        v3_rows = [r for r in rows if "v3_nano" in r["run"]]
        v3_rows.sort(key=lambda x: x["tokens"])
        if len(v3_rows) >= 2:
            best = min(v3_rows, key=lambda x: x["final_val_nll"])
            worst = max(v3_rows, key=lambda x: x["final_val_nll"])
            improvement = worst["final_val_nll"] - best["final_val_nll"]
            opt_ratio = best["tokens_per_param"]
            print(f"=== Chinchilla Study (v3_nano) ===")
            for r in v3_rows:
                marker = " ← BEST" if r["run"] == best["run"] else ""
                print(f"  D={r['tokens']:>10,} D/N={r['tokens_per_param']:>5.1f}  "
                      f"NLL={r['final_val_nll']:.4f}  BPB={r['final_val_bpb']:.4f}{marker}")
            print(f"  Best D/N = {opt_ratio:.1f}  Improvement over worst: {improvement:.4f} NLL")
            print()
            out["chinchilla"] = {
                "v3_nano_rows": v3_rows,
                "best_run": best["run"],
                "best_ratio_D_N": opt_ratio,
                "nll_improvement_vs_worst": round(improvement, 4),
                "ppl_improvement": round(math.exp(improvement), 2),
            }

        # ---- 2. Architecture comparison ----
        arch_rows = {r["run"]: r for r in rows}
        v3_10m = arch_rows.get("v3_nano_10M")
        v4_10m = arch_rows.get("v4_nano_10M")
        std_10m = arch_rows.get("standard_10M")
        print("=== Architecture Comparison @ 10M tokens ===")
        for name, r in [("v3_nano (476k, looped)", v3_10m),
                         ("v4_nano (437k, MoLE)", v4_10m),
                         ("standard_nano (796k, baseline)", std_10m)]:
            if r:
                print(f"  {name:35s}: NLL={r['final_val_nll']:.4f}  BPB={r['final_val_bpb']:.4f}  "
                      f"params={r['n_params']:,}  D/N={r['tokens_per_param']:.1f}")
        if v3_10m and v4_10m:
            diff = v3_10m["final_val_nll"] - v4_10m["final_val_nll"]
            print(f"\n  v4 vs v3 NLL diff: {diff:+.4f}  "
                  f"({'v4 wins' if diff > 0 else 'v3 wins'})")
        print()
        out["architecture"] = {
            "v3_nano_10M": v3_10m,
            "v4_nano_10M": v4_10m,
            "standard_10M": std_10m,
        }

    # ---- 3. Freeze Intelligence Scaling ----
    fr_scale = load_json(os.path.join(RESULTS, "freeze_scale", "freeze_scale_results.json"))
    if fr_scale:
        print("=== Freeze Intelligence Scaling ===")
        print(f"  {'Corpus tok':>12}  {'tok/FrzPrm':>12}  {'Base NLL':>9}  "
              f"{'Oracle NLL':>10}  {'Oracle Gain%':>13}  {'Slices':>10}  {'Smart?':>7}")
        smart_threshold_pct = 0.5  # 0.5% gain = model is "getting smarter"
        freeze_data = []
        for tag, m in sorted(fr_scale.get("results", {}).items(),
                              key=lambda x: x[1].get("corpus_tokens", 0)):
            is_smart = m["oracle_gain_pct"] >= smart_threshold_pct
            smart_str = "YES" if is_smart else "no"
            print(f"  {m['corpus_tokens']:>12,}  {m['corpus_tokens_per_freeze_param']:>12.3f}  "
                  f"{m['nll_base']:>9.4f}  {m['nll_oracle']:>10.4f}  "
                  f"{m['oracle_gain_pct']:>13.2f}%  "
                  f"{m.get('slices_trained',0):>5}/{m.get('slices_total',0):<5}  {smart_str:>7}")
            freeze_data.append(m)

        if len(freeze_data) >= 2:
            # Find the minimum corpus size where model is "smart" (oracle gain > 0.5%)
            smart_points = [m for m in freeze_data if m["oracle_gain_pct"] >= smart_threshold_pct]
            if smart_points:
                min_smart = min(smart_points, key=lambda x: x["corpus_tokens"])
                print(f"\n  Min corpus for 'smart' gain (>{smart_threshold_pct}%): "
                      f"{min_smart['corpus_tokens']:,} tokens "
                      f"({min_smart['corpus_tokens_per_freeze_param']:.2f} tok/freeze_param)")
            print()
        out["freeze_scale"] = {
            "results": list(fr_scale.get("results", {}).values()),
            "checkpoint": fr_scale.get("checkpoint"),
        }

    # ---- 4. Benchmark summary ----
    bench_dir = os.path.join(RESULTS, "bench")
    bench_data = {}
    if os.path.isdir(bench_dir):
        for name in sorted(os.listdir(bench_dir)):
            p = os.path.join(bench_dir, name, "bench_results.json")
            if os.path.exists(p):
                bench_data[name] = json.load(open(p))
    if bench_data:
        print("=== Benchmark Results ===")
        tasks = ["wikitext", "piqa", "hellaswag", "arceasy", "winogrande", "openbookqa"]
        header = f"{'Model':22s} {'Params':>8}"
        for t in tasks:
            header += f"  {t[:7]:>8}"
        print(header)
        for name, bd in sorted(bench_data.items(), key=lambda x: x[1].get("params", 0)):
            N = bd.get("params", "?")
            row = f"{name:22s} {str(N):>8}"
            for t in tasks:
                tv = bd.get("tasks", {}).get(t, {})
                v = tv.get("acc", tv.get("bits_per_byte", tv.get("bpb", None)))
                row += f"  {f'{v:.3f}' if v is not None else '   -  ':>8}"
            print(row)
        out["benchmarks"] = bench_data

    # ---- 5. Mathematical projection ----
    # Using Chinchilla scaling: NLL(N, D) = E + A/N^alpha + B/D^beta
    # Based on Exp6 fit: alpha=0.052, beta=0.206, E≈0, A=5.48, B=92.3
    # (These are from Exp6, so only indicative for Exp7)
    exp6_fit = {"E": 0.0, "A": 5.48, "alpha": 0.052, "B": 92.3, "beta": 0.206}

    def project_nll(N, D, fit=exp6_fit):
        return fit["E"] + fit["A"] / (N ** fit["alpha"]) + fit["B"] / (D ** fit["beta"])

    print("=== Mathematical Projections (using Exp6 scaling fit as reference) ===")
    print("  Note: These are indicative only; fit uncertainty is high (CI wide)")
    targets = [
        ("1M params, 20M tok",   1_000_000,    20_000_000),
        ("5M params, 100M tok",  5_000_000,   100_000_000),
        ("50M params, 1B tok",  50_000_000, 1_000_000_000),
        ("500M params, 10B tok",500_000_000,10_000_000_000),
    ]
    for label, N, D in targets:
        nll = project_nll(N, D)
        bpb = nll / math.log(2)
        ppl = math.exp(nll)
        print(f"  {label:30s}: NLL={nll:.3f}  BPB={bpb:.3f}  PPL={ppl:.1f}")
    print()
    print("  Reference BPB (different vocab/data, NOT directly comparable):")
    print("  GPT-2 (1.5B params): ~1.0 BPB on web text")
    print("  LLaMA-7B: ~0.73 BPB on common benchmarks")
    print("  Frontier models (GPT-6/Claude Opus level): estimated 0.5-0.6 BPB")
    print()
    print("  HONEST CAVEAT: our vocabulary is 2048 (vs GPT-4's 100k).")
    print("  With 2048 vocab, BPB cannot be directly compared to frontier models.")
    print("  Frontier-level performance requires: 16k+ vocab, 1B+ tokens, 100M+ params.")

    # Save full output
    out["projections"] = {
        "scaling_fit_from_exp6": exp6_fit,
        "targets": [{"label": l, "N": N, "D": D,
                     "projected_nll": round(project_nll(N, D), 3),
                     "projected_bpb": round(project_nll(N, D) / math.log(2), 3)}
                    for l, N, D in targets],
    }
    with open(os.path.join(RESULTS, "exp7_analysis.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nFull analysis saved -> {os.path.join(RESULTS, 'exp7_analysis.json')}")


if __name__ == "__main__":
    main()
