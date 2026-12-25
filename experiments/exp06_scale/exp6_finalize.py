"""Aggregate Exp6 component results into pre-registered criteria C1-C10.

This script only reads artifacts; it does not fit or tune anything. Missing
components are reported as FAIL with an explicit reason (never silently passed).

Usage:
  python exp6_finalize.py --scaling results/scaling/scaling_results.json \
      --freeze-eval results/freeze_eval/freeze_eval_results.json \
      --freeze-dir results/freeze \
      --rag results/rag/rag_results.json \
      --bench-dir results/bench \
      --runs-dir runs/scaling \
      --prereg PREREGISTRATION.json \
      --out results/criteria_results.json
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

BENCH_PRIMARY = {
    "wikitext": ("bits_per_byte", False),
    "lambada": ("acc_exact_teacher_greedy", True),
    "piqa": ("acc", True),
    "hellaswag": ("acc", True),
    "arceasy": ("acc", True),
    "winogrande": ("acc", True),
    "openbookqa": ("acc", True),
}


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def crit(name, ok, detail):
    return {"name": name, "pass": bool(ok), "detail": detail}


def slope_ci(x, y):
    """OLS slope of y on x with 95% CI; x = log10(N)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n < 3:
        return None
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    if sxx <= 0:
        return None
    b = float(((x - xm) * (y - ym)).sum() / sxx)
    a = float(ym - b * xm)
    resid = y - (a + b * x)
    dof = n - 2
    s2 = float((resid ** 2).sum() / dof)
    se = math.sqrt(max(s2, 0.0) / sxx)
    try:
        from scipy.stats import t as tdist
        tcrit = float(tdist.ppf(0.975, dof))
    except Exception:
        tcrit = 1.96
    return {"slope_per_decade": b, "se": se,
            "ci95": [b - tcrit * se, b + tcrit * se],
            "n": n, "intercept": a}


def evaluate_bench(bench_dirs):
    entries = []
    for d in sorted(bench_dirs):
        for p in sorted(glob.glob(os.path.join(d, "**", "bench_results.json"), recursive=True)):
            try:
                r = load_json(p)
            except Exception:
                continue
            if not r.get("tasks"):
                continue
            # derive a readable model name from path if needed
            if not r.get("model_name"):
                r["model_name"] = os.path.basename(os.path.dirname(p))
            entries.append(r)
    models = []
    for r in entries:
        models.append({"model_name": r.get("model_name"),
                       "params": int(r.get("params", 0)),
                       "path": r.get("checkpoint", "")})
    models.sort(key=lambda m: (m["params"], str(m["model_name"])))
    # group by task and (for wikitext) token limit
    groups = {}
    for r in entries:
        for task, tr in r.get("tasks", {}).items():
            if task not in BENCH_PRIMARY or "error" in tr:
                continue
            metric, higher = BENCH_PRIMARY[task]
            if metric not in tr:
                continue
            key = task
            if task == "wikitext":
                key = f"wikitext_limit_{r.get('wikitext_limit', 0)}"
            groups.setdefault(key, []).append({
                "model_name": r.get("model_name"), "params": int(r.get("params", 0)),
                "metric": metric, "higher_is_better": higher,
                "value": float(tr[metric]), "n": tr.get("n", tr.get("n_tokens")),
                "task": task,
            })
    trends = {}
    improved_any = []
    for key, rows in groups.items():
        rows.sort(key=lambda z: z["params"])
        # collapse duplicate model names/params (keep the latest file)
        uniq = {}
        for z in rows:
            uniq[z["params"]] = z
        rows = sorted(uniq.values(), key=lambda z: z["params"])
        if len(rows) < 3:
            trends[key] = {"n_models": len(rows), "status": "need>=3 models", "rows": rows}
            continue
        x = [math.log10(z["params"]) for z in rows]
        y = [z["value"] for z in rows]
        sc = slope_ci(x, y)
        higher = rows[0]["higher_is_better"]
        diffs = [y[i + 1] - y[i] for i in range(len(y) - 1)]
        monotone = all(d > 0 for d in diffs) if higher else all(d < 0 for d in diffs)
        ci_improves = False
        if sc:
            ci_improves = (sc["ci95"][0] > 0) if higher else (sc["ci95"][1] < 0)
        trends[key] = {"n_models": len(rows), "metric": rows[0]["metric"],
                       "higher_is_better": higher, "rows": rows,
                       "slope": sc, "monotone_improving": bool(monotone),
                       "ci_excludes_zero_improving": bool(ci_improves)}
        if monotone or ci_improves:
            improved_any.append(key)
    return {"models": models, "trends": trends, "improved_tasks": improved_any,
            "criterion_9_pass": bool(improved_any)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scaling", default=None)
    ap.add_argument("--freeze-eval", default=None)
    ap.add_argument("--freeze-dir", default=None)
    ap.add_argument("--rag", default=None)
    ap.add_argument("--bench-dir", default=None)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--prereg", default=None)
    ap.add_argument("--prereg-root", default=HERE)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = {"criteria": [], "components": {}}

    # ---------------- C1-C3 scaling
    scaling = load_json(args.scaling) if args.scaling and os.path.exists(args.scaling) else None
    out["components"]["scaling"] = {"path": args.scaling, "present": scaling is not None}
    crits = out["criteria"]
    if scaling is None:
        crits.append(crit("C1_scaling_runs_complete_and_finite", False, "scaling_results.json missing"))
        crits.append(crit("C2_monotone_bpb_N_and_D", False, "scaling_results.json missing"))
        crits.append(crit("C3_scaling_fit_and_loro", False, "scaling_results.json missing"))
    else:
        fit = scaling.get("fit", {})
        run_dirs = []
        if args.runs_dir and os.path.isdir(args.runs_dir):
            run_dirs = sorted([d for d in glob.glob(os.path.join(args.runs_dir, "*"))
                               if os.path.isdir(d)])
        c1_runs = {}
        all_ok = True
        for d in run_dirs:
            nm = os.path.basename(os.path.normpath(d))
            sp = os.path.join(d, "train_summary.json")
            complete = os.path.exists(sp)
            finite = True
            last_train = None
            val_final = None
            n_eval = 0
            lp = os.path.join(d, "train_log.jsonl")
            if os.path.exists(lp):
                for line in open(lp, encoding="utf-8"):
                    try:
                        rec = json.loads(line)
                    except Exception:
                        finite = False
                        continue
                    if "train_nll" in rec:
                        last_train = float(rec["train_nll"])
                        finite = finite and math.isfinite(last_train)
                    if "val" in rec:
                        v = float(rec["val"]["nll"])
                        finite = finite and math.isfinite(v)
                        val_final = v
                        n_eval += 1
            if complete:
                sm = load_json(sp)
                val_final = float(sm["final_val"]["nll"])
            train_lt_val = (last_train is not None and val_final is not None and last_train < val_final)
            ok = bool(complete and finite and train_lt_val and n_eval >= 1)
            all_ok = all_ok and ok
            c1_runs[nm] = {"complete": complete, "finite": finite,
                           "last_train_nll": last_train, "final_val_nll": val_final,
                           "final_train_lt_val": train_lt_val, "n_val_evals": n_eval}
        if not run_dirs:
            all_ok = False
        crits.append(crit("C1_scaling_runs_complete_and_finite", all_ok,
                          {"runs": c1_runs, "runs_dir": args.runs_dir}))
        # C2 monotone
        pts = scaling.get("points", [])
        by_run = {}
        for p in pts:
            if p.get("source") == "eval":
                by_run.setdefault(p["run"], []).append(p)
        d_mono = {}
        for run, rows in by_run.items():
            rows.sort(key=lambda z: z["D"])
            vals = [z["bpt"] for z in rows]
            d_mono[run] = {"n": len(vals), "monotone_decreasing": all(vals[i + 1] < vals[i] for i in range(len(vals) - 1)),
                           "bpt": vals, "D": [z["D"] for z in rows]}
        fp = sorted(scaling.get("final_points", []), key=lambda z: (z["N"], z["D"]))
        n_vals = [z["bpt"] for z in fp]
        # require common D for N monotonicity check
        Ds = [z["D"] for z in fp]
        same_D = len(set(Ds)) <= 1
        n_mono = same_D and len(n_vals) >= 2 and all(n_vals[i + 1] < n_vals[i] for i in range(len(n_vals) - 1))
        c2_ok = bool(n_mono and d_mono and all(v["monotone_decreasing"] for v in d_mono.values()))
        crits.append(crit("C2_monotone_bpb_N_and_D", c2_ok,
                          {"N_final_bpt": n_vals, "N_final_D": Ds, "same_D": same_D,
                           "N_monotone_decreasing": n_mono, "D_runs": d_mono}))
        loro = scaling.get("leave_one_run_out", [])
        max_loro = max([z["rmse_bpt"] for z in loro], default=None)
        c3_ok = bool(fit.get("r2_log", 0) >= 0.98 and max_loro is not None and max_loro <= 0.03)
        crits.append(crit("C3_scaling_fit_and_loro", c3_ok,
                          {"r2_log": fit.get("r2_log"), "r2_linear": fit.get("r2_linear"),
                           "rmse_bpt": fit.get("rmse_bpt"), "max_loro_rmse_bpt": max_loro,
                           "lr_n": len(loro), "fit": fit}))

    # ---------------- C4-C7 Freeze
    fe = load_json(args.freeze_eval) if args.freeze_eval and os.path.exists(args.freeze_eval) else None
    out["components"]["freeze_eval"] = {"path": args.freeze_eval, "present": fe is not None}
    if fe is None:
        for nm in ["C4_mem_gain>=1%_CI>0", "C5_gate_beats_controls_test_mem",
                   "C5b_test_gen_harm<=1%", "C6_controls_worse", "C7_index_integrity>=0.999"]:
            crits.append(crit(nm, False, "freeze_eval_results.json missing"))
    else:
        by_name = {c["name"]: c for c in fe.get("criteria", [])}
        for nm in ["C4_mem_gain>=1%_CI>0", "C5_gate_beats_controls_test_mem"]:
            c = by_name.get(nm)
            crits.append(crit(nm, bool(c and c.get("pass")), c.get("detail") if c else "missing"))
        c5b = by_name.get("C5b_test_gen_harm<=1%") or by_name.get("C5b_test_gen_harm<=1%")
        # accept either naming in code
        if c5b is None:
            for k, v in by_name.items():
                if k.startswith("C5b"):
                    c5b = v
                    break
        crits.append(crit("C5b_test_gen_harm<=1%", bool(c5b and c5b.get("pass")),
                          c5b.get("detail") if c5b else "missing"))
        c6 = by_name.get("C6_controls_worse")
        crits.append(crit("C6_controls_worse", bool(c6 and c6.get("pass")),
                          c6.get("detail") if c6 else "missing"))
        c7 = by_name.get("C7_index_integrity>=0.999")
        has_verify = "index_integrity" in fe
        crits.append(crit("C7_index_integrity>=0.999", bool(c7 and c7.get("pass")),
                          {"criterion": c7, "index_integrity": fe.get("index_integrity"),
                           "verified": has_verify}))

    # ---------------- C8 RAG
    rag = load_json(args.rag) if args.rag and os.path.exists(args.rag) else None
    out["components"]["rag"] = {"path": args.rag, "present": rag is not None}
    if rag is None:
        crits.append(crit("C8_freeze_beats_rag_leakfree", False, "rag_results.json missing"))
    else:
        c8 = rag.get("criterion_8")
        crits.append(crit("C8_freeze_beats_rag_leakfree", bool(c8 and c8.get("pass")),
                          c8 if c8 else "criterion_8 missing"))

    # ---------------- C9 benchmarks
    bench = evaluate_bench([args.bench_dir] if args.bench_dir else [])
    out["components"]["bench"] = bench
    crits.append(crit("C9_downstream_benchmark_improves_with_scale",
                      bool(bench["criterion_9_pass"]),
                      {"improved_tasks": bench["improved_tasks"],
                       "trends": {k: {"n_models": v.get("n_models"),
                                       "slope": v.get("slope"),
                                       "monotone": v.get("monotone_improving"),
                                       "ci_imp": v.get("ci_excludes_zero_improving"),
                                       "rows": v.get("rows")}
                                  for k, v in bench["trends"].items()}}))

    # ---------------- C10 artifacts + preregistration
    prereg_ok = False
    prereg_detail = {"checked": False}
    if args.prereg and os.path.exists(args.prereg):
        pr = load_json(args.prereg)
        files = pr.get("files", pr) if isinstance(pr, dict) else {}
        mism = []
        for rel, exp in files.items():
            p = rel if os.path.isabs(rel) else os.path.join(args.prereg_root, rel)
            if not os.path.exists(p):
                mism.append({"file": rel, "error": "missing"})
            else:
                got = sha256_file(p)
                if got != exp:
                    mism.append({"file": rel, "expected": exp, "got": got})
        prereg_ok = len(mism) == 0 and len(files) > 0
        prereg_detail = {"checked": True, "n_files": len(files), "mismatches": mism}
    required = []
    if args.scaling:
        required.append(args.scaling)
    if args.freeze_eval:
        required.append(args.freeze_eval)
    if args.rag:
        required.append(args.rag)
    if args.freeze_dir:
        for fn in ["centroids.pt", "experts.pt", "codes1.npy", "codes2.npy", "freeze_meta.json"]:
            required.append(os.path.join(args.freeze_dir, fn))
    art = {p: os.path.exists(p) for p in required}
    bench_files = bool(bench.get("models"))
    c10_ok = bool(prereg_ok and all(art.values()) and bench_files)
    crits.append(crit("C10_artifacts_and_preregistration", c10_ok,
                      {"preregistration": prereg_detail, "artifacts": art,
                       "benchmarks_present": bench_files}))

    n_pass = sum(1 for c in crits if c["pass"])
    out["n_criteria"] = len(crits)
    out["n_pass"] = n_pass
    out["all_pass"] = n_pass == len(crits)
    out["note"] = ("Criteria are evaluated exactly as pre-registered; failures are reported, "
                   "not hidden. Exp6 small-scale results cannot establish frontier-model superiority.")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"[finalize] {n_pass}/{len(crits)} criteria pass -> {args.out}", flush=True)
    for c in crits:
        print(f"[finalize] {'PASS' if c['pass'] else 'FAIL'} {c['name']}", flush=True)


if __name__ == "__main__":
    main()
