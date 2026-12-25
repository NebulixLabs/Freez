"""Exp7: Chinchilla Token/Param Ratio Study + Architecture Comparison.

Runs:
  1. Chinchilla study: v3_nano at D = {2M, 5M, 10M, 20M} tokens → find optimal D/N
  2. Architecture comparison: v4_nano vs v3_nano vs standard_nano at D=10M (Chinchilla-ish)
  3. Records tokens/param, val_nll at each step, final BPT

Outputs:
  results/ratio_study/ratio_results.json  — per-run final metrics
  results/ratio_study/ratio_curves.json   — training curves per run

Launches all runs in parallel (they're tiny models, T4 fits many at once).
"""
import json, math, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(ROOT, "results", "ratio_runs")
OUT = os.path.join(ROOT, "results", "ratio_study")
DATA = "/content/anthracite/exp7/data_cpu"
os.makedirs(RUNS_DIR, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
STATUS = os.path.join(OUT, "ratio_status.txt")


def note(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(STATUS, "a") as f:
        f.write(line + "\n")


# ---- Experiment design ----
# v3_nano: 476k params, Chinchilla-optimal = 9.5M tokens
# We test: D/N = 4.2, 10.5, 21, 42 (2M, 5M, 10M, 20M tokens)
# Also: v4_nano (437k) and standard_nano (796k) at D=10M for architecture comparison

CHINCHILLA_JOBS = [
    # (run_name, config, tokens, notes)
    ("v3_nano_2M",  "v3_nano",       2_000_000, "D/N=4.2 (undertrained)"),
    ("v3_nano_5M",  "v3_nano",       5_000_000, "D/N=10.5 (near Chinchilla)"),
    ("v3_nano_10M", "v3_nano",      10_000_000, "D/N=21 (Chinchilla-optimal)"),
    ("v3_nano_20M", "v3_nano",      20_000_000, "D/N=42 (over-trained)"),
]

ARCH_JOBS = [
    # Same token budget: 10M (Chinchilla-optimal for ~500k params)
    ("v4_nano_10M",      "v4_nano",      10_000_000, "MoLE, 8 loops, 2 experts"),
    ("standard_10M",     "standard_nano", 10_000_000, "Standard transformer (larger baseline)"),
]

ALL_JOBS = CHINCHILLA_JOBS + ARCH_JOBS

common_args = [
    "--data", DATA, "--seq", "512", "--batch", "16",
    "--lr", "3e-3", "--warmup", "200", "--min-lr-frac", "0.1",
    "--eval-every", "200", "--save-every", "2000",
    "--eval-windows", "64", "--log-every", "100", "--seed", "0",
]


def launch_job(run_name, config, tokens):
    out_dir = os.path.join(RUNS_DIR, run_name)
    os.makedirs(out_dir, exist_ok=True)
    done = os.path.join(out_dir, "train_summary.json")
    if os.path.exists(done):
        note(f"{run_name}: already done, skip")
        return None
    log = open(os.path.join(out_dir, "train.log"), "w")
    cmd = (["python3", "-u", os.path.join(ROOT, "exp7_train.py"),
            "--config", config, "--out", out_dir,
            "--tokens", str(tokens)] + common_args)
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True, env=env)
    note(f"{run_name}: launched pid={p.pid} config={config} tokens={tokens:,}")
    return p


def wait_all(jobs, timeout=7200):
    note(f"waiting for {len(jobs)} jobs...")
    t0 = time.time()
    while True:
        done = []
        for run_name, _, _ in jobs:
            p = os.path.join(RUNS_DIR, run_name, "train_summary.json")
            if os.path.exists(p):
                done.append(run_name)
        note(f"  done {len(done)}/{len(jobs)}: {done}")
        if len(done) == len(jobs) or time.time() - t0 > timeout:
            break
        time.sleep(30)


def collect_results():
    from exp7_core import build_model, param_breakdown, compute_ratio_metrics
    rows = []
    for run_name, config, tokens, notes in ALL_JOBS:
        sp = os.path.join(RUNS_DIR, run_name, "train_summary.json")
        if not os.path.exists(sp):
            note(f"MISSING summary: {run_name}")
            continue
        s = json.load(open(sp))
        N = s["params"]["total"]
        final_nll = s["final_val"]["nll"]
        bpb = final_nll / math.log(2)
        metrics = compute_ratio_metrics(N, tokens)
        rows.append({
            "run": run_name, "config": config, "tokens": tokens,
            "notes": notes, "n_params": N,
            "final_val_nll": round(final_nll, 4),
            "final_val_bpb": round(bpb, 4),
            "tokens_per_param": metrics["tokens_per_param"],
            "chinchilla_optimal_tokens": metrics["chinchilla_optimal_tokens"],
            "undertrain_factor": metrics["undertrain_factor"],
            "steps": s.get("steps"),
        })
    # Also read training curves
    curves = {}
    for run_name, _, _, _ in ALL_JOBS:
        lp = os.path.join(RUNS_DIR, run_name, "train_log.jsonl")
        if os.path.exists(lp):
            curve = []
            for line in open(lp):
                try:
                    r = json.loads(line)
                    if "val" in r:
                        curve.append({"D": r["tokens_seen"], "bpb": r["val"]["nll"] / math.log(2),
                                      "nll": r["val"]["nll"]})
                except Exception:
                    pass
            curves[run_name] = curve
    result = {"rows": rows, "curves": curves}
    with open(os.path.join(OUT, "ratio_results.json"), "w") as f:
        json.dump(result, f, indent=1)
    # Print summary
    print("\n=== RESULTS ===")
    print(f"{'Run':25s} {'N':>10} {'D':>10} {'D/N':>6} {'NLL':>7} {'BPB':>7} {'Chinchilla':>12}")
    for r in sorted(rows, key=lambda x: (x["config"], x["tokens"])):
        print(f"{r['run']:25s} {r['n_params']:>10,} {r['tokens']:>10,} "
              f"{r['tokens_per_param']:>6.1f} {r['final_val_nll']:>7.4f} "
              f"{r['final_val_bpb']:>7.4f} {r['chinchilla_optimal_tokens']:>12,}")
    return result


if __name__ == "__main__":
    import sys
    if "--collect" in sys.argv:
        collect_results()
        sys.exit(0)

    note("=== Exp7 Ratio Study START ===")

    # Launch Chinchilla study jobs first
    note("--- Phase 1: Chinchilla ratio study (v3_nano at 4 token budgets) ---")
    for run_name, config, tokens, _ in CHINCHILLA_JOBS:
        launch_job(run_name, config, tokens)

    wait_all(CHINCHILLA_JOBS)

    # Launch architecture comparison jobs
    note("--- Phase 2: Architecture comparison (v4 vs v3 vs standard at 10M tokens) ---")
    for run_name, config, tokens, _ in ARCH_JOBS:
        launch_job(run_name, config, tokens)

    wait_all(ARCH_JOBS)

    note("--- Collecting results ---")
    collect_results()
    note("=== Exp7 Ratio Study DONE ===")
