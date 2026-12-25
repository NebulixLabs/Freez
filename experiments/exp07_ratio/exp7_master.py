"""Exp7: Master launch script. Runs everything on T4 sequentially.

Steps:
  1. Build data (reuse cpu_micro profile)
  2. Launch all ratio-study training runs (sequentially to avoid GPU contention)
  3. Run Freeze intelligence scaling study
  4. Run benchmarks on best models
  5. Run analysis and produce final report

Logs to: results/exp7_master_status.txt
"""
import json, math, os, subprocess, sys, time

ROOT = "/content/anthracite/exp7_scale"
DATA = "/content/anthracite/exp7/data_cpu"
OLD_DATA = "/content/anthracite/exp6/data_cpu"
EXP6_SCALE = "/content/anthracite/exp6_scale"
RESULTS = os.path.join(ROOT, "results")
RUNS = os.path.join(RESULTS, "ratio_runs")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(RUNS, exist_ok=True)
STATUS = os.path.join(RESULTS, "exp7_master_status.txt")
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")


def note(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(STATUS, "a") as f:
        f.write(line + "\n")


def run_cmd(name, cmd, cwd=ROOT, timeout=None):
    note(f"START {name}")
    t0 = time.time()
    logf = open(os.path.join(RESULTS, f"log_{name}.txt"), "w")
    rc = subprocess.call(cmd, cwd=cwd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    elapsed = time.time() - t0
    note(f"END {name}: rc={rc} elapsed={elapsed:.0f}s")
    return rc


def run_stage(name, cmd, done_marker, cwd=ROOT):
    if os.path.exists(done_marker):
        note(f"SKIP {name}: marker exists")
        return True
    rc = run_cmd(name, cmd, cwd=cwd)
    return rc == 0


# =========================================================
# STEP 0: Setup data directory
# =========================================================
note("=== Exp7 Master Launch START ===")

# Reuse Exp6 data or rebuild if needed
if os.path.exists(os.path.join(OLD_DATA, "splits.json")) and \
   os.path.exists(os.path.join(OLD_DATA, "tokens.bin")) and \
   not os.path.exists(os.path.join(OLD_DATA, "tokens.bin.tmp")):
    note(f"Reusing Exp6 data: {OLD_DATA}")
    DATA = OLD_DATA
    # Also set up data_cpu_freeze dir
    DATA_FREEZE = "/content/anthracite/exp6/data_cpu_freeze"
    if not os.path.exists(os.path.join(DATA_FREEZE, "tokens.bin")):
        note("Setting up freeze data...")
        subprocess.call(["python3", "-u",
                        os.path.join(EXP6_SCALE, "make_freeze_data.py")],
                       cwd=EXP6_SCALE, env=env)
else:
    note(f"Building fresh data at {DATA}...")
    os.makedirs(DATA, exist_ok=True)
    run_stage("data_build",
              ["python3", "-u", os.path.join(EXP6_SCALE, "exp6_data.py"),
               "--profile", "cpu_micro", "--out", DATA],
              os.path.join(DATA, "splits.json"), cwd=EXP6_SCALE)
    DATA_FREEZE = DATA  # will use same splits.json (freeze_fit split already in it)

# Symlink data for exp7
if DATA != os.path.join(ROOT, "..", "..", "exp6", "data_cpu"):
    os.makedirs(os.path.dirname(DATA), exist_ok=True)

note(f"Using DATA={DATA}")

common = ["--data", DATA, "--seq", "512", "--batch", "16",
          "--lr", "3e-3", "--warmup", "200", "--min-lr-frac", "0.1",
          "--eval-every", "200", "--save-every", "5000",
          "--eval-windows", "64", "--log-every", "100", "--seed", "0"]


# =========================================================
# STEP 1: Chinchilla ratio study — v3_nano at 4 token budgets
# =========================================================
note("=== STEP 1: Chinchilla Ratio Study ===")
chinchilla_jobs = [
    ("v3_nano_2M",   "v3_nano",  2_000_000),
    ("v3_nano_5M",   "v3_nano",  5_000_000),
    ("v3_nano_10M",  "v3_nano", 10_000_000),
    ("v3_nano_20M",  "v3_nano", 20_000_000),
]
for run_name, cfg, tokens in chinchilla_jobs:
    out_dir = os.path.join(RUNS, run_name)
    os.makedirs(out_dir, exist_ok=True)
    run_stage(f"train_{run_name}",
              ["python3", "-u", os.path.join(ROOT, "exp7_train.py"),
               "--config", cfg, "--out", out_dir,
               "--tokens", str(tokens)] + common,
              os.path.join(out_dir, "train_summary.json"))


# =========================================================
# STEP 2: Architecture comparison — v4 MoLE vs standard
# =========================================================
note("=== STEP 2: Architecture Comparison ===")
arch_jobs = [
    ("v4_nano_10M",   "v4_nano",       10_000_000),
    ("standard_10M",  "standard_nano", 10_000_000),
    # Also v3_micro at Chinchilla-optimal for broader comparison
    ("v3_micro_17M",  "v3_micro",      17_000_000),
]
for run_name, cfg, tokens in arch_jobs:
    out_dir = os.path.join(RUNS, run_name)
    os.makedirs(out_dir, exist_ok=True)
    run_stage(f"train_{run_name}",
              ["python3", "-u", os.path.join(ROOT, "exp7_train.py"),
               "--config", cfg, "--out", out_dir,
               "--tokens", str(tokens)] + common,
              os.path.join(out_dir, "train_summary.json"))


# =========================================================
# STEP 3: Benchmarks on key models
# =========================================================
note("=== STEP 3: Benchmarks ===")
BENCH_DIR = os.path.join(RESULTS, "bench")
TASKS = "wikitext,lambada,piqa,hellaswag,arceasy,winogrande,openbookqa"
bench_runs = [
    ("v3_nano_5M",  os.path.join(RUNS, "v3_nano_5M",  "final.pt")),
    ("v3_nano_10M", os.path.join(RUNS, "v3_nano_10M", "final.pt")),
    ("v3_nano_20M", os.path.join(RUNS, "v3_nano_20M", "final.pt")),
    ("v4_nano_10M", os.path.join(RUNS, "v4_nano_10M", "final.pt")),
    ("standard_10M",os.path.join(RUNS, "standard_10M","final.pt")),
]
for name, ckpt in bench_runs:
    if not os.path.exists(ckpt):
        note(f"SKIP bench {name}: checkpoint not found")
        continue
    out_dir = os.path.join(BENCH_DIR, name)
    run_stage(f"bench_{name}",
              ["python3", "-u", os.path.join(EXP6_SCALE, "exp6_bench.py"),
               "--data", DATA, "--ckpt", ckpt, "--out", out_dir,
               "--name", name, "--tasks", TASKS,
               "--limit", "200", "--limit-wikitext", "100000", "--seed", "0"],
              os.path.join(out_dir, "bench_results.json"),
              cwd=EXP6_SCALE)


# =========================================================
# STEP 4: Freeze Intelligence Scaling
# =========================================================
note("=== STEP 4: Freeze Intelligence Scaling ===")

# Use best checkpoint: prefer v3_nano_10M (Chinchilla-optimal)
best_ckpt = os.path.join(RUNS, "v3_nano_10M", "final.pt")
if not os.path.exists(best_ckpt):
    best_ckpt = os.path.join(RUNS, "v3_nano_5M", "final.pt")
if os.path.exists(best_ckpt):
    run_stage("freeze_scale",
              ["python3", "-u", os.path.join(ROOT, "exp7_freeze_scale.py")],
              os.path.join(RESULTS, "freeze_scale", "freeze_scale_results.json"))
else:
    note("SKIP freeze_scale: no checkpoint")


# =========================================================
# STEP 5: Collect ratio study results
# =========================================================
note("=== STEP 5: Collect Ratio Study Results ===")
run_cmd("ratio_collect",
        ["python3", "-u", os.path.join(ROOT, "exp7_ratio.py"), "--collect"])


# =========================================================
# STEP 6: Final analysis
# =========================================================
note("=== STEP 6: Final Analysis ===")
run_cmd("analysis",
        ["python3", "-u", os.path.join(ROOT, "exp7_analysis.py")])

note("=== Exp7 Master Launch DONE ===")
