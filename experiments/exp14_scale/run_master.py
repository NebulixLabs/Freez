"""Exp14 Master Runner — runs all parts sequentially on T4.

Part A: Freeze on Horizon-10M (20M FineWeb tokens)
Part B: AGI-2 v2 ablation training (4 configs × 30M tokens)
Part C: Benchmarks + RAG comparison
"""
import subprocess, sys, os, time, json

os.makedirs("/content/exp14", exist_ok=True)
os.makedirs("/content/exp14/freeze", exist_ok=True)
os.makedirs("/content/exp14/ablation", exist_ok=True)
os.makedirs("/content/exp14/results", exist_ok=True)

status = {}

def run(name, cmd, log_path):
    t0 = time.time()
    print(f"\n{'='*60}\n[master] Starting: {name}\n{'='*60}", flush=True)
    with open(log_path, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    elapsed = round(time.time() - t0, 1)
    status[name] = {"rc": rc, "elapsed_s": elapsed, "log": log_path}
    print(f"[master] Done: {name} rc={rc} elapsed={elapsed}s", flush=True)
    # Show tail of log
    if os.path.exists(log_path):
        lines = open(log_path, errors="replace").readlines()
        for line in lines[-15:]:
            print(f"  | {line.rstrip()}")
    with open("/content/exp14/master_status.json", "w") as f:
        json.dump(status, f, indent=1)
    return rc


# ========================
# PART A: Freeze on Horizon-10M
# ========================
run("freeze_horizon",
    [sys.executable, "-u", "/content/freeze_horizon.py",
     "--model", "Nebulixlabs/Horizon-10M-Base",
     "--freeze-tokens", "20000000",
     "--eval-tokens", "500000",
     "--seq", "128", "--K", "256", "--rank", "8",
     "--subsample", "4", "--lora-epochs", "3", "--gate-epochs", "10",
     "--out", "/content/exp14/freeze"],
    "/content/exp14/freeze/freeze.log")


# ========================
# PART B: AGI-2 v2 Ablation (4 configs)
# ========================

# First, prepare data (reuse Exp13 if available, else rebuild)
if not os.path.exists("/content/exp13/data/tokens.bin"):
    run("data_prep",
        [sys.executable, "-u", "/content/prepare_fineweb.py",
         "--out", "/content/exp13/data", "--n-train", "30000000", "--n-val", "1000000",
         "--vocab", "4096", "--n-docs", "25000"],
        "/content/exp14/data_prep.log")

# Standard transformer baseline (same as Exp13 but fresh)
from agi2v2_core import build_agi2v2

for config_name in ["agi2v2_full", "agi2v2_no_memory", "agi2v2_no_gate", "agi2v2_minimal"]:
    out_dir = f"/content/exp14/ablation/{config_name}"
    run(f"train_{config_name}",
        [sys.executable, "-u", "/content/train_ablation.py",
         "--config", config_name,
         "--data", "/content/exp13/data",
         "--out", out_dir,
         "--tokens", "30000000", "--seq", "64", "--batch", "64",
         "--lr", "5e-4", "--warmup", "100", "--eval-every", "500",
         "--seed", "0"],
        f"{out_dir}/train.log")

# Also train standard transformer for comparison
run("train_std",
    [sys.executable, "-u", "/content/train_real.py",
     "--config", "std_2m",
     "--data", "/content/exp13/data",
     "--out", "/content/exp14/ablation/std_2m",
     "--tokens", "30000000", "--seq", "64", "--batch", "64",
     "--lr", "1e-3", "--warmup", "100", "--eval-every", "500",
     "--seed", "0"],
    "/content/exp14/ablation/std_2m/train.log")


# ========================
# PART C: Final Summary
# ========================
print(f"\n{'='*60}\n[master] ALL DONE\n{'='*60}", flush=True)
json.dump(status, open("/content/exp14/master_status.json", "w"), indent=1)
print(json.dumps(status, indent=1), flush=True)
