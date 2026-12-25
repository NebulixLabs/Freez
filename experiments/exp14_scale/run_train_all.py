#!/usr/bin/env python3
"""Master training runner for Exp14 ablation."""
import subprocess, sys, os, time, json

os.makedirs("/content/exp14/ablation", exist_ok=True)
status = {}

def run_one(name, cmd, log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    t0 = time.time()
    print(f"\n[master] Starting: {name}", flush=True)
    with open(log_path, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    elapsed = round(time.time() - t0, 1)
    status[name] = {"rc": rc, "elapsed_s": elapsed}
    print(f"[master] Done: {name} rc={rc} elapsed={elapsed}s", flush=True)
    if os.path.exists(log_path):
        lines = open(log_path, errors="replace").readlines()
        for line in lines[-5:]:
            print(f"  | {line.rstrip()}")
    with open("/content/exp14/master_status.json", "w") as f:
        json.dump(status, f, indent=1)

# 4 AGI-2 v2 ablation configs
for config in ["agi2v2_full", "agi2v2_no_memory", "agi2v2_no_gate", "agi2v2_minimal"]:
    out = f"/content/exp14/ablation/{config}"
    run_one(f"train_{config}",
        [sys.executable, "-u", "/content/train_ablation.py",
         "--config", config, "--data", "/content/exp13/data",
         "--out", out, "--tokens", "30000000", "--seq", "64", "--batch", "64",
         "--lr", "5e-4", "--warmup", "100", "--eval-every", "500", "--seed", "0"],
        f"{out}/train.log")

# Standard transformer baseline
out = "/content/exp14/ablation/std_2m"
os.makedirs(out, exist_ok=True)
run_one("train_std_2m",
    [sys.executable, "-u", "/content/train_real.py",
     "--config", "std_2m", "--data", "/content/exp13/data",
     "--out", out, "--tokens", "30000000", "--seq", "64", "--batch", "64",
     "--lr", "1e-3", "--warmup", "100", "--eval-every", "500", "--seed", "0"],
    f"{out}/train.log")

print(f"\n[master] ALL TRAINING DONE", flush=True)
json.dump(status, open("/content/exp14/master_status.json", "w"), indent=1)
print(json.dumps(status, indent=1), flush=True)
