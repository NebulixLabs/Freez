#!/usr/bin/env python3
"""Exp14 COMPLETE runner: data → 5 ablation trains → Freeze on Horizon → benchmarks → report.
seq=32, batch=128, 10M tokens per model. Fast on T4.
"""
import subprocess, sys, os, time, json, traceback

os.makedirs("/content/exp14/ablation", exist_ok=True)
os.makedirs("/content/exp14/freeze", exist_ok=True)
os.makedirs("/content/exp14/results", exist_ok=True)
status = {}

def run(name, cmd, log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    t0 = time.time()
    print(f"\n{'='*50}\n[EXP14] {name}\n{'='*50}", flush=True)
    with open(log_path, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    elapsed = round(time.time() - t0, 1)
    status[name] = {"rc": rc, "elapsed_s": elapsed}
    # Show tail
    if os.path.exists(log_path):
        for line in open(log_path, errors="replace").readlines()[-3:]:
            print(f"  | {line.rstrip()}")
    print(f"[EXP14] {name}: rc={rc} elapsed={elapsed}s", flush=True)
    with open("/content/exp14/master_status.json", "w") as f:
        json.dump(status, f, indent=1)
    return rc

# ============================================================
# STEP 1: Data prep
# ============================================================
if not os.path.exists("/content/exp13/data/tokens.bin"):
    run("data_prep",
        [sys.executable, "-u", "/content/prepare_fineweb.py",
         "--out", "/content/exp13/data",
         "--train-tokens", "30000000", "--val-tokens", "1000000",
         "--vocab", "4096", "--tok-docs", "10000"],
        "/content/exp14/data_prep.log")
else:
    print("[EXP14] Data exists, skipping prep", flush=True)

# ============================================================
# STEP 2: Train 4 AGI-2 v2 ablation configs + 1 standard baseline
# ============================================================
SEQ, BATCH, TOKENS = "32", "128", "10000000"

for config in ["agi2v2_full", "agi2v2_no_memory", "agi2v2_no_gate", "agi2v2_minimal"]:
    out = f"/content/exp14/ablation/{config}"
    run(f"train_{config}",
        [sys.executable, "-u", "/content/train_ablation.py",
         "--config", config, "--data", "/content/exp13/data",
         "--out", out, "--tokens", TOKENS, "--seq", SEQ, "--batch", BATCH,
         "--lr", "5e-4", "--warmup", "50", "--eval-every", "200", "--seed", "0"],
        f"{out}/train.log")

run("train_std_2m",
    [sys.executable, "-u", "/content/train_real.py",
     "--config", "std_2m", "--data", "/content/exp13/data",
     "--out", "/content/exp14/ablation/std_2m",
     "--tokens", TOKENS, "--seq", SEQ, "--batch", BATCH,
     "--lr", "1e-3", "--warmup", "50", "--eval-every", "200", "--seed", "0"],
    "/content/exp14/ablation/std_2m/train.log")

# ============================================================
# STEP 3: Freeze on Horizon-10M (20M FineWeb tokens)
# ============================================================
run("freeze_horizon",
    [sys.executable, "-u", "/content/freeze_horizon.py",
     "--model", "Nebulixlabs/Horizon-10M-Base",
     "--freeze-tokens", "20000000",
     "--eval-tokens", "500000",
     "--seq", "128", "--K", "256", "--rank", "8",
     "--subsample", "8", "--lora-epochs", "2", "--gate-epochs", "8",
     "--out", "/content/exp14/freeze"],
    "/content/exp14/freeze/freeze.log")

# ============================================================
# STEP 4: Collect all results
# ============================================================
print(f"\n{'='*60}\n[EXP14] COLLECTING RESULTS\n{'='*60}", flush=True)

results = {"ablation": {}, "freeze": None, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

# Ablation results
for d in ["agi2v2_full", "agi2v2_no_memory", "agi2v2_no_gate", "agi2v2_minimal", "std_2m"]:
    sp = f"/content/exp14/ablation/{d}/summary.json"
    if os.path.exists(sp):
        try:
            results["ablation"][d] = json.load(open(sp))
        except:
            results["ablation"][d] = {"error": "JSON parse failed"}
    else:
        # Try to extract from train log
        lp = f"/content/exp14/ablation/{d}/train.log"
        if os.path.exists(lp):
            lines = open(lp, errors="replace").readlines()
            results["ablation"][d] = {"log_lines": len(lines), "tail": [l.rstrip() for l in lines[-3:]]}

# Freeze result
fp = "/content/exp14/freeze/freeze_result.json"
if os.path.exists(fp):
    try:
        results["freeze"] = json.load(open(fp))
    except:
        results["freeze"] = {"error": "JSON parse failed"}

results["status"] = status
json.dump(results, open("/content/exp14/results/all_results.json", "w"), indent=1)

# Print summary table
print(f"\n{'='*60}\n[EXP14] FINAL SUMMARY\n{'='*60}", flush=True)
print(f"{'Config':<25} {'Params':>10} {'NLL':>8} {'PPL':>8} {'ThinkGate':>12} {'Time':>8}")
print("-" * 75)
for d in ["agi2v2_full", "agi2v2_no_memory", "agi2v2_no_gate", "agi2v2_minimal", "std_2m"]:
    r = results["ablation"].get(d, {})
    if "final_val" in r:
        nll = r["final_val"]["nll"]
        ppl = r["final_val"]["ppl"]
        par = r.get("params", {}).get("total", "?")
        tg = r.get("thinkgate", {})
        adapt = "YES" if tg.get("adaptive") else "NO" if "adaptive" in tg else "N/A"
        el = r.get("elapsed_s", "?")
        print(f"{d:<25} {par:>10,} {nll:>8.3f} {ppl:>8.1f} {adapt:>12} {el:>7}s")

if results["freeze"]:
    f = results["freeze"]
    print(f"\nFREEZE ON HORIZON-10M:")
    print(f"  Base NLL:   {f.get('base_nll', '?')}")
    print(f"  Freeze NLL: {f.get('freeze_nll', '?')}")
    print(f"  Oracle NLL: {f.get('oracle_nll', '?')}")
    print(f"  Freeze gain: {f.get('freeze_gain', '?')}")
    print(f"  Oracle gain: {f.get('oracle_gain', '?')}")

print(f"\n[EXP14] ALL DONE. Total jobs: {len(status)}", flush=True)
print(json.dumps(status, indent=1), flush=True)
