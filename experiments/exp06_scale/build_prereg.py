import hashlib, json, os, time

HERE = os.path.dirname(os.path.abspath(__file__))
_raw = open(r"C:\Users\I\colab-work\registration_info_raw.txt", "rb").read()
if _raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
    raw = _raw.decode("utf-16", errors="replace").splitlines()
else:
    raw = _raw.decode("utf-8", errors="replace").splitlines()
info = None
for ln in raw:
    ln = ln.strip()
    if ln.startswith('{"data"'):
        info = json.loads(ln)
        break
assert info is not None, "registration info line not found"
os.makedirs(os.path.join(HERE, "configs"), exist_ok=True)
for name in ["data_cpu", "data_cpu_freeze"]:
    with open(os.path.join(HERE, "configs", f"{name}_splits.json"), "w", encoding="utf-8") as f:
        json.dump(info["data"][name]["splits"], f, indent=1)
with open(os.path.join(HERE, "configs", "run_meta_scaling.json"), "w", encoding="utf-8") as f:
    json.dump(info["runs"], f, indent=1)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

files = {}
for fn in ["exp6_core.py", "exp6_data.py", "exp6_train.py", "exp6_freeze.py", "exp6_gate.py",
           "exp6_rag.py", "exp6_bench.py", "exp6_scaling.py", "exp6_finalize.py",
           "PLAN.md", "FRONTIER_CONTEXT.md",
           "configs/data_cpu_splits.json", "configs/data_cpu_freeze_splits.json",
           "configs/run_meta_scaling.json"]:
    p = os.path.join(HERE, fn)
    assert os.path.exists(p), fn
    files[fn] = sha(p)

criteria = [
    {"id": "C1", "name": "scaling_runs_complete_and_finite",
     "rule": "All v3 scaling run dirs under runs/scaling contain train_summary.json, train_log.jsonl losses and val evals are finite, each has >=1 val eval, and last logged train_nll < final val nll."},
    {"id": "C2", "name": "monotone_bpb_N_and_D",
     "rule": "All four final points share the same D (3,997,696) and final BPB strictly decreases with N across v3_pico<v3_nano<v3_micro<v3_small_n; within every run, eval BPB strictly decreases with D."},
    {"id": "C3", "name": "scaling_fit_and_loro",
     "rule": "Fit of bpt = E + A/N^alpha + B/D^beta in log space has R2_log >= 0.98 and max leave-one-run-out RMSE <= 0.03 BPB."},
    {"id": "C4", "name": "mem_gain>=1%_CI>0",
     "rule": "On test_mem (96 windows, seq 512, primary v3_nano), gate relative NLL change vs base <= -1% and window block-bootstrap 95% CI of gain (base - gate) lower bound > 0."},
    {"id": "C5", "name": "gate_beats_controls_test_mem",
     "rule": "On test_mem gate NLL is lower than global, top1, random, and entropy-router controls, and paired block-bootstrap 95% CI of (control - gate) lower bound > 0 for each of the four."},
    {"id": "C5b", "name": "test_gen_harm<=1%",
     "rule": "On test_gen (96 windows, seq 512) gate relative NLL change vs base <= +1%."},
    {"id": "C6", "name": "controls_worse",
     "rule": "On test_mem, wrong-cluster, shuffled-key, and random controls each have higher mean NLL than the gate."},
    {"id": "C7", "name": "index_integrity>=0.999",
     "rule": "Re-encoding 50,000 positions in corpus-aligned windows overlapping test_mem reproduces both stage-1 and stage-2 stored codes with match rate >= 0.999."},
    {"id": "C8", "name": "freeze_beats_rag_leakfree",
     "rule": "On test_gen (128 queries, ctx 256, target 64, top-4 RAG chunks from freeze_fit-only index): Freeze gate NLL < RAG NLL with paired-bootstrap 95% CI of (RAG - Freeze) lower bound > 0, AND Freeze latency < RAG latency, AND Freeze size < RAG size."},
    {"id": "C9", "name": "downstream_benchmark_improves_with_scale",
     "rule": "Across the four v3 models (200 examples per task; WikiText 100,000 tokens), at least one task shows monotone improvement over N or OLS slope on log10(N) with 95% CI excluding zero in the improving direction."},
    {"id": "C10", "name": "artifacts_and_preregistration",
     "rule": "Required artifacts exist (scaling_results.json, freeze_eval_results.json, rag_results.json, freeze index 5 files, >=1 benchmark result dir) and SHA-256 of every file in this PREREGISTRATION.json matches."},
]

prereg = {
    "protocol": "Exp6 CPU-lite Addendum A (PLAN.md)",
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "status": "frozen before any test-split Freeze/RAG/benchmark evaluation",
    "note": ("Full GPU protocol (16k vocab, 5M-30M params, 1.5B tokens) could not run because no GPU "
             "was allocatable. These criteria and the CPU-lite operationalization are binding for the "
             "reported results. Criteria are not edited after seeing test results."),
    "criteria": criteria,
    "protocol_config": {
        "data_profiles": ["cpu_micro (data_cpu)", "cpu_freeze_lite (data_cpu_freeze)"],
        "scaling_runs": ["pico=v3_pico", "nano=v3_nano", "micro=v3_micro", "small_n=v3_small_n"],
        "baseline_reference_only": "standard_nano (runs/baseline/standard_nano; excluded from scaling fit and C9)",
        "tokens_per_scaling_run": 3997696,
        "freeze_primary_model": "v3_nano",
        "freeze_index": {"k1": 64, "k2": 64, "rank": 8, "kmeans_iters": 12, "sample_prob": 1.0,
                          "samples_cap": 131072, "slice_steps": 120, "slice_batch": 128,
                          "slice_lr": 0.01, "slice_wd": 1e-4, "slice_eval_every": 20,
                          "min_slice_samples": 200, "max_slice_samples": 1500, "batch_windows": 16, "seed": 0},
        "gate": {"features": 36, "hidden": 32, "out": 5, "none_bias": 2.0, "calib_windows_per_split": 64,
                 "train_frac": 0.8, "steps": 400, "batch": 1024, "lr": 3e-3, "wd": 1e-4,
                 "eval_every": 25, "eval_windows_per_split": 96, "bootstrap": 1000, "seed": 0},
        "rag": {"tfidf": "unigram token-id", "chunk": 44, "topk": 4, "ctx": 256, "target": 64,
                "queries_per_split": 128, "batch": 8, "seed": 0, "index_split": "freeze_fit (2M tokens)"},
        "bench": {"tasks": ["wikitext", "lambada", "piqa", "hellaswag", "arceasy", "winogrande", "openbookqa"],
                  "limit": 200, "wikitext_tokens": 100000},
        "scaling_fit": {"bootstrap": 1000, "seed": 0, "formula": "bpt = E + A*N^-alpha + B*D^-beta in log space"},
        "commands": {
            "scaling": "python exp6_scaling.py --runs runs/scaling/pico runs/scaling/nano runs/scaling/micro runs/scaling/small_n --out results/scaling --bootstrap 1000",
            "freeze": "python exp6_freeze.py --data data_cpu_freeze --ckpt runs/scaling/nano/final.pt --out results/freeze_nano --seq 512 --samples 131072 --sample-prob 1.0 --k1 64 --k2 64 --kmeans-iters 12 --rank 8 --slice-steps 120 --slice-batch 128 --slice-lr 0.01 --slice-wd 1e-4 --slice-eval-every 20 --min-slice-samples 200 --max-slice-samples 1500 --batch-windows 16 --seed 0",
            "gate": "python exp6_gate.py --data data_cpu_freeze --ckpt runs/scaling/nano/final.pt --freeze results/freeze_nano --out results/freeze_eval --seq 512 --calib-windows 64 --eval-windows 96 --steps 400 --batch 1024 --lr 3e-3 --wd 1e-4 --eval-every 25 --hidden 32 --seed 0 --verify-index --verify-n 50000",
            "rag": "python exp6_rag.py --data data_cpu_freeze --ckpt runs/scaling/nano/final.pt --freeze results/freeze_nano --gate results/freeze_eval/gate.pt --out results/rag --queries 128 --batch 8 --ctx 256 --target 64 --topk 4 --chunk 44 --seed 0",
            "bench": "python exp6_bench.py --data data_cpu --ckpt runs/scaling/<run>/final.pt --out results/bench/<run> --name <run> --tasks wikitext,lambada,piqa,hellaswag,arceasy,winogrande,openbookqa --limit 200 --limit-wikitext 100000 --seed 0",
            "finalize": "python exp6_finalize.py --scaling results/scaling/scaling_results.json --freeze-eval results/freeze_eval/freeze_eval_results.json --freeze-dir results/freeze_nano --rag results/rag/rag_results.json --bench-dir results/bench --runs-dir runs/scaling --prereg PREREGISTRATION.json --out results/criteria_results.json",
        },
    },
    "data_sha256_remote": {
        k: {"sha256_splits": v["sha256_splits"], "sha256_tokenizer": v["sha256_tokenizer"],
            "sha256_tokens_bin": v["sha256_tokens_bin"]}
        for k, v in info["data"].items()
    },
    "scaling_run_meta_sha256_remote": {k: v["sha256"] for k, v in info["runs"].items()},
    "files": files,
}
with open(os.path.join(HERE, "PREREGISTRATION.json"), "w", encoding="utf-8") as f:
    json.dump(prereg, f, indent=1)
print("wrote PREREGISTRATION.json with", len(files), "file hashes")
for k, v in files.items():
    print(" ", k, v[:16])
