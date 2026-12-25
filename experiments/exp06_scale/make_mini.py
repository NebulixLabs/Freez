import numpy as np, json, os, sys
src = "data_synth2/tokens.bin"
x = np.memmap(src, dtype=np.uint16, mode="r")
out = "data_mini"
os.makedirs(out, exist_ok=True)
splits = [("train", 20000), ("val", 5000), ("freeze_fit", 15000), ("calib_mem", 5000),
          ("test_mem", 5000), ("calib_gen", 5000), ("test_gen", 5000)]
total = sum(n for _, n in splits)
arr = np.asarray(x[:total], dtype=np.uint16)
arr.tofile(os.path.join(out, "tokens.bin"))
meta = {"profile": "mini_synthetic", "total_tokens": total, "vocab_size": 2048,
        "tokenizer": os.path.join(out, "tokenizer.json"), "splits": {},
        "synthetic": True}
off = 0
for name, n in splits:
    meta["splits"][name] = {"start": off, "tokens": n}
    off += n
with open(os.path.join(out, "splits.json"), "w") as f:
    json.dump(meta, f, indent=1)
print("wrote", out, total)
