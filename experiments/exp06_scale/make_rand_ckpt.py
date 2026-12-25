import os, torch
from exp6_core import build_model, CONFIGS
m = build_model("v3_pico")
cfg = dict(m.cfg)
os.makedirs("runs/rand_pico", exist_ok=True)
torch.save({"config": cfg, "state_dict": m.state_dict(), "step": 0}, "runs/rand_pico/ckpt.pt")
print("saved rand pico", m.num_params(), cfg)
