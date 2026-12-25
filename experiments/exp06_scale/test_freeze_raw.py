import os, json, time
import numpy as np
import torch
import numpy as np
from exp6_freeze import fit_adapter
from exp6_core import adapter_apply
out = "runs/smoke2_freeze"
ck = torch.load(os.path.join(out, "centroids.pt"), weights_only=False)
c1 = ck["c1"].float()
H = np.load(os.path.join(out, "sample_h.npy"))
Y = np.load(os.path.join(out, "sample_y.npy"))
Hraw = torch.from_numpy(np.asarray(H)).float()
Yt = torch.from_numpy(Y.astype(np.int64))
Hn = torch.nn.functional.normalize(Hraw, dim=-1)
a1 = (Hn @ c1.T).argmax(-1)
# base model E
import torch
from exp6_freeze import load_model
model, cfg, _ = load_model("runs/smoke2/final.pt", torch.device("cpu"))
E = model.tok_emb.weight.detach().float()
logs = []
t0 = time.time()
gwin, gwout, gs = fit_adapter(Hraw, Yt, E, 4, 30, 128, 5e-3, 1e-4, 11, eval_every=10, log=logs)
print("global", gs["val_base_nll"], "->", gs["val_adapt_nll"], "best", gs["best_step"])
experts = {"global": {"win": gwin, "wout": gwout, "stats": gs}}
K = c1.size(0)
for c in range(K):
    idx = np.nonzero(a1.numpy() == c)[0]
    if len(idx) < 40:
        print("cluster", c, "skip small", len(idx)); continue
    if len(idx) > 600:
        idx = idx[:600]
    win, wout, st = fit_adapter(Hraw[idx], Yt[idx], E, 4, 40, 128, 5e-3, 1e-4, 100 + c, eval_every=10, log=logs)
    experts[str(c)] = {"win": win, "wout": wout, "stats": st}
    print("cluster", c, "n", len(idx), "base", round(st["val_base_nll"], 4), "->", round(st["val_adapt_nll"], 4), "best", st["best_step"])
torch.save(experts, os.path.join(out, "experts.pt"))
print("saved in", round(time.time() - t0, 1), "s")
