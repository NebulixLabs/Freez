import os, numpy as np, torch
import torch.nn.functional as F
from exp6_freeze import load_model, fit_adapter
from exp6_core import adapter_apply

out = "runs/smoke2_freeze"
ck = torch.load(os.path.join(out, "centroids.pt"), weights_only=False)
c1 = ck["c1"].float()
H = np.load(os.path.join(out, "sample_h.npy"))
Y = np.load(os.path.join(out, "sample_y.npy"))
print("H", H.shape, H.dtype, "Y", Y.shape, "c1", c1.shape)
model, cfg, _ = load_model("runs/smoke2/final.pt", torch.device("cpu"))
E = model.tok_emb.weight.detach()
Hraw = torch.from_numpy(np.asarray(H)).float()
Yt = torch.from_numpy(Y.astype(np.int64))
logs = []
gwin, gwout, gs = fit_adapter(Hraw, Yt, E, 4, 20, 128, 5e-3, 1e-4, 11,
                              eval_every=10, log=logs, device="cpu")
print("global base->adapt", gs["val_base_nll"], gs["val_adapt_nll"], "best_step", gs["best_step"])
Hn = F.normalize(Hraw, dim=-1)
a1 = (Hn @ c1.T).argmax(-1)
H1 = adapter_apply(Hraw, gwin, gwout)
experts = {"global": {"win": gwin, "wout": gwout, "stats": gs}}
K = c1.size(0)
done = 0
for c in range(K):
    idx = np.nonzero(a1.numpy() == c)[0]
    if len(idx) < 80:
        continue
    if len(idx) > 2000:
        idx = idx[:2000]
    win, wout, st = fit_adapter(H1[idx], Yt[idx], E, 4, 20, 128, 5e-3, 1e-4, 100 + c,
                                eval_every=10, log=logs, device="cpu")
    experts[str(c)] = {"win": win, "wout": wout, "stats": st}
    print("cluster", c, "n", len(idx), "base->adapt", st["val_base_nll"], st["val_adapt_nll"],
          "best_step", st["best_step"])
    done += 1
    if done >= 4:
        break
torch.save(experts, os.path.join(out, "experts.pt"))
print("saved experts", list(experts.keys()))
