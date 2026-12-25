import sys, time, torch, numpy as np
sys.path.insert(0, '/content/exp35/scripts')
torch.set_num_threads(2)
from freeze_kb import load_base_model, defrost_and_train
model, cfg, ck, info = load_base_model('/content/exp35/ckpts/soup_12.pt')
ids = np.fromfile('/content/exp35/data/kb_maths.bin', dtype=np.uint16)
vids = np.fromfile('/content/exp35/data/val_kb_maths.bin', dtype=np.uint16)
st = defrost_and_train(model, 4, ids, steps=8, batch=24, seq=128, lr=3e-4, val_ids=vids, seed=1, log_every=2, max_eval_steps=10)
print({k: st[k] for k in ('slice', 'steps_done', 'tokens', 'tokens_per_s', 'elapsed_s', 'val_nll_before', 'val_nll_after')}, flush=True)
