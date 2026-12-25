"""Clean interleaved timing: frozen base vs all-active sum (joint adapters), warmed up."""
import json, sys, time
import numpy as np
import torch
sys.path.insert(0, '/content/freeze_v11/code')
from if_data import build_freeze_slices
from if_lib import get_model_and_tok, InternalFreeze, generate_batch
from s16_active_all import load_adapter_state

model, tok = get_model_and_tok('Qwen/Qwen2.5-0.5B-Instruct', '/content/freeze_v11/cache')
freeze = InternalFreeze(model, [8, 12, 16, 20, 23], rank=224, seed=0)
for k in range(8):
    freeze.add_slice(k, seed=0 * 1000 + k)
state = torch.load('/content/freeze_v11/results/active_all_seed0_joint_adapters.pt', map_location='cpu', weights_only=True)
load_adapter_state(freeze, state)
del state
slices = build_freeze_slices(8, 10, 12, seed=0)
qs = [ex['q'] for sl in slices for ex in sl['eval']][:24]
freeze.mode = 'single'; freeze.active_k = -1
generate_batch(model, tok, freeze, qs[:8], max_new_tokens=8, batch_size=16, mode='single')
freeze.mode = 'sum'; freeze.active_k = -1
generate_batch(model, tok, freeze, qs[:8], max_new_tokens=8, batch_size=16, mode='sum')

res = {'base': [], 'sum': []}
for rep in range(6):
    order = ['base', 'sum'] if rep % 2 == 0 else ['sum', 'base']
    for which in order:
        mode = 'sum' if which == 'sum' else 'single'
        t0 = time.perf_counter()
        ans, el = generate_batch(model, tok, freeze, qs, max_new_tokens=8, batch_size=16, mode=mode)
        wall = time.perf_counter() - t0
        res[which].append(round(wall, 4))
out = {}
for k, v in res.items():
    arr = np.array(v)
    out[k] = {'times_s': v, 'mean_s': round(float(arr.mean()), 4), 'median_s': round(float(np.median(arr)), 4),
              'mean_ms_per_query': round(float(arr.mean() * 1000 / len(qs)), 2)}
out['n_queries'] = len(qs)
print('TIMING', json.dumps(out), flush=True)
json.dump(out, open('/content/freeze_v11/results/timing_interleaved.json', 'w'), indent=1)
