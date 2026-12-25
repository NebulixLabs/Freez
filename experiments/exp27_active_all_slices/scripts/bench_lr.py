import sys, time, torch, random
import torch.nn.functional as F
sys.path.insert(0, '/content/freeze_v11/code')
from if_data import build_freeze_slices
from if_lib import get_model_and_tok, InternalFreeze
from s16_active_all import tokenize_qa

t0 = time.time()
model, tok = get_model_and_tok('Qwen/Qwen2.5-0.5B-Instruct', '/content/freeze_v11/cache')
print('loaded', round(time.time() - t0, 1), flush=True)
slices = build_freeze_slices(8, 10, 12, seed=0)
all_ex = []
for k, sl in enumerate(slices):
    for ex in sl['train'][:30]:
        all_ex.append({'q': ex['q'], 'a': ex['a']})
examples = tokenize_qa(tok, all_ex, 160)
for lr in []:
    freeze = InternalFreeze(model, [8, 12, 16, 20, 23], rank=224, seed=0)
    for k in range(8):
        freeze.add_slice(k, seed=k)
    params = []
    for k in range(8):
        params += freeze.params_of(k)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    freeze.mode = 'sum'; freeze.active_k = -1
    model.train()
    g = torch.Generator(device='cpu'); g.manual_seed(0)
    order = torch.randperm(len(examples), generator=g).tolist()
    losses = []
    t1 = time.time()
    for step in range(25):
        batch = [examples[j] for j in order[step * 8:(step + 1) * 8]]
        maxlen = max(len(x[0]) for x in batch)
        ids = torch.full((8, maxlen), tok.pad_token_id, dtype=torch.long)
        labels = torch.full((8, maxlen), -100, dtype=torch.long)
        attn = torch.zeros((8, maxlen), dtype=torch.long)
        for bi, (x, y) in enumerate(batch):
            ids[bi, :len(x)] = torch.tensor(x); labels[bi, :len(y)] = torch.tensor(y); attn[bi, :len(x)] = 1
        ids = ids.to('cuda'); labels = labels.to('cuda'); attn = attn.to('cuda')
        out = model.model(input_ids=ids, attention_mask=attn, use_cache=False, return_dict=True)
        h = out.last_hidden_state
        lbl = labels[:, 1:]; sel = lbl != -100
        logits = F.linear(h[:, :-1, :][sel].float(), model.lm_head.weight.float())
        loss = F.cross_entropy(logits, lbl[sel])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        losses.append(round(float(loss.item()), 4))
    print('lr', lr, 'losses', losses[:5], '...', losses[-5:], 'mean_last5', round(sum(losses[-5:]) / 5, 4),
          's/step', round((time.time() - t1) / 25, 3), flush=True)
    freeze.remove_hooks()
    del freeze, params, opt
    torch.cuda.empty_cache()
