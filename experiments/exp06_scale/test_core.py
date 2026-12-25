import torch
import torch.nn.functional as F

from exp6_core import CONFIGS, build_model, param_breakdown


def main():
    torch.manual_seed(0)
    for name in ["v3_pico", "v3_nano", "v3_micro", "v3_small_n", "v3_tiny", "v3_small",
                 "v3_medium", "v3_large", "standard_nano", "standard_micro",
                 "standard_tiny", "standard_medium"]:
        model = build_model(name)
        pb = param_breakdown(model)
        print(name, {k: f"{v:,}" for k, v in pb.items()})
        model.train()
        idx = torch.randint(0, model.cfg["vocab_size"], (2, 64))
        y = torch.randint(0, model.cfg["vocab_size"], (2, 64))
        logits = model(idx)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        gn = sum(float(p.grad.norm()) ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
        print(f"  logits {tuple(logits.shape)} loss {loss.item():.4f} grad_norm {gn:.4f}")
        # freeze hook smoke test
        def hook(h):
            return h * 1.0
        with torch.no_grad():
            h = model.forward_hidden(idx, freeze=hook)
            print("  hidden", tuple(h.shape), "finite", bool(torch.isfinite(h).all()))
    print("OK")


if __name__ == "__main__":
    main()
