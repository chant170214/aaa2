"""BitNet b1.58 Quantization-Aware Training (BitDistill / Continual QAT) wrapper."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BitLinear158(nn.Module):
    """Drop-in 1.58-bit ternary weight + 8-bit per-token activation QAT linear layer."""

    def __init__(self, orig_linear: nn.Linear):
        super().__init__()
        self.in_features = orig_linear.in_features
        self.out_features = orig_linear.out_features
        self.weight = orig_linear.weight
        self.bias = orig_linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        # Absmean ternary quantization {-1, 0, +1} with STE
        w_scale = w.detach().abs().mean().clamp(min=1e-5)
        w_q = torch.clamp(torch.round(w / w_scale), -1.0, 1.0) * w_scale
        w_ste = w + (w_q - w).detach()

        # Per-token absmax 8-bit activation quantization with STE
        x_scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        x_q = torch.clamp(torch.round(x * (127.0 / x_scale)), -128.0, 127.0) * (x_scale / 127.0)
        x_ste = x + (x_q - x).detach()

        return F.linear(x_ste.to(w_ste.dtype), w_ste, self.bias)


def convert_layers_to_bitnet158(model: nn.Module) -> int:
    """Replace nn.Linear inside model.model.layers with BitLinear158 (keep emb/head/norms BF16)."""
    replaced = 0

    def _replace_recursive(module: nn.Module):
        nonlocal replaced
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, name, BitLinear158(child))
                replaced += 1
            else:
                _replace_recursive(child)

    _replace_recursive(model.model.layers)
    return replaced


def estimate_bitnet_footprint_mb(model: nn.Module) -> dict:
    """Compute theoretical packed 1.58-bit weight size vs BF16 size."""
    bit158_params = 0
    bf16_params = 0
    seen = set()
    for m_name, mod in model.named_modules():
        if isinstance(mod, BitLinear158):
            p = mod.weight
            if id(p) not in seen:
                seen.add(id(p))
                bit158_params += p.numel()
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            bf16_params += p.numel()

    bit158_mb = bit158_params * 1.58 / 8.0 / (1024 ** 2)
    bf16_mb = bf16_params * 2.0 / (1024 ** 2)
    total_bf16_mb = (bit158_params + bf16_params) * 2.0 / (1024 ** 2)
    return {
        "bit158_params": bit158_params,
        "bf16_params": bf16_params,
        "packed_158bit_mb": round(bit158_mb, 1),
        "bf16_other_mb": round(bf16_mb, 1),
        "effective_total_mb": round(bit158_mb + bf16_mb, 1),
        "baseline_bf16_mb": round(total_bf16_mb, 1),
    }


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lin = nn.Linear(256, 512, bias=False).to(device=device, dtype=torch.bfloat16)
    bit_lin = BitLinear158(lin)
    x = torch.randn(2, 32, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    y = bit_lin(x)
    y.pow(2).mean().backward()
    assert torch.isfinite(y).all() and torch.isfinite(bit_lin.weight.grad).all() and torch.isfinite(x.grad).all()
    print(f"BitLinear158 self-test passed on {device}: out_std={y.std().item():.4f}, grad_w_norm={bit_lin.weight.grad.norm().item():.4f}")
