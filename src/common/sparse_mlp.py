"""Dynamic Top-K Sparse MLP activation wrapper for brain-like energy-efficient SLMs."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseSwiGLUMLP(nn.Module):
    """Wraps a SwiGLU MLP (gate_proj, up_proj, down_proj) with per-token Top-K sparse gating."""

    def __init__(self, orig_mlp: nn.Module, active_ratio: float = 0.30):
        super().__init__()
        self.gate_proj = orig_mlp.gate_proj
        self.up_proj = orig_mlp.up_proj
        self.down_proj = orig_mlp.down_proj
        self.active_ratio = float(active_ratio)
        self.intermediate_size = self.gate_proj.out_features
        self.k = max(1, int(round(self.intermediate_size * self.active_ratio)))
        self._last_active_ratio = self.active_ratio

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        if self.k < self.intermediate_size:
            # Per-token Top-K magnitude selection (exact k active neurons per token)
            _, topk_idx = torch.topk(h.abs(), k=self.k, dim=-1, sorted=False)
            mask = torch.zeros_like(h)
            mask.scatter_(-1, topk_idx, 1.0)
            h = h * mask
            self._last_active_ratio = float(self.k) / float(self.intermediate_size)
        else:
            self._last_active_ratio = 1.0
        return self.down_proj(h)


def convert_mlps_to_sparse(model: nn.Module, active_ratio: float = 0.30) -> int:
    """Replace each Transformer layer's MLP with SparseSwiGLUMLP."""
    count = 0
    for layer in model.model.layers:
        if hasattr(layer, "mlp") and not isinstance(layer.mlp, SparseSwiGLUMLP):
            layer.mlp = SparseSwiGLUMLP(layer.mlp, active_ratio=active_ratio)
            count += 1
    return count


def get_mean_active_ratio(model: nn.Module) -> float:
    ratios = [m._last_active_ratio for m in model.modules() if isinstance(m, SparseSwiGLUMLP)]
    if not ratios:
        return 1.0
    return sum(ratios) / len(ratios)


if __name__ == "__main__":
    class DummyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(128, 512, bias=False)
            self.up_proj = nn.Linear(128, 512, bias=False)
            self.down_proj = nn.Linear(512, 128, bias=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sp = SparseSwiGLUMLP(DummyMLP(), active_ratio=0.30).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(2, 32, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    y = sp(x)
    y.pow(2).mean().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    print(f"SparseSwiGLUMLP self-test passed on {device}: active_ratio={sp._last_active_ratio:.3f} (k={sp.k}/{sp.intermediate_size})")
