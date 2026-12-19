"""Muon + AdamW hybrid optimizer and WSD learning rate scheduler."""

import math
from typing import Iterable, Tuple
import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute the zeroth power / orthogonalization of a 2D matrix via Newton-Schulz."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.is_cuda else G.float()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True

    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.T
    return X


class MuonAdamW(Optimizer):
    """Hybrid optimizer applying Muon to 2D hidden matrices and AdamW to the rest."""

    def __init__(
        self,
        muon_params: Iterable[torch.nn.Parameter],
        adam_params: Iterable[torch.nn.Parameter],
        lr_muon: float = 1e-3,
        lr_adam: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        muon_list = [p for p in muon_params if p.requires_grad]
        adam_list = [p for p in adam_params if p.requires_grad]
        defaults = dict(
            lr=lr_muon,
            lr_muon=lr_muon,
            lr_adam=lr_adam,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        param_groups = []
        if muon_list:
            param_groups.append(
                {
                    "params": muon_list,
                    "is_muon": True,
                    "lr": lr_muon,
                    "initial_lr": lr_muon,
                    "weight_decay": weight_decay,
                }
            )
        if adam_list:
            param_groups.append(
                {
                    "params": adam_list,
                    "is_muon": False,
                    "lr": lr_adam,
                    "initial_lr": lr_adam,
                    "weight_decay": weight_decay,
                }
            )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get("is_muon", False):
                lr = group["lr"]
                wd = group["weight_decay"]
                momentum = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    if nesterov:
                        g_eff = g + momentum * buf
                    else:
                        g_eff = buf

                    orth = zeropower_via_newtonschulz5(g_eff, steps=ns_steps).to(p.dtype)
                    scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * scale)
            else:
                lr = group["lr"]
                wd = group["weight_decay"]
                beta1, beta2 = group["betas"]
                eps = group["eps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                    state["step"] += 1
                    t = state["step"]
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bias_c1 = 1.0 - beta1 ** t
                    bias_c2 = 1.0 - beta2 ** t
                    denom = (v.sqrt() / math.sqrt(bias_c2)).add_(eps)
                    step_size = lr / bias_c1

                    if wd != 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m.to(p.dtype), denom.to(p.dtype), value=-step_size)

        return loss


def build_muon_optimizer(
    model: torch.nn.Module,
    lr_muon: float = 1e-3,
    lr_adam: float = 3e-4,
    weight_decay: float = 0.01,
) -> MuonAdamW:
    """Split model parameters into 2D hidden matrices (Muon) and others (AdamW)."""
    muon_params = []
    adam_params = []
    seen = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        lower = name.lower()
        is_emb_or_head = (
            "embed" in lower
            or "wte" in lower
            or "lm_head" in lower
            or "tok_emb" in lower
        )
        if param.ndim == 2 and not is_emb_or_head:
            muon_params.append(param)
        else:
            adam_params.append(param)
    return MuonAdamW(
        muon_params=muon_params,
        adam_params=adam_params,
        lr_muon=lr_muon,
        lr_adam=lr_adam,
        weight_decay=weight_decay,
    )


class WSDScheduler:
    """Warmup-Stable-Decay scheduler driven by normalized progress in [0, 1]."""

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_frac: float = 0.05,
        decay_frac: float = 0.20,
        min_lr_ratio: float = 0.05,
    ):
        self.optimizer = optimizer
        self.warmup_frac = warmup_frac
        self.decay_frac = decay_frac
        self.min_lr_ratio = min_lr_ratio
        for group in self.optimizer.param_groups:
            if "initial_lr" not in group:
                group["initial_lr"] = group["lr"]

    def get_multiplier(self, progress: float) -> float:
        p = max(0.0, min(1.0, progress))
        if self.warmup_frac > 0 and p < self.warmup_frac:
            return max(1e-3, p / self.warmup_frac)
        decay_start = 1.0 - self.decay_frac
        if self.decay_frac > 0 and p > decay_start:
            rem = (p - decay_start) / self.decay_frac
            return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * (1.0 - rem)
        return 1.0

    def step(self, progress: float) -> float:
        mult = self.get_multiplier(progress)
        for group in self.optimizer.param_groups:
            group["lr"] = group["initial_lr"] * mult
        return mult
