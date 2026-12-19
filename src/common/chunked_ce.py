"""Memory-efficient Chunked Cross-Entropy and Top-K Distillation Loss.

Avoids materializing full [B*T, V] logit tensors in VRAM by processing tokens
in chunks of size `chunk_size`, keeping peak VRAM low even for large vocabularies
such as Qwen3's 151,936 tokens on an 8GB GPU.
"""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class _ChunkedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
        valid_count: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(h, weight, targets, valid_count)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index

        n = h.shape[0]
        loss_sum = torch.zeros((), device=h.device, dtype=torch.float32)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            logits_c = F.linear(h[start:end], weight).float()
            loss_sum = loss_sum + F.cross_entropy(
                logits_c, targets[start:end], ignore_index=ignore_index, reduction="sum"
            )
        return loss_sum / valid_count.clamp(min=1).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        h, weight, targets, valid_count = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index

        n = h.shape[0]
        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]

        grad_h = torch.empty_like(h) if need_h else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if need_w else None

        scale = grad_output.float() / valid_count.clamp(min=1).float()

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            h_c = h[start:end]
            t_c = targets[start:end]

            logits_c = F.linear(h_c, weight).float()
            probs_c = F.softmax(logits_c, dim=-1)

            mask_c = t_c != ignore_index
            safe_t = torch.where(mask_c, t_c, 0)
            probs_c.scatter_add_(
                -1, safe_t.unsqueeze(-1), -mask_c.float().unsqueeze(-1)
            )
            probs_c.mul_(mask_c.float().unsqueeze(-1))
            probs_c.mul_(scale)

            dlogits_typed = probs_c.to(weight.dtype)
            if need_h:
                grad_h[start:end] = (dlogits_typed @ weight).to(h.dtype)
            if need_w:
                grad_w.addmm_(dlogits_typed.t().float(), h_c.float())

        grad_w_out = grad_w.to(weight.dtype) if need_w else None
        return grad_h, grad_w_out, None, None, None, None


def chunked_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 256,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute cross-entropy loss directly from hidden_states and lm_head weight."""
    h = hidden_states.reshape(-1, hidden_states.shape[-1])
    t = targets.reshape(-1)
    valid_count = (t != ignore_index).sum()
    if valid_count.item() == 0:
        return (h.sum() * 0.0).float()
    return _ChunkedLinearCE.apply(h, weight, t, chunk_size, ignore_index, valid_count)


def chunked_distill_loss(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_logits: torch.Tensor,
    temperature: float = 2.0,
    alpha_kl: float = 0.5,
    chunk_size: int = 256,
    ignore_index: int = -100,
    kl_mode: str = "forward",
    skew_lambda: float = 0.1,
) -> torch.Tensor:
    """Compute combined CE + Top-K (Forward or Skewed Reverse) KL distillation loss in chunks."""
    h = hidden_states.reshape(-1, hidden_states.shape[-1])
    t = targets.reshape(-1)
    k = topk_indices.shape[-1]
    idx = topk_indices.reshape(-1, k)
    tlog = topk_logits.reshape(-1, k)

    valid_count = (t != ignore_index).sum()
    if valid_count.item() == 0:
        return (h.sum() * 0.0).float()

    def _chunk_fn(h_c, w, t_c, idx_c, tlog_c):
        s_logits = F.linear(h_c, w).float()
        ce = F.cross_entropy(s_logits, t_c, ignore_index=ignore_index, reduction="sum")
        mask = (t_c != ignore_index).float()
        t_log_probs = F.log_softmax(tlog_c.float() / temperature, dim=-1)
        t_probs = t_log_probs.exp()

        if kl_mode == "forward":
            s_log_probs = F.log_softmax(s_logits / temperature, dim=-1)
            s_topk_lp = s_log_probs.gather(-1, idx_c.long())
            kl_tok = (t_probs * (t_log_probs - s_topk_lp)).sum(dim=-1)
        elif kl_mode == "skewed_reverse":
            s_topk_logits = s_logits.gather(-1, idx_c.long()) / temperature
            s_topk_lp = F.log_softmax(s_topk_logits, dim=-1)
            s_topk_p = s_topk_lp.exp()
            m_probs = (skew_lambda * s_topk_p + (1.0 - skew_lambda) * t_probs).clamp(min=1e-8)
            kl_tok = (s_topk_p * (s_topk_lp - m_probs.log())).sum(dim=-1)
        else:
            raise ValueError(f"Unsupported kl_mode: {kl_mode}")

        kl = (kl_tok * mask).sum()
        return (1.0 - alpha_kl) * ce + alpha_kl * (temperature ** 2) * kl

    n = h.shape[0]
    total_loss = torch.zeros((), device=h.device, dtype=torch.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk_loss = checkpoint(
            _chunk_fn,
            h[start:end],
            weight,
            t[start:end],
            idx[start:end],
            tlog[start:end],
            use_reentrant=False,
        )
        total_loss = total_loss + chunk_loss

    return total_loss / valid_count.clamp(min=1).float()


if __name__ == "__main__":
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, T, H, V = 2, 64, 128, 512
    h1 = torch.randn(B, T, H, device=device, dtype=torch.float32, requires_grad=True)
    w1 = torch.randn(V, H, device=device, dtype=torch.float32, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    targets = torch.randint(0, V, (B, T), device=device)
    targets[0, :5] = -100

    naive_logits = F.linear(h1, w1)
    naive_loss = F.cross_entropy(naive_logits.view(-1, V), targets.view(-1), ignore_index=-100)
    naive_loss.backward()

    chunk_loss = chunked_linear_cross_entropy(h2, w2, targets, chunk_size=37, ignore_index=-100)
    chunk_loss.backward()

    loss_diff = (naive_loss - chunk_loss).abs().item()
    gh_diff = (h1.grad - h2.grad).abs().max().item()
    gw_diff = (w1.grad - w2.grad).abs().max().item()
    print(f"Self-test on {device}: loss_diff={loss_diff:.2e}, grad_h_diff={gh_diff:.2e}, grad_w_diff={gw_diff:.2e}")
    assert loss_diff < 1e-5, f"loss mismatch: {loss_diff}"
    assert gh_diff < 1e-4, f"grad_h mismatch: {gh_diff}"
    assert gw_diff < 1e-4, f"grad_w mismatch: {gw_diff}"

    # Also test chunked_distill_loss forward + backward
    idx = torch.randint(0, V, (B, T, 16), device=device, dtype=torch.int32)
    tlog = torch.randn(B, T, 16, device=device, dtype=torch.float16)
    h3 = h1.detach().clone().requires_grad_(True)
    w3 = w1.detach().clone().requires_grad_(True)
    d_loss = chunked_distill_loss(h3, w3, targets, idx, tlog, chunk_size=37, kl_mode="forward")
    d_loss.backward()
    assert torch.isfinite(d_loss).item() and torch.isfinite(h3.grad).all().item()
    print(f"Distill forward KL self-test passed: d_loss={d_loss.item():.4f}")

    h4 = h1.detach().clone().requires_grad_(True)
    w4 = w1.detach().clone().requires_grad_(True)
    r_loss = chunked_distill_loss(h4, w4, targets, idx, tlog, chunk_size=37, kl_mode="skewed_reverse")
    r_loss.backward()
    assert torch.isfinite(r_loss).item() and torch.isfinite(h4.grad).all().item()
    print(f"Distill skewed_reverse KL self-test passed: r_loss={r_loss.item():.4f}")
