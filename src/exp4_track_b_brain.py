"""Track B: Zero-from-Scratch Brain-Inspired 1.58-bit x Ultra-Sparse 20% SLM Training & Benchmark."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from common.chunked_ce import chunked_distill_loss, chunked_linear_cross_entropy
from common.eval_harness import evaluate_bpb, evaluate_generations
from common.optim_muon import WSDScheduler, build_muon_optimizer
from model_brain_scratch import BrainScratchConfig, BrainScratchSLM

DATA_DIR = Path(r"C:\slm_lab\data")
RESULTS_DIR = Path(r"C:\slm_lab\results")
CKPT_DIR = Path(r"C:\slm_lab\checkpoints")
PRUNED_TOK_DIR = DATA_DIR / "qwen3_ja_32k_tok"
CACHE_4B_PATH = DATA_DIR / "teacher_logits_cache" / "qwen3_4b_ja32k_top32.pt"


def benchmark_ternary_sparse_prototype(model: BrainScratchSLM) -> dict:
    """Lightweight prototype measuring packed ternary weight compression & sparse active-neuron ops."""
    st = model.stats()
    # Compare dense MLP FLOPs vs Top-20% sparse MLP FLOPs per token
    d_model = model.cfg.d_model
    d_ff = model.cfg.d_ff
    active_k = max(1, int(round(d_ff * model.cfg.active_ratio)))
    dense_mlp_macs = 2 * d_model * d_ff * model.cfg.n_layers
    sparse_mlp_macs = (d_model * d_ff + d_model * active_k) * model.cfg.n_layers  # up full + down sparse 20%
    return {
        "effective_weight_mb": st["effective_mb"],
        "baseline_bf16_mb": st["baseline_bf16_mb"],
        "weight_compression_ratio": round(st["baseline_bf16_mb"] / max(st["effective_mb"], 1e-6), 2),
        "active_neuron_pct": st["active_neuron_pct"],
        "mlp_down_proj_mac_reduction_pct": round((1.0 - active_k / d_ff) * 100.0, 1),
        "total_mlp_mac_reduction_pct": round((1.0 - sparse_mlp_macs / dense_mlp_macs) * 100.0, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--mode", choices=["ce", "distill_4b"], required=True)
    parser.add_argument("--active_ratio", type=float, default=0.20)
    parser.add_argument("--time_budget_sec", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr_muon", type=float, default=4e-3)
    parser.add_argument("--lr_adam", type=float, default=8e-4)
    parser.add_argument("--chunk_size", type=int, default=128)
    parser.add_argument("--save_ckpt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(PRUNED_TOK_DIR))
    cfg = BrainScratchConfig(
        vocab_size=len(tokenizer),
        d_model=512,
        n_layers=12,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        d_ff=2048,
        active_ratio=args.active_ratio,
        use_bitnet_158=True,
        grad_checkpointing=True,
    )
    model = BrainScratchSLM(cfg).to(device=device, dtype=torch.bfloat16)
    st = model.stats()
    print(
        f"[{args.run_name}] Zero-Scratch BrainSLM: total={st['params_total']/1e6:.2f}M "
        f"(non_emb={st['params_non_embedding']/1e6:.2f}M) | eff_size={st['effective_mb']} MB (vs BF16 {st['baseline_bf16_mb']} MB) "
        f"| active={args.active_ratio:.0%}"
    )

    cache = torch.load(CACHE_4B_PATH, map_location="cpu", weights_only=True)
    c_ids = cache["input_ids"]
    c_idx = cache["topk_indices"]
    c_tlog = cache["topk_logits"]
    n_cache = c_ids.shape[0]

    optimizer = build_muon_optimizer(model, lr_muon=args.lr_muon, lr_adam=args.lr_adam, weight_decay=0.01)
    scheduler = WSDScheduler(optimizer, warmup_frac=0.05, decay_frac=0.20, min_lr_ratio=0.05)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_cache)
    ptr = 0
    epochs = 0

    def next_batch():
        nonlocal perm, ptr, epochs
        if ptr + args.batch_size > n_cache:
            epochs += 1
            perm = rng.permutation(n_cache)
            ptr = 0
        sel = torch.from_numpy(perm[ptr : ptr + args.batch_size]).long()
        ptr += args.batch_size
        return (
            c_ids[sel].to(torch.long).to(device, non_blocking=True),
            c_idx[sel].to(torch.long).to(device, non_blocking=True),
            c_tlog[sel].to(device, non_blocking=True),
        )

    torch.cuda.reset_peak_memory_stats()
    model.train()
    loss_history = []
    step = 0
    total_tokens = 0
    train_start = time.perf_counter()
    last_log = train_start

    while True:
        elapsed = time.perf_counter() - train_start
        if elapsed >= args.time_budget_sec:
            break
        progress = min(1.0, elapsed / args.time_budget_sec)
        lr_mult = scheduler.step(progress)
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _ in range(args.grad_accum):
            bx, bidx, btlog = next_batch()
            x_in, y_tgt = bx[:, :-1], bx[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(x_in)
                if args.mode == "ce":
                    loss = chunked_linear_cross_entropy(h, model.head_weight, y_tgt, chunk_size=args.chunk_size)
                else:
                    loss = chunked_distill_loss(
                        h,
                        model.head_weight,
                        y_tgt,
                        bidx,
                        btlog,
                        temperature=2.0,
                        alpha_kl=0.5,
                        chunk_size=args.chunk_size,
                        kl_mode="skewed_reverse",
                        skew_lambda=0.1,
                    )
                (loss / args.grad_accum).backward()
            step_loss += loss.item() / args.grad_accum
            total_tokens += y_tgt.numel()

        if not np.isfinite(step_loss):
            raise RuntimeError(f"Non-finite loss in {args.run_name} at step {step}: {step_loss}")

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1

        now = time.perf_counter()
        if step <= 5 or now - last_log >= 30.0 or (now - train_start) >= args.time_budget_sec:
            el = now - train_start
            tps = total_tokens / max(el, 1e-6)
            pvram = torch.cuda.max_memory_allocated() / (1024 ** 2)
            loss_history.append({"step": step, "elapsed_sec": round(el, 1), "loss": round(step_loss, 4), "tokens": total_tokens})
            print(
                f"[{args.run_name}] step={step:4d} | t={el:5.1f}s ({100*min(1.0, el/args.time_budget_sec):4.1f}%) "
                f"| loss={step_loss:.4f} | lr_mult={lr_mult:.3f} | tok/s={tps:,.0f} | peak_vram={pvram:.0f} MiB"
            )
            last_log = now

    torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - train_start
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    tps_final = round(total_tokens / max(total_elapsed, 1e-6), 1)

    model.eval()
    bpb_metrics = evaluate_bpb(model, tokenizer, str(DATA_DIR / "ja_eval.jsonl"), device=device, max_seq_len=1024)
    gen_path = RESULTS_DIR / f"gen_{args.run_name}.json"
    gen_metrics = evaluate_generations(
        model, tokenizer, str(DATA_DIR / "eval_prompts.json"), device=device, max_new_tokens=96, use_chat_template=True, output_path=str(gen_path)
    )
    proto = benchmark_ternary_sparse_prototype(model)

    ckpt_path = None
    if args.save_ckpt:
        ckpt_path = CKPT_DIR / f"track_b_{args.run_name}.pt"
        torch.save({"config": cfg.__dict__, "state_dict": model.state_dict(), "stats": proto}, ckpt_path)

    summary = {
        "run_name": args.run_name,
        "track": "Track B (Zero-Scratch 1.58-bit x Ultra-Sparse 20% BrainSLM)",
        "mode": args.mode,
        "params_total": st["params_total"],
        "params_non_embedding": st["params_non_embedding"],
        "effective_size_mb": proto["effective_weight_mb"],
        "active_neuron_pct": proto["active_neuron_pct"],
        "prototype_metrics": proto,
        "time_budget_sec": args.time_budget_sec,
        "steps": step,
        "epochs_completed": epochs,
        "total_tokens": total_tokens,
        "train_tok_per_sec": tps_final,
        "peak_train_vram_mib": peak_vram,
        "final_train_loss": loss_history[-1]["loss"] if loss_history else None,
        "eval_bpb": bpb_metrics,
        "gen_tok_per_sec": gen_metrics["gen_tok_per_sec"],
        "checkpoint_path": str(ckpt_path) if ckpt_path else None,
    }
    out_json = RESULTS_DIR / f"exp4_{args.run_name}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(
        f"[{args.run_name}] Done | Eval BPB={bpb_metrics['bpb']} | Active={proto['active_neuron_pct']}% "
        f"| Size={proto['effective_weight_mb']} MB | Gen tok/s={gen_metrics['gen_tok_per_sec']}"
    )


if __name__ == "__main__":
    main()
