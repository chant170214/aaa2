"""Track A1: Brain-like Top-K Sparse MLP (30% active) + 2-Stage BitNet b1.58 QAT on 210M model."""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.bitnet_qat import convert_layers_to_bitnet158, estimate_bitnet_footprint_mb
from common.chunked_ce import chunked_distill_loss
from common.eval_harness import evaluate_bpb, evaluate_generations
from common.optim_muon import WSDScheduler, build_muon_optimizer
from common.sparse_mlp import convert_mlps_to_sparse, get_mean_active_ratio

DATA_DIR = Path(r"C:\slm_lab\data")
RESULTS_DIR = Path(r"C:\slm_lab\results")
STAGE1_CKPT = Path(r"C:\slm_lab\checkpoints\exp3_stage1")
CACHE_4B_PATH = DATA_DIR / "teacher_logits_cache" / "qwen3_4b_ja32k_top32.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--init_ckpt", type=str, default=str(STAGE1_CKPT))
    parser.add_argument("--out_ckpt", type=str, default="")
    parser.add_argument("--active_ratio", type=float, default=0.30)
    parser.add_argument("--bitnet", action="store_true")
    parser.add_argument("--time_budget_sec", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr_muon", type=float, default=3e-4)
    parser.add_argument("--lr_adam", type=float, default=5e-5)
    parser.add_argument("--chunk_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.init_ckpt)
    model = AutoModelForCausalLM.from_pretrained(
        args.init_ckpt,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    ).to(device)
    model.set_use_kernels(False)
    model.model.set_use_kernels(False)

    # 1. Apply Top-K Dynamic Sparse MLP
    n_sp = convert_mlps_to_sparse(model, active_ratio=args.active_ratio)
    print(f"[{args.run_name}] Converted {n_sp} MLPs to SparseSwiGLUMLP (active_ratio={args.active_ratio:.0%})")

    # 2. Optionally apply BitNet b1.58 QAT (works seamlessly on SparseSwiGLUMLP's inner nn.Linear projections!)
    bitnet_info = None
    if args.bitnet:
        n_bn = convert_layers_to_bitnet158(model)
        bitnet_info = estimate_bitnet_footprint_mb(model)
        print(
            f"[{args.run_name}] Converted {n_bn} linear layers to BitLinear158 | "
            f"effective footprint={bitnet_info['effective_total_mb']} MB"
        )

    cache = torch.load(CACHE_4B_PATH, map_location="cpu", weights_only=True)
    c_ids = cache["input_ids"]
    c_idx = cache["topk_indices"]
    c_tlog = cache["topk_logits"]
    n_cache = c_ids.shape[0]
    print(f"[{args.run_name}] Loaded Qwen3-4B Top-32 cache: {n_cache} seqs x {c_ids.shape[1]}")

    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    optimizer = build_muon_optimizer(model, lr_muon=args.lr_muon, lr_adam=args.lr_adam, weight_decay=0.01)
    scheduler = WSDScheduler(optimizer, warmup_frac=0.05, decay_frac=0.25, min_lr_ratio=0.05)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_cache)
    ptr = 0

    def next_batch():
        nonlocal perm, ptr
        if ptr + args.batch_size > n_cache:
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
    loss_history = []
    step = 0
    total_tokens = 0
    last_log_t = time.perf_counter()
    train_start = time.perf_counter()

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
                h = model.model(input_ids=x_in, use_cache=False).last_hidden_state
                loss = chunked_distill_loss(
                    h,
                    model.lm_head.weight,
                    y_tgt,
                    bidx,
                    btlog,
                    temperature=2.0,
                    alpha_kl=0.5,
                    chunk_size=args.chunk_size,
                    kl_mode="skewed_reverse",
                    skew_lambda=0.1,
                )
                scaled_loss = loss / args.grad_accum
            scaled_loss.backward()
            step_loss += loss.item() / args.grad_accum
            total_tokens += y_tgt.numel()

        if not np.isfinite(step_loss):
            raise RuntimeError(f"Non-finite loss in {args.run_name} at step {step}: {step_loss}")

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1

        now = time.perf_counter()
        if step <= 5 or now - last_log_t >= 30.0 or (now - train_start) >= args.time_budget_sec:
            el = now - train_start
            tps = total_tokens / max(el, 1e-6)
            pvram = torch.cuda.max_memory_allocated() / (1024 ** 2)
            loss_history.append({"step": step, "elapsed_sec": round(el, 1), "loss": round(step_loss, 4), "tokens": total_tokens})
            print(
                f"[{args.run_name}] step={step:4d} | t={el:5.1f}s ({100*min(1.0, el/args.time_budget_sec):4.1f}%) "
                f"| loss={step_loss:.4f} | lr_mult={lr_mult:.3f} | tok/s={tps:,.0f} | peak_vram={pvram:.0f} MiB"
            )
            last_log_t = now

    torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - train_start
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    tps_final = round(total_tokens / max(total_elapsed, 1e-6), 1)
    mean_active = get_mean_active_ratio(model)

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    bpb_metrics = evaluate_bpb(model, tokenizer, str(DATA_DIR / "ja_eval.jsonl"), device=device, max_seq_len=1024)
    gen_path = RESULTS_DIR / f"gen_{args.run_name}.json"
    gen_metrics = evaluate_generations(
        model, tokenizer, str(DATA_DIR / "eval_prompts.json"), device=device, max_new_tokens=96, use_chat_template=True, output_path=str(gen_path)
    )

    if args.out_ckpt:
        out_dir = Path(args.out_ckpt)
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # Save clean state dict (standard HF save_pretrained works when non-bitnet, or pt for wrapped)
        if args.bitnet:
            torch.save(
                {"state_dict": model.state_dict(), "active_ratio": args.active_ratio, "bitnet_footprint": bitnet_info},
                out_dir / "sparse_bitnet158.pt",
            )
            tokenizer.save_pretrained(out_dir)
        else:
            # Unwrap SparseSwiGLUMLP weights back to standard Qwen3MLP for clean HF saving
            for layer in model.model.layers:
                sp = layer.mlp
                orig_cls = type(AutoModelForCausalLM.from_pretrained(args.init_ckpt, dtype=torch.bfloat16, use_kernels=False).model.layers[0].mlp)
                break
            torch.save({"state_dict": model.state_dict(), "active_ratio": args.active_ratio}, out_dir / "sparse_bf16.pt")
            tokenizer.save_pretrained(out_dir)

    summary = {
        "run_name": args.run_name,
        "track": "Track A1 (Brain-like Sparse + BitNet)",
        "active_neuron_pct": round(mean_active * 100.0, 1),
        "bitnet_158": args.bitnet,
        "effective_size_mb": bitnet_info["effective_total_mb"] if bitnet_info else 400.1,
        "time_budget_sec": args.time_budget_sec,
        "steps": step,
        "total_tokens": total_tokens,
        "train_tok_per_sec": tps_final,
        "peak_train_vram_mib": peak_vram,
        "final_train_loss": loss_history[-1]["loss"] if loss_history else None,
        "eval_bpb": bpb_metrics,
        "gen_tok_per_sec": gen_metrics["gen_tok_per_sec"],
    }
    out_json = RESULTS_DIR / f"exp4_{args.run_name}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(
        f"[{args.run_name}] Eval BPB={bpb_metrics['bpb']} | Active={summary['active_neuron_pct']}% "
        f"| Size={summary['effective_size_mb']} MB | Gen tok/s={gen_metrics['gen_tok_per_sec']}"
    )


if __name__ == "__main__":
    main()
