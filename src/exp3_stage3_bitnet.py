"""Experiment #3 Stage 3: Post-Recovery 2-Stage BitNet b1.58 QAT (97.2 MB effective footprint).

Starts from the converged Stage 2 BF16 checkpoint (not from unrecovered pruned init),
and mixes 60% Stage 2 Assistant-Masked Chat/Reasoning SFT + 40% Stage 1 Skewed Reverse KL
teacher replay so the 1.58-bit ternary student preserves both low BPB and natural chat!
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.bitnet_qat import convert_layers_to_bitnet158, estimate_bitnet_footprint_mb
from common.chunked_ce import chunked_distill_loss, chunked_linear_cross_entropy
from common.eval_harness import evaluate_bpb, evaluate_generations
from common.optim_muon import WSDScheduler, build_muon_optimizer
from exp3_stage2_sft import build_packed_sft_dataset

DATA_DIR = Path(r"C:\slm_lab\data")
RESULTS_DIR = Path(r"C:\slm_lab\results")
STAGE2_CKPT = Path(r"C:\slm_lab\checkpoints\exp3_stage2")
STAGE3_CKPT = Path(r"C:\slm_lab\checkpoints\exp3_stage3_bitnet158")
CACHE_6K_PATH = DATA_DIR / "teacher_logits_cache" / "qwen3_17b_ja32k_top32_6k.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_ckpt", type=str, default=str(STAGE2_CKPT))
    parser.add_argument("--out_ckpt", type=str, default=str(STAGE3_CKPT))
    parser.add_argument("--time_budget_sec", type=int, default=900)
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

    n_rep = convert_layers_to_bitnet158(model)
    bitnet_info = estimate_bitnet_footprint_mb(model)
    print(
        f"[Stage3-BitNet] Converted {n_rep} layers to BitLinear158 | "
        f"effective footprint={bitnet_info['effective_total_mb']} MB (vs BF16 {bitnet_info['baseline_bf16_mb']} MB)"
    )

    # Load both Stage 2 SFT packed data and Stage 1 6k Top-32 teacher replay cache
    sft_inp, sft_lbl = build_packed_sft_dataset(tokenizer, seq_len=512)
    cache = torch.load(CACHE_6K_PATH, map_location="cpu", weights_only=True)
    c_ids = cache["input_ids"]
    c_idx = cache["topk_indices"]
    c_tlog = cache["topk_logits"]
    n_sft = sft_inp.shape[0]
    n_cache = c_ids.shape[0]

    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    optimizer = build_muon_optimizer(model, lr_muon=args.lr_muon, lr_adam=args.lr_adam, weight_decay=0.01)
    scheduler = WSDScheduler(optimizer, warmup_frac=0.05, decay_frac=0.25, min_lr_ratio=0.05)

    rng = np.random.default_rng(args.seed)
    sft_perm = rng.permutation(n_sft)
    c_perm = rng.permutation(n_cache)
    sft_ptr = 0
    c_ptr = 0

    def next_sft_batch():
        nonlocal sft_perm, sft_ptr
        if sft_ptr + args.batch_size > n_sft:
            sft_perm = rng.permutation(n_sft)
            sft_ptr = 0
        sel = sft_perm[sft_ptr : sft_ptr + args.batch_size]
        sft_ptr += args.batch_size
        return (
            torch.from_numpy(sft_inp[sel, :-1]).long().to(device, non_blocking=True),
            torch.from_numpy(sft_lbl[sel, 1:]).long().to(device, non_blocking=True),
        )

    def next_distill_batch():
        nonlocal c_perm, c_ptr
        if c_ptr + args.batch_size > n_cache:
            c_perm = rng.permutation(n_cache)
            c_ptr = 0
        sel = torch.from_numpy(c_perm[c_ptr : c_ptr + args.batch_size]).long()
        c_ptr += args.batch_size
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

        # Within grad_accum=4: 2 microbatches SFT (assistant-masked) + 2 microbatches 1.7B Skewed Reverse KL replay
        step_loss = 0.0
        for mb in range(args.grad_accum):
            if mb < args.grad_accum // 2:
                x_in, y_tgt = next_sft_batch()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model.model(input_ids=x_in, use_cache=False).last_hidden_state
                    loss = chunked_linear_cross_entropy(
                        h, model.lm_head.weight, y_tgt, chunk_size=args.chunk_size, ignore_index=-100
                    )
                    scaled_loss = loss / args.grad_accum
                scaled_loss.backward()
                step_loss += loss.item() / args.grad_accum
                total_tokens += x_in.numel()
            else:
                bx, bidx, btlog = next_distill_batch()
                x_in = bx[:, :-1]
                y_tgt = bx[:, 1:]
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
            raise RuntimeError(f"Non-finite loss in Stage 3 at step {step}: {step_loss}")

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1

        now = time.perf_counter()
        if step <= 5 or now - last_log_t >= 60.0 or (now - train_start) >= args.time_budget_sec:
            el = now - train_start
            tps = total_tokens / max(el, 1e-6)
            pvram = torch.cuda.max_memory_allocated() / (1024 ** 2)
            loss_history.append({"step": step, "elapsed_sec": round(el, 1), "loss": round(step_loss, 4), "tokens": total_tokens})
            print(
                f"[Stage3-BitNet] step={step:4d} | t={el:6.1f}s ({100*min(1.0, el/args.time_budget_sec):4.1f}%) "
                f"| loss={step_loss:.4f} | lr_mult={lr_mult:.3f} | tok/s={tps:,.0f} | peak_vram={pvram:.0f} MiB"
            )
            last_log_t = now

    torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - train_start
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    tps_final = round(total_tokens / max(total_elapsed, 1e-6), 1)
    print(f"[Stage3-BitNet] Done: steps={step}, tokens={total_tokens:,}, tok/s={tps_final:,.1f}, peak_vram={peak_vram} MiB")

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    bpb_metrics = evaluate_bpb(model, tokenizer, str(DATA_DIR / "ja_eval.jsonl"), device=device, max_seq_len=1024)
    gen_path = RESULTS_DIR / "gen_exp3_stage3_bitnet.json"
    gen_metrics = evaluate_generations(
        model, tokenizer, str(DATA_DIR / "eval_prompts.json"), device=device, max_new_tokens=128, use_chat_template=True, output_path=str(gen_path)
    )

    out_dir = Path(args.out_ckpt)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "bitnet_footprint": bitnet_info}, out_dir / "bitnet158_qat.pt")
    tokenizer.save_pretrained(out_dir)

    summary = {
        "run_name": "exp3_stage3_bitnet",
        "stage": "Stage 3 (Post-Recovery BitNet b1.58 QAT)",
        "bitnet_footprint": bitnet_info,
        "time_budget_sec": args.time_budget_sec,
        "actual_train_sec": round(total_elapsed, 2),
        "steps": step,
        "total_tokens": total_tokens,
        "train_tok_per_sec": tps_final,
        "peak_train_vram_mib": peak_vram,
        "final_train_loss": loss_history[-1]["loss"] if loss_history else None,
        "loss_history": loss_history,
        "eval_bpb": bpb_metrics,
        "gen_tok_per_sec": gen_metrics["gen_tok_per_sec"],
        "checkpoint_dir": str(out_dir),
    }
    out_json = RESULTS_DIR / "exp3_stage3_bitnet.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Stage3-BitNet] Saved {out_json} | Eval BPB={bpb_metrics['bpb']} | Gen tok/s={gen_metrics['gen_tok_per_sec']}")


if __name__ == "__main__":
    main()
