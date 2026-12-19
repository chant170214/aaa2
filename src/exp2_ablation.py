"""Experiment #2: Controlled ablations on 210M Vocab-Pruned Qwen3 + Qwen3-1.7B Teacher.

Supports:
  - Forward KL vs Skewed Reverse KL (--kl_mode)
  - Fixed seq_len=512 vs 256->512 Sequence-Length Curriculum (--seq_curriculum)
  - BF16 vs Approach C BitNet b1.58 QAT (--bitnet)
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
from common.chunked_ce import chunked_distill_loss
from common.eval_harness import evaluate_bpb, evaluate_generations
from common.optim_muon import WSDScheduler, build_muon_optimizer

DATA_DIR = Path(r"C:\slm_lab\data")
RESULTS_DIR = Path(r"C:\slm_lab\results")
INIT_CKPT_DIR = Path(r"C:\slm_lab\checkpoints\qwen3_210m_init")
CACHE_PATH = DATA_DIR / "teacher_logits_cache" / "qwen3_17b_ja32k_top32.pt"


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    emb = model.model.embed_tokens.weight.numel()
    if not model.config.tie_word_embeddings and hasattr(model, "lm_head"):
        emb += model.lm_head.weight.numel()
    return {"total": total, "non_embedding": total - emb, "embedding": emb}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--kl_mode", choices=["forward", "skewed_reverse"], default="forward")
    parser.add_argument("--skew_lambda", type=float, default=0.1)
    parser.add_argument("--alpha_kl", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--seq_curriculum", action="store_true")
    parser.add_argument("--bitnet", action="store_true")
    parser.add_argument("--time_budget_sec", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr_muon", type=float, default=5e-4)
    parser.add_argument("--lr_adam", type=float, default=1e-4)
    parser.add_argument("--chunk_size", type=int, default=128)
    parser.add_argument("--cache_path", type=str, default=str(CACHE_PATH))
    parser.add_argument("--out_ckpt", type=str, default="")
    parser.add_argument("--save_ckpt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(INIT_CKPT_DIR))
    model = AutoModelForCausalLM.from_pretrained(
        str(INIT_CKPT_DIR),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    ).to(device)
    model.set_use_kernels(False)
    model.model.set_use_kernels(False)

    bitnet_info = None
    if args.bitnet:
        n_rep = convert_layers_to_bitnet158(model)
        bitnet_info = estimate_bitnet_footprint_mb(model)
        print(
            f"[{args.run_name}] Converted {n_rep} layers to BitLinear158 | "
            f"effective footprint={bitnet_info['effective_total_mb']} MB (vs BF16 {bitnet_info['baseline_bf16_mb']} MB)"
        )

    p_counts = count_params(model)
    print(
        f"[{args.run_name}] Params: total={p_counts['total']/1e6:.2f}M, "
        f"non_emb={p_counts['non_embedding']/1e6:.2f}M, emb={p_counts['embedding']/1e6:.2f}M"
    )

    cache = torch.load(args.cache_path, map_location="cpu", weights_only=True)
    c_ids = cache["input_ids"]       # [N, 512] uint16
    c_idx = cache["topk_indices"]    # [N, 511, 32] uint16
    c_tlog = cache["topk_logits"]    # [N, 511, 32] float16
    n_cache = c_ids.shape[0]
    print(f"[{args.run_name}] Loaded 1.7B teacher cache: {n_cache} seqs x {c_ids.shape[1]} tokens")

    # With 32k vocab, embed_tokens is only 33.6M (67MB BF16), so we can unfreeze ALL params cleanly!
    for p in model.parameters():
        p.requires_grad_(True)

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    optimizer = build_muon_optimizer(
        model, lr_muon=args.lr_muon, lr_adam=args.lr_adam, weight_decay=0.01
    )
    scheduler = WSDScheduler(optimizer, warmup_frac=0.05, decay_frac=0.20, min_lr_ratio=0.05)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_cache)
    ptr = 0
    epochs = 0

    def next_batch(bs: int, seq_len: int):
        nonlocal perm, ptr, epochs
        if ptr + bs > n_cache:
            epochs += 1
            perm = rng.permutation(n_cache)
            ptr = 0
        sel = torch.from_numpy(perm[ptr : ptr + bs]).long()
        ptr += bs
        bx = c_ids[sel, :seq_len].to(torch.long).to(device, non_blocking=True)
        bidx = c_idx[sel, : seq_len - 1].to(torch.long).to(device, non_blocking=True)
        btlog = c_tlog[sel, : seq_len - 1].to(device, non_blocking=True)
        return bx, bidx, btlog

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

        # Sequence-length curriculum: first 50% at seq_len=256 (2x faster step rate), second 50% at seq_len=512
        if args.seq_curriculum and progress < 0.50:
            cur_seq_len = 256
            cur_bs = args.batch_size
            cur_ga = args.grad_accum
        else:
            cur_seq_len = 512
            cur_bs = args.batch_size
            cur_ga = args.grad_accum

        step_loss = 0.0
        for _ in range(cur_ga):
            bx, bidx, btlog = next_batch(cur_bs, cur_seq_len)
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
                    temperature=args.temperature,
                    alpha_kl=args.alpha_kl,
                    chunk_size=args.chunk_size,
                    kl_mode=args.kl_mode,
                    skew_lambda=args.skew_lambda,
                )
                scaled_loss = loss / cur_ga
            scaled_loss.backward()
            step_loss += loss.item() / cur_ga
            total_tokens += y_tgt.numel()

        if not np.isfinite(step_loss):
            raise RuntimeError(f"Non-finite loss in {args.run_name} at step {step}: {step_loss}")

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1

        now = time.perf_counter()
        if step <= 5 or now - last_log_t >= 20.0 or (now - train_start) >= args.time_budget_sec:
            el = now - train_start
            tps = total_tokens / max(el, 1e-6)
            pvram = torch.cuda.max_memory_allocated() / (1024 ** 2)
            loss_history.append(
                {
                    "step": step,
                    "elapsed_sec": round(el, 1),
                    "seq_len": cur_seq_len,
                    "loss": round(step_loss, 4),
                    "tokens": total_tokens,
                }
            )
            print(
                f"[{args.run_name}] step={step:4d} (L={cur_seq_len}) | t={el:5.1f}s ({100*min(1.0, el/args.time_budget_sec):4.1f}%) "
                f"| loss={step_loss:.4f} | lr_mult={lr_mult:.3f} | tok/s={tps:,.0f} | peak_vram={pvram:.0f} MiB"
            )
            last_log_t = now

    torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - train_start
    peak_train_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    train_tok_per_sec = round(total_tokens / max(total_elapsed, 1e-6), 1)
    print(
        f"[{args.run_name}] Done: steps={step}, tokens={total_tokens:,}, "
        f"tok/s={train_tok_per_sec:,.1f}, peak_vram={peak_train_vram_mib} MiB"
    )

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    bpb_metrics = evaluate_bpb(model, tokenizer, str(DATA_DIR / "ja_eval.jsonl"), device=device, max_seq_len=1024)
    gen_path = RESULTS_DIR / f"gen_{args.run_name}.json"
    gen_metrics = evaluate_generations(
        model, tokenizer, str(DATA_DIR / "eval_prompts.json"), device=device, max_new_tokens=96, use_chat_template=True, output_path=str(gen_path)
    )

    ckpt_dir = None
    if args.save_ckpt or args.out_ckpt:
        ckpt_dir = Path(args.out_ckpt) if args.out_ckpt else (Path(r"C:\slm_lab\checkpoints") / f"exp2_{args.run_name}")
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)

    summary = {
        "run_name": args.run_name,
        "kl_mode": args.kl_mode,
        "skew_lambda": args.skew_lambda if args.kl_mode == "skewed_reverse" else None,
        "seq_curriculum": args.seq_curriculum,
        "bitnet_158": args.bitnet,
        "bitnet_footprint": bitnet_info,
        "lr_muon": args.lr_muon,
        "lr_adam": args.lr_adam,
        "params_total": p_counts["total"],
        "params_non_embedding": p_counts["non_embedding"],
        "time_budget_sec": args.time_budget_sec,
        "actual_train_sec": round(total_elapsed, 2),
        "steps": step,
        "epochs_completed": epochs,
        "total_tokens": total_tokens,
        "train_tok_per_sec": train_tok_per_sec,
        "peak_train_vram_mib": peak_train_vram_mib,
        "final_train_loss": loss_history[-1]["loss"] if loss_history else None,
        "loss_history": loss_history,
        "eval_bpb": bpb_metrics,
        "gen_tok_per_sec": gen_metrics["gen_tok_per_sec"],
        "checkpoint_dir": str(ckpt_dir) if ckpt_dir else None,
    }
    out_path = RESULTS_DIR / f"exp2_{args.run_name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[{args.run_name}] Saved {out_path} | Eval BPB={bpb_metrics['bpb']} | Gen tok/s={gen_metrics['gen_tok_per_sec']}")


if __name__ == "__main__":
    main()
