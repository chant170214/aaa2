"""Train Experiment #1B: Modern Scratch SLM (AdamW vs Muon+AdamW, fixed time budget)."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from common.chunked_ce import chunked_linear_cross_entropy
from common.eval_harness import evaluate_bpb, evaluate_generations
from common.optim_muon import WSDScheduler, build_muon_optimizer
from model_scratch import ScratchConfig, ScratchSLM

DATA_DIR = Path(r"C:\slm_lab\data")
RESULTS_DIR = Path(r"C:\slm_lab\results")
CKPT_DIR = Path(r"C:\slm_lab\checkpoints")


def build_or_load_packed_dataset(tokenizer: Tokenizer, seq_len: int = 512) -> np.ndarray:
    cache_path = DATA_DIR / f"scratch_train_{seq_len + 1}.npy"
    if cache_path.exists():
        arr = np.load(cache_path, mmap_mode="r")
        print(f"[Data] Loaded packed scratch dataset: {arr.shape} ({arr.nbytes / 1e6:.1f} MB)")
        return arr

    bos_id = tokenizer.token_to_id("<|bos|>")
    eos_id = tokenizer.token_to_id("<|eos|>")

    wiki_texts = [json.loads(line)["text"] for line in open(DATA_DIR / "ja_wiki_train.jsonl", encoding="utf-8")]
    dolly_texts = [json.loads(line)["text"] for line in open(DATA_DIR / "ja_dolly_train.jsonl", encoding="utf-8")]

    # Upsample dolly 2x so dialogue/instruction style is ~35-40% of tokens alongside wiki
    all_texts = wiki_texts + dolly_texts + dolly_texts
    random.Random(42).shuffle(all_texts)

    print(f"[Data] Tokenizing and packing {len(all_texts)} docs into seq_len={seq_len}...")
    token_stream = []
    for i, text in enumerate(all_texts):
        ids = tokenizer.encode(text).ids
        token_stream.append(bos_id)
        token_stream.extend(ids)
        token_stream.append(eos_id)
        if (i + 1) % 5000 == 0:
            print(f"  tokenized {i + 1}/{len(all_texts)} docs ({len(token_stream)/1e6:.2f}M tokens)")

    block_len = seq_len + 1
    n_blocks = len(token_stream) // block_len
    arr = np.array(token_stream[: n_blocks * block_len], dtype=np.uint16).reshape(n_blocks, block_len)
    np.save(cache_path, arr)
    print(f"[Data] Saved packed dataset {arr.shape} ({arr.nbytes / 1e6:.1f} MB) to {cache_path}")
    return np.load(cache_path, mmap_mode="r")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optim", choices=["adamw", "muon"], required=True)
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--time_budget_sec", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--lr_adam", type=float, default=6e-4)
    parser.add_argument("--lr_muon", type=float, default=3e-3)
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--grad_checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda"

    tokenizer = Tokenizer.from_file(str(DATA_DIR / "jp_bpe_32k" / "tokenizer.json"))
    data_arr = build_or_load_packed_dataset(tokenizer, seq_len=args.seq_len)
    n_blocks = data_arr.shape[0]

    cfg = ScratchConfig(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=640,
        n_layers=16,
        n_heads=10,
        n_kv_heads=2,
        head_dim=64,
        d_ff=1792,
        max_seq_len=1024,
        tie_word_embeddings=True,
        use_qk_norm=True,
        grad_checkpointing=args.grad_checkpointing,
    )
    model = ScratchSLM(cfg).to(device=device, dtype=torch.bfloat16)
    p_counts = model.param_counts()
    print(f"[{args.run_name}] Model params: total={p_counts['total']/1e6:.2f}M, non_emb={p_counts['non_embedding']/1e6:.2f}M")

    if args.optim == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr_adam, betas=(0.9, 0.95), weight_decay=0.01
        )
    else:
        optimizer = build_muon_optimizer(
            model, lr_muon=args.lr_muon, lr_adam=args.lr_adam, weight_decay=0.01
        )

    scheduler = WSDScheduler(optimizer, warmup_frac=0.05, decay_frac=0.20, min_lr_ratio=0.05)

    # Initial (untrained) BPB sanity check on first run or fast check
    torch.cuda.reset_peak_memory_stats()
    model.train()

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_blocks)
    ptr = 0
    epoch = 0

    def next_batch():
        nonlocal perm, ptr, epoch
        if ptr + args.batch_size > n_blocks:
            epoch += 1
            perm = rng.permutation(n_blocks)
            ptr = 0
        idxs = perm[ptr : ptr + args.batch_size]
        ptr += args.batch_size
        batch_np = np.array(data_arr[idxs], dtype=np.int64)
        batch = torch.from_numpy(batch_np).to(device, non_blocking=True)
        return batch[:, :-1], batch[:, 1:]

    # Warmup 1 step outside timed loop for fair kernel init? No, tiny 1-step warmup is standard, or include all.
    # Let's do 2 quick warmup forward/backward steps before timing only if we want clean tok/s,
    # OR better: start timer right away so wall-clock budget is strictly honored!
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
            x, y = next_batch()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(x)
                loss = chunked_linear_cross_entropy(
                    h, model.head_weight, y, chunk_size=args.chunk_size
                )
                scaled_loss = loss / args.grad_accum
            scaled_loss.backward()
            step_loss += loss.item() / args.grad_accum
            total_tokens += x.numel()

        if not np.isfinite(step_loss):
            raise RuntimeError(f"Non-finite loss detected at step {step}: {step_loss}")

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1

        now = time.perf_counter()
        if step <= 5 or now - last_log_t >= 20.0 or (now - train_start) >= args.time_budget_sec:
            el = now - train_start
            tps = total_tokens / max(el, 1e-6)
            loss_history.append({"step": step, "elapsed_sec": round(el, 1), "loss": round(step_loss, 4), "tokens": total_tokens})
            print(
                f"[{args.run_name}] step={step:4d} | t={el:5.1f}s ({100*min(1.0, el/args.time_budget_sec):4.1f}%) "
                f"| loss={step_loss:.4f} | lr_mult={lr_mult:.3f} | tok/s={tps:,.0f}"
            )
            last_log_t = now

    torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - train_start
    peak_train_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    train_tok_per_sec = round(total_tokens / max(total_elapsed, 1e-6), 1)

    print(f"[{args.run_name}] Training complete: steps={step}, tokens={total_tokens:,}, tok/s={train_tok_per_sec:,.1f}, peak_vram={peak_train_vram_mib} MiB")

    # Save BF16 weights only (no optimizer state to save disk)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"scratch_{args.run_name}.pt"
    torch.save({"config": cfg.__dict__, "state_dict": model.state_dict()}, ckpt_path)

    # Evaluate BPB and fixed prompts
    bpb_metrics = evaluate_bpb(model, tokenizer, str(DATA_DIR / "ja_eval.jsonl"), device=device, max_seq_len=1024)
    gen_path = RESULTS_DIR / f"gen_{args.run_name}.json"
    gen_metrics = evaluate_generations(
        model, tokenizer, str(DATA_DIR / "eval_prompts.json"), device=device, max_new_tokens=96, use_chat_template=False, output_path=str(gen_path)
    )

    summary = {
        "run_name": args.run_name,
        "approach": "B (Scratch)",
        "optimizer": args.optim,
        "lr_adam": args.lr_adam,
        "lr_muon": args.lr_muon if args.optim == "muon" else None,
        "params_total": p_counts["total"],
        "params_non_embedding": p_counts["non_embedding"],
        "time_budget_sec": args.time_budget_sec,
        "actual_train_sec": round(total_elapsed, 2),
        "steps": step,
        "epochs_completed": epoch,
        "total_tokens": total_tokens,
        "train_tok_per_sec": train_tok_per_sec,
        "peak_train_vram_mib": peak_train_vram_mib,
        "final_train_loss": loss_history[-1]["loss"] if loss_history else None,
        "loss_history": loss_history,
        "eval_bpb": bpb_metrics,
        "gen_tok_per_sec": gen_metrics["gen_tok_per_sec"],
        "checkpoint_path": str(ckpt_path),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"exp1_{args.run_name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[{args.run_name}] Saved results to {out_path} | Eval BPB={bpb_metrics['bpb']}, Gen tok/s={gen_metrics['gen_tok_per_sec']}")


if __name__ == "__main__":
    main()
