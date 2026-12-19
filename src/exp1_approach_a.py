"""Experiment #1A: Structured Pruning + Offline Top-K Distillation on Qwen/Qwen3-0.6B."""

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.chunked_ce import chunked_distill_loss
from common.eval_harness import evaluate_bpb, evaluate_generations
from common.optim_muon import WSDScheduler, build_muon_optimizer

DATA_DIR = Path(r"C:\slm_lab\data")
RESULTS_DIR = Path(r"C:\slm_lab\results")
CKPT_DIR = Path(r"C:\slm_lab\checkpoints")
CACHE_PATH = DATA_DIR / "teacher_logits_cache" / "qwen3_06b_top32_cache.pt"
MODEL_ID = "Qwen/Qwen3-0.6B"


def build_qwen_sequences(tokenizer, n_seqs: int = 1800, seq_len: int = 512) -> torch.Tensor:
    """Pack mixed Japanese Wikipedia + Dolly texts into [n_seqs, seq_len] int32 tensor."""
    wiki_texts = [json.loads(line)["text"] for line in open(DATA_DIR / "ja_wiki_train.jsonl", encoding="utf-8")]
    dolly_texts = [json.loads(line)["text"] for line in open(DATA_DIR / "ja_dolly_train.jsonl", encoding="utf-8")]

    # Format dolly entries with chat template or clean Q&A so student learns conversational structure too
    formatted_dolly = []
    for t in dolly_texts:
        if "### 指示:\n" in t and "\n\n### 回答:\n" in t:
            parts = t.split("\n\n### 回答:\n", 1)
            user_msg = parts[0].replace("### 指示:\n", "").replace("\n\n### 入力:\n", "\n")
            asst_msg = parts[1]
            try:
                chat_str = tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_msg}, {"role": "assistant", "content": asst_msg}],
                    tokenize=False,
                    enable_thinking=False,
                )
            except TypeError:
                chat_str = tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_msg}, {"role": "assistant", "content": asst_msg}],
                    tokenize=False,
                )
            formatted_dolly.append(chat_str)
        else:
            formatted_dolly.append(t)

    # 60% wiki / 40% dolly mix
    rng = random.Random(42)
    rng.shuffle(wiki_texts)
    rng.shuffle(formatted_dolly)
    mix = wiki_texts[:6000] + formatted_dolly[:4000]
    rng.shuffle(mix)

    eos_id = tokenizer.eos_token_id
    need_tokens = n_seqs * seq_len
    buf: List[int] = []
    for doc in mix:
        ids = tokenizer.encode(doc, add_special_tokens=False)
        buf.extend(ids)
        buf.append(eos_id)
        if len(buf) >= need_tokens:
            break

    arr = torch.tensor(buf[:need_tokens], dtype=torch.int32).view(n_seqs, seq_len)
    return arr


@torch.no_grad()
def stage_cache_teacher(teacher, tokenizer, n_seqs: int = 1200, seq_len: int = 512, topk: int = 32, batch_size: int = 2):
    if CACHE_PATH.exists():
        print(f"[A-Cache] Found existing cache at {CACHE_PATH}")
        return torch.load(CACHE_PATH, map_location="cpu", weights_only=True)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    seqs = build_qwen_sequences(tokenizer, n_seqs=n_seqs, seq_len=seq_len)
    n = seqs.shape[0]
    topk_indices = torch.empty((n, seq_len - 1, topk), dtype=torch.int32)
    topk_logits = torch.empty((n, seq_len - 1, topk), dtype=torch.float16)

    teacher.eval()
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = seqs[start:end].long().cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = teacher(input_ids=x, use_cache=False).logits[:, :-1, :]
        vals, idx = torch.topk(logits, k=topk, dim=-1)
        topk_indices[start:end] = idx.to(torch.int32).cpu()
        topk_logits[start:end] = vals.to(torch.float16).cpu()
        if (start // batch_size) % 50 == 0:
            el = time.perf_counter() - t0
            print(f"  [A-Cache] {end}/{n} seqs ({el:.1f}s)")

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    payload = {
        "input_ids": seqs,
        "topk_indices": topk_indices,
        "topk_logits": topk_logits,
        "cache_time_sec": round(elapsed, 2),
    }
    torch.save(payload, CACHE_PATH)
    size_mb = CACHE_PATH.stat().st_size / 1e6
    print(f"[A-Cache] Saved {n} seqs ({n*(seq_len-1):,} tokens) to {CACHE_PATH} ({size_mb:.1f} MB) in {elapsed:.1f}s")
    return payload


@torch.no_grad()
def prune_qwen3_minitron(teacher, calib_seqs: torch.Tensor, keep_layers: int = 14, target_inter: int = 2048):
    """Minitron-style structured depth (Block Influence) + MLP width pruning."""
    teacher.eval()
    n_layers = len(teacher.model.layers)
    old_inter = teacher.config.intermediate_size

    # Register hooks on down_proj input to capture silu(gate(x)) * up(x)
    act_accum = [torch.zeros(old_inter, dtype=torch.float64) for _ in range(n_layers)]
    act_counts = [0 for _ in range(n_layers)]
    hooks = []

    def make_hook(li):
        def hook_fn(mod, inp, out):
            # inp[0]: [B, T, inter]
            mean_abs = inp[0].detach().abs().mean(dim=(0, 1)).to(torch.float64).cpu()
            act_accum[li] += mean_abs
            act_counts[li] += 1
        return hook_fn

    for li, layer in enumerate(teacher.model.layers):
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook(li)))

    bi_accum = torch.zeros(n_layers, dtype=torch.float64)
    bi_batches = 0
    batch_size = 1
    n_calib = min(32, calib_seqs.shape[0])

    try:
        for start in range(0, n_calib, batch_size):
            x = calib_seqs[start : start + batch_size].long().cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = teacher.model(input_ids=x, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states  # tuple of n_layers + 1
            for li in range(n_layers):
                h_in = hs[li].float()
                h_out = hs[li + 1].float()
                cos = F.cosine_similarity(h_in, h_out, dim=-1).mean().item()
                bi_accum[li] += 1.0 - cos
            bi_batches += 1
    finally:
        for hk in hooks:
            hk.remove()

    bi_scores = (bi_accum / max(bi_batches, 1)).tolist()
    # Keep layer 0 and last layer always, pick top (keep_layers - 2) from middle
    middle_indices = list(range(1, n_layers - 1))
    middle_sorted = sorted(middle_indices, key=lambda i: bi_scores[i], reverse=True)
    kept_indices = sorted([0] + middle_sorted[: keep_layers - 2] + [n_layers - 1])
    print(f"[A-Prune] Block Influence scores (min={min(bi_scores):.4f}, max={max(bi_scores):.4f})")
    print(f"[A-Prune] Kept {len(kept_indices)}/{n_layers} layers: {kept_indices}")

    # Prune layers list
    kept_modules = nn.ModuleList([teacher.model.layers[i] for i in kept_indices])
    teacher.model.layers = kept_modules
    teacher.config.num_hidden_layers = len(kept_indices)
    if hasattr(teacher.config, "layer_types") and isinstance(teacher.config.layer_types, list):
        teacher.config.layer_types = [teacher.config.layer_types[i] for i in kept_indices]

    # Prune MLP width in kept layers and re-index layer_idx
    for new_li, orig_li in enumerate(kept_indices):
        layer = teacher.model.layers[new_li]
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = new_li

        mlp = layer.mlp
        mean_act = (act_accum[orig_li] / max(act_counts[orig_li], 1)).float()
        down_norm = mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
        importance = mean_act * down_norm
        top_idx = torch.topk(importance, k=target_inter, largest=True).indices.sort().values.to(mlp.gate_proj.weight.device)

        def _slice_linear(old_lin: nn.Linear, rows=None, cols=None) -> nn.Linear:
            w = old_lin.weight.data
            if rows is not None:
                w = w[rows, :]
            if cols is not None:
                w = w[:, cols]
            new_lin = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=w.dtype, device=w.device)
            new_lin.weight.data.copy_(w)
            return new_lin

        mlp.gate_proj = _slice_linear(mlp.gate_proj, rows=top_idx)
        mlp.up_proj = _slice_linear(mlp.up_proj, rows=top_idx)
        mlp.down_proj = _slice_linear(mlp.down_proj, cols=top_idx)
        if hasattr(mlp, "intermediate_size"):
            mlp.intermediate_size = target_inter

    teacher.config.intermediate_size = target_inter
    torch.cuda.empty_cache()

    total_params = sum(p.numel() for p in teacher.parameters())
    emb_params = teacher.model.embed_tokens.weight.numel()
    if not teacher.config.tie_word_embeddings and hasattr(teacher, "lm_head"):
        emb_params += teacher.lm_head.weight.numel()
    print(f"[A-Prune] Pruned model params: total={total_params/1e6:.2f}M, non_emb={(total_params-emb_params)/1e6:.2f}M")
    return teacher, {
        "kept_layers": kept_indices,
        "intermediate_size": target_inter,
        "bi_scores": [round(x, 4) for x in bi_scores],
        "params_total": total_params,
        "params_non_embedding": total_params - emb_params,
    }


def count_model_params(model) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    emb = model.model.embed_tokens.weight.numel()
    if not model.config.tie_word_embeddings and hasattr(model, "lm_head"):
        emb += model.lm_head.weight.numel()
    return {"total": total, "non_embedding": total - emb, "embedding": emb}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--time_budget_sec", type=int, default=300)
    parser.add_argument("--n_cache_seqs", type=int, default=1800)
    parser.add_argument("--keep_layers", type=int, default=14)
    parser.add_argument("--target_inter", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr_muon", type=float, default=3e-4)
    parser.add_argument("--lr_adam", type=float, default=1e-4)
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--alpha_kl", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[A-Ref] Loading {MODEL_ID} in BF16...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    teacher = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    ).to(device)
    teacher.set_use_kernels(False)
    ref_counts = count_model_params(teacher)
    print(f"[A-Ref] Params: total={ref_counts['total']/1e6:.2f}M, non_emb={ref_counts['non_embedding']/1e6:.2f}M")

    # Stage 1: Evaluate A-Ref
    a_ref_json = RESULTS_DIR / "exp1_a_ref.json"
    a_ref_gen_json = RESULTS_DIR / "gen_a_ref.json"
    if a_ref_json.exists() and a_ref_gen_json.exists():
        print("[A-Ref] Skipping (already exists)")
    else:
        a_ref_bpb = evaluate_bpb(teacher, tokenizer, str(DATA_DIR / "ja_eval.jsonl"), device=device, max_seq_len=1024)
        a_ref_gen = evaluate_generations(
            teacher, tokenizer, str(DATA_DIR / "eval_prompts.json"), device=device, max_new_tokens=96, use_chat_template=True, output_path=str(a_ref_gen_json)
        )
        ref_summary = {
            "run_name": "a_ref",
            "model_id": MODEL_ID,
            "params_total": ref_counts["total"],
            "params_non_embedding": ref_counts["non_embedding"],
            "eval_bpb": a_ref_bpb,
            "gen_tok_per_sec": a_ref_gen["gen_tok_per_sec"],
        }
        with open(a_ref_json, "w", encoding="utf-8") as f:
            json.dump(ref_summary, f, ensure_ascii=False, indent=2)
        print(f"[A-Ref] Eval BPB={a_ref_bpb['bpb']} | Gen tok/s={a_ref_gen['gen_tok_per_sec']}")

    # Stage 2: Offline Top-K Teacher Logit Caching
    cache = stage_cache_teacher(teacher, tokenizer, n_seqs=args.n_cache_seqs, seq_len=512, topk=32, batch_size=2)

    # Stage 3: Prune teacher in-place -> student
    student, prune_info = prune_qwen3_minitron(
        teacher, cache["input_ids"][:32], keep_layers=args.keep_layers, target_inter=args.target_inter
    )
    student.cpu()
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    student = student.to(device)

    a_pruned_json = RESULTS_DIR / "exp1_a_pruned.json"
    a_pruned_gen_json = RESULTS_DIR / "gen_a_pruned.json"
    if a_pruned_json.exists() and a_pruned_gen_json.exists():
        print("[A-Pruned] Skipping (already exists)")
    else:
        a_pruned_bpb = evaluate_bpb(student, tokenizer, str(DATA_DIR / "ja_eval.jsonl"), device=device, max_seq_len=1024)
        a_pruned_gen = evaluate_generations(
            student, tokenizer, str(DATA_DIR / "eval_prompts.json"), device=device, max_new_tokens=96, use_chat_template=True, output_path=str(a_pruned_gen_json)
        )
        pruned_summary = {
            "run_name": "a_pruned",
            "prune_info": prune_info,
            "eval_bpb": a_pruned_bpb,
            "gen_tok_per_sec": a_pruned_gen["gen_tok_per_sec"],
        }
        with open(a_pruned_json, "w", encoding="utf-8") as f:
            json.dump(pruned_summary, f, ensure_ascii=False, indent=2)
        print(f"[A-Pruned] Eval BPB={a_pruned_bpb['bpb']} (before recovery) | Gen tok/s={a_pruned_gen['gen_tok_per_sec']}")

    # Stage 4: Recovery via Offline Top-32 Distillation + Muon + WSD
    # Freeze embed_tokens (and tied lm_head) to save ~1.55 GB VRAM and preserve logit geometry
    student.set_use_kernels(False)
    student.model.set_use_kernels(False)
    student.model.embed_tokens.requires_grad_(False)
    if hasattr(student, "lm_head") and student.lm_head is not None:
        student.lm_head.weight.requires_grad_(False)

    student.train()
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.config.use_cache = False

    optimizer = build_muon_optimizer(
        student, lr_muon=args.lr_muon, lr_adam=args.lr_adam, weight_decay=0.01
    )
    scheduler = WSDScheduler(optimizer, warmup_frac=0.05, decay_frac=0.20, min_lr_ratio=0.05)

    c_ids = cache["input_ids"]
    c_idx = cache["topk_indices"]
    c_tlog = cache["topk_logits"]
    n_cache = c_ids.shape[0]

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_cache)
    ptr = 0
    epochs = 0

    def next_cache_batch():
        nonlocal perm, ptr, epochs
        if ptr + args.batch_size > n_cache:
            epochs += 1
            perm = rng.permutation(n_cache)
            ptr = 0
        sel = torch.from_numpy(perm[ptr : ptr + args.batch_size]).long()
        ptr += args.batch_size
        bx = c_ids[sel].long().to(device, non_blocking=True)
        bidx = c_idx[sel].to(device, non_blocking=True)
        btlog = c_tlog[sel].to(device, non_blocking=True)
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

        step_loss = 0.0
        for _ in range(args.grad_accum):
            bx, bidx, btlog = next_cache_batch()
            x_in = bx[:, :-1]
            y_tgt = bx[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = student.model(input_ids=x_in, use_cache=False)
                h = out.last_hidden_state
                loss = chunked_distill_loss(
                    h,
                    student.lm_head.weight,
                    y_tgt,
                    bidx,
                    btlog,
                    temperature=args.temperature,
                    alpha_kl=args.alpha_kl,
                    chunk_size=args.chunk_size,
                )
                scaled_loss = loss / args.grad_accum
            scaled_loss.backward()
            step_loss += loss.item() / args.grad_accum
            total_tokens += y_tgt.numel()

        if not np.isfinite(step_loss):
            raise RuntimeError(f"Non-finite loss in A0 at step {step}: {step_loss}")

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        step += 1

        now = time.perf_counter()
        if step <= 5 or now - last_log_t >= 20.0 or (now - train_start) >= args.time_budget_sec:
            el = now - train_start
            tps = total_tokens / max(el, 1e-6)
            pvram = torch.cuda.max_memory_allocated() / (1024 ** 2)
            loss_history.append({"step": step, "elapsed_sec": round(el, 1), "loss": round(step_loss, 4), "tokens": total_tokens})
            print(
                f"[A0] step={step:4d} | t={el:5.1f}s ({100*min(1.0, el/args.time_budget_sec):4.1f}%) "
                f"| loss={step_loss:.4f} | lr_mult={lr_mult:.3f} | tok/s={tps:,.0f} | peak_vram={pvram:.0f} MiB"
            )
            last_log_t = now

    torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - train_start
    peak_train_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    train_tok_per_sec = round(total_tokens / max(total_elapsed, 1e-6), 1)
    print(f"[A0] Recovery complete: steps={step}, tokens={total_tokens:,}, tok/s={train_tok_per_sec:,.1f}, peak_vram={peak_train_vram_mib} MiB")

    # Re-enable cache for eval/generation
    student.gradient_checkpointing_disable()
    student.config.use_cache = True
    student.eval()

    a0_bpb = evaluate_bpb(student, tokenizer, str(DATA_DIR / "ja_eval.jsonl"), device=device, max_seq_len=1024)
    a0_gen = evaluate_generations(
        student, tokenizer, str(DATA_DIR / "eval_prompts.json"), device=device, max_new_tokens=96, use_chat_template=True, output_path=str(RESULTS_DIR / "gen_a0.json")
    )

    ckpt_dir = CKPT_DIR / "a0_recovered"
    student.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)

    a0_summary = {
        "run_name": "a0",
        "approach": "A (Prune + Offline Top-32 Distill)",
        "optimizer": "muon",
        "lr_muon": args.lr_muon,
        "lr_adam": args.lr_adam,
        "params_total": prune_info["params_total"],
        "params_non_embedding": prune_info["params_non_embedding"],
        "time_budget_sec": args.time_budget_sec,
        "actual_train_sec": round(total_elapsed, 2),
        "steps": step,
        "epochs_completed": epochs,
        "total_tokens": total_tokens,
        "train_tok_per_sec": train_tok_per_sec,
        "peak_train_vram_mib": peak_train_vram_mib,
        "final_train_loss": loss_history[-1]["loss"] if loss_history else None,
        "loss_history": loss_history,
        "eval_bpb": a0_bpb,
        "gen_tok_per_sec": a0_gen["gen_tok_per_sec"],
        "checkpoint_dir": str(ckpt_dir),
    }
    with open(RESULTS_DIR / "exp1_a0.json", "w", encoding="utf-8") as f:
        json.dump(a0_summary, f, ensure_ascii=False, indent=2)
    print(f"[A0] Final Eval BPB={a0_bpb['bpb']} | Gen tok/s={a0_gen['gen_tok_per_sec']}")


if __name__ == "__main__":
    main()
