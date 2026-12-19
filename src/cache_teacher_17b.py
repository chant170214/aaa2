"""Step 2: Evaluate Qwen/Qwen3-1.7B teacher & build 32k-vocab-projected Top-32 logit cache."""

import json
import random
import time
from pathlib import Path
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.eval_harness import evaluate_bpb, evaluate_generations

DATA_DIR = Path(r"C:\slm_lab\data")
RESULTS_DIR = Path(r"C:\slm_lab\results")
PRUNED_TOK_DIR = DATA_DIR / "qwen3_ja_32k_tok"
CACHE_PATH = DATA_DIR / "teacher_logits_cache" / "qwen3_17b_ja32k_top32.pt"
TEACHER_ID = "Qwen/Qwen3-1.7B"


def build_pruned_sequences(pruned_tok, n_seqs: int = 1600, seq_len: int = 512) -> torch.Tensor:
    """Pack mixed Japanese Wiki (55%) + Dolly chat-formatted (45%) into [n_seqs, seq_len] uint16."""
    wiki_texts = [json.loads(line)["text"] for line in open(DATA_DIR / "ja_wiki_train.jsonl", encoding="utf-8")]
    dolly_texts = [json.loads(line)["text"] for line in open(DATA_DIR / "ja_dolly_train.jsonl", encoding="utf-8")]

    formatted_dolly = []
    for t in dolly_texts:
        if "### 指示:\n" in t and "\n\n### 回答:\n" in t:
            parts = t.split("\n\n### 回答:\n", 1)
            user_msg = parts[0].replace("### 指示:\n", "").replace("\n\n### 入力:\n", "\n")
            asst_msg = parts[1]
            try:
                chat_str = pruned_tok.apply_chat_template(
                    [{"role": "user", "content": user_msg}, {"role": "assistant", "content": asst_msg}],
                    tokenize=False,
                    enable_thinking=False,
                )
            except TypeError:
                chat_str = pruned_tok.apply_chat_template(
                    [{"role": "user", "content": user_msg}, {"role": "assistant", "content": asst_msg}],
                    tokenize=False,
                )
            formatted_dolly.append(chat_str)
        else:
            formatted_dolly.append(t)

    rng = random.Random(42)
    rng.shuffle(wiki_texts)
    rng.shuffle(formatted_dolly)
    mix = wiki_texts[:6000] + formatted_dolly[:5500]
    rng.shuffle(mix)

    eos_id = pruned_tok.eos_token_id
    need_tokens = n_seqs * seq_len
    buf: List[int] = []
    for doc in mix:
        ids = pruned_tok.encode(doc, add_special_tokens=False)
        buf.extend(ids)
        buf.append(eos_id)
        if len(buf) >= need_tokens:
            break

    arr = torch.tensor(buf[:need_tokens], dtype=torch.uint16).view(n_seqs, seq_len)
    return arr


@torch.no_grad()
def main():
    device = "cuda"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

    pruned_tok = AutoTokenizer.from_pretrained(str(PRUNED_TOK_DIR))
    vocab_map = torch.load(PRUNED_TOK_DIR / "vocab_map.pt", map_location="cpu", weights_only=True)
    new_to_old = vocab_map["new_to_old"].long()  # [V_new]
    v_new = new_to_old.numel()
    print(f"[T-1.7B] Loaded pruned tokenizer (V_new={v_new})")

    print(f"[T-1.7B] Loading {TEACHER_ID} in BF16...")
    base_tok = AutoTokenizer.from_pretrained(TEACHER_ID)
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    ).to(device)
    teacher.set_use_kernels(False)
    teacher.eval()

    total_params = sum(p.numel() for p in teacher.parameters())
    emb_params = teacher.model.embed_tokens.weight.numel()
    print(f"[T-1.7B] Params: total={total_params/1e6:.2f}M, non_emb={(total_params-emb_params)/1e6:.2f}M")

    # Stage 1: Evaluate Qwen3-1.7B reference
    ref_json = RESULTS_DIR / "exp2_t17b_ref.json"
    gen_json = RESULTS_DIR / "gen_t17b_ref.json"
    if ref_json.exists() and gen_json.exists():
        print("[T-1.7B] Skipping reference eval (already exists)")
    else:
        bpb_metrics = evaluate_bpb(teacher, base_tok, str(DATA_DIR / "ja_eval.jsonl"), device=device, max_seq_len=1024)
        gen_metrics = evaluate_generations(
            teacher, base_tok, str(DATA_DIR / "eval_prompts.json"), device=device, max_new_tokens=96, use_chat_template=True, output_path=str(gen_json)
        )
        summary = {
            "run_name": "t17b_ref",
            "model_id": TEACHER_ID,
            "params_total": total_params,
            "params_non_embedding": total_params - emb_params,
            "eval_bpb": bpb_metrics,
            "gen_tok_per_sec": gen_metrics["gen_tok_per_sec"],
        }
        with open(ref_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"[T-1.7B] Eval BPB={bpb_metrics['bpb']} | Gen tok/s={gen_metrics['gen_tok_per_sec']} | Peak VRAM={bpb_metrics['peak_vram_mib']} MiB")

    # Stage 2: Cache Top-32 teacher logits projected to pruned 32k vocab
    if CACHE_PATH.exists():
        print(f"[T-1.7B Cache] Already exists at {CACHE_PATH}")
        return

    n_seqs = 1600
    seq_len = 512
    topk = 32
    batch_size = 2

    seqs_new = build_pruned_sequences(pruned_tok, n_seqs=n_seqs, seq_len=seq_len)
    topk_indices = torch.empty((n_seqs, seq_len - 1, topk), dtype=torch.uint16)
    topk_logits = torch.empty((n_seqs, seq_len - 1, topk), dtype=torch.float16)

    new_to_old_gpu = new_to_old.to(device)
    # Pre-slice teacher's lm_head weight to V_new!
    # Mathematically identical to full logits[:, :, new_to_old] AND 4.6x faster + 4.6x less VRAM!
    pruned_lm_head_w = teacher.lm_head.weight.data[new_to_old_gpu].contiguous()

    t0 = time.perf_counter()
    for start in range(0, n_seqs, batch_size):
        end = min(start + batch_size, n_seqs)
        x_new = seqs_new[start:end].long().to(device)
        x_old = new_to_old_gpu[x_new]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = teacher.model(input_ids=x_old, use_cache=False).last_hidden_state[:, :-1, :]
            logits_pruned = torch.nn.functional.linear(h, pruned_lm_head_w)
        vals, idx = torch.topk(logits_pruned, k=topk, dim=-1)
        topk_indices[start:end] = idx.to(torch.uint16).cpu()
        topk_logits[start:end] = vals.to(torch.float16).cpu()

        if (start // batch_size) % 100 == 0:
            el = time.perf_counter() - t0
            print(f"  [T-1.7B Cache] {end}/{n_seqs} seqs ({el:.1f}s)")

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    payload = {
        "input_ids": seqs_new,
        "topk_indices": topk_indices,
        "topk_logits": topk_logits,
        "vocab_size": v_new,
        "teacher_id": TEACHER_ID,
        "cache_time_sec": round(elapsed, 2),
    }
    torch.save(payload, CACHE_PATH)
    size_mb = CACHE_PATH.stat().st_size / 1e6
    print(f"[T-1.7B Cache] Saved {n_seqs} seqs ({n_seqs*(seq_len-1):,} tokens) to {CACHE_PATH} ({size_mb:.1f} MB) in {elapsed:.1f}s")
    assert int(topk_indices.max().item()) < v_new


if __name__ == "__main__":
    main()
