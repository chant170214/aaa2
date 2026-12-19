"""Experiment #3 Stage 1 Prep: Build 6,000-seq (~3.07M tok) Qwen3-1.7B Top-32 cache & free 1.7B HF cache."""

import gc
import json
import random
import shutil
import time
from pathlib import Path
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA_DIR = Path(r"C:\slm_lab\data")
PRUNED_TOK_DIR = DATA_DIR / "qwen3_ja_32k_tok"
CACHE_PATH = DATA_DIR / "teacher_logits_cache" / "qwen3_17b_ja32k_top32_6k.pt"
TEACHER_ID = "Qwen/Qwen3-1.7B"


def build_expanded_sequences(pruned_tok, n_seqs: int = 6000, seq_len: int = 512) -> torch.Tensor:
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

    rng = random.Random(2026)
    rng.shuffle(wiki_texts)
    rng.shuffle(formatted_dolly)
    # ~50% Wikipedia prose + ~50% Dolly chat Q&A
    mix = wiki_texts + formatted_dolly + formatted_dolly[:5000]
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

    assert len(buf) >= need_tokens, f"Only got {len(buf)} tokens, needed {need_tokens}"
    return torch.tensor(buf[:need_tokens], dtype=torch.uint16).view(n_seqs, seq_len)


@torch.no_grad()
def main():
    if CACHE_PATH.exists():
        print(f"[Stage1-Cache] Already exists at {CACHE_PATH}")
        return

    device = "cuda"
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

    pruned_tok = AutoTokenizer.from_pretrained(str(PRUNED_TOK_DIR))
    vocab_map = torch.load(PRUNED_TOK_DIR / "vocab_map.pt", map_location="cpu", weights_only=True)
    new_to_old = vocab_map["new_to_old"].long()
    v_new = new_to_old.numel()

    n_seqs = 6000
    seq_len = 512
    topk = 32
    batch_size = 2

    print(f"[Stage1-Cache] Building {n_seqs} packed sequences ({n_seqs*seq_len:,} tokens)...")
    seqs_new = build_expanded_sequences(pruned_tok, n_seqs=n_seqs, seq_len=seq_len)

    print(f"[Stage1-Cache] Loading {TEACHER_ID} in BF16...")
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    ).to(device)
    teacher.set_use_kernels(False)
    teacher.eval()

    topk_indices = torch.empty((n_seqs, seq_len - 1, topk), dtype=torch.uint16)
    topk_logits = torch.empty((n_seqs, seq_len - 1, topk), dtype=torch.float16)

    new_to_old_gpu = new_to_old.to(device)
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

        if (start // batch_size) % 250 == 0:
            el = time.perf_counter() - t0
            rate = end / max(el, 1e-6)
            eta = (n_seqs - end) / max(rate, 1e-6)
            print(f"  [Stage1-Cache] {end:4d}/{n_seqs} seqs | {el:5.1f}s elapsed | ETA {eta:5.1f}s")

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    mx = int(topk_indices.to(torch.int32).max().item())
    assert mx < v_new, f"max idx {mx} >= {v_new}"
    assert bool(torch.isfinite(topk_logits.float()).all()), "Non-finite logits!"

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
    print(f"[Stage1-Cache] Saved {n_seqs} seqs ({n_seqs*(seq_len-1):,} tokens) to {CACHE_PATH} ({size_mb:.1f} MB) in {elapsed:.1f}s")

    # Free GPU & delete Qwen3-1.7B HF cache cleanly now that offline cache is verified
    del teacher, pruned_lm_head_w
    gc.collect()
    torch.cuda.empty_cache()

    hf_17b_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-1.7B"
    if hf_17b_dir.exists():
        shutil.rmtree(hf_17b_dir, ignore_errors=True)
        print(f"[Stage1-Cache] Removed {hf_17b_dir} to reclaim disk space.")

    # Also remove smaller 1.6k cache now that 6k cache is built
    old_16k = DATA_DIR / "teacher_logits_cache" / "qwen3_17b_ja32k_top32.pt"
    if old_16k.exists():
        old_16k.unlink()
        print(f"[Stage1-Cache] Removed superseded {old_16k}.")


if __name__ == "__main__":
    main()
