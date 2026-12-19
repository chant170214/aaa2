"""Phase 0: Stream llm-jp/magpie-sft-v1.0 & build Qwen/Qwen3-4B-Instruct-2507 32k Top-32 cache."""

import gc
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA_DIR = Path(r"C:\slm_lab\data")
RESULTS_DIR = Path(r"C:\slm_lab\results")
PRUNED_TOK_DIR = DATA_DIR / "qwen3_ja_32k_tok"
MAGPIE_PATH = DATA_DIR / "ja_magpie_sft.jsonl"
CACHE_4B_PATH = DATA_DIR / "teacher_logits_cache" / "qwen3_4b_ja32k_top32.pt"
TEACHER_ID = "Qwen/Qwen3-4B-Instruct-2507"


def fetch_magpie_ja(target_count: int = 6000):
    if MAGPIE_PATH.exists() and sum(1 for _ in open(MAGPIE_PATH, encoding="utf-8")) >= target_count:
        print(f"[Magpie] Found existing {MAGPIE_PATH}")
        return

    print(f"[Magpie] Streaming {target_count} diverse Japanese dialogues from llm-jp/magpie-sft-v1.0...")
    ds = load_dataset("llm-jp/magpie-sft-v1.0", split="train", streaming=True)
    rows = []
    for item in ds:
        conv = item.get("conversations") or []
        if len(conv) < 2:
            continue
        u = (conv[0].get("content") or "").strip()
        a = (conv[1].get("content") or "").strip()
        if not u or not a or len(a) < 20 or len(u) + len(a) > 1800:
            continue
        rows.append({"user": u, "assistant": a})
        if len(rows) >= target_count:
            break
        if len(rows) % 1500 == 0:
            print(f"  streamed {len(rows)}/{target_count} Magpie-ja pairs...")

    with open(MAGPIE_PATH, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[Magpie] Saved {len(rows)} dialogues to {MAGPIE_PATH} ({MAGPIE_PATH.stat().st_size/1e6:.2f} MB)")


def build_4b_sequences(pruned_tok, n_seqs: int = 2000, seq_len: int = 512) -> torch.Tensor:
    wiki_texts = [json.loads(line)["text"] for line in open(DATA_DIR / "ja_wiki_train.jsonl", encoding="utf-8")]
    magpie_rows = [json.loads(line) for line in open(MAGPIE_PATH, encoding="utf-8")]

    formatted_chat = []
    for r in magpie_rows:
        try:
            s = pruned_tok.apply_chat_template(
                [{"role": "user", "content": r["user"]}, {"role": "assistant", "content": r["assistant"]}],
                tokenize=False,
                enable_thinking=False,
            )
        except TypeError:
            s = pruned_tok.apply_chat_template(
                [{"role": "user", "content": r["user"]}, {"role": "assistant", "content": r["assistant"]}],
                tokenize=False,
            )
        formatted_chat.append(s)

    rng = random.Random(2026)
    rng.shuffle(wiki_texts)
    rng.shuffle(formatted_chat)
    # 40% Wikipedia + 60% Magpie-ja high-quality dialogues
    mix = wiki_texts[:3000] + formatted_chat[:4500]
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
    assert len(buf) >= need_tokens, f"Only got {len(buf)} tokens"
    return torch.tensor(buf[:need_tokens], dtype=torch.uint16).view(n_seqs, seq_len)


@torch.no_grad()
def eval_bpb_offloaded(teacher, tokenizer, eval_jsonl_path: str, max_docs: int = 300):
    """Evaluate exact BPB cleanly even when teacher uses device_map='auto' (GPU+CPU offload)."""
    teacher.eval()
    texts = [json.loads(l)["text"] for l in open(eval_jsonl_path, encoding="utf-8")][:max_docs]
    start_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    first_dev = next(teacher.model.embed_tokens.parameters()).device
    head_w = teacher.lm_head.weight

    total_nll = 0.0
    total_toks = 0
    total_bytes = 0
    t0 = time.perf_counter()

    for i, text in enumerate(texts):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        total_bytes += len(text.encode("utf-8"))
        seq = torch.tensor([[start_id] + ids], dtype=torch.long, device=first_dev)
        h = teacher.model(input_ids=seq, use_cache=False).last_hidden_state[:, :-1, :]
        h_shift = h.reshape(-1, h.shape[-1]).to(head_w.device)
        t_shift = seq[:, 1:].reshape(-1).to(head_w.device)
        for s in range(0, h_shift.shape[0], 128):
            e = min(s + 128, h_shift.shape[0])
            logits_c = F.linear(h_shift[s:e], head_w).float()
            total_nll += F.cross_entropy(logits_c, t_shift[s:e], reduction="sum").item()
        total_toks += t_shift.numel()
        if (i + 1) % 100 == 0:
            print(f"  [T-4B Eval] {i+1}/{len(texts)} docs ({time.perf_counter()-t0:.1f}s)")

    elapsed = max(time.perf_counter() - t0, 1e-6)
    bpb = total_nll / (max(total_bytes, 1) * math.log(2.0))
    return {
        "bpb": round(bpb, 4),
        "mean_nll_per_token": round(total_nll / max(total_toks, 1), 4),
        "total_tokens": total_toks,
        "total_utf8_bytes": total_bytes,
        "eval_tok_per_sec": round(total_toks / elapsed, 1),
        "eval_time_sec": round(elapsed, 2),
    }


@torch.no_grad()
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_4B_PATH.parent.mkdir(parents=True, exist_ok=True)

    fetch_magpie_ja(target_count=6000)

    if CACHE_4B_PATH.exists() and (RESULTS_DIR / "exp4_t4b_ref.json").exists():
        print(f"[T-4B] Cache and ref eval already exist, skipping.")
        return

    pruned_tok = AutoTokenizer.from_pretrained(str(PRUNED_TOK_DIR))
    vocab_map = torch.load(PRUNED_TOK_DIR / "vocab_map.pt", map_location="cpu", weights_only=True)
    new_to_old = vocab_map["new_to_old"].long()
    v_new = new_to_old.numel()

    print(f"[T-4B] Loading {TEACHER_ID} in BF16 with hybrid GPU (6.2GiB) + CPU (16GiB) offload...")
    base_tok = AutoTokenizer.from_pretrained(TEACHER_ID)
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "6200MiB", "cpu": "16GiB"},
        attn_implementation="sdpa",
        use_kernels=False,
    )
    teacher.set_use_kernels(False)
    teacher.eval()

    total_params = sum(p.numel() for p in teacher.parameters())
    print(f"[T-4B] Loaded {TEACHER_ID}: total={total_params/1e6:.2f}M | hf_device_map={len(set(teacher.hf_device_map.values()))} devices")

    ref_json = RESULTS_DIR / "exp4_t4b_ref.json"
    if not ref_json.exists():
        bpb_metrics = eval_bpb_offloaded(teacher, base_tok, str(DATA_DIR / "ja_eval.jsonl"), max_docs=300)
        with open(ref_json, "w", encoding="utf-8") as f:
            json.dump(
                {"run_name": "t4b_ref", "model_id": TEACHER_ID, "params_total": total_params, "eval_bpb": bpb_metrics},
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"[T-4B] Eval BPB={bpb_metrics['bpb']} ({bpb_metrics['eval_time_sec']}s)")

    if not CACHE_4B_PATH.exists():
        n_seqs = 1600
        seq_len = 512
        topk = 32
        batch_size = 2

        seqs_new = build_4b_sequences(pruned_tok, n_seqs=n_seqs, seq_len=seq_len)
        topk_indices = torch.empty((n_seqs, seq_len - 1, topk), dtype=torch.uint16)
        topk_logits = torch.empty((n_seqs, seq_len - 1, topk), dtype=torch.float16)

        first_dev = next(teacher.model.embed_tokens.parameters()).device
        head_dev = teacher.lm_head.weight.device
        pruned_lm_head_w = teacher.lm_head.weight.data[new_to_old.to(head_dev)].contiguous()

        t0 = time.perf_counter()
        for start in range(0, n_seqs, batch_size):
            end = min(start + batch_size, n_seqs)
            x_new = seqs_new[start:end].long()
            x_old = new_to_old[x_new].to(first_dev)
            h = teacher.model(input_ids=x_old, use_cache=False).last_hidden_state[:, :-1, :]
            logits_pruned = F.linear(h.to(head_dev), pruned_lm_head_w)
            vals, idx = torch.topk(logits_pruned, k=topk, dim=-1)
            topk_indices[start:end] = idx.to(torch.uint16).cpu()
            topk_logits[start:end] = vals.to(torch.float16).cpu()

            if (start // batch_size) % 100 == 0:
                el = time.perf_counter() - t0
                rate = end / max(el, 1e-6)
                eta = (n_seqs - end) / max(rate, 1e-6)
                print(f"  [T-4B Cache] {end:4d}/{n_seqs} seqs | {el:5.1f}s elapsed | ETA {eta:5.1f}s")

        elapsed = time.perf_counter() - t0
        mx = int(topk_indices.to(torch.int32).max().item())
        assert mx < v_new and bool(torch.isfinite(topk_logits.float()).all())

        torch.save(
            {
                "input_ids": seqs_new,
                "topk_indices": topk_indices,
                "topk_logits": topk_logits,
                "vocab_size": v_new,
                "teacher_id": TEACHER_ID,
                "cache_time_sec": round(elapsed, 2),
            },
            CACHE_4B_PATH,
        )
        print(f"[T-4B Cache] Saved {n_seqs} seqs ({CACHE_4B_PATH.stat().st_size/1e6:.1f} MB) in {elapsed:.1f}s")

    # Free GPU & delete Qwen3-4B HF cache to keep disk > 10 GB
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    hf_4b_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-4B-Instruct-2507"
    if hf_4b_dir.exists():
        shutil.rmtree(hf_4b_dir, ignore_errors=True)
        print(f"[T-4B] Removed {hf_4b_dir} to reclaim ~8 GB disk space.")


if __name__ == "__main__":
    main()
