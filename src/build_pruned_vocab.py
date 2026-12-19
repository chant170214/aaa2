"""Build lossless 32k Japanese-focused Qwen3 tokenizer & pruned ~210M student init."""

import collections
import gc
import json
import shutil
from pathlib import Path

import torch
import torch.nn as nn
from tokenizers import pre_tokenizers
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.eval_harness import evaluate_bpb
from exp1_approach_a import count_model_params, prune_qwen3_minitron

DATA_DIR = Path(r"C:\slm_lab\data")
TOK_OUT_DIR = DATA_DIR / "qwen3_ja_32k_tok"
INIT_CKPT_DIR = Path(r"C:\slm_lab\checkpoints\qwen3_210m_init")
MODEL_ID = "Qwen/Qwen3-0.6B"
TARGET_VOCAB = 32768


def build_pruned_tokenizer(target_vocab: int = TARGET_VOCAB):
    print(f"[VocabPrune] Loading base tokenizer {MODEL_ID}...")
    base_tok = AutoTokenizer.from_pretrained(MODEL_ID)

    # Save base tokenizer files to temp dir so we can cleanly inspect & edit tokenizer.json
    tmp_dir = DATA_DIR / "_tmp_qwen3_tok"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    base_tok.save_pretrained(tmp_dir)

    tok_json_path = tmp_dir / "tokenizer.json"
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tok_data = json.load(f)

    old_vocab = tok_data["model"]["vocab"]  # str -> int
    id_to_tok = {v: k for k, v in old_vocab.items()}
    old_merges = tok_data["model"]["merges"]
    added_tokens = tok_data.get("added_tokens", [])

    # Build merge parent map: merged_str -> (left_str, right_str)
    parents = {}
    merges_are_lists = len(old_merges) > 0 and isinstance(old_merges[0], list)
    for m in old_merges:
        if merges_are_lists:
            a, b = m[0], m[1]
        else:
            a, b = m.split(" ", 1)
        merged = a + b
        if merged not in parents:
            parents[merged] = (a, b)

    # Count token frequencies on Japanese wiki + dolly
    print("[VocabPrune] Counting token frequencies on Japanese corpus...")
    freq = collections.Counter()
    for fname, limit in [("ja_wiki_train.jsonl", 6000), ("ja_dolly_train.jsonl", 8000)]:
        with open(DATA_DIR / fname, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= limit:
                    break
                text = json.loads(line)["text"]
                ids = base_tok.encode(text, add_special_tokens=False)
                freq.update(ids)

    # Mandatory tokens: added_tokens + 256 ByteLevel alphabet + single-char ASCII
    kept_tokens = set()
    added_ids = set()
    for entry in added_tokens:
        added_ids.add(int(entry["id"]))
        if entry["content"] in old_vocab:
            kept_tokens.add(entry["content"])

    byte_alphabet = set(pre_tokenizers.ByteLevel.alphabet())
    for ch in byte_alphabet:
        if ch in old_vocab:
            kept_tokens.add(ch)

    for tok_str in old_vocab:
        if len(tok_str) == 1:
            kept_tokens.add(tok_str)

    def get_closure(tok_str: str):
        needed = set()
        stack = [tok_str]
        while stack:
            cur = stack.pop()
            if cur in kept_tokens or cur in needed:
                continue
            needed.add(cur)
            if cur in parents:
                a, b = parents[cur]
                if a not in kept_tokens and a not in needed:
                    stack.append(a)
                if b not in kept_tokens and b not in needed:
                    stack.append(b)
        return needed

    # Total budget for model.vocab entries = target_vocab - len(extra_added_not_in_vocab)
    extra_added_ids = [aid for aid in sorted(added_ids) if aid not in id_to_tok]
    vocab_budget = target_vocab - len(extra_added_ids)
    print(f"[VocabPrune] Mandatory base tokens={len(kept_tokens)}, extra_added={len(extra_added_ids)}, vocab_budget={vocab_budget}")

    # Add most frequent tokens from Japanese corpus with BPE closure
    for old_id, _ in freq.most_common():
        if len(kept_tokens) >= vocab_budget:
            break
        tok_str = id_to_tok.get(old_id)
        if tok_str is None or tok_str in kept_tokens:
            continue
        closure = get_closure(tok_str)
        if len(kept_tokens) + len(closure) <= vocab_budget:
            kept_tokens.update(closure)

    # If still under vocab_budget, fill with lowest-ID (highest-priority BPE) tokens whose closure fits
    if len(kept_tokens) < vocab_budget:
        for old_id in range(len(old_vocab)):
            if len(kept_tokens) >= vocab_budget:
                break
            tok_str = id_to_tok.get(old_id)
            if tok_str is None or tok_str in kept_tokens:
                continue
            closure = get_closure(tok_str)
            if len(kept_tokens) + len(closure) <= vocab_budget:
                kept_tokens.update(closure)

    kept_old_ids = sorted([old_vocab[t] for t in kept_tokens] + extra_added_ids)
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_old_ids)}
    new_to_old = torch.tensor(kept_old_ids, dtype=torch.int32)

    print(f"[VocabPrune] Final vocab size: {len(kept_old_ids)} (from {len(base_tok)})")

    # Rebuild model.vocab, model.merges, added_tokens
    new_vocab = {t: old_to_new[old_vocab[t]] for t in kept_tokens}
    new_merges = []
    for m in old_merges:
        if merges_are_lists:
            a, b = m[0], m[1]
        else:
            a, b = m.split(" ", 1)
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab:
            new_merges.append(m)

    new_added = []
    for entry in added_tokens:
        e = dict(entry)
        e["id"] = old_to_new[int(entry["id"])]
        new_added.append(e)

    tok_data["model"]["vocab"] = new_vocab
    tok_data["model"]["merges"] = new_merges
    tok_data["added_tokens"] = new_added

    if TOK_OUT_DIR.exists():
        shutil.rmtree(TOK_OUT_DIR)
    shutil.copytree(tmp_dir, TOK_OUT_DIR)
    shutil.rmtree(tmp_dir)

    with open(TOK_OUT_DIR / "tokenizer.json", "w", encoding="utf-8") as f:
        json.dump(tok_data, f, ensure_ascii=False)

    # Remove old vocab.json / merges.txt so AutoTokenizer loads strictly from tokenizer.json
    for obsolete in ("vocab.json", "merges.txt"):
        p = TOK_OUT_DIR / obsolete
        if p.exists():
            p.unlink()

    torch.save({"new_to_old": new_to_old, "old_to_new": old_to_new}, TOK_OUT_DIR / "vocab_map.pt")

    # Verify lossless round-trip on all 300 ja_eval.jsonl docs
    pruned_tok = AutoTokenizer.from_pretrained(str(TOK_OUT_DIR))
    eval_docs = [json.loads(l)["text"] for l in open(DATA_DIR / "ja_eval.jsonl", encoding="utf-8")]
    exact_matches = 0
    total_chars = 0
    total_bytes = 0
    total_toks = 0
    for text in eval_docs:
        ids = pruned_tok.encode(text, add_special_tokens=False)
        dec = pruned_tok.decode(ids, skip_special_tokens=False)
        if dec == text:
            exact_matches += 1
        total_chars += len(text)
        total_bytes += len(text.encode("utf-8"))
        total_toks += len(ids)

    match_pct = 100.0 * exact_matches / len(eval_docs)
    print(
        f"[VocabPrune] Round-trip lossless check: {exact_matches}/{len(eval_docs)} ({match_pct:.2f}%) | "
        f"tok/char={total_toks/total_chars:.4f} | bytes/tok={total_bytes/total_toks:.4f}"
    )
    assert match_pct >= 99.0, f"Lossless round-trip failed: {match_pct:.2f}%"
    return pruned_tok, new_to_old, old_to_new


def build_pruned_210m_student(pruned_tok, new_to_old: torch.Tensor, old_to_new: dict):
    print(f"[Init210M] Loading {MODEL_ID} for depth+MLP+vocab pruning...")
    teacher = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    ).cuda()
    teacher.set_use_kernels(False)

    # Use existing Exp #1 cache's input_ids (first 32 seqs) for calibration
    exp1_cache = torch.load(
        DATA_DIR / "teacher_logits_cache" / "qwen3_06b_top32_cache.pt",
        map_location="cpu",
        weights_only=True,
    )
    student, prune_info = prune_qwen3_minitron(
        teacher, exp1_cache["input_ids"][:32], keep_layers=14, target_inter=2048
    )

    # Slice embed_tokens (and tied lm_head) to new_to_old
    idx = new_to_old.long().to(student.model.embed_tokens.weight.device)
    old_emb = student.model.embed_tokens.weight.data
    new_v, h_dim = idx.numel(), old_emb.shape[1]
    new_emb = nn.Embedding(new_v, h_dim, dtype=old_emb.dtype, device=old_emb.device)
    new_emb.weight.data.copy_(old_emb[idx])
    student.model.embed_tokens = new_emb

    if student.config.tie_word_embeddings:
        new_head = nn.Linear(h_dim, new_v, bias=False, dtype=old_emb.dtype, device=old_emb.device)
        new_head.weight = student.model.embed_tokens.weight
        student.lm_head = new_head
    else:
        old_head = student.lm_head.weight.data
        new_head = nn.Linear(h_dim, new_v, bias=False, dtype=old_head.dtype, device=old_head.device)
        new_head.weight.data.copy_(old_head[idx])
        student.lm_head = new_head

    # Update config IDs cleanly
    student.config.vocab_size = new_v
    if student.config.eos_token_id is not None:
        if isinstance(student.config.eos_token_id, list):
            student.config.eos_token_id = [old_to_new[i] for i in student.config.eos_token_id if i in old_to_new]
        elif student.config.eos_token_id in old_to_new:
            student.config.eos_token_id = old_to_new[student.config.eos_token_id]
    if student.config.pad_token_id is not None and student.config.pad_token_id in old_to_new:
        student.config.pad_token_id = old_to_new[student.config.pad_token_id]
    if student.config.bos_token_id is not None and student.config.bos_token_id in old_to_new:
        student.config.bos_token_id = old_to_new[student.config.bos_token_id]

    if hasattr(student, "generation_config") and student.generation_config is not None:
        gc_cfg = student.generation_config
        if gc_cfg.eos_token_id is not None:
            if isinstance(gc_cfg.eos_token_id, list):
                gc_cfg.eos_token_id = [old_to_new[i] for i in gc_cfg.eos_token_id if i in old_to_new]
            elif gc_cfg.eos_token_id in old_to_new:
                gc_cfg.eos_token_id = old_to_new[gc_cfg.eos_token_id]
        if gc_cfg.pad_token_id is not None and gc_cfg.pad_token_id in old_to_new:
            gc_cfg.pad_token_id = old_to_new[gc_cfg.pad_token_id]
        if gc_cfg.bos_token_id is not None and gc_cfg.bos_token_id in old_to_new:
            gc_cfg.bos_token_id = old_to_new[gc_cfg.bos_token_id]

    student.cpu()
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    student = student.cuda()

    counts = count_model_params(student)
    print(
        f"[Init210M] Final 210M params: total={counts['total']/1e6:.2f}M, "
        f"non_emb={counts['non_embedding']/1e6:.2f}M, emb={counts['embedding']/1e6:.2f}M"
    )

    bpb_init = evaluate_bpb(student, pruned_tok, str(DATA_DIR / "ja_eval.jsonl"), device="cuda", max_seq_len=1024)
    print(f"[Init210M] Unrecovered pruned 210M Eval BPB={bpb_init['bpb']} (peak_vram={bpb_init['peak_vram_mib']} MiB)")

    if INIT_CKPT_DIR.exists():
        shutil.rmtree(INIT_CKPT_DIR)
    student.save_pretrained(INIT_CKPT_DIR)
    pruned_tok.save_pretrained(INIT_CKPT_DIR)
    with open(INIT_CKPT_DIR / "init_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "params": counts,
                "prune_info": prune_info,
                "eval_bpb_init": bpb_init,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[Init210M] Saved to {INIT_CKPT_DIR}")


def main():
    pruned_tok, new_to_old, old_to_new = build_pruned_tokenizer(TARGET_VOCAB)
    build_pruned_210m_student(pruned_tok, new_to_old, old_to_new)


if __name__ == "__main__":
    main()
