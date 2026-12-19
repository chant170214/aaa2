"""Unified cross-tokenizer evaluation harness (BPB + fixed Japanese prompts)."""

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F


def _encode_no_special(tokenizer: Any, text: str) -> List[int]:
    if hasattr(tokenizer, "encode"):
        # HF PreTrainedTokenizer vs tokenizers.Tokenizer
        try:
            out = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            out = tokenizer.encode(text)
        if hasattr(out, "ids"):
            return list(out.ids)
        return list(out)
    raise ValueError(f"Unsupported tokenizer type: {type(tokenizer)}")


def _get_start_token_id(tokenizer: Any) -> int:
    for attr in ("bos_token_id", "eos_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            return int(val)
    if hasattr(tokenizer, "token_to_id"):
        for tok in ("<|bos|>", "<|eos|>", "<|endoftext|>"):
            tid = tokenizer.token_to_id(tok)
            if tid is not None:
                return int(tid)
    return 0


def _get_stop_token_ids(tokenizer: Any) -> List[int]:
    stops = set()
    for attr in ("eos_token_id",):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            stops.add(int(val))
    if hasattr(tokenizer, "token_to_id"):
        for tok in ("<|eos|>", "<|endoftext|>", "<|im_end|>"):
            tid = tokenizer.token_to_id(tok)
            if tid is not None:
                stops.add(int(tid))
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        for tok in ("<|endoftext|>", "<|im_end|>"):
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0:
                stops.add(tid)
    return sorted(stops)


def _decode(tokenizer: Any, ids: List[int]) -> str:
    if hasattr(tokenizer, "decode"):
        try:
            return tokenizer.decode(ids, skip_special_tokens=True)
        except TypeError:
            return tokenizer.decode(ids)
    raise ValueError(f"Unsupported tokenizer type: {type(tokenizer)}")


@torch.no_grad()
def evaluate_bpb(
    model: torch.nn.Module,
    tokenizer: Any,
    eval_jsonl_path: str,
    device: str = "cuda",
    max_seq_len: int = 1024,
) -> Dict[str, Any]:
    """Compute Bits-Per-Byte (BPB) over identical UTF-8 strings across tokenizers."""
    model.eval()
    if torch.cuda.is_available() and "cuda" in device:
        torch.cuda.reset_peak_memory_stats()

    texts: List[str] = []
    with open(eval_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            texts.append(obj["text"])

    start_id = _get_start_token_id(tokenizer)
    total_nll_nats = 0.0
    total_pred_tokens = 0
    total_utf8_bytes = 0
    total_chars = 0
    truncated_docs = 0

    t0 = time.perf_counter()
    for text in texts:
        ids = _encode_no_special(tokenizer, text)
        if not ids:
            continue
        if len(ids) > max_seq_len - 1:
            ids = ids[: max_seq_len - 1]
            truncated_docs += 1
            used_text = _decode(tokenizer, ids)
        else:
            used_text = text

        total_utf8_bytes += len(used_text.encode("utf-8"))
        total_chars += len(used_text)

        seq = torch.tensor([[start_id] + ids], dtype=torch.long, device=device)
        shift_labels = seq[:, 1:].reshape(-1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=("cuda" in device)):
            if hasattr(model, "model") and hasattr(model, "lm_head"):
                h = model.model(input_ids=seq, use_cache=False).last_hidden_state
                head_w = model.lm_head.weight
            elif hasattr(model, "forward_hidden") and hasattr(model, "head_weight"):
                h = model.forward_hidden(seq)
                head_w = model.head_weight
            else:
                h = None
                out = model(seq)
                logits = out.logits if hasattr(out, "logits") else out

        if h is not None:
            h_shift = h[:, :-1, :].reshape(-1, h.shape[-1])
            nll_val = 0.0
            for s in range(0, h_shift.shape[0], 128):
                e = min(s + 128, h_shift.shape[0])
                logits_c = F.linear(h_shift[s:e], head_w).float()
                nll_val += F.cross_entropy(logits_c, shift_labels[s:e], reduction="sum").item()
            total_nll_nats += nll_val
        else:
            shift_logits = logits[:, :-1, :].contiguous().float()
            nll = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels,
                reduction="sum",
            )
            total_nll_nats += nll.item()
        total_pred_tokens += shift_labels.numel()

    if torch.cuda.is_available() and "cuda" in device:
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)

    bpb = total_nll_nats / (max(total_utf8_bytes, 1) * math.log(2.0))
    peak_vram_mib = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if torch.cuda.is_available() and "cuda" in device
        else 0.0
    )

    return {
        "bpb": round(bpb, 4),
        "mean_nll_per_token": round(total_nll_nats / max(total_pred_tokens, 1), 4),
        "total_tokens": total_pred_tokens,
        "total_utf8_bytes": total_utf8_bytes,
        "total_chars": total_chars,
        "tokens_per_char": round(total_pred_tokens / max(total_chars, 1), 4),
        "bytes_per_token": round(total_utf8_bytes / max(total_pred_tokens, 1), 4),
        "truncated_docs": truncated_docs,
        "eval_tok_per_sec": round(total_pred_tokens / elapsed, 1),
        "eval_time_sec": round(elapsed, 2),
        "peak_vram_mib": round(peak_vram_mib, 1),
    }


@torch.no_grad()
def evaluate_generations(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts_json_path: str,
    device: str = "cuda",
    max_new_tokens: int = 96,
    use_chat_template: bool = False,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run deterministic greedy generation on fixed Japanese prompts."""
    model.eval()
    with open(prompts_json_path, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    stop_ids = set(_get_stop_token_ids(tokenizer))
    start_id = _get_start_token_id(tokenizer)
    results = []
    total_gen_tokens = 0
    t0 = time.perf_counter()

    for item in prompts:
        raw_prompt = item["prompt"]
        if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
            msgs = [{"role": "user", "content": raw_prompt}]
            try:
                formatted = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                formatted = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            input_ids = _encode_no_special(tokenizer, formatted)
        else:
            formatted = f"### 指示:\n{raw_prompt}\n### 回答:\n"
            input_ids = [start_id] + _encode_no_special(tokenizer, formatted)

        x = torch.tensor([input_ids], dtype=torch.long, device=device)

        if hasattr(model, "generate") and hasattr(model, "config"):
            gen_ids = model.generate(
                x,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=start_id,
                eos_token_id=list(stop_ids) if stop_ids else None,
            )
            new_tokens = gen_ids[0, x.shape[1] :].tolist()
        else:
            # Generic greedy generation loop (for ScratchSLM)
            cur = x
            new_tokens = []
            for _ in range(max_new_tokens):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=("cuda" in device)):
                    out = model(cur)
                    logits = out.logits if hasattr(out, "logits") else out
                next_id = int(logits[0, -1, :].argmax().item())
                if next_id in stop_ids:
                    break
                new_tokens.append(next_id)
                cur = torch.cat(
                    [cur, torch.tensor([[next_id]], dtype=torch.long, device=device)],
                    dim=1,
                )

        # Trim trailing stop tokens if any
        clean_tokens = []
        for tid in new_tokens:
            if tid in stop_ids:
                break
            clean_tokens.append(tid)

        response_text = _decode(tokenizer, clean_tokens).strip()
        total_gen_tokens += len(clean_tokens)
        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": raw_prompt,
                "response": response_text,
                "num_tokens": len(clean_tokens),
            }
        )

    if torch.cuda.is_available() and "cuda" in device:
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)

    payload = {
        "total_gen_tokens": total_gen_tokens,
        "gen_time_sec": round(elapsed, 2),
        "gen_tok_per_sec": round(total_gen_tokens / elapsed, 1),
        "samples": results,
    }
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload
