"""Experiment #0: RTX 5060 Laptop (Blackwell) hardware & kernel profiling."""

import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from common.chunked_ce import chunked_linear_cross_entropy

RESULTS_PATH = Path(r"C:\slm_lab\results\exp0_profile.json")
EVAL_PATH = Path(r"C:\slm_lab\data\ja_eval.jsonl")
JP_TOK_PATH = Path(r"C:\slm_lab\data\jp_bpe_32k\tokenizer.json")


def bench_sdpa(B: int, H: int, T: int, D: int, steps: int = 30):
    device = "cuda"
    torch.cuda.reset_peak_memory_stats()
    q = torch.randn(B, H, T, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, H, T, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, H, T, D, device=device, dtype=torch.bfloat16, requires_grad=True)

    for _ in range(5):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out.sum().backward()
        q.grad = k.grad = v.grad = None

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(steps):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out.sum().backward()
        q.grad = k.grad = v.grad = None
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "shape": f"B={B},H={H},T={T},D={D}",
        "ms_per_iter": round(1000.0 * elapsed / steps, 2),
        "tok_per_sec": round(B * T * steps / elapsed, 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
    }


def bench_ce_pair(N: int, H: int, V: int, chunk_size: int = 256, steps: int = 10):
    device = "cuda"
    out = {"N": N, "H": H, "V": V}

    for mode in ("naive_fp32_logits", "chunked_ce"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            h = torch.randn(N, H, device=device, dtype=torch.bfloat16, requires_grad=True)
            w = torch.randn(V, H, device=device, dtype=torch.bfloat16, requires_grad=True)
            tgt = torch.randint(0, V, (N,), device=device)

            def run_once():
                if mode == "naive_fp32_logits":
                    logits = F.linear(h, w).float()
                    loss = F.cross_entropy(logits, tgt)
                else:
                    loss = chunked_linear_cross_entropy(h, w, tgt, chunk_size=chunk_size)
                loss.backward()
                h.grad = None
                w.grad = None

            for _ in range(2):
                run_once()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(steps):
                run_once()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            out[mode] = {
                "status": "ok",
                "ms_per_iter": round(1000.0 * elapsed / steps, 2),
                "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            }
        except torch.OutOfMemoryError as e:
            out[mode] = {"status": "OOM", "error": str(e)[:140]}
        finally:
            torch.cuda.empty_cache()

    return out


def probe_torch_compile():
    try:
        mod = nn.Sequential(nn.RMSNorm(512), nn.Linear(512, 512, bias=False)).cuda().bfloat16()
        compiled = torch.compile(mod)
        x = torch.randn(4, 128, 512, device="cuda", dtype=torch.bfloat16)
        y = compiled(x)
        y.sum().backward()
        torch.cuda.synchronize()
        return {"supported": True, "backend": "inductor"}
    except Exception as e:
        return {"supported": False, "error": f"{type(e).__name__}: {str(e)[:220]}"}


def compare_tokenizers():
    texts = []
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            texts.append(json.loads(line)["text"])

    total_chars = sum(len(t) for t in texts)
    total_bytes = sum(len(t.encode("utf-8")) for t in texts)

    jp_tok = Tokenizer.from_file(str(JP_TOK_PATH))
    jp_toks = sum(len(jp_tok.encode(t).ids) for t in texts)

    qwen_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    qwen_toks = sum(len(qwen_tok.encode(t, add_special_tokens=False)) for t in texts)

    return {
        "eval_docs": len(texts),
        "total_chars": total_chars,
        "total_utf8_bytes": total_bytes,
        "jp_bpe_32k": {
            "vocab_size": jp_tok.get_vocab_size(),
            "total_tokens": jp_toks,
            "tokens_per_char": round(jp_toks / total_chars, 4),
            "bytes_per_token": round(total_bytes / jp_toks, 4),
        },
        "qwen3_tokenizer": {
            "vocab_size": len(qwen_tok),
            "total_tokens": qwen_toks,
            "tokens_per_char": round(qwen_toks / total_chars, 4),
            "bytes_per_token": round(total_bytes / qwen_toks, 4),
        },
    }


def main():
    props = torch.cuda.get_device_properties(0)
    results = {
        "device": {
            "name": props.name,
            "vram_mib": round(props.total_memory / (1024 ** 2), 1),
            "compute_capability": f"{props.major}.{props.minor}",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "sdpa_benchmarks": [
            bench_sdpa(B=4, H=10, T=512, D=64),
            bench_sdpa(B=2, H=10, T=1024, D=64),
        ],
        "ce_benchmarks": [
            bench_ce_pair(N=2048, H=640, V=32768, chunk_size=256),
            bench_ce_pair(N=2048, H=1024, V=151936, chunk_size=256),
            bench_ce_pair(N=4096, H=1024, V=151936, chunk_size=256),
        ],
        "torch_compile_probe": probe_torch_compile(),
        "tokenizer_comparison": compare_tokenizers(),
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
