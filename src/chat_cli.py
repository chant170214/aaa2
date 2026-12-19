"""Interactive Terminal Chat & Adaptive-RAG CLI for C:\slm_lab models (v2).

Features:
  - Supports Sparse30 (Top-30% dynamic sparse MLP) & dense BF16 checkpoints seamlessly
  - Anti-repetition defaults: repetition_penalty=1.18, no_repeat_ngram_size=4, temp=0.3, top_p=0.9
  - Displays retrieved RAG article titles & scores (or 該当なし when below relevance threshold)

Usage examples:
  uv run python src/chat_cli.py --rag
  uv run python src/chat_cli.py --model exp5_final --rag --greedy
"""

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from common.sparse_mlp import convert_mlps_to_sparse
from rag.local_rag import LocalJapaneseRAG

CKPT_ROOT = Path(r"C:\slm_lab\checkpoints")
MODEL_ALIASES = {
    "exp5_final": CKPT_ROOT / "exp5_final_sparse30_rag",
    "exp4_track_a_rag": CKPT_ROOT / "exp4_track_a_rag",
    "exp3_stage2": CKPT_ROOT / "exp3_stage2",
    "exp3_stage1": CKPT_ROOT / "exp3_stage1",
}


def load_slm(ckpt_path: Path):
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
    sparse_pt = ckpt_path / "sparse_bf16.pt"
    if sparse_pt.exists():
        meta = json.loads((ckpt_path / "sparse_meta.json").read_text(encoding="utf-8"))
        active_ratio = float(meta.get("active_ratio", 0.30))
        cfg = AutoConfig.from_pretrained(str(ckpt_path))
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").to(device="cuda", dtype=torch.bfloat16)
        model.set_use_kernels(False)
        model.model.set_use_kernels(False)
        convert_mlps_to_sparse(model, active_ratio=active_ratio)
        sd = torch.load(sparse_pt, map_location="cuda", weights_only=True)["state_dict"]
        model.load_state_dict(sd)
        info = f"SparseSwiGLU (Active={active_ratio:.0%})"
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(ckpt_path), dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
        ).cuda()
        model.set_use_kernels(False)
        info = "Dense BF16"
    model.eval()
    return model, tokenizer, info


def generate_reply(
    model,
    tokenizer,
    user_text: str,
    max_new_tokens: int = 192,
    temperature: float = 0.3,
    top_p: float = 0.9,
    repetition_penalty: float = 1.18,
    no_repeat_ngram_size: int = 4,
    greedy: bool = False,
) -> tuple[str, float]:
    try:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    x = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], dtype=torch.long, device="cuda")
    t0 = time.perf_counter()
    with torch.no_grad():
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=[tokenizer.eos_token_id],
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        if not greedy and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_kwargs.update(do_sample=False)
        out = model.generate(x, **gen_kwargs)
    dt = max(time.perf_counter() - t0, 1e-6)
    new_toks = out[0, x.shape[1] :]
    tps = len(new_toks) / dt
    return tokenizer.decode(new_toks, skip_special_tokens=True).strip(), tps


def main():
    parser = argparse.ArgumentParser(description="SLM Lab Interactive Chat & Adaptive-RAG CLI (v2)")
    parser.add_argument("--model", type=str, default="exp5_final", help="Model alias or checkpoint path")
    parser.add_argument("--rag", action="store_true", help="Enable Adaptive RAG ([SEARCH: query] auto-lookup)")
    parser.add_argument("--temp", type=float, default=0.3, help="Sampling temperature (default: 0.3)")
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--rep_penalty", type=float, default=1.08)
    parser.add_argument("--no_repeat_ngram", type=int, default=5)
    parser.add_argument("--greedy", action="store_true", help="Force deterministic greedy decoding")
    parser.add_argument("--max_tokens", type=int, default=192)
    args = parser.parse_args()

    ckpt_path = MODEL_ALIASES.get(args.model, Path(args.model))
    print(f"Loading model from {ckpt_path} ...")
    model, tokenizer, mode_info = load_slm(ckpt_path)

    rag = LocalJapaneseRAG.build_or_load() if args.rag else None
    print(
        f"Ready! [{mode_info} | Adaptive-RAG={'ON' if args.rag else 'OFF'} | "
        f"rep_penalty={args.rep_penalty}, no_repeat_ngram={args.no_repeat_ngram}, temp={0.0 if args.greedy else args.temp}]"
    )
    print("Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input or user_input.lower() in ("exit", "quit"):
            break

        # Routing step: deterministic greedy for clean [NO_SEARCH] / [SEARCH: ...] / [CLARIFY] tag!
        reply, tps = generate_reply(
            model,
            tokenizer,
            user_input,
            max_new_tokens=args.max_tokens,
            temperature=args.temp,
            top_p=args.top_p,
            repetition_penalty=args.rep_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram,
            greedy=args.greedy,
        )

        if args.rag and rag is not None:
            m = re.search(r"\[SEARCH:\s*([^\]]+)\]", reply)
            if m:
                query = m.group(1).strip()
                t_r = time.perf_counter()
                hits = rag.search(query, top_k=2, max_chars=260, min_score=16.0)
                rag_ms = (time.perf_counter() - t_r) * 1000
                if hits:
                    hit_str = ", ".join(f"'{h['title']}' (score={h['score']})" for h in hits)
                    print(f"  [Adaptive-RAG] SEARCH('{query}') -> {len(hits)} hits in {rag_ms:.1f} ms: {hit_str}")
                    ctx = "\n".join(f"[タイトル: {h['title']}]\n{h['text']}" for h in hits)
                else:
                    print(f"  [Adaptive-RAG] SEARCH('{query}') -> 該当なし ({rag_ms:.1f} ms)")
                    ctx = "該当なし"

                rag_prompt = (
                    f"{user_input}\n\n<rag_context>\n{ctx}\n</rag_context>\n"
                    "上記の参考情報が質問に関係ある場合のみ参照し、簡潔に回答してください。"
                    "無関係または該当なしの場合は参考情報を無視してください。"
                )
                reply, tps = generate_reply(
                    model,
                    tokenizer,
                    rag_prompt,
                    max_new_tokens=args.max_tokens,
                    temperature=args.temp,
                    top_p=args.top_p,
                    repetition_penalty=args.rep_penalty,
                    no_repeat_ngram_size=args.no_repeat_ngram,
                    greedy=args.greedy,
                )

        print(f"SLM ({tps:.1f} tok/s)> {reply}\n")


if __name__ == "__main__":
    main()
