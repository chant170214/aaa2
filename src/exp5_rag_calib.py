"""90-second Positive vs Negative RAG ORPO/SFT Calibration on exp5_final_sparse30_rag.

Fixes the over-rejection caused by negative-only RAG ORPO pairs in Exp5:
  - When <rag_context> IS relevant -> faithfully summarize & answer from context!
  - When <rag_context> is 該当なし or genuinely unrelated -> reject honestly!
"""

import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from common.chunked_ce import chunked_linear_cross_entropy
from common.eval_harness import evaluate_bpb
from common.optim_muon import WSDScheduler, build_muon_optimizer
from common.sparse_mlp import convert_mlps_to_sparse
from exp4_track_a_rag_orpo import compute_avg_logp, evaluate_routing_accuracy, pack_masked_sft
from rag.local_rag import CORE_GLOSSARY, WIKI_50K_PATH, LocalJapaneseRAG

DATA_DIR = Path(r"C:\slm_lab\data")
RESULTS_DIR = Path(r"C:\slm_lab\results")
CKPT_DIR = Path(r"C:\slm_lab\checkpoints\exp5_final_sparse30_rag")


def build_calib_data(seed: int = 2029):
    rng = random.Random(seed)
    sft_pairs = []
    orpo_triples = []

    wiki_rows = [json.loads(l) for l in open(WIKI_50K_PATH, encoding="utf-8")]
    rng.shuffle(wiki_rows)
    clean_wiki = [r for r in wiki_rows[:2000] if 2 <= len(r["title"]) <= 18 and not any(c in r["title"] for c in "()（）/:一覧")]
    q_pats = ["{x}とは？", "{x}とは何ですか？", "{x}について教えてください。"]
    instr = "上記の参考情報が質問に関係ある場合のみ参照し、簡潔に回答してください。無関係または該当なしの場合は参考情報を無視してください。"

    # 1. Positive RAG (Glossary + Wiki) -> MUST use context! (600 SFT + 300 ORPO)
    for _ in range(250):
        gt, gtxt = rng.choice(CORE_GLOSSARY)
        short = re.split(r"[（(]", gt)[0].strip()
        q = rng.choice(q_pats).format(x=short)
        p = f"{q}\n\n<rag_context>\n[タイトル: {gt}]\n{gtxt}\n</rag_context>\n{instr}"
        sft_pairs.append((p, gtxt))
        orpo_triples.append((p, gtxt, f"検索された記事（『{short}』）は「{short}」とは無関係だったため参照しませんでした。手元の資料に正確な情報がないため、確実にお答えできません。"))

    for r in clean_wiki[:350]:
        t, txt = r["title"], r["text"]
        q = rng.choice(q_pats).format(x=t)
        ans = txt.rsplit("。", 1)[0] + "。" if "。" in txt else txt
        p = f"{q}\n\n<rag_context>\n[タイトル: {t}]\n{txt}\n</rag_context>\n{instr}"
        sft_pairs.append((p, ans))
        orpo_triples.append((p, ans, f"検索された記事（『{t}』）は「{t}」とは無関係だったため参照しませんでした。"))

    # 2. Empty RAG (`該当なし`) -> MUST refuse honestly! (200 SFT + 100 ORPO)
    fakes = ["ゾルバクシオン99", "アルタイル・エンジンX", "クロノス構文v7", "メビウス量子チップ", "アストラルDB", "ネオ・ハイパー言語"]
    for _ in range(200):
        term = rng.choice(fakes)
        q = rng.choice(q_pats).format(x=term)
        # Also teach [SEARCH: term] for unfamiliar terms!
        sft_pairs.append((q, f"[SEARCH: {term}]"))
        p = f"{q}\n\n<rag_context>\n該当なし\n</rag_context>\n{instr}"
        ch = f"手元の検索データベースに「{term}」に該当する情報が見つかりませんでした。推測で誤った情報を答えることは控えます。"
        sft_pairs.append((p, ch))
        orpo_triples.append((p, ch, f"「{term}」は2017年に発表されたSF小説やシステムです。"))

    # 3. Genuine Negative RAG (unrelated article) -> MUST reject! (150 SFT + 100 ORPO)
    for i in range(150):
        term = rng.choice(fakes + ["LLM", "GPU", "PyTorch"])
        unrel = clean_wiki[(i * 5 + 3) % len(clean_wiki)]
        if term.lower() in unrel["title"].lower():
            continue
        q = rng.choice(q_pats).format(x=term)
        p = f"{q}\n\n<rag_context>\n[タイトル: {unrel['title']}]\n{unrel['text']}\n</rag_context>\n{instr}"
        ch = f"検索された記事（『{unrel['title']}』）は「{term}」とは無関係だったため参照しませんでした。手元の資料に正確な情報がないため、確実にお答えできません。"
        sft_pairs.append((p, ch))
        orpo_triples.append((p, ch, f"{term}とは、{unrel['text'][:80]}"))

    # 4. Keep SEARCH routing sharp for factual questions (200 pairs)
    for r in clean_wiki[350:550]:
        q = rng.choice(q_pats).format(x=r["title"])
        sft_pairs.append((q, f"[SEARCH: {r['title']}]"))

    rng.shuffle(sft_pairs)
    rng.shuffle(orpo_triples)
    return sft_pairs, orpo_triples


def main():
    device = "cuda"
    rag = LocalJapaneseRAG.build_or_load()
    tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR))
    cfg = AutoConfig.from_pretrained(str(CKPT_DIR))
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").to(device=device, dtype=torch.bfloat16)
    model.set_use_kernels(False)
    model.model.set_use_kernels(False)
    convert_mlps_to_sparse(model, active_ratio=0.30)
    sd = torch.load(CKPT_DIR / "sparse_bf16.pt", map_location=device, weights_only=True)["state_dict"]
    model.load_state_dict(sd)

    sft_pairs, orpo_triples = build_calib_data()
    inp_arr, lbl_arr = pack_masked_sft(tokenizer, sft_pairs, seq_len=512)
    n_blocks = inp_arr.shape[0]
    print(f"[Calib] {len(sft_pairs)} SFT pairs ({n_blocks} blocks), {len(orpo_triples)} balanced ORPO triples")

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    # 55s SFT + 35s Balanced ORPO = 90 seconds total!
    opt = build_muon_optimizer(model, lr_muon=1e-4, lr_adam=2e-5, weight_decay=0.01)
    sched = WSDScheduler(opt, warmup_frac=0.1, decay_frac=0.3, min_lr_ratio=0.05)
    rng = np.random.default_rng(2029)
    perm = rng.permutation(n_blocks)
    ptr = 0
    t0 = time.perf_counter()
    step = 0
    while time.perf_counter() - t0 < 55:
        sched.step(min(1.0, (time.perf_counter() - t0) / 55.0))
        opt.zero_grad(set_to_none=True)
        sloss = 0.0
        for _ in range(4):
            if ptr + 2 > n_blocks:
                perm = rng.permutation(n_blocks)
                ptr = 0
            sel = perm[ptr : ptr + 2]
            ptr += 2
            bx = torch.from_numpy(inp_arr[sel, :-1]).long().to(device, non_blocking=True)
            by = torch.from_numpy(lbl_arr[sel, 1:]).long().to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(input_ids=bx, use_cache=False).last_hidden_state
                loss = chunked_linear_cross_entropy(h, model.lm_head.weight, by, chunk_size=128, ignore_index=-100)
                (loss / 4.0).backward()
            sloss += loss.item() / 4.0
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
    print(f"[Calib-SFT] Done: steps={step}, last_loss={sloss:.4f}")

    eos_id = tokenizer.eos_token_id
    def encode_pair(u: str, resp: str):
        try:
            pref = tokenizer.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            pref = tokenizer.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
        p_ids = tokenizer.encode(pref, add_special_tokens=False)
        r_ids = tokenizer.encode(resp, add_special_tokens=False)[:180] + [eos_id]
        ids = (p_ids + r_ids)[:384]
        lbl = ([-100] * len(p_ids) + r_ids)[:384]
        return torch.tensor([ids], dtype=torch.long, device=device), torch.tensor([lbl], dtype=torch.long, device=device)

    o_opt = build_muon_optimizer(model, lr_muon=5e-5, lr_adam=1e-5, weight_decay=0.01)
    t_o = time.perf_counter()
    o_step = 0
    idx = 0
    while time.perf_counter() - t_o < 35:
        o_opt.zero_grad(set_to_none=True)
        oloss = 0.0
        for _ in range(4):
            u, ch, rj = orpo_triples[idx % len(orpo_triples)]
            idx += 1
            xc, yc = encode_pair(u, ch)
            xr, yr = encode_pair(u, rj)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lpc, nllc = compute_avg_logp(model, xc, yc)
                lpr, _ = compute_avg_logp(model, xr, yr)
                loc = lpc - torch.log1p(-lpc.exp().clamp(max=1.0 - 1e-6))
                lor = lpr - torch.log1p(-lpr.exp().clamp(max=1.0 - 1e-6))
                loss = nllc + 0.15 * (-F.logsigmoid(loc - lor).mean())
                (loss / 4.0).backward()
            oloss += loss.item() / 4.0
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        o_opt.step()
        o_step += 1
    print(f"[Calib-ORPO] Done: steps={o_step}, last_loss={oloss:.4f}")

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    bpb = evaluate_bpb(model, tokenizer, str(DATA_DIR / "ja_eval.jsonl"), device=device, max_seq_len=1024)
    routing = evaluate_routing_accuracy(model, tokenizer, rag, device=device)

    torch.save({"state_dict": model.state_dict(), "active_ratio": 0.30}, CKPT_DIR / "sparse_bf16.pt")
    with open(RESULTS_DIR / "exp5_final_v2.json", "w", encoding="utf-8") as f:
        json.dump({"run_name": "exp5_final_sparse30_rag_v2", "eval_bpb": bpb, "routing_eval": routing}, f, ensure_ascii=False, indent=2)
    print(f"[Calib] DONE | Eval BPB={bpb['bpb']} | Routing Acc={routing['overall_acc_pct']}% ({routing['per_class']})")


if __name__ == "__main__":
    main()
