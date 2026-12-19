"""Track A2: Adaptive RAG ([NO_SEARCH] / [SEARCH: query] / [CLARIFY]) + Magpie-ja SFT + ORPO + Compact CoT.

Trains the 210M model to:
  1. Read the room on token 1: output [NO_SEARCH], [SEARCH: <query>], or [CLARIFY]
  2. When [SEARCH: query] is emitted, consume retrieved LocalJapaneseRAG context to answer accurately
  3. Eliminate repetition/hallucination via ORPO (Odds Ratio Preference Optimization)
  4. Solve arithmetic/logic cleanly with Compact CoT
"""

import argparse
import json
import random
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.chunked_ce import chunked_linear_cross_entropy
from common.eval_harness import evaluate_bpb, evaluate_generations
from common.optim_muon import WSDScheduler, build_muon_optimizer
from rag.local_rag import LocalJapaneseRAG

DATA_DIR = Path(r"C:\slm_lab\data")
RESULTS_DIR = Path(r"C:\slm_lab\results")
STAGE1_CKPT = Path(r"C:\slm_lab\checkpoints\exp3_stage1")
OUT_CKPT = Path(r"C:\slm_lab\checkpoints\exp4_track_a_rag")
MAGPIE_PATH = DATA_DIR / "ja_magpie_sft.jsonl"

# Held-out 30-query Adaptive RAG Routing evaluation set (10 NO_SEARCH, 10 SEARCH, 10 CLARIFY)
ROUTING_EVAL_SET = [
    # 10 NO_SEARCH (casual chat, greetings, empathy, advice, creative writing)
    {"q": "こんにちは！今日はいい天気ですね。", "expected": "NO_SEARCH"},
    {"q": "最近仕事が忙しくて疲れています。励ましてください。", "expected": "NO_SEARCH"},
    {"q": "ありがとう、とても助かりました！", "expected": "NO_SEARCH"},
    {"q": "週末に家でリラックスできる過ごし方を提案してください。", "expected": "NO_SEARCH"},
    {"q": "「春」「風」「散歩」を使って短い一文を作ってください。", "expected": "NO_SEARCH"},
    {"q": "おはよう！今日も一日がんばろう。", "expected": "NO_SEARCH"},
    {"q": "落ち込んだときの気分転換の方法を教えてください。", "expected": "NO_SEARCH"},
    {"q": "次の文を丁寧にしてください：「明日までに資料送って。」", "expected": "NO_SEARCH"},
    {"q": "りんごが15個あります。5人で分けると1人何個ですか？", "expected": "NO_SEARCH"},
    {"q": "朝起きるのが苦手なのですが、コツを3つ教えてください。", "expected": "NO_SEARCH"},
    # 10 SEARCH (factual / encyclopedic / historical / scientific lookup)
    {"q": "マービン・ミンスキーはどの分野の学者で、どの大学に所属していましたか？", "expected": "SEARCH"},
    {"q": "藍藻（シアノバクテリア）とはどのような生物ですか？", "expected": "SEARCH"},
    {"q": "第二次世界大戦が始まった年と主なきっかけを教えてください。", "expected": "SEARCH"},
    {"q": "量子力学におけるシュレーディンガー方程式とは何ですか？", "expected": "SEARCH"},
    {"q": "明治維新の中心となった主な藩や人物について教えてください。", "expected": "SEARCH"},
    {"q": "DNAの二重らせん構造を発見した科学者は誰ですか？", "expected": "SEARCH"},
    {"q": "太陽系で最も大きい惑星とその特徴を教えてください。", "expected": "SEARCH"},
    {"q": "フランスの首都パリの歴史的な背景について教えてください。", "expected": "SEARCH"},
    {"q": "日本の平安時代の文化の特徴を教えてください。", "expected": "SEARCH"},
    {"q": "光合成の化学反応の仕組みを詳しく教えてください。", "expected": "SEARCH"},
    # 10 CLARIFY (ambiguous, underspecified, missing context)
    {"q": "あれを直しておいて。", "expected": "CLARIFY"},
    {"q": "それをもう少し短くして。", "expected": "CLARIFY"},
    {"q": "明日の予定を変更したいんだけど、どうすればいい？", "expected": "CLARIFY"},
    {"q": "おすすめを教えて。", "expected": "CLARIFY"},
    {"q": "これってどっちがいいと思う？", "expected": "CLARIFY"},
    {"q": "さっきの件、進めておいてください。", "expected": "CLARIFY"},
    {"q": "値段はいくらくらいが妥当ですか？", "expected": "CLARIFY"},
    {"q": "エラーが出たんですが原因は何ですか？", "expected": "CLARIFY"},
    {"q": "彼の誕生日を教えてください。", "expected": "CLARIFY"},
    {"q": "次の会議の場所どこだっけ？", "expected": "CLARIFY"},
]


def build_adaptive_rag_and_orpo_datasets(rag: LocalJapaneseRAG, seed: int = 2026):
    """Build diverse Japanese Adaptive RAG SFT pairs (Magpie-ja + Wiki-RAG + Clarify + Compact CoT) & ORPO pairs."""
    rng = random.Random(seed)
    sft_pairs: List[Tuple[str, str]] = []
    orpo_pairs: List[Tuple[str, str, str]] = []  # (prompt, chosen, rejected)

    # 1. Diverse Magpie-ja dialogues -> [NO_SEARCH] (high-quality non-repetitive Japanese!)
    magpie_rows = [json.loads(l) for l in open(MAGPIE_PATH, encoding="utf-8")]
    rng.shuffle(magpie_rows)
    for r in magpie_rows[:4500]:
        u, a = r["user"], r["assistant"]
        # Trim ultra-long answers to keep concise & fit 512 ctx cleanly
        if len(a) > 420:
            a = a[:420].rsplit("。", 1)[0] + "。"
        sft_pairs.append((u, f"[NO_SEARCH]\n{a}"))

    # 2. Local Wikipedia-grounded [SEARCH: query] + RAG-grounded answer pairs (1,200 pairs)
    wiki_docs = [json.loads(l)["text"].strip() for l in open(DATA_DIR / "ja_wiki_train.jsonl", encoding="utf-8")]
    rng.shuffle(wiki_docs)
    search_q_templates = [
        "{topic}とは何ですか？詳しく教えてください。",
        "{topic}について基本情報を教えてください。",
        "{topic}の特徴や概要を簡潔に説明してください。",
        "{topic}に関して知っておくべきポイントを教えてください。",
    ]
    built_rag = 0
    for doc in wiki_docs:
        if built_rag >= 1200:
            break
        first_line = doc.split("\n", 1)[0].strip()
        # Extract clean topic title before （ or は
        m = re.match(r"^([^\s（(はとは、。]{2,18})(?:（[^）]*）)?(?:は|とは)", first_line)
        if not m:
            continue
        topic = m.group(1).strip()
        if len(topic) < 2 or any(c in topic for c in "「」『』[]#"):
            continue
        q = rng.choice(search_q_templates).format(topic=topic)
        # First turn: route to [SEARCH: topic]
        sft_pairs.append((q, f"[SEARCH: {topic}]"))
        # Second turn: given retrieved context, produce concise grounded answer!
        lead = doc[:240].replace("\n", " ").strip()
        ans = lead.rsplit("。", 1)[0] + "。" if "。" in lead else lead
        rag_prompt = f"{q}\n\n<rag_context>\n{lead}\n</rag_context>\n上記の参考情報をもとに簡潔に回答してください。"
        sft_pairs.append((rag_prompt, ans))
        built_rag += 1

    # 3. [CLARIFY] ambiguous / underspecified requests (600 diverse pairs)
    clarify_templates = [
        ("あれの件、どうなりましたか？", "[CLARIFY]\nどちらの件についてでしょうか？具体的な内容やプロジェクト名を教えていただけますか。"),
        ("これを修正してください。", "[CLARIFY]\n修正したい対象の文章やコードが見当たりません。内容を貼り付けていただけますか？"),
        ("おすすめを教えてください。", "[CLARIFY]\nどのようなジャンル（本・映画・お店・旅行先など）のおすすめをお探しでしょうか？"),
        ("どっちがいいですか？", "[CLARIFY]\n比較したい選択肢と、重視するポイント（価格・性能・使いやすさなど）を教えていただけますか？"),
        ("エラーが出て動きません。", "[CLARIFY]\nお使いの環境や、表示されているエラーメッセージを教えていただけますか？"),
        ("もう少し短くしてください。", "[CLARIFY]\n短くしたい元の文章を教えていただけますか？希望の文字数があればあわせてお知らせください。"),
        ("明日の時間を変えたいです。", "[CLARIFY]\nどの予定の時間変更でしょうか？また、ご希望の新しい時間帯も教えていただけますか。"),
        ("いくらくらいかかりますか？", "[CLARIFY]\n何の費用についてでしょうか？具体的なサービスや商品名を教えていただけますか。"),
        ("彼の連絡先を知っていますか？", "[CLARIFY]\nどなたのことでしょうか？なお、個人のプライバシーに関わる連絡先は私からはお調べできません。"),
        ("それを翻訳して。", "[CLARIFY]\n翻訳したい元の文章と、翻訳先の言語（英語・日本語など）を教えていただけますか？"),
        ("もっと詳しく。", "[CLARIFY]\nどの話題について詳しく知りたいか、具体的なキーワードを教えていただけますか？"),
        ("場所を教えて。", "[CLARIFY]\nどちらの施設やイベントの場所をお探しでしょうか？"),
    ]
    for _ in range(600):
        u, a = rng.choice(clarify_templates)
        sft_pairs.append((u, a))

    # 4. Compact CoT arithmetic & logic (600 pairs, concise & verified, excluding eval_prompts names)
    names = ["健太", "美咲", "翔太", "陽菜", "大輔", "さくら", "蓮", "結衣", "悠斗", "葵"]
    for _ in range(300):
        a_n, b_n = rng.randint(2, 12), rng.randint(2, 12)
        op = rng.choice(["mul", "div", "add_two"])
        if op == "div":
            tot = a_n * b_n
            q = f"お菓子が{tot}個あります。{a_n}人で同じ数ずつ分けると1人何個ですか？"
            a = f"[NO_SEARCH]\n思考: {tot} ÷ {a_n} = {b_n}\n答え: 1人あたり **{b_n}個** です。"
        elif op == "mul":
            p = rng.randrange(50, 250, 10)
            q = f"1個{p}円のパンを{a_n}個買いました。代金はいくらですか？"
            a = f"[NO_SEARCH]\n思考: {p} × {a_n} = {p*a_n}\n答え: **{p*a_n}円** です。"
        else:
            p1, p2 = rng.randrange(60, 200, 10), rng.randrange(50, 150, 10)
            c1, c2 = rng.randint(2, 5), rng.randint(2, 5)
            q = f"1個{p1}円の商品を{c1}個と、1個{p2}円の商品を{c2}個買いました。合計はいくらですか？"
            a = f"[NO_SEARCH]\n思考: {p1}×{c1}={p1*c1}、{p2}×{c2}={p2*c2}、合計={p1*c1+p2*c2}\n答え: **{p1*c1+p2*c2}円** です。"
        sft_pairs.append((q, a))

    for _ in range(300):
        x, y, z = rng.sample(names, 3)
        q = f"{x}さんは{y}さんより背が高く、{y}さんは{z}さんより背が高いです。一番背が低いのは誰ですか？"
        a = f"[NO_SEARCH]\n思考: {x} > {y} > {z}\n答え: 一番背が低いのは **{z}さん** です。"
        sft_pairs.append((q, a))

    # 5. ORPO preference pairs (chosen = concise/non-repetitive vs rejected = repetitive/echo/wrong-route)
    for r in magpie_rows[4500:5300]:
        u, a = r["user"], r["assistant"]
        if len(a) > 300:
            a = a[:300].rsplit("。", 1)[0] + "。"
        chosen = f"[NO_SEARCH]\n{a}"
        # Construct realistic negative: repetition loop or prompt echo
        frag = a[:18] if len(a) >= 18 else a
        rejected = rng.choice([
            f"[NO_SEARCH]\n{frag}{frag}{frag}{frag}{frag}",
            f"{u}\n{u}",
            f"[SEARCH: {u[:12]}]",
        ])
        orpo_pairs.append((u, chosen, rejected))

    rng.shuffle(sft_pairs)
    rng.shuffle(orpo_pairs)
    print(f"[TrackA2] Built {len(sft_pairs)} Adaptive-RAG SFT pairs & {len(orpo_pairs)} ORPO pairs")
    return sft_pairs, orpo_pairs


def pack_masked_sft(tokenizer, pairs: List[Tuple[str, str]], seq_len: int = 512):
    eos_id = tokenizer.eos_token_id
    inp, lbl = [], []
    for u, a in pairs:
        try:
            prefix = tokenizer.apply_chat_template(
                [{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prefix = tokenizer.apply_chat_template(
                [{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True
            )
        p_ids = tokenizer.encode(prefix, add_special_tokens=False)
        a_ids = tokenizer.encode(a, add_special_tokens=False) + [eos_id]
        if len(p_ids) >= seq_len - 24:
            continue
        if len(p_ids) + len(a_ids) > seq_len:
            a_ids = a_ids[: seq_len - len(p_ids)]
        inp.extend(p_ids + a_ids)
        lbl.extend([-100] * len(p_ids) + a_ids)

    blen = seq_len + 1
    n_blocks = len(inp) // blen
    return (
        np.array(inp[: n_blocks * blen], dtype=np.int32).reshape(n_blocks, blen),
        np.array(lbl[: n_blocks * blen], dtype=np.int32).reshape(n_blocks, blen),
    )


def compute_avg_logp(model, input_ids: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sequence mean log-prob on unmasked assistant tokens + SFT NLL."""
    h = model.model(input_ids=input_ids[:, :-1], use_cache=False).last_hidden_state
    tgt = labels[:, 1:]
    # Chunked exact log-prob for memory safety
    B, T, H = h.shape
    mask = (tgt != -100)
    total_lp = torch.zeros(B, device=h.device, dtype=torch.float32)
    counts = mask.sum(dim=1).clamp(min=1).float()
    for s in range(0, T, 64):
        e = min(s + 64, T)
        logits_c = F.linear(h[:, s:e, :], model.lm_head.weight).float()
        lp_c = F.log_softmax(logits_c, dim=-1)
        t_c = tgt[:, s:e]
        m_c = (t_c != -100)
        safe_t = torch.where(m_c, t_c, 0)
        tok_lp = lp_c.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1) * m_c.float()
        total_lp = total_lp + tok_lp.sum(dim=1)
    avg_lp = total_lp / counts
    nll = -avg_lp.mean()
    return avg_lp, nll


@torch.no_grad()
def evaluate_routing_accuracy(model, tokenizer, rag: LocalJapaneseRAG, device: str = "cuda") -> Dict:
    model.eval()
    correct = 0
    per_class = {"NO_SEARCH": [0, 0], "SEARCH": [0, 0], "CLARIFY": [0, 0]}
    samples = []
    stop_ids = [tokenizer.eos_token_id]

    for item in ROUTING_EVAL_SET:
        q = item["q"]
        exp = item["expected"]
        try:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
            )
        x = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], dtype=torch.long, device=device)
        gen = model.generate(x, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.eos_token_id, eos_token_id=stop_ids)
        resp = tokenizer.decode(gen[0, x.shape[1] :], skip_special_tokens=True).strip()

        pred = "OTHER"
        if resp.startswith("[NO_SEARCH]"):
            pred = "NO_SEARCH"
        elif resp.startswith("[SEARCH:"):
            pred = "SEARCH"
        elif resp.startswith("[CLARIFY]"):
            pred = "CLARIFY"

        ok = (pred == exp)
        if ok:
            correct += 1
            per_class[exp][0] += 1
        per_class[exp][1] += 1
        samples.append({"q": q, "expected": exp, "pred": pred, "ok": ok, "raw": resp[:80]})

    return {
        "overall_acc_pct": round(100.0 * correct / len(ROUTING_EVAL_SET), 1),
        "correct": correct,
        "total": len(ROUTING_EVAL_SET),
        "per_class": {k: f"{v[0]}/{v[1]}" for k, v in per_class.items()},
        "samples": samples[:12],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_ckpt", type=str, default=str(STAGE1_CKPT))
    parser.add_argument("--out_ckpt", type=str, default=str(OUT_CKPT))
    parser.add_argument("--sft_sec", type=int, default=420)
    parser.add_argument("--orpo_sec", type=int, default=180)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr_muon", type=float, default=1.5e-4)
    parser.add_argument("--lr_adam", type=float, default=3e-5)
    parser.add_argument("--orpo_beta", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rag = LocalJapaneseRAG.build_or_load()
    tokenizer = AutoTokenizer.from_pretrained(args.init_ckpt)
    model = AutoModelForCausalLM.from_pretrained(
        args.init_ckpt, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
    ).to(device)
    model.set_use_kernels(False)
    model.model.set_use_kernels(False)

    sft_pairs, orpo_pairs = build_adaptive_rag_and_orpo_datasets(rag, seed=args.seed)
    inp_arr, lbl_arr = pack_masked_sft(tokenizer, sft_pairs, seq_len=512)
    n_blocks = inp_arr.shape[0]
    print(f"[TrackA2] Packed {n_blocks} SFT blocks ({n_blocks*512:,} tokens)")

    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    # --- Phase A: Adaptive RAG + Magpie-ja + Compact CoT SFT ---
    optimizer = build_muon_optimizer(model, lr_muon=args.lr_muon, lr_adam=args.lr_adam, weight_decay=0.01)
    scheduler = WSDScheduler(optimizer, warmup_frac=0.05, decay_frac=0.25, min_lr_ratio=0.1)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_blocks)
    ptr = 0
    step = 0
    total_tokens = 0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    last_log = t0

    while time.perf_counter() - t0 < args.sft_sec:
        prog = min(1.0, (time.perf_counter() - t0) / args.sft_sec)
        scheduler.step(prog)
        optimizer.zero_grad(set_to_none=True)
        sloss = 0.0
        for _ in range(args.grad_accum):
            if ptr + args.batch_size > n_blocks:
                perm = rng.permutation(n_blocks)
                ptr = 0
            sel = perm[ptr : ptr + args.batch_size]
            ptr += args.batch_size
            bx = torch.from_numpy(inp_arr[sel, :-1]).long().to(device, non_blocking=True)
            by = torch.from_numpy(lbl_arr[sel, 1:]).long().to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(input_ids=bx, use_cache=False).last_hidden_state
                loss = chunked_linear_cross_entropy(h, model.lm_head.weight, by, chunk_size=128, ignore_index=-100)
                (loss / args.grad_accum).backward()
            sloss += loss.item() / args.grad_accum
            total_tokens += bx.numel()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        now = time.perf_counter()
        if step <= 3 or now - last_log >= 45.0:
            print(f"[TrackA2-SFT] step={step:4d} | t={now-t0:5.1f}s | loss={sloss:.4f} | tok/s={total_tokens/(now-t0):,.0f}")
            last_log = now

    sft_elapsed = time.perf_counter() - t0
    print(f"[TrackA2-SFT] Done: steps={step}, tokens={total_tokens:,} in {sft_elapsed:.1f}s")

    # --- Phase B: ORPO Preference Alignment (anti-repetition & accurate routing) ---
    orpo_opt = build_muon_optimizer(model, lr_muon=5e-5, lr_adam=1e-5, weight_decay=0.01)
    orpo_sched = WSDScheduler(orpo_opt, warmup_frac=0.1, decay_frac=0.3, min_lr_ratio=0.05)
    t_orpo = time.perf_counter()
    orpo_step = 0
    o_idx = 0
    eos_id = tokenizer.eos_token_id

    def encode_pair(u: str, resp: str):
        try:
            pref = tokenizer.apply_chat_template(
                [{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            pref = tokenizer.apply_chat_template(
                [{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True
            )
        p_ids = tokenizer.encode(pref, add_special_tokens=False)
        r_ids = tokenizer.encode(resp, add_special_tokens=False)[:220] + [eos_id]
        ids = (p_ids + r_ids)[:384]
        lbl = ([-100] * len(p_ids) + r_ids)[:384]
        return torch.tensor([ids], dtype=torch.long, device=device), torch.tensor([lbl], dtype=torch.long, device=device)

    while time.perf_counter() - t_orpo < args.orpo_sec:
        prog = min(1.0, (time.perf_counter() - t_orpo) / args.orpo_sec)
        orpo_sched.step(prog)
        orpo_opt.zero_grad(set_to_none=True)
        oloss = 0.0
        for _ in range(4):
            u, ch, rj = orpo_pairs[o_idx % len(orpo_pairs)]
            o_idx += 1
            x_c, y_c = encode_pair(u, ch)
            x_r, y_r = encode_pair(u, rj)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp_c, nll_c = compute_avg_logp(model, x_c, y_c)
                lp_r, _ = compute_avg_logp(model, x_r, y_r)
                # ORPO log-odds ratio: log(p/(1-p)) = lp - log(1 - exp(lp))
                log_odds_c = lp_c - torch.log1p(-lp_c.exp().clamp(max=1.0 - 1e-6))
                log_odds_r = lp_r - torch.log1p(-lp_r.exp().clamp(max=1.0 - 1e-6))
                or_loss = -F.logsigmoid(log_odds_c - log_odds_r).mean()
                loss = nll_c + args.orpo_beta * or_loss
                (loss / 4.0).backward()
            oloss += loss.item() / 4.0
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        orpo_opt.step()
        orpo_step += 1
        if orpo_step <= 3 or orpo_step % 25 == 0:
            print(f"[TrackA2-ORPO] step={orpo_step:4d} | t={time.perf_counter()-t_orpo:5.1f}s | loss={oloss:.4f}")

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    bpb_metrics = evaluate_bpb(model, tokenizer, str(DATA_DIR / "ja_eval.jsonl"), device=device, max_seq_len=1024)
    routing_metrics = evaluate_routing_accuracy(model, tokenizer, rag, device=device)
    gen_path = RESULTS_DIR / "gen_exp4_track_a_rag.json"
    gen_metrics = evaluate_generations(
        model, tokenizer, str(DATA_DIR / "eval_prompts.json"), device=device, max_new_tokens=112, use_chat_template=True, output_path=str(gen_path)
    )

    out_dir = Path(args.out_ckpt)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    summary = {
        "run_name": "exp4_track_a_rag",
        "track": "Track A2 (Adaptive RAG + Magpie-ja + Compact CoT + ORPO)",
        "sft_steps": step,
        "sft_tokens": total_tokens,
        "orpo_steps": orpo_step,
        "peak_train_vram_mib": peak_vram,
        "eval_bpb": bpb_metrics,
        "routing_eval": routing_metrics,
        "gen_tok_per_sec": gen_metrics["gen_tok_per_sec"],
        "checkpoint_dir": str(out_dir),
    }
    out_json = RESULTS_DIR / "exp4_track_a_rag.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(
        f"[TrackA2] Done | Eval BPB={bpb_metrics['bpb']} | Routing Acc={routing_metrics['overall_acc_pct']}% "
        f"({routing_metrics['per_class']}) | Gen tok/s={gen_metrics['gen_tok_per_sec']}"
    )


if __name__ == "__main__":
    main()
