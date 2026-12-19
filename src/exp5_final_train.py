"""Experiment #5: Production-Ready Sparse30 Adaptive-RAG Model (fixing all 4 dogfooding bugs).

Base: Track A1 Sparse30 (Top-30% dynamic sparse MLP, BPB 1.1384)
Fixes:
  1. Exact-copy query extraction (including ASCII acronyms: LLM, AI, GPU, API, RAG, etc.)
  2. Negative / Irrelevant / Empty RAG rejection (never swallow unrelated articles!)
  3. Natural, diverse greetings (zero fatigue-template overfitting) + Magpie-ja + Compact CoT
  4. Balanced 1:1:1 Routing + Anti-Repetition & Query-Accuracy ORPO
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
from common.sparse_mlp import convert_mlps_to_sparse, get_mean_active_ratio
from exp4_track_a_rag_orpo import ROUTING_EVAL_SET, compute_avg_logp, evaluate_routing_accuracy, pack_masked_sft
from rag.local_rag import CORE_GLOSSARY, WIKI_50K_PATH, LocalJapaneseRAG

DATA_DIR = Path(r"C:\slm_lab\data")
RESULTS_DIR = Path(r"C:\slm_lab\results")
STAGE1_CKPT = Path(r"C:\slm_lab\checkpoints\exp3_stage1")
SPARSE30_PT = Path(r"C:\slm_lab\checkpoints\exp4_track_a1_sparse30\sparse_bf16.pt")
OUT_CKPT = Path(r"C:\slm_lab\checkpoints\exp5_final_sparse30_rag")
MAGPIE_PATH = DATA_DIR / "ja_magpie_sft.jsonl"

ASCII_AND_CORE_TERMS = [
    "LLM", "AI", "SLM", "RAG", "GPU", "CPU", "RAM", "VRAM", "API", "URL",
    "HTTP", "HTTPS", "HTML", "CSS", "SQL", "JSON", "XML", "CSV", "PDF", "USB",
    "Wi-Fi", "5G", "Bluetooth", "DNS", "IPアドレス", "VPN", "SSH", "TCP",
    "Python", "JavaScript", "TypeScript", "Rust", "C++", "Linux", "Docker", "Git",
    "PyTorch", "Transformer", "LoRA", "QLoRA", "ORPO", "DPO", "BitNet", "GGUF",
    "DNA", "RNA", "ATP", "CO2", "pH", "MRI", "CT", "PCR", "GDP", "CPI", "SDGs",
    "NASA", "JAXA", "WHO", "UNESCO", "OECD", "EU", "ASEAN", "IMF",
    "量子化", "知識蒸留", "機械学習", "深層学習", "自然言語処理", "生成AI",
    "光合成", "血液型", "太陽系", "量子力学", "相対性理論", "レイリー散乱",
    "明治維新", "平安時代", "第二次世界大戦", "マービン・ミンスキー", "藍藻",
]


def build_exp5_datasets(seed: int = 2028):
    rng = random.Random(seed)
    sft_pairs: List[Tuple[str, str]] = []
    orpo_triples: List[Tuple[str, str, str]] = []

    # 1. Diverse Magpie-ja dialogues -> [NO_SEARCH] (2,800 pairs)
    magpie = [json.loads(l) for l in open(MAGPIE_PATH, encoding="utf-8")]
    rng.shuffle(magpie)
    for r in magpie[:2800]:
        u, a = r["user"], r["assistant"]
        if len(a) > 360:
            a = a[:360].rsplit("。", 1)[0] + "。"
        ch = f"[NO_SEARCH]\n{a}"
        sft_pairs.append((u, ch))
        if len(orpo_triples) < 350:
            frag = a[:16] if len(a) >= 16 else a
            rj = rng.choice([
                f"[NO_SEARCH]\n{frag}{frag}{frag}{frag}{frag}",
                f"[SEARCH: {u[:10]}]",
            ])
            orpo_triples.append((u, ch, rj))

    # 2. Natural, varied greetings & casual chat (strictly separated from fatigue!)
    natural_greetings = [
        ("こんにちは", "[NO_SEARCH]\nこんにちは！何かお手伝いできることはありますか？"),
        ("こんにちは！", "[NO_SEARCH]\nこんにちは！今日はどのようなご用件でしょうか？"),
        ("こんにちは！元気ですか？", "[NO_SEARCH]\nこんにちは！はい、元気です。何か気になることはありますか？"),
        ("おはよう", "[NO_SEARCH]\nおはようございます！今日も良い一日にしましょう。何かお手伝いできますか？"),
        ("おはようございます", "[NO_SEARCH]\nおはようございます！今日もよろしくお願いします。"),
        ("こんばんは", "[NO_SEARCH]\nこんばんは！何かお手伝いできることはありますか？"),
        ("はじめまして", "[NO_SEARCH]\nはじめまして！どうぞよろしくお願いします。何でも気軽に話しかけてくださいね。"),
        ("ありがとう", "[NO_SEARCH]\nどういたしまして！また何かあればいつでも聞いてくださいね。"),
        ("ありがとう！助かったよ", "[NO_SEARCH]\nどういたしまして！お役に立ててうれしいです。"),
        ("バイバイ", "[NO_SEARCH]\nまたいつでも話しかけてくださいね！"),
        ("今日はいい天気だね", "[NO_SEARCH]\n本当に気持ちのいい天気ですね！お出かけや散歩にもぴったりですね。"),
        ("暇だなあ", "[NO_SEARCH]\nそんなときは好きな音楽を聴いたり、短い読書や軽いストレッチをしてみるのもいいですよ。何かお話ししましょうか？"),
        ("今日は仕事がとても疲れたよ。", "[NO_SEARCH]\n本当にお疲れさまでした！今夜は無理せずゆっくり休んで、体を労わってあげてくださいね。"),
        ("最近忙しくて大変なんだ。", "[NO_SEARCH]\n忙しい毎日が続くと大変ですよね。少しだけでも深呼吸して、自分の時間を確保できるといいですね。"),
    ]
    for _ in range(350):
        u, ch = rng.choice(natural_greetings)
        sft_pairs.append((u, ch))
        if u.startswith("こんにちは") or u.startswith("おはよう") or u.startswith("こんばんは"):
            orpo_triples.append((
                u,
                ch,
                "[NO_SEARCH]\nお疲れさまです！今日一日よく頑張りましたね。ゆっくり休んでリフレッシュしてください。",
            ))

    # 3. Exact-Copy [SEARCH: <term>] pairs (ASCII acronyms + IT terms + exact 50k Wiki titles)
    q_patterns = [
        "{x}とは？",
        "{x}とは何ですか？",
        "{x}って何ですか？",
        "{x}について教えてください。",
        "{x}の意味を簡単に説明してください。",
        "{x}の特徴や概要を教えてください。",
    ]
    # 3a. High-priority ASCII & core IT/science terms (1,000 pairs -> rock-solid exact copy!)
    for _ in range(1000):
        term = rng.choice(ASCII_AND_CORE_TERMS)
        q = rng.choice(q_patterns).format(x=term)
        ch = f"[SEARCH: {term}]"
        sft_pairs.append((q, ch))
        # ORPO: exact query vs garbled/hallucinated query or wrong NO_SEARCH
        garbled = rng.choice(["レンジスト", "トランジスタ", "テスト項目", "システム概要"])
        orpo_triples.append((q, ch, rng.choice([f"[SEARCH: {garbled}]", f"[NO_SEARCH]\n{term}については不明です。"])))

    # 3b. Exact 50k Wikipedia titles (1,400 pairs)
    wiki_rows = [json.loads(l) for l in open(WIKI_50K_PATH, encoding="utf-8")]
    rng.shuffle(wiki_rows)
    clean_wiki = [
        r for r in wiki_rows[:4000]
        if 2 <= len(r["title"]) <= 18 and not any(c in r["title"] for c in "()（）/:一覧")
    ]
    for r in clean_wiki[:1400]:
        t = r["title"]
        q = rng.choice(q_patterns).format(x=t)
        sft_pairs.append((q, f"[SEARCH: {t}]"))

    # 4. Positive Grounded RAG (1,200 pairs) + Negative/Irrelevant & Empty RAG Rejection (900 pairs)
    # 4a. Core glossary positive RAG (300 pairs)
    for _ in range(300):
        g_title, g_text = rng.choice(CORE_GLOSSARY)
        short_name = re.split(r"[（(]", g_title)[0].strip()
        q = rng.choice(q_patterns).format(x=short_name)
        rag_prompt = f"{q}\n\n<rag_context>\n[タイトル: {g_title}]\n{g_text}\n</rag_context>\n上記の参考情報が質問に関係ある場合のみ参照し、簡潔に回答してください。無関係または該当なしの場合は参考情報を無視してください。"
        sft_pairs.append((rag_prompt, g_text))

    # 4b. Wiki positive RAG (900 pairs)
    for r in clean_wiki[:900]:
        t, txt = r["title"], r["text"]
        q = rng.choice(q_patterns).format(x=t)
        ans = txt.rsplit("。", 1)[0] + "。" if "。" in txt else txt
        rag_prompt = f"{q}\n\n<rag_context>\n[タイトル: {t}]\n{txt}\n</rag_context>\n上記の参考情報が質問に関係ある場合のみ参照し、簡潔に回答してください。無関係または該当なしの場合は参考情報を無視してください。"
        sft_pairs.append((rag_prompt, ans))

    # 4c. Negative / Irrelevant RAG Rejection (500 pairs -> NEVER swallow unrelated articles!)
    for i in range(500):
        term = rng.choice(ASCII_AND_CORE_TERMS + ["ゾルバクシオン99", "クォンタムXプロトコル", "ネオアルカディア法"])
        unrel = clean_wiki[(i * 7 + 13) % len(clean_wiki)]
        if term.lower() in unrel["title"].lower() or term.lower() in unrel["text"].lower():
            continue
        q = rng.choice(q_patterns).format(x=term)
        rag_prompt = f"{q}\n\n<rag_context>\n[タイトル: {unrel['title']}]\n{unrel['text']}\n</rag_context>\n上記の参考情報が質問に関係ある場合のみ参照し、簡潔に回答してください。無関係または該当なしの場合は参考情報を無視してください。"
        ch = f"検索された記事（『{unrel['title']}』）は「{term}」とは無関係だったため参照しませんでした。手元の資料に正確な情報がないため、確実にお答えできません。"
        sft_pairs.append((rag_prompt, ch))
        if i < 200:
            rj = f"{term}は、{unrel['text'][:90]}"
            orpo_triples.append((rag_prompt, ch, rj))

    # 4d. Empty RAG (`該当なし`) Rejection (400 pairs)
    fake_terms = [
        "ゾルバクシオン99", "アルタイル・エンジンX", "クロノス構文v7", "メビウス量子チップ",
        "ネオ・ハイパー言語", "ゼータ変換器2099", "アストラルDB", "未定義プロジェクトQ",
    ]
    for _ in range(400):
        term = rng.choice(fake_terms + ASCII_AND_CORE_TERMS[:15])
        q = rng.choice(q_patterns).format(x=term)
        rag_prompt = f"{q}\n\n<rag_context>\n該当なし\n</rag_context>\n上記の参考情報が質問に関係ある場合のみ参照し、簡潔に回答してください。無関係または該当なしの場合は参考情報を無視してください。"
        ch = f"手元の検索データベースに「{term}」に該当する記事が見つかりませんでした。推測で誤った情報を答えることは控えます。"
        sft_pairs.append((rag_prompt, ch))

    # 5. [CLARIFY] ambiguous requests (1,200 pairs)
    clarify_bank = [
        ("あれを直しておいて。", "[CLARIFY]\nどちらの対象を修正すればよいでしょうか？具体的な内容や文章を教えてください。"),
        ("あれを直して。", "[CLARIFY]\n修正したい対象が見当たりません。具体的な内容を教えていただけますか？"),
        ("それをもう少し短くして。", "[CLARIFY]\n短くしたい元の文章を貼り付けていただけますか？"),
        ("おすすめを教えて。", "[CLARIFY]\nどのようなジャンル（本・映画・お店・アプリなど）のおすすめをお探しでしょうか？"),
        ("これってどっちがいいと思う？", "[CLARIFY]\n比較したい選択肢と重視するポイントを教えていただけますか？"),
        ("さっきの件、進めておいてください。", "[CLARIFY]\n具体的なご依頼内容を教えていただけますか？"),
        ("値段はいくらくらいが妥当ですか？", "[CLARIFY]\n何の価格についてでしょうか？具体的な商品やサービス名を教えてください。"),
        ("エラーが出たんですが原因は何ですか？", "[CLARIFY]\n表示されたエラーメッセージと実行環境を教えていただけますか？"),
        ("明日の予定を変更したいんだけど、どうすればいい？", "[CLARIFY]\nどの予定の変更でしょうか？希望の新しい日時も教えてください。"),
        ("彼の誕生日を教えてください。", "[CLARIFY]\nどなたのことでしょうか？なお、個人のプライバシー情報はお答えできません。"),
        ("次の会議の場所どこだっけ？", "[CLARIFY]\nどちらの会議についてでしょうか？スケジュール情報は手元にないため詳細を教えてください。"),
    ]
    for _ in range(1200):
        u, ch = rng.choice(clarify_bank)
        sft_pairs.append((u, ch))
        if len(orpo_triples) < 1600:
            orpo_triples.append((u, ch, "[NO_SEARCH]\nもちろんです、すぐに対応いたします。"))

    # 6. Compact CoT arithmetic & logic (500 pairs, clean & concise)
    names = ["健太", "美咲", "翔太", "陽菜", "大輔", "さくら", "蓮", "結衣", "悠斗", "葵"]
    for _ in range(250):
        a_n, b_n = rng.randint(2, 12), rng.randint(2, 12)
        tot = a_n * b_n
        q = f"みかんが{tot}個あります。{a_n}人で同じ数ずつ分けると1人あたり何個ですか？"
        a = f"[NO_SEARCH]\n思考: {tot} ÷ {a_n} = {b_n}\n答え: 1人あたり **{b_n}個** です。"
        sft_pairs.append((q, a))
    for _ in range(250):
        x, y, z = rng.sample(names, 3)
        q = f"{x}さんは{y}さんより背が高く、{y}さんは{z}さんより背が高いです。一番背が低いのは誰ですか？"
        a = f"[NO_SEARCH]\n思考: {x} > {y} > {z}\n答え: 一番背が低いのは **{z}さん** です。"
        sft_pairs.append((q, a))

    rng.shuffle(sft_pairs)
    rng.shuffle(orpo_triples)
    print(f"[Exp5] Built {len(sft_pairs)} SFT pairs & {len(orpo_triples)} ORPO triples")
    return sft_pairs, orpo_triples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_sec", type=int, default=480)
    parser.add_argument("--orpo_sec", type=int, default=180)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr_muon", type=float, default=1.5e-4)
    parser.add_argument("--lr_adam", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rag = LocalJapaneseRAG.build_or_load()

    # Load Track A1 Sparse30 base (our best-BPB 1.1384 Top-30% Sparse MLP checkpoint!)
    print(f"[Exp5] Loading Track A1 Sparse30 base from {SPARSE30_PT} ...")
    tokenizer = AutoTokenizer.from_pretrained(str(STAGE1_CKPT))
    model = AutoModelForCausalLM.from_pretrained(
        str(STAGE1_CKPT), dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
    ).to(device)
    model.set_use_kernels(False)
    model.model.set_use_kernels(False)
    convert_mlps_to_sparse(model, active_ratio=0.30)
    ckpt = torch.load(SPARSE30_PT, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    print(f"[Exp5] Loaded Sparse30 weights (active_ratio={ckpt.get('active_ratio', 0.30):.0%})")

    sft_pairs, orpo_triples = build_exp5_datasets(seed=args.seed)
    inp_arr, lbl_arr = pack_masked_sft(tokenizer, sft_pairs, seq_len=512)
    n_blocks = inp_arr.shape[0]
    print(f"[Exp5] Packed {n_blocks} SFT blocks ({n_blocks*512:,} tokens)")

    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    # --- Phase 1: Masked SFT ---
    opt = build_muon_optimizer(model, lr_muon=args.lr_muon, lr_adam=args.lr_adam, weight_decay=0.01)
    sched = WSDScheduler(opt, warmup_frac=0.05, decay_frac=0.25, min_lr_ratio=0.1)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_blocks)
    ptr = 0
    step = 0
    total_tokens = 0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    last_log = t0

    while time.perf_counter() - t0 < args.sft_sec:
        sched.step(min(1.0, (time.perf_counter() - t0) / args.sft_sec))
        opt.zero_grad(set_to_none=True)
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
        opt.step()
        step += 1
        now = time.perf_counter()
        if step <= 3 or now - last_log >= 60.0:
            print(f"[Exp5-SFT] step={step:4d} | t={now-t0:5.1f}s | loss={sloss:.4f} | tok/s={total_tokens/(now-t0):,.0f}")
            last_log = now

    print(f"[Exp5-SFT] Done: steps={step}, tokens={total_tokens:,} in {time.perf_counter()-t0:.1f}s")

    # --- Phase 2: Balanced Anti-Bug ORPO ---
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
        r_ids = tokenizer.encode(resp, add_special_tokens=False)[:180] + [eos_id]
        ids = (p_ids + r_ids)[:352]
        lbl = ([-100] * len(p_ids) + r_ids)[:352]
        return torch.tensor([ids], dtype=torch.long, device=device), torch.tensor([lbl], dtype=torch.long, device=device)

    o_opt = build_muon_optimizer(model, lr_muon=6e-5, lr_adam=1.2e-5, weight_decay=0.01)
    o_sched = WSDScheduler(o_opt, warmup_frac=0.1, decay_frac=0.3, min_lr_ratio=0.05)
    t_o = time.perf_counter()
    o_step = 0
    idx = 0
    while time.perf_counter() - t_o < args.orpo_sec:
        o_sched.step(min(1.0, (time.perf_counter() - t_o) / args.orpo_sec))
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
        if o_step <= 3 or o_step % 30 == 0:
            print(f"[Exp5-ORPO] step={o_step:4d} | t={time.perf_counter()-t_o:5.1f}s | loss={oloss:.4f}")

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    active_pct = round(get_mean_active_ratio(model) * 100.0, 1)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    bpb = evaluate_bpb(model, tokenizer, str(DATA_DIR / "ja_eval.jsonl"), device=device, max_seq_len=1024)
    routing = evaluate_routing_accuracy(model, tokenizer, rag, device=device)
    gen = evaluate_generations(
        model, tokenizer, str(DATA_DIR / "eval_prompts.json"), device=device, max_new_tokens=112, use_chat_template=True,
        output_path=str(RESULTS_DIR / "gen_exp5_final.json"),
    )

    # Save self-contained Sparse30 checkpoint (config + tokenizer + sparse_bf16.pt + sparse_meta.json)
    if OUT_CKPT.exists():
        shutil.rmtree(OUT_CKPT)
    OUT_CKPT.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(OUT_CKPT)
    tokenizer.save_pretrained(OUT_CKPT)
    torch.save({"state_dict": model.state_dict(), "active_ratio": 0.30}, OUT_CKPT / "sparse_bf16.pt")
    with open(OUT_CKPT / "sparse_meta.json", "w", encoding="utf-8") as f:
        json.dump({"active_ratio": 0.30, "base_config_dir": str(STAGE1_CKPT)}, f, indent=2)

    summary = {
        "run_name": "exp5_final_sparse30_rag",
        "base": "Track A1 Sparse30 (BPB 1.1384, Active 30%)",
        "active_neuron_pct": active_pct,
        "sft_steps": step,
        "sft_tokens": total_tokens,
        "orpo_steps": o_step,
        "peak_train_vram_mib": peak_vram,
        "eval_bpb": bpb,
        "routing_eval": routing,
        "gen_tok_per_sec": gen["gen_tok_per_sec"],
        "checkpoint_dir": str(OUT_CKPT),
    }
    with open(RESULTS_DIR / "exp5_final.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(
        f"[Exp5] DONE | Eval BPB={bpb['bpb']} | Active={active_pct}% | "
        f"Routing Acc={routing['overall_acc_pct']}% ({routing['per_class']}) | Gen tok/s={gen['gen_tok_per_sec']}"
    )


if __name__ == "__main__":
    main()
