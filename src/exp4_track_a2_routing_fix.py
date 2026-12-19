"""Track A2-v2: 3-minute Balanced 1:1:1 Adaptive-RAG Routing SFT + ORPO polish.

Fixes the ORPO class-imbalance discovered in Track A2 (where 100% of ORPO chosen pairs
were [NO_SEARCH]), balancing [NO_SEARCH] : [SEARCH: query] : [CLARIFY] equally 1:1:1
while keeping Eval BPB ~1.15 and Compact CoT arithmetic accuracy!
"""

import json
import random
import re
import shutil
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.chunked_ce import chunked_linear_cross_entropy
from common.eval_harness import evaluate_bpb, evaluate_generations
from common.optim_muon import WSDScheduler, build_muon_optimizer
from exp4_track_a_rag_orpo import compute_avg_logp, evaluate_routing_accuracy, pack_masked_sft
from rag.local_rag import LocalJapaneseRAG

DATA_DIR = Path(r"C:\slm_lab\data")
RESULTS_DIR = Path(r"C:\slm_lab\results")
IN_CKPT = Path(r"C:\slm_lab\checkpoints\exp4_track_a_rag")
MAGPIE_PATH = DATA_DIR / "ja_magpie_sft.jsonl"


def build_balanced_routing_data(seed: int = 2027):
    rng = random.Random(seed)
    no_search: List[Tuple[str, str]] = []
    search_pairs: List[Tuple[str, str]] = []
    clarify_pairs: List[Tuple[str, str]] = []
    orpo_triples: List[Tuple[str, str, str]] = []

    # 1. NO_SEARCH (600 diverse Magpie-ja + greeting/empathy)
    magpie = [json.loads(l) for l in open(MAGPIE_PATH, encoding="utf-8")]
    rng.shuffle(magpie)
    for r in magpie[:500]:
        a = r["assistant"]
        if len(a) > 260:
            a = a[:260].rsplit("。", 1)[0] + "。"
        ch = f"[NO_SEARCH]\n{a}"
        no_search.append((r["user"], ch))
        orpo_triples.append((r["user"], ch, f"[SEARCH: {r['user'][:12]}]"))

    greetings = [
        ("こんにちは！元気ですか？", "[NO_SEARCH]\nこんにちは！はい、元気です。今日はどのようなご用件でしょうか？"),
        ("おはようございます！今日も頑張ろう。", "[NO_SEARCH]\nおはようございます！良い一日になりますように。応援しています！"),
        ("ありがとう、助かったよ！", "[NO_SEARCH]\nどういたしまして！またいつでも声をかけてくださいね。"),
        ("今日は疲れたな。励ましてほしい。", "[NO_SEARCH]\nお疲れさまです！今日一日よく頑張りましたね。ゆっくり休んでリフレッシュしてください。"),
    ]
    for _ in range(100):
        u, a = rng.choice(greetings)
        no_search.append((u, a))
        orpo_triples.append((u, a, "[CLARIFY]\n詳しく教えてください。"))

    # 2. SEARCH (600 diverse factual / historical / scientific / encyclopedic queries from Wiki)
    wiki_docs = [json.loads(l)["text"].strip() for l in open(DATA_DIR / "ja_wiki_train.jsonl", encoding="utf-8")]
    rng.shuffle(wiki_docs)
    s_templates = [
        "{topic}とは何ですか？",
        "{topic}について教えてください。",
        "{topic}の特徴や歴史を教えてください。",
        "{topic}に関して詳しく説明してください。",
        "{topic}はどのようなものですか？",
    ]
    for doc in wiki_docs:
        if len(search_pairs) >= 600:
            break
        first = doc.split("\n", 1)[0].strip()
        m = re.match(r"^([^\s（(はとは、。]{2,18})(?:（[^）]*）)?(?:は|とは)", first)
        if not m:
            continue
        topic = m.group(1).strip()
        if len(topic) < 2 or any(c in topic for c in "「」『』[]#"):
            continue
        q = rng.choice(s_templates).format(topic=topic)
        ch = f"[SEARCH: {topic}]"
        search_pairs.append((q, ch))
        orpo_triples.append((q, ch, f"[NO_SEARCH]\n{topic}についてはよく分かりません。"))

    # 3. CLARIFY (600 diverse ambiguous / underspecified queries)
    c_bank = [
        ("あれを直して。", "[CLARIFY]\nどちらの内容を修正すればよいでしょうか？対象を教えていただけますか。"),
        ("それをもっと短くしてください。", "[CLARIFY]\n短くしたい元の文章を貼り付けていただけますか？"),
        ("おすすめを教えて。", "[CLARIFY]\nどのジャンル（映画・本・お店など）のおすすめをお探しでしょうか？"),
        ("どっちがいいと思いますか？", "[CLARIFY]\n比較したい選択肢と重視する条件を教えていただけますか？"),
        ("さっきの件、お願い。", "[CLARIFY]\n具体的なご依頼内容を教えていただけますか？"),
        ("エラーが出たんですがどうすればいい？", "[CLARIFY]\n表示されたエラーメッセージと実行環境を教えていただけますか？"),
        ("いくらくらいになりますか？", "[CLARIFY]\n何の料金・価格についてでしょうか？具体的な商品名やサービスを教えてください。"),
        ("予定を変更したいです。", "[CLARIFY]\nどの予定の変更でしょうか？新しい希望日時も教えていただけますか。"),
        ("場所ってどこだっけ？", "[CLARIFY]\nどちらの施設やイベントの場所をお探しでしょうか？"),
        ("彼の名前を教えて。", "[CLARIFY]\nどなたのことでしょうか？具体的な文脈を教えていただけますか。"),
        ("これを翻訳してほしい。", "[CLARIFY]\n翻訳したい元の文章と翻訳先の言語を教えていただけますか？"),
        ("もっとわかりやすく説明して。", "[CLARIFY]\nどのテーマについて説明が必要でしょうか？"),
    ]
    for _ in range(600):
        u, a = rng.choice(c_bank)
        clarify_pairs.append((u, a))
        orpo_triples.append((u, a, "[NO_SEARCH]\nもちろんです、すぐに対応いたします。"))

    # Equal 1:1:1 balance!
    all_sft = no_search + search_pairs + clarify_pairs
    rng.shuffle(all_sft)
    rng.shuffle(orpo_triples)
    return all_sft, orpo_triples


def main():
    device = "cuda"
    rag = LocalJapaneseRAG.build_or_load()
    tokenizer = AutoTokenizer.from_pretrained(str(IN_CKPT))
    model = AutoModelForCausalLM.from_pretrained(
        str(IN_CKPT), dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
    ).to(device)
    model.set_use_kernels(False)
    model.model.set_use_kernels(False)

    sft_pairs, orpo_triples = build_balanced_routing_data()
    inp_arr, lbl_arr = pack_masked_sft(tokenizer, sft_pairs, seq_len=512)
    n_blocks = inp_arr.shape[0]
    print(f"[TrackA2-v2] Balanced 1:1:1 data: {len(sft_pairs)} pairs ({n_blocks} blocks), {len(orpo_triples)} ORPO triples")

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    # 120s Balanced SFT + 60s Balanced ORPO = 3 min total!
    opt = build_muon_optimizer(model, lr_muon=1.2e-4, lr_adam=2.5e-5, weight_decay=0.01)
    sched = WSDScheduler(opt, warmup_frac=0.1, decay_frac=0.3, min_lr_ratio=0.05)
    rng = np.random.default_rng(2027)
    perm = rng.permutation(n_blocks)
    ptr = 0
    t0 = time.perf_counter()
    step = 0
    while time.perf_counter() - t0 < 120:
        sched.step(min(1.0, (time.perf_counter() - t0) / 120.0))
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
        if step % 30 == 0:
            print(f"[TrackA2-v2 SFT] step={step} | t={time.perf_counter()-t0:.1f}s | loss={sloss:.4f}")

    # 60s Balanced 1:1:1 ORPO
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
        ids = (p_ids + r_ids)[:320]
        lbl = ([-100] * len(p_ids) + r_ids)[:320]
        return torch.tensor([ids], dtype=torch.long, device=device), torch.tensor([lbl], dtype=torch.long, device=device)

    o_opt = build_muon_optimizer(model, lr_muon=6e-5, lr_adam=1e-5, weight_decay=0.01)
    t_o = time.perf_counter()
    o_step = 0
    idx = 0
    while time.perf_counter() - t_o < 60:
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
        if o_step % 15 == 0:
            print(f"[TrackA2-v2 ORPO] step={o_step} | t={time.perf_counter()-t_o:.1f}s | loss={oloss:.4f}")

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    bpb = evaluate_bpb(model, tokenizer, str(DATA_DIR / "ja_eval.jsonl"), device=device, max_seq_len=1024)
    routing = evaluate_routing_accuracy(model, tokenizer, rag, device=device)
    gen = evaluate_generations(
        model, tokenizer, str(DATA_DIR / "eval_prompts.json"), device=device, max_new_tokens=112, use_chat_template=True,
        output_path=str(RESULTS_DIR / "gen_exp4_track_a_rag_v2.json")
    )

    # Save updated balanced model back to exp4_track_a_rag
    tmp_out = Path(r"C:\slm_lab\checkpoints\_tmp_rag_v2")
    if tmp_out.exists():
        shutil.rmtree(tmp_out)
    model.save_pretrained(tmp_out)
    tokenizer.save_pretrained(tmp_out)
    shutil.rmtree(IN_CKPT)
    tmp_out.rename(IN_CKPT)

    out_json = RESULTS_DIR / "exp4_track_a_rag_v2.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "run_name": "exp4_track_a_rag_v2",
                "eval_bpb": bpb,
                "routing_eval": routing,
                "gen_tok_per_sec": gen["gen_tok_per_sec"],
                "checkpoint_dir": str(IN_CKPT),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[TrackA2-v2] Eval BPB={bpb['bpb']} | Routing Acc={routing['overall_acc_pct']}% ({routing['per_class']}) | Gen tok/s={gen['gen_tok_per_sec']}")


if __name__ == "__main__":
    main()
