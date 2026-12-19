"""Experiment #3 Stage 2: Assistant-Only Masked Japanese Chat & Reasoning SFT."""

import argparse
import json
import random
import shutil
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.chunked_ce import chunked_linear_cross_entropy
from common.eval_harness import evaluate_bpb, evaluate_generations
from common.optim_muon import WSDScheduler, build_muon_optimizer

DATA_DIR = Path(r"C:\slm_lab\data")
RESULTS_DIR = Path(r"C:\slm_lab\results")
STAGE1_CKPT = Path(r"C:\slm_lab\checkpoints\exp3_stage1")
STAGE2_CKPT = Path(r"C:\slm_lab\checkpoints\exp3_stage2")


def generate_synthetic_ja_reasoning_and_chat(seed: int = 2026) -> List[Tuple[str, str]]:
    """Generate ~3,200 verified Japanese arithmetic, logic, formatting, and daily chat pairs.
    Strictly disjoint from data/eval_prompts.json!
    """
    rng = random.Random(seed)
    pairs: List[Tuple[str, str]] = []

    # 1. Arithmetic word problems (1,000 examples)
    items_food = ["みかん", "いちご", "クッキー", "チョコレート", "キャンディ", "ドーナツ", "バナナ", "おにぎり"]
    for _ in range(350):
        item = rng.choice(items_food)
        people = rng.randint(2, 9)
        per = rng.randint(2, 15)
        total = people * per
        q = f"{item}が{total}個あります。{people}人で同じ数ずつ分けると、1人あたり何個になりますか？"
        a = f"{total}個を{people}人で同じ数ずつ分けると、{total} ÷ {people} = {per} となります。\nしたがって、1人あたり **{per}個** です。"
        pairs.append((q, a))

    shop_items = [
        ("消しゴム", "個", [60, 80, 100, 120]),
        ("ボールペン", "本", [90, 110, 120, 150, 180]),
        ("ファイル", "冊", [120, 140, 160, 200]),
        ("定規", "本", [100, 130, 150, 220]),
        ("パン", "個", [130, 150, 180, 210]),
        ("お茶", "本", [110, 130, 140, 160]),
    ]
    for _ in range(400):
        (n1, u1, p1s), (n2, u2, p2s) = rng.sample(shop_items, 2)
        p1, p2 = rng.choice(p1s), rng.choice(p2s)
        c1, c2 = rng.randint(2, 6), rng.randint(2, 6)
        s1, s2 = p1 * c1, p2 * c2
        tot = s1 + s2
        q = f"1{u1}{p1}円の{n1}を{c1}{u1}と、1{u2}{p2}円の{n2}を{c2}{u2}買いました。合計金額はいくらですか？"
        a = (
            f"それぞれの代金は次の通りです。\n"
            f"- {n1}：{p1}円 × {c1} = {s1}円\n"
            f"- {n2}：{p2}円 × {c2} = {s2}円\n\n"
            f"合計は {s1} + {s2} = **{tot}円** です。"
        )
        pairs.append((q, a))

    for _ in range(250):
        pay = rng.choice([500, 1000, 2000])
        price = rng.randrange(120, pay - 50, 10)
        change = pay - price
        item = rng.choice(["お弁当", "本", "お菓子", "傘", "飲み物"])
        q = f"{price}円の{item}を買い、{pay}円を出しました。おつりはいくらですか？"
        a = f"{pay}円 − {price}円 = **{change}円** です。したがって、おつりは{change}円になります。"
        pairs.append((q, a))

    # 2. Comparative & transitive logic puzzles (800 examples, excluding 太郎/花子/次郎)
    names_pool = ["健太", "美咲", "翔太", "陽菜", "大輔", "さくら", "蓮", "結衣", "悠斗", "葵", "陸", "凛"]
    attrs = [
        ("背が高く", "一番背が低い", "一番背が高い"),
        ("走るのが速く", "一番走るのが遅い", "一番走るのが速い"),
        ("テストの点数が高く", "一番点数が低い", "一番点数が高い"),
        ("年齢が上で", "一番年下", "一番年上"),
    ]
    for _ in range(800):
        a_n, b_n, c_n = rng.sample(names_pool, 3)
        comp, low_q, high_q = rng.choice(attrs)
        ask_low = rng.random() < 0.6
        if ask_low:
            q = f"{a_n}さんは{b_n}さんより{comp}、{b_n}さんは{c_n}さんより{comp}です。3人の中で{low_q}のは誰ですか？"
            a = f"条件を並べると、{a_n}さん ＞ {b_n}さん ＞ {c_n}さん の順になります。\nしたがって、3人の中で{low_q}のは **{c_n}さん** です。"
        else:
            q = f"{a_n}さんは{b_n}さんより{comp}、{b_n}さんは{c_n}さんより{comp}です。3人の中で{high_q}のは誰ですか？"
            a = f"条件を並べると、{a_n}さん ＞ {b_n}さん ＞ {c_n}さん の順になります。\nしたがって、3人の中で{high_q}のは **{a_n}さん** です。"
        pairs.append((q, a))

    # 3. Instruction following & formatting (700 examples)
    word_sets = [
        (["夜", "音楽", "気分"], "夜は好きな音楽を聴いて、気分をゆったり整えます。"),
        (["春", "風", "散歩"], "春のやわらかい風を感じながら、近所を散歩するのが好きです。"),
        (["本", "静か", "カフェ"], "静かなカフェでお気に入りの本を読むひとときは最高です。"),
        (["雨", "傘", "帰り道"], "雨の帰り道は、お気に入りの傘をさしてゆっくり歩きます。"),
        (["海", "夏", "思い出"], "夏の海で過ごした一日は、今でも大切な思い出です。"),
        (["料理", "週末", "楽しみ"], "週末に新しい料理に挑戦するのが、最近の小さな楽しみです。"),
        (["星", "空", "きれい"], "今夜は空が澄んでいて、星がとてもきれいに見えます。"),
        (["笑顔", "挨拶", "大切"], "毎日のちょっとした笑顔と挨拶は、人間関係においてとても大切です。"),
    ]
    for _ in range(300):
        ws, sent = rng.choice(word_sets)
        q = f"「{ws[0]}」「{ws[1]}」「{ws[2]}」の3つの言葉をすべて使って、2文以内の短い文章を作ってください。"
        pairs.append((q, sent))

    list_templates = [
        (
            "集中力を高めるための手順を「1.」「2.」「3.」の番号付きリストでアドバイスしてください。",
            "1. スマホの通知をオフにして視界から外す。\n2. 25分作業＋5分休憩のタイマーをセットする。\n3. 机の上を片付けて目の前の1タスクだけに絞る。",
        ),
        (
            "夜ぐっすり眠るためのコツを「1.」「2.」「3.」の番号付きリストで教えてください。",
            "1. 就寝の1時間前にはスマホやPCの画面を見るのを控える。\n2. ぬるめのお風呂にゆっくり浸かって体を温める。\n3. 部屋の照明を落とし、深呼吸をしてリラックスする。",
        ),
        (
            "勉強を習慣化するためのステップを「1.」「2.」「3.」の番号付きリストで提案してください。",
            "1. 最初は「毎日10分だけ」などハードルの低い目標にする。\n2. 毎日同じ時間・同じ場所で始めるルールを作る。\n3. できた日にカレンダーへ印をつけて達成感を可視化する。",
        ),
        (
            "健康的な食生活のためのポイントを3つ、箇条書きで教えてください。",
            "- 野菜や海藻など食物繊維の多い食材を毎食取り入れる。\n- よく噛んでゆっくり食べ、腹八分目を意識する。\n- 水分をこまめに摂り、甘い飲み物や間食を控えめにする。",
        ),
    ]
    for _ in range(200):
        pairs.append(rng.choice(list_templates))

    polite_templates = [
        (
            "次の文を丁寧なビジネスメール調に書き換えてください：「見積書を送ったから確認して返事ください。」",
            "お世話になっております。先ほど見積書をお送りいたしましたので、ご確認のうえご返信いただけますと幸いです。よろしくお願いいたします。",
        ),
        (
            "次の文を丁寧なビジネスメール調に書き換えてください：「来週の打ち合わせだけど、14時からに変更できる？」",
            "お世話になっております。来週の打ち合わせの件ですが、14時からの開始に変更していただくことは可能でしょうか。ご都合をご確認いただけますと幸いです。",
        ),
        (
            "次の文を丁寧なビジネスメール調に書き換えてください：「急ぎで対応してくれてありがとう、助かったよ。」",
            "お世話になっております。このたびは迅速にご対応いただき、誠にありがとうございました。大変助かりました。引き続きよろしくお願いいたします。",
        ),
    ]
    for _ in range(200):
        pairs.append(rng.choice(polite_templates))

    # 4. Warm daily conversation & concise knowledge (700 examples)
    chat_pairs = [
        ("今日はとても忙しくて疲れたよ。", "本当にお疲れさまです！忙しい一日を乗り切った自分をたくさん労わってあげてくださいね。今夜は温かい飲み物でも飲んで、ゆっくり休んでください。"),
        ("最近やる気が出ないんだけど、どうしたらいいかな？", "やる気が出ない日もありますよね。そんなときは無理に頑張ろうとせず、まずは5分だけ散歩したり、好きな音楽を聴いて気分転換するのがおすすめです。"),
        ("おはよう！今日もいい一日にしたいな。", "おはようございます！前向きな気持ちでスタートできて素敵ですね。今日も実りある楽しい一日になりますように！"),
        ("ありがとう、すごく助かったよ！", "どういたしまして！お役に立ててうれしいです。また何か困ったことがあればいつでも声をかけてくださいね。"),
        ("休日にリフレッシュする方法を教えてください。", "自然のある公園を散歩したり、普段読めない本をゆっくり読んだり、好きなカフェで一息つくのがおすすめです。デジタル機器から少し離れるだけでも頭がすっきりしますよ。"),
        ("水を沸騰させるとどうなりますか？小学生にもわかるように教えてください。", "水を温めて100度くらいになると、ぶくぶくと泡が出て「水蒸気」という目に見えない気体に変わって空気中へ飛び出していきます。やかんの口から見える白い湯気は、その水蒸気が冷えて細かい水の粒に戻ったものです。"),
        ("重力とは何か簡単に教えてください。", "重力とは、地球などの大きなものが周囲の物体を中心に引き寄せる力のことです。私たちが地面に立っていられたり、ボールを投げると下に落ちたりするのは重力のおかげです。"),
        ("インターネットとWi-Fiの違いを簡潔に教えてください。", "インターネットは世界中のコンピュータをつなぐ大きなネットワークそのもので、Wi-FiはそのインターネットにスマホやPCをケーブルなしで無線接続するための技術です。"),
    ]
    for _ in range(700):
        pairs.append(rng.choice(chat_pairs))

    rng.shuffle(pairs)
    return pairs


def build_packed_sft_dataset(tokenizer, seq_len: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Pack Dolly-ja + Synthetic Japanese chat/reasoning with assistant-only loss masks (-100)."""
    dolly_pairs: List[Tuple[str, str]] = []
    with open(DATA_DIR / "ja_dolly_train.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"]
            if "### 指示:\n" in t and "\n\n### 回答:\n" in t:
                parts = t.split("\n\n### 回答:\n", 1)
                u = parts[0].replace("### 指示:\n", "").replace("\n\n### 入力:\n", "\n").strip()
                a = parts[1].strip()
                if u and a:
                    dolly_pairs.append((u, a))

    synth_pairs = generate_synthetic_ja_reasoning_and_chat(seed=2026)
    # Mix ~75% Dolly + ~25% high-density synthetic reasoning/chat (upsample synth 1.5x)
    all_pairs = dolly_pairs + synth_pairs + synth_pairs[:1600]
    random.Random(2026).shuffle(all_pairs)
    print(f"[Stage2-SFT] Total SFT dialogues: {len(all_pairs)} (Dolly={len(dolly_pairs)}, Synth={len(synth_pairs)})")

    eos_id = tokenizer.eos_token_id
    input_stream: List[int] = []
    label_stream: List[int] = []

    for u, a in all_pairs:
        try:
            prefix = tokenizer.apply_chat_template(
                [{"role": "user", "content": u}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prefix = tokenizer.apply_chat_template(
                [{"role": "user", "content": u}],
                tokenize=False,
                add_generation_prompt=True,
            )
        p_ids = tokenizer.encode(prefix, add_special_tokens=False)
        a_ids = tokenizer.encode(a, add_special_tokens=False) + [eos_id]
        if len(p_ids) + len(a_ids) > seq_len:
            # Skip ultra-long examples that would cut off assistant answer
            if len(p_ids) >= seq_len - 32:
                continue
            a_ids = a_ids[: seq_len - len(p_ids)]

        input_stream.extend(p_ids)
        input_stream.extend(a_ids)
        label_stream.extend([-100] * len(p_ids))
        label_stream.extend(a_ids)

    block_len = seq_len + 1
    n_blocks = len(input_stream) // block_len
    inp_arr = np.array(input_stream[: n_blocks * block_len], dtype=np.int32).reshape(n_blocks, block_len)
    lbl_arr = np.array(label_stream[: n_blocks * block_len], dtype=np.int32).reshape(n_blocks, block_len)
    valid_ratio = (lbl_arr[:, 1:] != -100).mean()
    print(f"[Stage2-SFT] Packed {n_blocks} blocks x {seq_len} ({n_blocks*seq_len:,} tokens, assistant_mask_ratio={valid_ratio:.2%})")
    return inp_arr, lbl_arr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_ckpt", type=str, default=str(STAGE1_CKPT))
    parser.add_argument("--out_ckpt", type=str, default=str(STAGE2_CKPT))
    parser.add_argument("--time_budget_sec", type=int, default=1200)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr_muon", type=float, default=1.5e-4)
    parser.add_argument("--lr_adam", type=float, default=3e-5)
    parser.add_argument("--chunk_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.init_ckpt)
    model = AutoModelForCausalLM.from_pretrained(
        args.init_ckpt,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    ).to(device)
    model.set_use_kernels(False)
    model.model.set_use_kernels(False)

    inp_arr, lbl_arr = build_packed_sft_dataset(tokenizer, seq_len=512)
    n_blocks = inp_arr.shape[0]

    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    optimizer = build_muon_optimizer(model, lr_muon=args.lr_muon, lr_adam=args.lr_adam, weight_decay=0.01)
    scheduler = WSDScheduler(optimizer, warmup_frac=0.05, decay_frac=0.25, min_lr_ratio=0.05)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_blocks)
    ptr = 0
    epochs = 0

    def next_batch():
        nonlocal perm, ptr, epochs
        if ptr + args.batch_size > n_blocks:
            epochs += 1
            perm = rng.permutation(n_blocks)
            ptr = 0
        sel = perm[ptr : ptr + args.batch_size]
        ptr += args.batch_size
        bx = torch.from_numpy(inp_arr[sel, :-1]).long().to(device, non_blocking=True)
        by = torch.from_numpy(lbl_arr[sel, 1:]).long().to(device, non_blocking=True)
        return bx, by

    torch.cuda.reset_peak_memory_stats()
    loss_history = []
    step = 0
    total_tokens = 0
    last_log_t = time.perf_counter()
    train_start = time.perf_counter()

    while True:
        elapsed = time.perf_counter() - train_start
        if elapsed >= args.time_budget_sec:
            break

        progress = min(1.0, elapsed / args.time_budget_sec)
        lr_mult = scheduler.step(progress)
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _ in range(args.grad_accum):
            x_in, y_tgt = next_batch()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(input_ids=x_in, use_cache=False).last_hidden_state
                loss = chunked_linear_cross_entropy(
                    h, model.lm_head.weight, y_tgt, chunk_size=args.chunk_size, ignore_index=-100
                )
                scaled_loss = loss / args.grad_accum
            scaled_loss.backward()
            step_loss += loss.item() / args.grad_accum
            total_tokens += x_in.numel()

        if not np.isfinite(step_loss):
            raise RuntimeError(f"Non-finite loss in Stage 2 at step {step}: {step_loss}")

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1

        now = time.perf_counter()
        if step <= 5 or now - last_log_t >= 60.0 or (now - train_start) >= args.time_budget_sec:
            el = now - train_start
            tps = total_tokens / max(el, 1e-6)
            pvram = torch.cuda.max_memory_allocated() / (1024 ** 2)
            loss_history.append({"step": step, "elapsed_sec": round(el, 1), "loss": round(step_loss, 4), "tokens": total_tokens})
            print(
                f"[Stage2-SFT] step={step:4d} | t={el:6.1f}s ({100*min(1.0, el/args.time_budget_sec):4.1f}%) "
                f"| loss={step_loss:.4f} | lr_mult={lr_mult:.3f} | tok/s={tps:,.0f} | peak_vram={pvram:.0f} MiB"
            )
            last_log_t = now

    torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - train_start
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    tps_final = round(total_tokens / max(total_elapsed, 1e-6), 1)
    print(f"[Stage2-SFT] Done: steps={step}, epochs={epochs}, tokens={total_tokens:,}, tok/s={tps_final:,.1f}, peak_vram={peak_vram} MiB")

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    bpb_metrics = evaluate_bpb(model, tokenizer, str(DATA_DIR / "ja_eval.jsonl"), device=device, max_seq_len=1024)
    gen_path = RESULTS_DIR / "gen_exp3_stage2.json"
    gen_metrics = evaluate_generations(
        model, tokenizer, str(DATA_DIR / "eval_prompts.json"), device=device, max_new_tokens=128, use_chat_template=True, output_path=str(gen_path)
    )

    out_dir = Path(args.out_ckpt)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    summary = {
        "run_name": "exp3_stage2",
        "stage": "Stage 2 (Assistant-Masked Chat & Reasoning SFT)",
        "time_budget_sec": args.time_budget_sec,
        "actual_train_sec": round(total_elapsed, 2),
        "steps": step,
        "epochs_completed": epochs,
        "total_tokens": total_tokens,
        "train_tok_per_sec": tps_final,
        "peak_train_vram_mib": peak_vram,
        "final_train_loss": loss_history[-1]["loss"] if loss_history else None,
        "loss_history": loss_history,
        "eval_bpb": bpb_metrics,
        "gen_tok_per_sec": gen_metrics["gen_tok_per_sec"],
        "checkpoint_dir": str(out_dir),
    }
    out_json = RESULTS_DIR / "exp3_stage2.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Stage2-SFT] Saved {out_json} | Eval BPB={bpb_metrics['bpb']} | Gen tok/s={gen_metrics['gen_tok_per_sec']}")


if __name__ == "__main__":
    main()
