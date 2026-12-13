"""Fine-tune a small T5 on the teacher's (conversation -> query) pairs, on the Mac GPU.

    uv run python experiments/rewriter/train.py <run_name> [--base google/flan-t5-small] [--epochs 8] [--lr 5e-4]
    uv run python experiments/rewriter/train.py v2-run --v2 --base data/runs/flan-s-ep3/best   # duet-v2
    uv run python experiments/rewriter/train.py v3-flan --v3 --epochs 6 --bs 16                # duet-v3

--v2 trains on data/v2/pairs.jsonl (the v1 conversations relabelled by the v2 teacher plus the new
real-call-shaped ones) and holds out the v1 AND v2 dev businesses. --base may be a checkpoint path
(continue from duet-v1).

--v3 trains on data/v3/pairs.jsonl (v3 teacher labels; an empty query means "no search") with the same
held-out businesses, and shows the student each turn in written form (duet.knowledge.spoken.written_form),
which is what the planner feeds it in production.

Dev split is BY BUSINESS (common.DEV_BUSINESSES): the checkpoint is chosen on businesses the
student never trained on, which is the closest proxy we have for the unseen eval domains
without touching them. Selection metric: token F1 against the teacher on dev, plus the rate of
"novel" words (generated words absent from the conversation), the hallucination signal rcd1's
postfilter was built for.

--v4 trains on data/v4/pairs.jsonl (v4.py: per turn, the teacher's candidate summary that retrieved the
right page best; never empty, the gate decides whether to search), written form like v3, same held-out
businesses; the synthetic Tillwave turns are training data.

--data v5 trains on the v4 turns (re-picked without the company name) plus the v5 pairs (v5.py), holding out common.DEV_BUSINESSES_ALL; --data
v5-focus on the same turns, each with an operator's search instruction (or "none") after the turns.

Output: data/runs/<run_name>/ (HF weights, tokenizer, vocab_map.json, log.json).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from common import (DATA, DATA_V2, DATA_V3, DATA_V4, DATA_V5, DATA_V5B, DEV_BUSINESSES, DEV_BUSINESSES_ALL, DEV_BUSINESSES_V2,
                    MAX_SRC_TOKENS, MAX_TGT_TOKENS, student_input)
from duet.knowledge.spoken import written_form

WORD = re.compile(r"[a-z0-9]+")
DEV_GEN = 400  # dev examples decoded per epoch (greedy), enough for a stable F1


# v5: the v4 turns (re-picked without the company's name) plus the new v5 pairs; v5-focus: the same turns with an operator's search instruction each
# (v5.py ipairs), read by the student as "focus: <instruction>" after the turns.
FILES = {"v1": [DATA / "pairs.jsonl"], "v2": [DATA_V2 / "pairs.jsonl"], "v3": [DATA_V3 / "pairs.jsonl"],
         "v4": [DATA_V4 / "pairs.jsonl"], "v5": [DATA_V5 / "pairs_v4clean.jsonl", DATA_V5 / "pairs.jsonl"],
         "v5-top2": [DATA_V5 / "pairs_v4clean_top2.jsonl", DATA_V5 / "pairs_top2.jsonl"],
         "v5-focus": [DATA_V5 / "instr" / "pairs.jsonl"],
         "v5-2t": [DATA_V5 / "luna" / "pairs.jsonl"],  # best of both teachers' candidates (v5.py lpairs)
         "v4clean": [DATA_V5 / "pairs_v4clean.jsonl"],  # ablation: the v4 turns alone, without the company name
         "v5b": [DATA_V5B / "pairs.jsonl"]}  # v4 + v5 + meaning turns, flipped candidates left out (v5b.py pairs)
FOCUS_PREFIX = "focus: "


def model_input(r) -> str:
    """The student's source text: the turns, then the search instruction when the row has one. The instruction goes
    last because the runtime keeps the LAST 384 tokens: at the front, a long call would cut it off."""
    text = student_input(r["messages"])
    return f"{text}\n{FOCUS_PREFIX}{r['focus']}" if "focus" in r else text


def load_pairs(data: str = "v1"):
    rows = [json.loads(line) for f in FILES[data] for line in f.open()]
    if data == "v3":
        # The v1/v2 conversations were generated so the last turn needs the KB; a NONE there breaks the
        # teacher's own rules (43% of details-only turns, 5-8% of confirms and transfer accepts), so only
        # the v3 continuations (ids "v3...") may teach an empty query.
        rows = [r for r in rows if r["query"] or r["id"].startswith("v3")]
    if data != "v1" and data != "v2":
        # the planner writes numbers and codes as digits before the rewriter sees a turn
        for r in rows:
            r["messages"] = [m | {"content": written_form(m["content"])} for m in r["messages"]]
    dev_b = DEV_BUSINESSES if data == "v1" else DEV_BUSINESSES_ALL
    train = [r for r in rows if r["business"] not in dev_b]
    dev = [r for r in rows if r["business"] in dev_b]
    return train, dev


def encode(tok, rows):
    src = [tok(model_input(r)).input_ids[-MAX_SRC_TOKENS:] for r in rows]
    tgt = [tok(r["query"]).input_ids[:MAX_TGT_TOKENS] for r in rows]
    return list(zip(src, tgt))


def batches(data, bs, shuffle, rng):
    idx = list(range(len(data)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        chunk = [data[j] for j in idx[i:i + bs]]
        ls, lt = max(len(s) for s, _ in chunk), max(len(t) for _, t in chunk)
        ids = torch.tensor([s + [0] * (ls - len(s)) for s, _ in chunk])
        lab = torch.tensor([t + [-100] * (lt - len(t)) for _, t in chunk])
        yield ids, (ids != 0).long(), lab


def token_f1(a, b):
    wa, wb = Counter(WORD.findall(a.lower())), Counter(WORD.findall(b.lower()))
    if not wa and not wb:  # both "no search" (v3)
        return 1.0
    common = sum((wa & wb).values())
    if not common:
        return 0.0
    p, r = common / sum(wa.values()), common / sum(wb.values())
    return 2 * p * r / (p + r)


def novel_rate(q, messages):
    seen = set(WORD.findall(" ".join(m["content"] for m in messages).lower()))
    words = WORD.findall(q.lower())
    return sum(w not in seen for w in words) / max(1, len(words))


@torch.no_grad()
def evaluate(model, tok, dev, dev_rows, device):
    model.eval()
    losses = []
    for ids, am, lab in batches(dev, 64, False, None):
        losses.append(model(input_ids=ids.to(device), attention_mask=am.to(device), labels=lab.to(device)).loss.item())
    preds = []
    sample = dev_rows[:DEV_GEN]
    for i in range(0, len(sample), 32):
        chunk = sample[i:i + 32]
        enc = [tok(model_input(r)).input_ids[-MAX_SRC_TOKENS:] for r in chunk]
        ls = max(map(len, enc))
        ids = torch.tensor([e + [0] * (ls - len(e)) for e in enc], device=device)
        out = model.generate(input_ids=ids, attention_mask=(ids != 0).long(), max_new_tokens=MAX_TGT_TOKENS, num_beams=1,
                             do_sample=False)
        preds += tok.batch_decode(out, skip_special_tokens=True)
    model.train()
    return {"dev_loss": round(sum(losses) / len(losses), 4),
            "dev_f1": round(sum(token_f1(p, r["query"]) for p, r in zip(preds, sample)) / len(sample), 4),
            "dev_novel": round(sum(novel_rate(p, r["messages"]) for p, r in zip(preds, sample)) / len(sample), 4),
            "teacher_novel": round(sum(novel_rate(r["query"], r["messages"]) for r in sample) / len(sample), 4),
            "examples": [{"last": r["messages"][-1]["content"], "teacher": r["query"], "student": p}
                         for p, r in list(zip(preds, sample))[:5]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--base", default="google/flan-t5-small")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--v3", action="store_true")
    ap.add_argument("--v4", action="store_true")
    ap.add_argument("--data", choices=sorted(FILES), help="training set (overrides --v2/--v3/--v4)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)  # other benchmarks share this machine; the GPU does the work
    rng = random.Random(a.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    out = DATA / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.base)
    model = T5ForConditionalGeneration.from_pretrained(a.base).to(device)
    train_rows, dev_rows = load_pairs(a.data or ("v4" if a.v4 else "v3" if a.v3 else "v2" if a.v2 else "v1"))
    rng.shuffle(dev_rows)
    train, dev = encode(tok, train_rows), encode(tok, dev_rows)
    print(f"train {len(train)} ({len({r['business'] for r in train_rows})} businesses), dev {len(dev)} "
          f"({len({r['business'] for r in dev_rows})} businesses), device {device}", flush=True)

    # Candidate vocab for the headless int8 decoder: every token the teacher ever produced.
    vocab = sorted({t for _, tgt in train + dev for t in tgt})
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(train) + a.bs - 1) // a.bs)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm))))
    log, best = [], -1.0
    model.train()
    for ep in range(1, a.epochs + 1):
        t0, tl = time.time(), []
        for ids, am, lab in batches(train, a.bs, True, rng):
            loss = model(input_ids=ids.to(device), attention_mask=am.to(device), labels=lab.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            tl.append(loss.item())
        m = evaluate(model, tok, dev, dev_rows, device)
        m.update(epoch=ep, train_loss=round(sum(tl) / len(tl), 4), secs=round(time.time() - t0))
        log.append(m)
        print(json.dumps({k: v for k, v in m.items() if k != "examples"}), flush=True)
        if m["dev_f1"] > best:
            best = m["dev_f1"]
            model.save_pretrained(out / "best")
            tok.save_pretrained(out / "best")
            (out / "best" / "selected.json").write_text(json.dumps({k: v for k, v in m.items()}, indent=1))
            (out / "best" / "vocab_map.json").write_text(json.dumps(vocab))
            # the planner reads this to know whether the rewriter takes the agent's search instruction
            (out / "best" / "rewriter.json").write_text(json.dumps({"focus": any("focus" in r for r in train_rows)}))
    (out / "log.json").write_text(json.dumps({"args": vars(a), "log": log}, indent=1))
    print("best dev_f1", best)


if __name__ == "__main__":
    main()
