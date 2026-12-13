"""A small cross-encoder that says whether a hit helps the caller's turn, for the demo page.

Training rows include the same hits after a swapped caller turn (relevance_cutoff.py augment):
the first model, trained without them, scored passages by the agent's last topic.

Off-the-shelf scores separate helpful hits from the rest poorly against an LLM judge
(relevance_cutoff.py compare): gte-base cosine AUC 0.73, ms-marco MiniLM 0.73, bge-reranker-base
0.78 at ~140 ms. This distils the judge into ms-marco-MiniLM-L6 (~25 ms for 3 hits, 2 threads):
input is the agent's turn before plus the caller's turn, then the passage; target is the verdict.
It runs after the knowledge is in the agent's context, so it never adds to a reply.

    uv run python experiments/retrieval/relevance_model.py cv        # leave one KB out, 5 folds
    uv run python experiments/retrieval/relevance_model.py final     # all KBs -> models/relevance/
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

from relevance_cutoff import DOMAINS, HITS, TOP_K, separation, turn_text  # noqa: E402

BASE = "cross-encoder/ms-marco-MiniLM-L6-v2"
from duet.knowledge.relevance import MAX_TOKENS  # noqa: E402
EPOCHS = 3
LR = 3e-5
BATCH = 16
SEED = 3


def rows() -> list[dict]:
    return [r for r in map(json.loads, HITS.open()) if "helps" in r]


def _enc(tok, batch):
    return tok([turn_text(r["messages"]) for r in batch], [r["text"] for r in batch], truncation="longest_first",
               max_length=MAX_TOKENS, padding=True, return_tensors="pt")


def fit(train_rows):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    data = list(train_rows)
    for _ in range(EPOCHS):
        model.train()
        rng.shuffle(data)
        for i in range(0, len(data), BATCH):
            b = data[i:i + BATCH]
            enc = {k: v.to(device) for k, v in _enc(tok, b).items()}
            y = torch.tensor([float(r["helps"]) for r in b], device=device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(**enc).logits.view(-1), y)
            loss.backward()
            opt.step(), opt.zero_grad()
    return model.eval(), tok, device


def score(model, tok, device, test_rows):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(test_rows), 64):
            enc = {k: v.to(device) for k, v in _enc(tok, test_rows[i:i + 64]).items()}
            out += torch.sigmoid(model(**enc).logits.view(-1)).tolist()
    return out


def cv() -> None:
    data = rows()
    scores, ordered = [], []
    for held in DOMAINS:
        model, tok, device = fit([r for r in data if r["domain"] != held])
        test = [r for r in data if r["domain"] == held]
        s = score(model, tok, device, test)
        print(held, separation(s, [r["helps"] for r in test],
                               np.array([not r["need_kb"] and r["rank"] == 0 for r in test])), flush=True)
        scores += s
        ordered += test
    no_kb = np.array([not r["need_kb"] and r["rank"] == 0 for r in ordered])
    report = separation(scores, [r["helps"] for r in ordered], no_kb)
    for cut in (0.3, 0.4, 0.5, 0.6):
        s, y = np.array(scores), np.array([r["helps"] for r in ordered])
        report[f"@{cut}"] = {"precision": round(float(y[s >= cut].mean()), 3),
                             "recall": round(float((s[y] >= cut).mean()), 3),
                             "no_kb_turns_shown": round(float((s[no_kb] >= cut).mean()), 3)}
    for kind in ("orig", "filler", "other_question"):
        idx = [i for i, r in enumerate(ordered) if r.get("aug", "orig") == kind]
        sub = np.array(scores)[idx]
        y = np.array([ordered[i]["helps"] for i in idx], dtype=bool)
        report[kind] = ({"n": len(idx), "auc": round(float((sub[y][:, None] > sub[~y][None, :]).mean()), 3)} if y.any() and (~y).any() else {"n": len(idx)}) | {
            "shown@0.5": round(float((sub >= 0.5).mean()), 3), "precision@0.5": round(float(y[sub >= 0.5].mean()), 3) if (sub >= 0.5).any() else None}
    (HERE / "data" / "relevance_model_cv.json").write_text(json.dumps(report, indent=1))
    print("pooled", json.dumps(report))


def final() -> None:
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    model, tok, _ = fit(rows())
    model = model.to("cpu")
    out = ROOT / "models" / "relevance"
    out.mkdir(parents=True, exist_ok=True)
    enc = tok("press menu then refund. okay what's next", "Refunds: press Menu, choose Refund", return_tensors="pt")
    fp32 = out / "model_fp32.onnx"
    torch.onnx.export(model, (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]), str(fp32),
                      input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["logits"],
                      dynamic_axes={k: {0: "batch", 1: "seq"} for k in ("input_ids", "attention_mask",
                                                                        "token_type_ids")} | {"logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    quantize_dynamic(str(fp32), str(out / "model_int8.onnx"), weight_type=QuantType.QInt8)
    fp32.unlink()
    tok.backend_tokenizer.no_padding()
    tok.backend_tokenizer.no_truncation()
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    (out / "SOURCE.json").write_text(json.dumps({"base": BASE, "trained": time.strftime("%Y-%m-%d"),
                                                 "max_tokens": MAX_TOKENS}, indent=1))
    print(f"exported -> {out}")


if __name__ == "__main__":
    {"cv": cv, "final": final}[sys.argv[1]]()
