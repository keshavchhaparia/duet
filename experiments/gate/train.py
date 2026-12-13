"""Train the gate (gate-v2 on): does the caller's last turn need a NEW knowledge-base lookup?

Same size, input and runtime as the shipped gate (MiniLM-L6, int8 ONNX, 128 tokens, kbtrigger's
fmt4 input: the caller's turn, then the 3 turns before it), so the latency does not move. It
learns the mean of two judges (judge.py) with a soft cross-entropy, and is picked on the dev
businesses, never on the live turns it is reported on.

    uv run python experiments/gate/train.py train <name> [key=value ...]   # -> data/run-<name>/
    uv run python experiments/gate/train.py soup <run-a> <run-b> <weight-b> <name>   # weight averaging -> data/run-<name>/
    uv run python experiments/gate/train.py export <run> [name]          # -> models/<name>/ (gate-v2, gate-v3, gate-v4)
    uv run python experiments/gate/train.py eval [gate[@bar] ...] [labels=v4]  # through QueryPlanner, as in a call

Training options (gate-v4 variants; defaults reproduce gate-v3's recipe):
    base=msmarco epochs=4 lr=5e-5   the encoder and schedule; base=run-gate-v3 continues an earlier run
    labels=v3|v4|v4t|pool|v4mini    which judge votes: v3 prompt, v4 prompt, v4 plus the third judge on splits,
                                    every vote a row has, or the v4 mini judge alone; the target is their mean
    hard=0|1                        1 rounds the mean (ties stay 0.5) instead of soft targets
    smooth=0.0                      pulls cut-off rows' targets toward 0.5 by this much
    sources=all|<a,b,...>           which data sources to train on (calls, snippets, short, calls4, contrast)
    keep=<source>:<fraction>,...    a random share of a source's rows (data mix), e.g. keep=contrast:0.5
    threads=4                       torch CPU threads (the Mac is shared; MPS is used when present)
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
sys.path[:0] = [str(ROOT), str(ROOT / "models")]

from duet.knowledge.planner import QueryPlanner, conversation  # noqa: E402
from kbtrigger import fmt4  # noqa: E402  (the shipped gate's input format)

DATA = HERE / "data"
MAX_TOKENS = 128
BATCH = 32
SEED = 5
BASES = {"minilm": "sentence-transformers/all-MiniLM-L6-v2", "msmarco": "cross-encoder/ms-marco-MiniLM-L6-v2"}


# label set -> (judge votes it needs, votes it adds when present)
LABELS = {"v3": (("mini", "luna"), ()), "v4": (("mini4", "luna4"), ()), "v4t": (("mini4", "luna4"), ("third4",)),
          "pool": (("mini4", "luna4"), ("mini", "luna", "third4")), "v4mini": (("mini4",), ())}
_JUDGED: list[dict] = []


def examples(split: str, labels: str = "v3") -> list[dict]:
    """Rows of one split with the judges' mean as the target. Rows without the votes `labels` needs are left out."""
    if not _JUDGED:
        _JUDGED.extend(json.loads(line) for line in (DATA / "judged.jsonl").open())
    need, extra = LABELS[labels]
    out = []
    for r in _JUDGED:
        if r["split"] != split or not all(k in r for k in need):
            continue
        turns = conversation(r["messages"])
        if not turns or turns[-1]["role"] != "user":
            continue
        a, b = fmt4(turns)
        votes = [r[k] for k in need] + [r[k] for k in extra if k in r]
        out.append({"id": r["id"], "a": a, "b": b, "y": sum(votes) / len(votes), "turns": turns,
                    "source": r["source"], "kind": r.get("kind")})
    return out


def _encode(tok, batch):
    return tok([x["a"] for x in batch], [x["b"] or None for x in batch] if any(x["b"] for x in batch) else None,
               truncation="only_second" if any(x["b"] for x in batch) else True, max_length=MAX_TOKENS,
               padding=True, return_tensors="pt")


def _targets(rows: list[dict], hard: bool, smooth: float) -> None:
    for x in rows:
        if hard and x["y"] != 0.5:
            x["y"] = float(x["y"] > 0.5)
        if smooth and x["kind"] == "cutoff":
            x["y"] = x["y"] * (1 - smooth) + 0.5 * smooth


def train(name: str, *options: str) -> None:
    cfg = {"base": "msmarco", "epochs": "4", "lr": "5e-5", "labels": "v3", "hard": "0", "smooth": "0",
           "sources": "all", "keep": "", "threads": "4"}
    for o in options:
        k, v = o.split("=", 1)
        if k not in cfg:
            raise SystemExit(f"unknown option {k}; known: {sorted(cfg)}")
        cfg[k] = v
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(int(cfg["threads"]))
    torch.manual_seed(SEED)
    random.seed(SEED)
    base, epochs, lr = cfg["base"], cfg["epochs"], cfg["lr"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    src = BASES.get(base) or DATA / base  # a pretrained encoder, or an earlier run to continue (base=run-gate-v3)
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=2,
                                                               ignore_mismatched_sizes=True).to(device)
    tr, dev = examples("train", cfg["labels"]), examples("dev", cfg["labels"])
    if cfg["sources"] != "all":
        tr = [x for x in tr if x["source"] in cfg["sources"].split(",")]
    for part in filter(None, cfg["keep"].split(",")):  # e.g. keep=contrast:0.5 trains on half the contrast rows
        src, frac = part.split(":")
        tr = [x for x in tr if x["source"] != src or random.random() < float(frac)]
    _targets(tr, cfg["hard"] == "1", float(cfg["smooth"]))
    print(f"train {len(tr)}  dev {len(dev)}  device {device}  {cfg}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.01)
    steps = int(epochs) * (len(tr) // BATCH + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / (0.06 * steps)) * max(0.0, 1 - s / steps))
    run = DATA / f"run-{name}"  # named for the gate it becomes, so a later run never overwrites it
    if run.exists():
        raise SystemExit(f"{run} exists; pick another name")
    best = -1.0
    for epoch in range(int(epochs)):
        model.train()
        random.shuffle(tr)
        for i in range(0, len(tr), BATCH):
            batch = tr[i:i + BATCH]
            enc = {k: v.to(device) for k, v in _encode(tok, batch).items()}
            y = torch.tensor([x["y"] for x in batch], device=device)
            logp = torch.log_softmax(model(**enc).logits, -1)
            loss = -(y * logp[:, 1] + (1 - y) * logp[:, 0]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step(), opt.zero_grad()
        probs = predict(model, tok, dev, device)
        m = metrics(probs, [x["y"] for x in dev])
        print(f"epoch {epoch + 1}: dev {m}", flush=True)
        if m["auc"] > best:
            best = m["auc"]
            model.save_pretrained(run), tok.save_pretrained(run)
            (run / "options.json").write_text(json.dumps(cfg | {"epoch": epoch + 1, "dev": m}, indent=1))
    print(f"best dev AUC {best:.4f} -> {run}")


def soup(run_a: str, run_b: str, weight_b: str, name: str) -> None:
    """Weight averaging of two runs fine-tuned from the same encoder: same size and latency as either, and often
    keeps what each learnt. -> data/run-<name>/ (weight_b of run_b, the rest run_a)"""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    a = AutoModelForSequenceClassification.from_pretrained(DATA / run_a)
    b = AutoModelForSequenceClassification.from_pretrained(DATA / run_b).state_dict()
    w = float(weight_b)
    a.load_state_dict({k: (1 - w) * v + w * b[k] if v.is_floating_point() else v for k, v in a.state_dict().items()})
    out = DATA / f"run-{name}"
    a.save_pretrained(out), AutoTokenizer.from_pretrained(DATA / run_a).save_pretrained(out)
    (out / "options.json").write_text(json.dumps({"soup": [run_a, run_b], "weight_b": w}))
    print(f"soup -> {out}")


def predict(model, tok, rows, device) -> list[float]:
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            enc = {k: v.to(device) for k, v in _encode(tok, rows[i:i + 64]).items()}
            out += torch.softmax(model(**enc).logits, -1)[:, 1].tolist()
    return out


def metrics(probs, ys, threshold: float | None = None) -> dict:
    """Against the judges: AUC on the turns they agree on, and at a threshold the share of
    lookup turns skipped (the costly error) and of no-lookup turns skipped (the point)."""
    p, y = np.array(probs), np.array(ys)
    clear = (y == 0) | (y == 1)
    pos, neg = p[clear & (y == 1)], p[clear & (y == 0)]
    auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
    out = {"auc": round(auc, 4), "n": int(clear.sum())}
    if threshold is not None:
        out |= {"missed_lookups": round(float((pos < threshold).mean()), 3),
                "skipped_no_lookup": round(float((neg < threshold).mean()), 3),
                "borderline_skipped": round(float((p[y == 0.5] < threshold).mean()), 3) if (y == 0.5).any() else None}
    return out


def export(run: str, name: str = "gate-v2") -> None:
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    src = DATA / run
    out = ROOT / "models" / name
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForSequenceClassification.from_pretrained(src).eval()
    tok = AutoTokenizer.from_pretrained(src)
    enc = tok("okay what's next", "agent: press menu, then refund", return_tensors="pt")
    fp32 = out / "model_fp32.onnx"
    torch.onnx.export(model, (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]), str(fp32),
                      input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["logits"],
                      dynamic_axes={k: {0: "batch_size", 1: "sequence_length"}
                                    for k in ("input_ids", "attention_mask", "token_type_ids")}
                      | {"logits": {0: "batch_size"}}, opset_version=17, dynamo=False)
    quantize_dynamic(str(fp32), str(out / "model_int8.onnx"), weight_type=QuantType.QInt8)
    fp32.unlink()
    tok.backend_tokenizer.no_padding()
    tok.backend_tokenizer.no_truncation()
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    (out / "SOURCE.json").write_text(json.dumps({"run": run, "trained": time.strftime("%Y-%m-%d")}, indent=1))
    print(f"exported -> {out}")


# The borderline turns the gate-v4 work set out to move (live demo turns by id, test only) and the receipts-call
# probes from tests/test_gate.py. want: "skip" or "search". "It says I'm in what now?" (tamper-alert-4) was reported
# as skipped wrongly, but both v4 judges call it no lookup (the caller is in and asks for the next step): kept as a
# probe, not a target.
PAPER = [{"role": "user", "content": "My receipts are coming out blank."},
         {"role": "assistant", "content": "Let's check the paper roll. Open the paper cover at the top of the "
                                          "terminal and tell me which way the roll faces."}]
PROBES_LIVE = {"live2-runs-h-tillwave-double-charge-6": "skip", "live2-sim4-tillwave-double-charge-5": "skip",
               "live2-sim4-tillwave-tamper-alert-4": "search"}
PROBES_PAPER = {"Is there a": "skip", "So can I": "skip", "Yeah.": "skip", "Mm-hmm.": "skip", "Yeah, I": "skip",
                "Why?": "search", "Which way up?": "search", "It's still blank.": "search",
                "What does that mean?": "search"}
BARS = [round(0.001 * i, 3) for i in range(1, 10)] + [round(0.01 * i, 2) for i in range(1, 100)]


def _rate(probs, bar):
    return round(float((np.array(probs) < bar).mean()), 3) if len(probs) else None


def evaluate(*args: str) -> None:
    """Each gate through QueryPlanner.gate, exactly as a call runs it, on every held-out set: agreement with the
    judges at fixed bars and at the gate's own bar (the lowest that skips as many no-lookup turns of the held-out
    businesses' whole calls as gate-v3 at 0.1), the bars at which it is no worse than gate-v3 on any synthetic set, skip rates per generated kind, the borderline probes, and latency
    (2 threads, warm, gates interleaved turn by turn so load hits them alike)."""
    # a gate may carry a fixed bar ("gate-v4@0.12"), e.g. one chosen on the v4-labelled dev sets
    fixed = {a.split("@")[0]: float(a.split("@")[1]) for a in args if "=" not in a and "@" in a}
    gates = [a.split("@")[0] for a in args if "=" not in a] or ["gate-v3"]
    labels = dict(a.split("=", 1) for a in args if "=" in a).get("labels", "v4")
    dev = examples("dev", labels)
    sets = {"dev": [x for x in dev if x["source"] in ("calls", "snippets")],
            "dev_short": [x for x in dev if x["source"] == "short"],
            "dev_calls4": [x for x in dev if x["source"] == "calls4"],
            "dev_contrast": [x for x in dev if x["source"] == "contrast"],
            "live": examples("live", labels), "live2": examples("live2", labels)}
    live2_all = {r["id"]: r for r in _JUDGED if r["split"] == "live2"}
    probes = [(pid, want, conversation(live2_all[pid]["messages"])) for pid, want in PROBES_LIVE.items()
              if pid in live2_all]
    probes += [(turn, want, PAPER + [{"role": "user", "content": turn}]) for turn, want in PROBES_PAPER.items()]
    planners = {g: QueryPlanner(ROOT / "models", threshold=0.0, gate=g) for g in gates}
    probs = {g: {} for g in gates}
    times = {g: [] for g in gates}
    for p in planners.values():
        for _ in range(20):
            p.gate(PAPER)
    for name, rows in sets.items():
        for x in rows:
            for g, p in planners.items():
                t0 = time.perf_counter()
                probs[g][(name, x["id"])] = p.gate(x["turns"]).gate_prob
                times[g].append((time.perf_counter() - t0) * 1000)
    # The gate's own bar, chosen on synthetic data only (live is reported at it): the lowest bar at which it skips
    # at least as many no-lookup turns of the held-out businesses' whole calls as gate-v3 at 0.1. At equal skipping
    # on ordinary turns, the comparison is then about missed lookups and the border kinds. (Matching misses
    # instead was tried: pooled with the contrast turns it let the bar rise too far, and per set it was decided
    # by a set where gate-v3 missed none, which pushed every gate-v4 run to a bar near 0.)
    synth = [n for n in sets if n.startswith("dev") and sets[n]]

    def set_probs(g, n):
        return [probs[g][(n, x["id"])] for x in sets[n]]

    ref = "gate-v3" if "gate-v3" in gates else gates[0]
    ref_at = {n: metrics(set_probs(ref, n), [x["y"] for x in sets[n]], 0.1) for n in synth}
    ref_missed = {n: m["missed_lookups"] for n, m in ref_at.items()}
    ref_skipped = {n: m["skipped_no_lookup"] for n, m in ref_at.items()}

    pooled_y = [x["y"] for n in synth for x in sets[n]]

    def pooled(g):
        return [p for n in synth for p in set_probs(g, n)]

    calls = [n for n in ("dev", "dev_calls4") if sets[n]]

    def calls_skipped(g, b):
        ps = [p for n in calls for p in set_probs(g, n)]
        return metrics(ps, [x["y"] for n in calls for x in sets[n]], b)["skipped_no_lookup"]

    ref_calls_skipped = calls_skipped(ref, 0.1)

    report = {"labels": labels, "sizes": {n: len(r) for n, r in sets.items()}, "ref_missed@0.1": ref_missed,
              "ys": {n: [x["y"] for x in sets[n]] for n in sets}, "kinds": {n: [x["kind"] for x in sets[n]] for n in sets}}
    for g in gates:
        own = fixed.get(g) or 0.1 if g == ref else fixed.get(g) or min(
            [b for b in BARS if calls_skipped(g, b) >= ref_calls_skipped] or [BARS[-1]])
        r = {"bar": own, "ms_p50": round(float(np.percentile(times[g], 50)), 2),
             "ms_p95": round(float(np.percentile(times[g], 95)), 2),
             "pooled_dev@bar": metrics(pooled(g), pooled_y, own)}
        for name, rows in sets.items():
            ps, ys = [probs[g][(name, x["id"])] for x in rows], [x["y"] for x in rows]
            if not rows:
                continue
            r[name] = {"all": metrics(ps, ys), "@bar": metrics(ps, ys, own),
                       **{f"@{th}": metrics(ps, ys, th) for th in (0.05, 0.1, 0.2, 0.3)}}
            kinds = sorted({x["kind"] for x in rows if x["kind"]})
            if kinds:
                r[name]["skipped_by_kind@bar"] = {k: _rate([p for p, x in zip(ps, rows) if x["kind"] == k], own)
                                                  for k in kinds}
        r["live_probs"] = {x["id"]: [round(probs[g][(n, x["id"])], 4), x["y"], x["turns"][-1]["content"][:100]]
                           for n in ("live", "live2") for x in sets[n]}
        # bars at which this gate is at least as good as gate-v3@0.1 on every synthetic set: no more missed
        # lookups and no fewer skipped no-lookup turns
        r["dominant_bars"] = [b for b in BARS if all(
            (m := metrics(set_probs(g, n), [x["y"] for x in sets[n]], b))["missed_lookups"] <= ref_missed[n]
            and m["skipped_no_lookup"] >= ref_skipped[n] for n in synth)]
        r["set_probs"] = {n: [round(p, 4) for p in set_probs(g, n)] for n in sets}
        r["probes"] = {}
        for key, want, turns in probes:
            prob = planners[g].gate(turns).gate_prob
            r["probes"][turns[-1]["content"][-40:]] = {"p": round(prob, 3), "want": want,
                                                       "ok": (prob < own) == (want == "skip")}
        report[g] = r
    out = DATA / f"eval-{labels}-{'-'.join(gates)}.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k in ("labels", "sizes", "ref_missed@0.1")}))
    for g in gates:
        r = report[g]
        print(f"\n== {g}  dominant bars {r['dominant_bars']}")
        print(f"== {g}  bar {r['bar']}  p50 {r['ms_p50']} p95 {r['ms_p95']} ms  pooled {r['pooled_dev@bar']}")
        for name in sets:
            if name in r:
                print(f"  {name:13s} auc {r[name]['all']['auc']}  @bar {r[name]['@bar']}"
                      + (f"  kinds {r[name]['skipped_by_kind@bar']}" if "skipped_by_kind@bar" in r[name] else ""))
        print("  probes", {k: (v["p"], v["want"], "ok" if v["ok"] else "WRONG") for k, v in r["probes"].items()})
    print(f"-> {out}")


if __name__ == "__main__":
    {"train": train, "export": export, "eval": evaluate, "soup": soup}[sys.argv[1]](*sys.argv[2:])
