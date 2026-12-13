"""Decide what to ask the knowledge base for a caller's turn: whether to ask, and with which query.

Runs on CPU in a worker thread, inside the voice turn, so it has to be fast. Measured
choices:

* Gate: a MiniLM-L6 fine-tuned need-KB classifier (int8 ONNX, ~9 ms p95).
  On domains it never saw it matched a frozen-embedding classifier on F1 and was 3x
  faster; an LLM gate skipped 13-15% of turns that needed the KB and took 650+ ms.
* Rewrite (`rewriter`):
    duet-v5f default. duet-v5's turns, each trained with an optional search instruction after them ("focus:
             <instruction>" or "focus: none"); run with none, as no agent sets one yet. A fresh live set (345
             searched turns of 3 businesses, harness callers, each hit judged), + turn: helpful hit 0.858 vs
             0.832 (v5) and 0.838 (v4), helpful top hit 0.719 vs 0.707 and 0.690, ahead on both halves of the
             set; real calls hit@3 + turn 0.725 vs 0.705 (v5 and v4); numbers exact (guarded); p95 46.8 vs
             46.9 ms (v5) on the same turns. With a business's instruction it scored lower (0.842/0.672 on
             the first half), so the instruction stays off.
    duet-v5  the previous default. duet-v4's recipe on 2.3x the data (31,666 pairs: 36 more business types, half with
             manual-style guides, 12 call shapes, 240 more synthetic Tillwave calls), with the company's own
             name removed from targets. Live demo turns, + turn: helpful top hit 72% vs 65% (v4), helpful hit
             84% both; synthetic hit@3 + turn 0.868 vs 0.860, worst domain 0.799 vs 0.786; numbers exact
             (guarded); p50/p95 22.6/42.4 vs 21.9/40.8 ms on the same turns.
    duet-v4  the previous default. Retrieval-checked distillation: per training turn the teacher writes 4 search
             phrases, each is searched (synthetic: generated help articles; Tillwave: the live KB, judged)
             and the one that finds the right page is the target. Always writes (the gate decides
             whether to search). Live demo turns, + turn: a helpful hit on 84% vs 77% (v2), helpful top
             hit 65% vs 62%; synthetic hit@3 + turn 0.860 vs 0.849; 6.2 vs 8.2 words; p95 ~42 vs ~53 ms.
             Needs the caller's words appended: alone it drops to 72% on live turns.
    duet-v2  the previous default. duet-v1's recipe plus 3,393 conversations shaped like real calls (workflow
             short answers, transfer offers, detail-only and rambling turns, ASR errors) in 21
             more business types, all relabelled by a teacher prompt with rules for those turns.
             Real calls, + turn: hit@3 0.684 vs 0.641 (all KB turns), judged quality 1.42 vs 1.02; synthetic hit@3 0.827 vs 0.814; p95 ~53 vs ~77 ms.
    duet-v3  short search phrases (4.8 vs 8.2 words, no filler, no caller record numbers) and an empty
             query for no-search turns (goodbyes, "okay", "sorry, go on"). Synthetic hit@3 + turn 0.862 vs
             0.849, p95 ~0.7x v2. Selectable, not yet the default.
    duet-v1  flan-t5-small distilled from gpt-5.4-mini rewrites of 6,067 voice conversations in
             24 OTHER business types, int8. hit@3 0.814 vs LLM 0.816 (synthetic).
    rcd1     an older distilled t5-small (hit@3 0.751 with the caller's turn).
* Which query to send is a strategy chosen in prefetch.py (`raw`, `rewrite`, `fuse`);
  the planner only offers the two steps, so the caller can run them concurrently.

The models live in `models/` (gitignored, not part of this repo). They are KB-agnostic:
trained on other products, never on Duet's.
"""
from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from duet.knowledge.spoken import keep_numbers, written_form

# Context the caller never said, removed before the models see the turn.
_TAGS = re.compile(r"^\s*(\[On the page\]\s*|\[Photo from the user\][^\]]*\)?\s*)+")


@dataclass
class Plan:
    need_kb: bool
    gate_prob: float
    turns: list[dict] = field(default_factory=list)  # cleaned conversation, input to rewrite()
    queries: list[str] = field(default_factory=list)  # filled in by the caller as queries are made
    rewrite: str = ""  # the rewriter's own phrase, before the caller's words are appended
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def raw(self) -> str:
        return self.turns[-1]["content"] if self.turns else ""


def conversation(messages: list, max_turns: int = 8) -> list[dict]:
    """LLM context -> plain caller/agent turns: drops notes, tool calls, knowledge and images."""
    turns = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        content = m.get("content")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not isinstance(content, str) or not content.strip():
            continue
        if content.startswith(("[Note:", "[Knowledge", "[Shown on the page]", "[Summary")):
            continue
        turns.append({"role": m["role"], "content": written_form(_TAGS.sub("", content).strip())})
    return turns[-max_turns:]


# Distilled rewriters: name -> folder under models/, all run the same way (SpecT5 + trim_repeats).
# duet-v3 writes short search phrases and an empty query for a turn that needs no search.
DISTILLED = {"duet-v2": "rewriter-duet-v2", "duet-v3": "rewriter-duet-v3", "duet-v4": "rewriter-duet-v4",
             "duet-v5": "rewriter-duet-v5", "duet-v5f": "rewriter-duet-v5f",
             "duet-v1": "rewriter-duet-v1"}
REWRITERS = (*DISTILLED, "rcd1")
DEFAULT_REWRITER = "duet-v5f"  # DUET_KB_REWRITER; see the module docstring for the numbers
REWRITE_PREFIX, REWRITE_TURNS = "rewrite: ", 6


FOCUS_PREFIX = "focus: "  # a search instruction, for rewriters trained to read one (rewriter.json "focus": true)


def rewrite_input(turns: list[dict], focus: str | None = None) -> str:
    """The training format of the rewriters: prefix + the last 6 turns as User:/Assistant: lines, then the agent's
    search instruction for a rewriter that reads one (last, so the runtime's 384-token window never cuts it)."""
    text = REWRITE_PREFIX + "\n".join(f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}"
                                      for t in turns[-REWRITE_TURNS:])
    return text if focus is None else f"{text}\n{FOCUS_PREFIX}{focus or 'none'}"


def reads_focus(model_dir: Path) -> bool:
    """Was this rewriter trained with a search instruction after the turns? (its rewriter.json says so)"""
    meta = model_dir / "rewriter.json"
    return meta.exists() and bool(json.loads(meta.read_text()).get("focus"))


def trim_repeats(query: str, n: int = 3) -> str:
    """Cut a greedy decoding loop ("max pipe length ... max pipe length") at the first repeated n-gram."""
    words, seen = query.split(), set()
    for i in range(len(words) - n + 1):
        gram = tuple(w.lower() for w in words[i:i + n])
        if gram in seen:
            return " ".join(words[:i])
        seen.add(gram)
    return query


_WARM_TURNS = [{"role": "assistant", "content": "How can I help?"}, {"role": "user", "content": "my unit shows an error"}]


# The gate package's transfer rule (a short turn matching this -> no KB) matched the bare
# word "transfer", so "I want to transfer some money" was never looked up (real-call
# check, Dec 2026). Duet's version needs a transfer TO a person or of the call.
LIVE_AGENT = re.compile(
    r"\b(live|real|human) (agent|person|operator)"
    r"|speak (to|with) (someone|a person|an agent|a human|the agent)"
    r"|transfer (me|my call|the call|this call)\b"
    r"|transfer (me )?to (a |an |the )?(person|agent|human|someone|representative|operator|support|customer service)"
    r"|customer service|adviser|advisor", re.I)


DEFAULT_GATE = "gate-v4"  # the need-KB classifier's folder under models/ (DUET_KB_GATE_MODEL picks another)
# Its bar (DUET_KB_GATE_THRESHOLD). Each gate needs its own: gate-v2 ran at 0.05, gate-v3 at 0.1. gate-v4 at 0.06
# skips as many ordinary no-lookup turns as gate-v3 at 0.1 on unseen businesses, and 98% of fillers and cut-offs
# (gate-v3: 84%), with fewer missed lookups overall (0.5% vs 2.1% on all held-out synthetic turns; it no longer
# skips a caller accepting an offer to be talked through something) and a higher live AUC.
DEFAULT_GATE_THRESHOLD = 0.06


def _gate_only(kb_trigger_cls, models_dir: Path, threads: int, gate: str = DEFAULT_GATE):
    """The gate alone, without the rcd1 rewriter KBTrigger's constructor also loads (177 MB on
    disk and in memory, for nothing when a distilled rewriter is used). Mirrors the gate lines of
    KBTrigger.__init__, which is not edited."""
    import onnxruntime as ort
    from tokenizers import Tokenizer
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    kb = kb_trigger_cls.__new__(kb_trigger_cls)
    kb.gs = ort.InferenceSession(str(models_dir / gate / "model_int8.onnx"), options,
                                 providers=["CPUExecutionProvider"])
    kb.gt = Tokenizer.from_file(str(models_dir / gate / "tokenizer.json"))
    kb.gt.enable_truncation(128, strategy="only_second")
    kb.gn = [i.name for i in kb.gs.get_inputs()]
    return kb


class QueryPlanner:
    def __init__(self, models_dir: Path, *, threshold: float, rewriter: str = DEFAULT_REWRITER, threads: int = 2,
                 max_tokens: int = 40, gate: str = DEFAULT_GATE, focus: str = ""):
        """`focus`: the agent's optional search instruction; only a rewriter trained to read one sees it."""
        if rewriter not in REWRITERS:
            raise ValueError(f"rewriter must be one of {REWRITERS}")
        sys.path.insert(0, str(models_dir))
        import kbtrigger
        from kbtrigger import KBTrigger  # the gate's loader (and rcd1)
        kbtrigger.LIVE = LIVE_AGENT      # the loader is kept as shipped, so override, don't edit
        from fast_t5 import SpecT5       # exact greedy + span-copy speculative decoding
        self._threshold = threshold
        if rewriter in DISTILLED:
            self._kb = _gate_only(KBTrigger, models_dir, threads, gate)
            d = models_dir / DISTILLED[rewriter]
            student = SpecT5(str(d), threads, str(d / "vocab_map.json"))
            instruction = focus if reads_focus(d) else None
            self._rewrite = lambda turns: trim_repeats(
                student.run(rewrite_input(turns, instruction), max_tokens)[0].strip())
        else:
            self._kb = KBTrigger(str(models_dir), threads=threads)
            self._rewrite = self._kb.rewrite

    def warm(self) -> None:
        """One tiny gate + rewrite. After a few seconds idle both run 2-3x slower on a busy
        CPU, and a call idles between every turn, so the prefetch warms them as the caller
        starts speaking (prefetch.py)."""
        self.rewrite(self.gate(_WARM_TURNS))

    def gate(self, messages: list) -> Plan:
        """Does the caller's latest turn need the KB? (~5-10 ms)"""
        turns = conversation(messages)
        if not turns or turns[-1]["role"] != "user":
            return Plan(need_kb=False, gate_prob=0.0)
        t0 = time.perf_counter()
        prob = self._kb.gate_prob(turns)
        return Plan(need_kb=prob >= self._threshold, gate_prob=prob, turns=turns,
                    timings_ms={"gate": round((time.perf_counter() - t0) * 1000, 1)})

    def rewrite(self, plan: Plan) -> str:
        """A standalone query for the turn, from the conversation (~50-60 ms warm).
        Empty when the rewriter says the turn needs no search (duet-v3 on thanks, goodbyes, "okay")."""
        t0 = time.perf_counter()
        rewritten = self._rewrite(plan.turns)
        query = keep_numbers(rewritten, plan.turns) if rewritten else ""
        plan.timings_ms["rewrite"] = round((time.perf_counter() - t0) * 1000, 1)
        return query
