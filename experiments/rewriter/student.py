"""Loader for the distilled query rewriter (models/rewriter-duet-v1), for duet/knowledge/planner.py.

    from experiments.rewriter.student import rewrite
    rewrite([{"role": "assistant", "content": "..."}, {"role": "user", "content": "..."}])  # -> query

Input is the cleaned conversation (planner.conversation()), last turn = the caller. Runs the int8
ONNX files with models/fast_t5.SpecT5 (exact greedy, span-copy speculative decoding) on 2 CPU
threads, the same runtime as rcd1. Set OMP_NUM_THREADS=1 before numpy is imported (duet does).

Returns the bare rewrite. Keep prefetch.py's `rewrite+turn` mode (caller's words appended): on the
4 eval domains it lifts this model from hit@3 0.782 to 0.814. rcd1's postfilter is OFF by default
because it lowered hit@3 (0.814 -> 0.806): most "novel" words are useful generic expansions
("cancellation policy", "setup") rather than invented product names.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "rewriter-duet-v1"
PREFIX, MAX_TURNS, MAX_TOKENS = "rewrite: ", 6, 64
_WORD = re.compile(r"[a-z0-9]+")


def source(turns: list[dict]) -> str:
    """'rewrite: ' + the last 6 turns as User:/Assistant: lines (the training format)."""
    return PREFIX + "\n".join(f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}"
                              for t in turns[-MAX_TURNS:])


def postfilter(query: str, turns: list[dict]) -> str:
    """Drop generated words that appear nowhere in the conversation (rcd1's anti-hallucination step)."""
    seen = set(_WORD.findall(" ".join(t["content"] for t in turns).lower()))
    keep = [w for w in query.split() if all(p in seen for p in _WORD.findall(w.lower()))]
    return " ".join(keep) if keep else query


def trim_repeats(query: str, n: int = 3) -> str:
    """Cut a degenerate greedy loop ("max pipe length ... max pipe length ...") at the first repeated
    n-gram of words. Greedy decoding without a repetition penalty does this on some turns."""
    words, seen = query.split(), set()
    for i in range(len(words) - n + 1):
        g = tuple(w.lower() for w in words[i:i + n])
        if g in seen:
            return " ".join(words[:i])
        seen.add(g)
    return query


class StudentRewriter:
    def __init__(self, model_dir: Path = MODEL_DIR, threads: int = 2, use_postfilter: bool = False):
        if str(ROOT / "models") not in sys.path:
            sys.path.insert(0, str(ROOT / "models"))
        from fast_t5 import SpecT5
        self._rw = SpecT5(str(model_dir), threads, str(Path(model_dir) / "vocab_map.json"))
        self._postfilter = use_postfilter

    def rewrite(self, turns: list[dict]) -> str:
        q = trim_repeats(self._rw.run(source(turns), MAX_TOKENS)[0].strip())
        return postfilter(q, turns) if self._postfilter else q


_default: StudentRewriter | None = None


def rewrite(turns: list[dict]) -> str:
    """Standalone search query for the caller's last turn (model loaded on first call)."""
    global _default
    if _default is None:
        _default = StudentRewriter()
    return _default.rewrite(turns)
