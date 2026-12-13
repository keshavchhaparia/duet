"""How well each prefetched hit helps the caller's turn, for display only.

A MiniLM-L6 cross-encoder distilled from an LLM judge (experiments/retrieval/relevance_model.py),
int8 ONNX, about 25 ms for 3 hits on 2 threads. Its input is the agent's turn before plus the
caller's turn, then the passage. Raw embedding similarity separates helpful hits from the rest
too poorly to show (AUC 0.73 against the judge), so the demo page uses this score instead. The
agent is given every hit either way: nothing here changes what it reads, and prefetch runs it
after the knowledge is in the context.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MAX_TOKENS = 256
DEFAULT_MIN_RELEVANCE = 0.3  # the demo page's bar: on live Tillwave turns 84% of hits shown help
TURN_CHARS = 300
CONTEXT_CHARS = 150


def relevance_input(messages: list[dict]) -> str:
    """The caller's last turn first, then the end of the agent's turn before it as context. The
    caller comes first and the context is short because a first model, given the agent's turn
    first, scored passages by the agent's topic and ignored a caller who changed it."""
    last = messages[-1]["content"] if messages else ""
    prev = next((m["content"] for m in reversed(messages[:-1]) if m.get("role") == "assistant"), "")
    return f"{last[-TURN_CHARS:]} | agent: {prev[-CONTEXT_CHARS:]}" if prev else last[-TURN_CHARS:]


class RelevanceScorer:
    def __init__(self, model_dir: Path, threads: int = 2):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        self._session = ort.InferenceSession(str(model_dir / "model_int8.onnx"), options,
                                             providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tok.enable_truncation(MAX_TOKENS, strategy="longest_first")
        self._tok.enable_padding()

    def score(self, messages: list[dict], texts: list[str]) -> list[float]:
        """0-1 per passage: how likely it helps answer the caller's last turn."""
        if not texts:
            return []
        turn = relevance_input(messages)
        enc = self._tok.encode_batch([(turn, t) for t in texts])
        feed = {"input_ids": np.array([e.ids for e in enc], np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], np.int64),
                "token_type_ids": np.array([e.type_ids for e in enc], np.int64)}
        logits = self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0].reshape(-1)
        return (1 / (1 + np.exp(-logits))).round(3).tolist()
