"""Every tunable value, read once from the environment.

Defaults live here and nowhere else. ``.env.example`` lists the same names.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from duet.knowledge.planner import DEFAULT_GATE, DEFAULT_GATE_THRESHOLD, DEFAULT_REWRITER

ROOT = Path(__file__).resolve().parent.parent


DEFAULT_KB_INDEX_CONFIG = {
    "parser": {"name": "docling", "params": {"ocr": "auto"}},
    "chunker": {"name": "recursive", "params": {"max_tokens": 200}},
    "enrich": {"parent_child": False, "contextual": False, "heading_prefix": True},
    "embedder": {"name": "gte-base"},
    "retrieval": {"hybrid_weight": 0.25, "k": 4, "candidates": 30, "expand_parents": True},
}


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    public_base_url: str
    join_url: str          # the companion page that takes a call's code
    tts_voice_id: str | None  # a flow agent's voice when it names none

    code_length: int
    code_ttl_s: int
    join_max_failures: int
    join_failure_window_s: int

    photo_max_side: int
    photo_keep_last: int
    photo_max_mb: int
    photo_reply_wait_s: float  # a photo sent mid-turn: how long after the turn to wait for a reply before answering it

    typed_reply: str  # "voice_and_page" or "page_only"

    kb_top_k: int

    # a flow call's knowledge lookup: the gate and rewriter models, then Quarry
    kb_prefetch: bool
    kb_prefetch_budget_ms: int
    kb_models_dir: Path
    kb_gate_threshold: float
    kb_gate_model: str    # folder under kb_models_dir holding the gate (model_int8.onnx + tokenizer.json)
    kb_rewriter: str      # duet-v5f | duet-v5 | duet-v4 | duet-v2 | duet-v3 | duet-v1 | rcd1 (see planner.py)
    kb_planner_threads: int  # CPU threads for the gate and rewriter models
    kb_rewrite_max_tokens: int  # longest rewritten query; decoding time grows with it

    # Quarry holds the knowledge bases; empty quarry_url = no knowledge search
    quarry_url: str
    quarry_token: str
    quarry_timeout_s: float

    flux_model: str
    flux_eot_threshold: float
    flux_eot_timeout_ms: int
    flux_min_confidence: float
    turn_agg_timeout_s: float
    barge_in_min_words: int

    db_path: Path                     # SQLite: conversation history, and the web chat's conversations
    chat_keep_days: float             # a web chat nobody has touched for this long is deleted; 0 keeps them all
    chat_left_after_min: float        # a chat nobody has written in for this long counts as left (Calls view)
    kb_index_config: dict             # Quarry index config for knowledge bases built on the Knowledge page
    kb_parse_wait_s: float            # how long auto-indexing waits for uploads to be parsed

    # Simulated calls: an AI caller phones a flow agent, for recorded demos
    scenarios_dir: Path               # one YAML file per scenario
    caller_model: str                 # the caller's LLM; "claude-..." needs ANTHROPIC_API_KEY
    caller_voice_id: str              # Cartesia voice when a scenario names none
    sim_max_minutes: float            # a simulated call ends after this, whatever happens
    sim_sample_rate: int              # audio on the in-memory line and to the demo page
    sim_hangup_grace_s: float         # after the caller hangs up, how long the line stays open
    sim_hangup_settle_s: float        # silence on both sides that means the goodbyes are said

    # What an agent's tools may call besides public addresses (flows/tools.py)
    tool_local_paths: tuple[str, ...]    # routes of this server a "/path" tool url may name, by prefix
    tool_private_hosts: tuple[str, ...]  # hosts on a private network or this machine; none unless listed
    tool_log_data: bool                  # log tools' arguments and replies in full: they hold personal details

    basic_auth: str                   # "user:password" for a public deployment; empty = no sign-in


def _list(name: str, default: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in os.getenv(name, default).split(",") if part.strip())


def load_settings() -> Settings:
    port = _int("DUET_PORT", 7870)
    typed_reply = os.getenv("DUET_TYPED_REPLY", "voice_and_page")
    if typed_reply not in ("voice_and_page", "page_only"):
        raise ValueError("DUET_TYPED_REPLY must be voice_and_page or page_only")
    return Settings(
        host=os.getenv("DUET_HOST", "127.0.0.1"),
        port=port,
        public_base_url=(public := os.getenv("DUET_PUBLIC_BASE_URL", f"http://localhost:{port}").rstrip("/")),
        # A front page that takes the code itself (a recorded demo shows just the domain) can be named here.
        join_url=os.getenv("DUET_JOIN_URL", f"{public}/join").rstrip("/"),
        tts_voice_id=os.getenv("CARTESIA_VOICE_ID") or None,
        code_length=_int("DUET_CODE_LENGTH", 6),
        code_ttl_s=_int("DUET_CODE_TTL_S", 600),
        join_max_failures=_int("DUET_JOIN_MAX_FAILURES", 10),
        join_failure_window_s=_int("DUET_JOIN_FAILURE_WINDOW_S", 300),
        photo_max_side=_int("DUET_PHOTO_MAX_SIDE", 1280),
        photo_keep_last=_int("DUET_PHOTO_KEEP_LAST", 3),
        photo_max_mb=_int("DUET_PHOTO_MAX_MB", 10),
        photo_reply_wait_s=_float("DUET_PHOTO_REPLY_WAIT_S", 4.0),
        typed_reply=typed_reply,
        # 5, not 3: across 8 corpora k=5 adds +0.046 judged sufficiency for ~320 more words, and beats
        # changing the chunker at the same word budget. AC answers: 0.97 vs 0.93 correct.
        kb_top_k=_int("DUET_KB_TOP_K", 5),
        kb_prefetch=os.getenv("DUET_KB_PREFETCH", "on") == "on",
        # 400 ms: gate + rewrite + Quarry is ~70-130 ms idle but 230-330 ms on a loaded CPU
        # (live calls, Dec 2026), and missing the budget costs far more (the agent's own
        # search, ~2.6 s). Still within the 100-200 ms each for rewrite and Quarry.
        kb_prefetch_budget_ms=_int("DUET_KB_PREFETCH_BUDGET_MS", 400),
        kb_models_dir=Path(os.getenv("DUET_KB_MODELS_DIR", str(ROOT / "models"))),
        # The bar belongs to the gate model (planner.DEFAULT_GATE_THRESHOLD); set both together.
        kb_gate_threshold=_float("DUET_KB_GATE_THRESHOLD", DEFAULT_GATE_THRESHOLD),
        kb_gate_model=os.getenv("DUET_KB_GATE_MODEL", DEFAULT_GATE),
        # Why this default: planner.py docstring.
        kb_rewriter=os.getenv("DUET_KB_REWRITER", DEFAULT_REWRITER),
        kb_planner_threads=_int("DUET_KB_PLANNER_THREADS", 2),
        kb_rewrite_max_tokens=_int("DUET_KB_REWRITE_MAX_TOKENS", 40),
        quarry_url=os.getenv("DUET_QUARRY_URL", ""),
        quarry_token=os.getenv("DUET_QUARRY_TOKEN", ""),
        # A Quarry request's own limit. A call's lookup has its much tighter budget (kb_prefetch_budget_ms)
        # and gives up first, so this never slows a normal turn.
        quarry_timeout_s=_float("DUET_QUARRY_TIMEOUT_S", 2.0),
        flux_model=os.getenv("DUET_FLUX_MODEL", "flux-general-en"),
        flux_eot_threshold=_float("DUET_FLUX_EOT_THRESHOLD", 0.7),
        flux_eot_timeout_ms=_int("DUET_FLUX_EOT_TIMEOUT_MS", 5000),
        flux_min_confidence=_float("DUET_FLUX_MIN_CONFIDENCE", 0.3),
        turn_agg_timeout_s=_float("DUET_TURN_AGG_TIMEOUT_S", 0.05),
        # While the agent speaks, the caller's words needed to cut it off. A stop word ("wait", "no") interrupts alone; "okay"/"yeah" never do.
        barge_in_min_words=_int("DUET_BARGE_IN_MIN_WORDS", 2),
        db_path=Path(os.getenv("DUET_DB_PATH", str(ROOT / "data" / "duet.db"))),
        chat_keep_days=_float("DUET_CHAT_KEEP_DAYS", 30),
        chat_left_after_min=_float("DUET_CHAT_LEFT_AFTER_MIN", 30),
        # The AC knowledge base's index: 200-token recursive chunks with the
        # heading prefixed, gte-base, hybrid weight 0.25. Markdown is parsed as markdown, PDFs by docling.
        kb_index_config=json.loads(os.getenv("DUET_KB_INDEX_CONFIG", json.dumps(DEFAULT_KB_INDEX_CONFIG))),
        kb_parse_wait_s=_float("DUET_KB_PARSE_WAIT_S", 600),
        scenarios_dir=Path(os.getenv("DUET_SCENARIOS_DIR", str(ROOT / "scenarios"))),
        caller_model=os.getenv("DUET_CALLER_MODEL", "gpt-4.1"),
        caller_voice_id=os.getenv("DUET_CALLER_VOICE_ID", "694f9389-aac1-45b6-b726-9d9369183238"),
        sim_max_minutes=_float("DUET_SIM_MAX_MINUTES", 6),
        # 16 kHz: what Flux expects, and plenty for speech; the page resamples for playback
        sim_sample_rate=_int("DUET_SIM_SAMPLE_RATE", 16000),
        sim_hangup_grace_s=_float("DUET_SIM_HANGUP_GRACE_S", 1.5),
        sim_hangup_settle_s=_float("DUET_SIM_HANGUP_SETTLE_S", 2.5),
        tool_local_paths=_list("DUET_TOOL_LOCAL_PATHS", "/api/demo/,/api/flows/builder/mock/"),
        tool_private_hosts=_list("DUET_TOOL_PRIVATE_HOSTS", ""),
        tool_log_data=os.getenv("DUET_LOG_TOOL_DATA", "off") == "on",
        basic_auth=os.getenv("DUET_BASIC_AUTH", ""),
    )
