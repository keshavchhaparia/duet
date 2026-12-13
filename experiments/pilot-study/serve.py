"""Run Duet for the Pilot study: python experiments/pilot-study/serve.py <state dir>

Two things are added from outside, and nothing in Duet, Pilot, the engine or the suite is changed:

- the knowledge stand-in (knowledge_standin.py) answers every request aimed at DUET_QUARRY_URL, in process;
- the usage meter (meter.py) appends one line per OpenAI reply to <state dir>/usage.jsonl, so cost can be
  counted without touching the code under study.

The server's own settings (port, database, Pilot's folder) come from the environment as usual; the caller
sets DUET_FLOWS_DB_PATH and DUET_FLOWS_ASSISTANT_DIR inside the state dir.
"""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))   # the Duet checkout

import meter  # noqa: E402
from knowledge_standin import make_app  # noqa: E402

STATE = Path(sys.argv[1]).resolve()
STATE.mkdir(parents=True, exist_ok=True)
FAKE = "http://fake-quarry"
standin = make_app(STATE / "knowledge.json")


_init = httpx.AsyncClient.__init__


def _patched_init(self, *args, **kwargs):
    if str(kwargs.get("base_url", "")).startswith(FAKE):
        kwargs["transport"] = httpx.ASGITransport(app=standin)
    _init(self, *args, **kwargs)


httpx.AsyncClient.__init__ = _patched_init
meter.install(STATE)

# duet/server.py loads .env with override=True; the variables set for this run must win.
import dotenv  # noqa: E402

_load = dotenv.load_dotenv
dotenv.load_dotenv = lambda *a, **k: _load(*a, **{**k, "override": False})

import runpy  # noqa: E402

sys.argv = ["duet.server"]
runpy.run_module("duet.server", run_name="__main__")
