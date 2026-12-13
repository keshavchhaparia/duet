"""A small stand-in for the Quarry knowledge service, for the Pilot study.

It speaks the part of Quarry's HTTP API that Duet uses (collections, uploads, index builds, retrieve), keeps
everything in one JSON file so a restart loses nothing, and retrieves by keyword overlap: each paragraph of
each document is scored by how many of the query's words (4 letters or more) it contains, best first. That
is much cruder than Quarry, so the study's limitations say so. The documents are one page each, which keeps
the gap small.
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

MIN_WORD = 4


def make_app(path: Path) -> FastAPI:
    app = FastAPI()
    state = json.loads(path.read_text()) if path.exists() else {"cols": {}, "docs": {}, "idx": {}}

    def save() -> None:
        path.write_text(json.dumps(state, indent=1))

    def docs(cid: str) -> list[dict]:
        return [{"id": d["id"], "filename": d["filename"], "byte_size": len(d["text"]), "parse_status": "ready",
                 "parse_error": None} for d in state["docs"].get(cid, [])]

    @app.get("/v1/collections")
    def list_cols(limit: int = 200):
        return [{**c, "document_count": len(state["docs"].get(c["id"], []))} for c in state["cols"].values()]

    @app.post("/v1/collections")
    def create(body: dict):
        if any(c["name"].lower() == body["name"].lower() for c in state["cols"].values()):
            return JSONResponse({"detail": f"collection '{body['name']}' already exists"}, 409)
        cid = uuid.uuid4().hex[:12]
        state["cols"][cid] = {"id": cid, "name": body["name"], "created_at": "2026-12-13T00:00:00Z"}
        save()
        return state["cols"][cid]

    @app.get("/v1/collections/{cid}")
    def get(cid: str):
        return state["cols"][cid]

    @app.get("/v1/collections/{cid}/documents")
    def list_docs(cid: str):
        return docs(cid)

    @app.post("/v1/collections/{cid}/documents")
    async def upload(cid: str, files: list[UploadFile] = File(...)):
        for f in files:
            state["docs"].setdefault(cid, []).append(
                {"id": uuid.uuid4().hex[:8], "filename": f.filename, "text": (await f.read()).decode(errors="ignore")})
        save()
        return docs(cid)

    @app.get("/v1/collections/{cid}/indexes")
    def list_idx(cid: str):
        built = state["idx"].get(cid, [])
        return [{"id": i["id"], "status": "ready", "is_active": i is built[-1], "document_count": i["n"],
                 "chunk_count": i["n"], "config": {}} for i in built]

    @app.post("/v1/collections/{cid}/indexes")
    def build(cid: str, body: dict):
        i = {"id": uuid.uuid4().hex[:8], "n": len(state["docs"].get(cid, []))}
        state["idx"].setdefault(cid, []).append(i)
        save()
        return {"id": i["id"], "status": "ready"}

    @app.post("/v1/retrieve")
    def retrieve(body: dict):
        words = {w for w in re.findall(r"[a-z0-9']+", body["query"].lower()) if len(w) >= MIN_WORD}
        scored = []
        for d in state["docs"].get(body["kb_id"], []):
            for n, para in enumerate(p.strip() for p in d["text"].split("\n\n") if p.strip()):
                score = sum(w in para.lower() for w in words)
                if score:
                    scored.append((score, {"chunk_id": f"{d['id']}-{n}", "document_id": d["id"], "heading": "",
                                           "content": para, "meta": {"filename": d["filename"]}}))
        scored.sort(key=lambda s: -s[0])
        return {"hits": [hit for _, hit in scored[: body.get("k", 5)]]}

    return app
