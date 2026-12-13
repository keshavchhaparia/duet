"""The conversation history's HTTP API (duet/history.py): what the builder's Calls view will read.

    GET /api/conversations         ?agent=<flow agent id>&limit=: calls, newest first
    GET /api/conversations/{id}    one conversation, turn by turn

The routes read the ``History`` from ``app.state.history`` (set by the server's lifespan).
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

router = APIRouter(prefix="/api/conversations", tags=["history"])


@router.get("")
async def list_conversations(request: Request, agent: str | None = None, limit: int = Query(50, ge=1, le=500)):
    return request.app.state.history.list(agent, limit)


@router.get("/{conversation_id}")
async def get_conversation(conversation_id: str, request: Request):
    try:
        return request.app.state.history.get(conversation_id)
    except KeyError:
        raise HTTPException(404, "conversation not found")
