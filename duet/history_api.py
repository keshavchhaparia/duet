"""The conversation history's HTTP API (duet/history.py): what the builder's Calls view reads.

    GET /api/conversations         ?agent=<agent id>&limit=&customers=1: conversations, newest first, each with its path.
                                   customers: without the ones made to test the agent
    GET /api/conversations/steps   ?agent=<agent id>&limit=&customers=1: how many of them came to each step, and left there
    GET /api/conversations/{id}    one conversation, turn by turn, with what the engine did

The routes read the ``History`` from ``app.state.history`` (set by the server's lifespan).
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

router = APIRouter(prefix="/api/conversations", tags=["history"])


@router.get("")
async def list_conversations(request: Request, agent: str | None = None, customers: bool = False,
                             limit: int = Query(50, ge=1, le=500)):
    return request.app.state.history.list(agent, limit, customers)


@router.get("/steps")
async def steps(request: Request, agent: str, customers: bool = False, limit: int = Query(200, ge=1, le=500)):
    return request.app.state.history.steps(agent, limit, customers)


@router.get("/{conversation_id}")
async def get_conversation(conversation_id: str, request: Request):
    try:
        return request.app.state.history.get(conversation_id)
    except KeyError:
        raise HTTPException(404, "conversation not found")
