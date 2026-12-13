"""Routes that replaced the single-prompt runtime: /chat goes to the flow chat, and the history API."""
from fastapi.testclient import TestClient

from duet.history import History, connect
from duet.server import app


def _client() -> TestClient:
    # No ``with``: the lifespan (API keys, models, Quarry) is not needed for these routes.
    return TestClient(app, follow_redirects=False)


def test_chat_links_go_to_the_flow_chat_with_their_agent():
    r = _client().get("/chat?agent=front_desk")
    assert r.status_code == 307 and r.headers["location"] == "/flows-chat?agent=front_desk"
    assert _client().get("/chat").headers["location"] == "/flows-chat"


def test_conversation_history_api():
    history = History(connect(":memory:"))
    history.start("c1", agent_id="front_desk", agent_name="Front desk", channel="voice")
    history.add("c1", "user", "voice", "I'd like to book a cleaning")
    history.end("c1")
    app.state.history = history
    client = _client()
    listed = client.get("/api/conversations?agent=front_desk").json()
    assert [c["id"] for c in listed] == ["c1"] and listed[0]["user_turns"] == 1
    assert client.get("/api/conversations/c1").json()["messages"][0]["text"] == "I'd like to book a cleaning"
    assert client.get("/api/conversations/nope").status_code == 404
    assert client.get("/api/studio/agents").status_code == 404   # the single-prompt API is gone
