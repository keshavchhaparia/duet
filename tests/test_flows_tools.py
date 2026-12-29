"""Tool urls: a "/path" url is a route on this Duet server, so an agent can use its demo endpoints anywhere."""
import pytest

from duet.flows.tools import call_tool, local_url, valid_url


def test_which_urls_a_tool_may_have():
    assert valid_url("https://api.example.test/orders") and valid_url("/api/demo/terminal-status")
    assert not valid_url("//evil.test/x") and not valid_url("ftp://x") and not valid_url("") and not valid_url(None)


def test_a_path_is_called_on_this_server_over_loopback(monkeypatch):
    monkeypatch.setenv("DUET_PORT", "7999")
    assert local_url("/api/demo/support-case") == "http://127.0.0.1:7999/api/demo/support-case"
    assert local_url("https://api.example.test/x") == "https://api.example.test/x"


async def test_call_tool_uses_the_local_url(monkeypatch):
    import httpx
    seen = []

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def request(self, method, url, json, headers):
            seen.append(url)
            return httpx.Response(200, json={"ok": True}, request=httpx.Request(method, url))

    monkeypatch.setenv("DUET_PORT", "7999")
    monkeypatch.setattr(httpx, "AsyncClient", Client)
    tool = {"id": "t", "url": "/api/demo/x", "method": "POST", "headers": {}, "timeout_ms": 1000}
    assert await call_tool(tool, {"a": 1}) == {"ok": True}
    assert seen == ["http://127.0.0.1:7999/api/demo/x"]


@pytest.mark.parametrize("url", ["/api/demo/terminal-status", "https://api.example.test/t"])
def test_an_agent_may_name_either(url):
    import json
    from duet.flows import flow_config
    from duet.flows.flow_config import load_flow
    raw = json.loads(flow_config.agent_path("bright_smile_dental").read_text())
    raw["tools"][0]["url"] = url
    assert load_flow(raw)["tools"][0]["url"] == url


def test_a_tool_argument_the_model_left_out_comes_from_a_settled_value():
    from duet.flows.flow_config import load_flow, AGENTS_DIR
    from duet.flows.graph import CallState
    flow = load_flow(AGENTS_DIR / "tillwave_terminal_support.json")
    st = CallState(flow, channel="chat")
    tool = st.tool("transaction_lookup")
    assert st.tool_args(tool, {"amount": "42.50"}) == {"amount": "42.50"}   # heard is not settled: nothing filled
    st.vars["serial_number"].value, st.vars["serial_number"].status = "15302248", "done"
    assert st.tool_args(tool, {"amount": "42.50", "serial_number": ""}) == {"amount": "42.50", "serial_number": "15302248"}
    assert st.tool_args(tool, {"serial_number": "99999999"})["serial_number"] == "99999999"   # the model's own wins


def test_a_detail_the_current_step_collects_too_is_not_a_correction():
    """The serial is collected by the support step and by the tamper step: given in the tamper step, it is that
    step's own answer, and the call stays there instead of going back to support as if correcting it."""
    from duet.flows.flow_config import load_flow, AGENTS_DIR
    from duet.flows.graph import CallState
    st = CallState(load_flow(AGENTS_DIR / "tillwave_terminal_support.json"), channel="chat")
    st.settle("support")
    st.transition([("go", "tamper_alert")])
    assert st.node == "tamper_alert"
    node, why = st.transition([("set", "serial_number", "20481177")])
    assert node == "tamper_alert" and why != "correction"


# A small agent whose step lets the model call a tool, and whose next step needs that tool's result.
BOOKING_FLOW = {
    "id": "tool_step", "name": "Tool step", "global_prompt": "You book visits.", "channels": ["chat"],
    "start_node_id": "hello",
    "variables": [{"id": "day", "type": "text", "description": "the day they want"},
                  {"id": "booking_id", "type": "text", "description": "set by the system"}],
    "tools": [{"id": "book", "url": "/api/demo/book", "description": "Book a visit.", "parameters": {"day": "the day"},
               "response_variables": {"booking_id": "id"}}],
    "nodes": [{"id": "hello", "type": "conversation", "name": "Hello",
               "instruction": {"type": "static_text", "text": "Hello, which day?"}, "always_edge": {"to": "ask"}},
              {"id": "ask", "type": "conversation", "name": "Ask", "instruction": {"type": "prompt", "text": "Book it."},
               "collects": ["day"], "tools": ["book"],
               "edges": [{"id": "e1", "to": "booked", "condition": {"type": "equation", "match": "all",
                                                                   "rules": [["booking_id", "exists"]]}}]},
              {"id": "booked", "type": "conversation", "name": "Booked",
               "instruction": {"type": "prompt", "text": "Give the booking id."},
               "edges": [{"id": "e2", "to": "bye", "condition": {"type": "prompt", "text": "they are done"}}]},
              {"id": "bye", "type": "end", "name": "Bye", "say": "Bye."}]}


async def test_a_refused_move_can_still_make_the_call_and_the_result_moves_the_call_on():
    """The model wrote "go booked" instead of calling the tool. The engine refuses the move; the second reply
    may now make the call it skipped (it could not, and an agent said a case was open when nothing had run,
    2026-12-12), and the tool's result settles the step's edge, so the reply after it is the next step's."""
    from duet.flows.conversation import FlowConversation
    from duet.flows.flow_config import load_flow

    replies = ["[go booked] You're booked.", '[call book {}] One moment.', "[] Your booking is B-1."]
    asked, called = [], []

    def stream(system, messages, model):
        asked.append(system)
        reply = replies.pop(0)

        async def gen():
            for i in range(0, len(reply), 7):
                yield reply[i:i + 7]
        return gen()

    async def tool(t, args):
        called.append((t["id"], args))
        return {"id": "B-1"}

    conv = FlowConversation(load_flow(BOOKING_FLOW), "chat", stream=stream, tool=tool, values={"day": "Tuesday"})
    async for _ in conv.start():
        pass
    said = "".join([piece async for piece in conv.send("Tuesday please, go ahead.")])

    assert called == [("book", {"day": "Tuesday"})]   # the argument it left out came from the settled day
    assert conv.state.node == "booked"
    assert "You're booked" not in said and "One moment." in said and "B-1" in said
    # the first reply and the reply after the tool are not offered a call; only the redo of the refused move is
    assert ["[call TOOL {...}]" in a for a in asked] == [False, True, False]


async def test_an_owed_read_back_is_asked_even_with_add_missing_question_off():
    """On a call, a serial that needs a read-back was set but the reply did not read it back. The engine
    holds such words and asks the read-back itself; with add_missing_question off it used to ask nothing,
    and the turn went out silent (live simulated call, 2026-12-12)."""
    from duet.flows.conversation import FlowConversation
    from duet.flows.flow_config import AGENTS_DIR, load_flow

    def stream(system, messages, model):
        async def gen():
            yield "[set serial_number=20481177] Got it."
        return gen()

    flow = load_flow(AGENTS_DIR / "tillwave_terminal_support.json")
    assert flow["safety_nets"]["add_missing_question"] is False
    conv = FlowConversation(flow, "voice", stream=stream)
    async for _ in conv.start():
        pass
    conv.state.settle("support", walk=False)
    said = "".join([piece async for piece in conv.send("It's two zero four eight one one seven seven.")])
    assert "20481177" in said and said.rstrip().endswith("?")


def test_a_number_read_back_in_words_counts_as_said():
    from duet.flows.graph import spoken
    assert spoken("20481177", "That's two zero four eight, one one seven seven. Right?")
    assert spoken("07700900456", "I have oh double seven double oh nine zero zero four five six.")
    assert spoken("20481177", "That's 2048 1177?")
    assert not spoken("20481177", "That's two zero four eight one one seven six?")
    assert spoken("jo@example.com", "jo at example dot com") and not spoken("", "anything")


def test_a_step_can_turn_a_safety_net_on_for_itself():
    """One step asks for what it still needs while the rest of the flow leaves that to the model."""
    from duet.flows.flow_config import load_flow, validate
    from duet.flows.graph import CallState
    flow = load_flow({**BOOKING_FLOW, "safety_nets": {"add_missing_question": False}})
    flow["nodes"][1]["safety_nets"] = {"add_missing_question": True}
    st = CallState(flow, channel="chat")
    assert st.nets(flow["nodes"][0])["add_missing_question"] is False
    assert st.nets(flow["nodes"][1])["add_missing_question"] is True
    assert st.nets(flow["nodes"][1])["add_missing_read_back"] is True   # the rest stay the flow's
    flow["nodes"][1]["safety_nets"] = {"ask_twice": True, "add_missing_question": "yes"}
    errors = " ".join(validate(flow))
    assert "safety_nets.ask_twice" in errors and "safety_nets.add_missing_question" in errors


# ---- where a tool may call, what a failure means, what is logged ------------------------------------------

@pytest.fixture
def web(monkeypatch):
    """Names resolve to the addresses given here, and requests are answered by ``web.answer``; both recorded."""
    import asyncio

    import httpx

    class Web:
        names, asked, answer = {"api.example": ["93.184.215.14"]}, [], None

        def handle(self, request):
            self.asked.append(str(request.url))
            return self.answer(request) if self.answer else httpx.Response(200, json={"ok": True})
    web = Web()
    web.asked = []

    async def getaddrinfo(self, host, port, **kwargs):
        return [(2, 1, 6, "", (address, port)) for address in web.names.get(host, [host])]
    monkeypatch.setattr(asyncio.BaseEventLoop, "getaddrinfo", getaddrinfo)
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real(transport=httpx.MockTransport(web.handle), **kwargs))
    return web


def tool_at(url: str, **over) -> dict:
    return {"id": "lookup", "url": url, "method": "POST", "headers": {}, "timeout_ms": 1000, **over}


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:7870/api/flows/builder/agents", "http://localhost.example/x", "http://10.0.0.5/crm",
    "http://169.254.169.254/latest/meta-data", "http://[::1]:7870/", "http://[::ffff:127.0.0.1]/", "http://mixed.example/"])
async def test_a_tool_cannot_reach_a_private_address(web, url):
    web.names.update({"localhost.example": ["127.0.0.1"], "mixed.example": ["93.184.215.14", "10.0.0.5"]})
    result = await call_tool(tool_at(url), {})
    assert result["error"].startswith("refused") and "unknown" not in result and web.asked == []


async def test_a_private_host_can_be_allowed_by_name(web, monkeypatch):
    monkeypatch.setenv("DUET_TOOL_PRIVATE_HOSTS", "crm.internal, 10.0.0.9")
    web.names["crm.internal"] = ["10.0.0.5"]
    assert await call_tool(tool_at("http://crm.internal/x"), {}) == {"ok": True}
    assert "refused" in (await call_tool(tool_at("http://10.0.0.5/x"), {}))["error"]


@pytest.mark.parametrize("url", ["/api/flows/builder/agents", "/api/demo/../flows/builder/agents",
                                 "/api/demo/%2e%2e/flows/builder/agents", "/api/demonstration"])
async def test_a_path_reaches_only_the_demo_endpoints(web, url):
    assert (await call_tool(tool_at(url), {}))["error"].startswith("refused") and web.asked == []


async def test_a_redirect_is_not_followed(web):
    import httpx
    web.answer = lambda request: httpx.Response(307, headers={"location": "http://127.0.0.1:7870/api/flows/builder/agents"})
    result = await call_tool(tool_at("https://api.example/x"), {})
    assert "error" in result and web.asked == ["https://api.example/x"]


def _raises(name: str):
    def answer(request):
        import httpx
        raise getattr(httpx, name)("lost", request=request)
    return answer


def _status(code: int, body: bytes = b"{}"):
    def answer(request):
        import httpx
        return httpx.Response(code, content=body)
    return answer


@pytest.mark.parametrize("answer,unknown", [
    (_raises("ConnectError"), False), (_raises("ConnectTimeout"), False), (_raises("PoolTimeout"), False),   # never sent
    (_raises("ReadTimeout"), True), (_raises("WriteTimeout"), True), (_raises("ReadError"), True),
    (_raises("WriteError"), True), (_raises("RemoteProtocolError"), True),                  # sent, no answer came back
    (_status(400), False), (_status(409), False), (_status(500), False), (_status(503), False),    # it answered: no
    (_status(502), True), (_status(504), True),                                       # a gateway that got no answer
    (_status(200, b"<html>"), True),                                     # accepted, but what it did cannot be read
], ids=str)
async def test_no_answer_is_told_apart_from_a_failure(web, answer, unknown):
    web.answer = answer
    result = await call_tool(tool_at("https://api.example/x"), {})
    assert result["error"] and result.get("unknown", False) is unknown


@pytest.mark.parametrize("debug", [False, True])
async def test_the_log_leaves_out_what_the_person_said_unless_asked(web, monkeypatch, debug):
    from loguru import logger
    if debug:
        monkeypatch.setenv("DUET_LOG_TOOL_DATA", "on")
    lines = []
    sink = logger.add(lines.append, format="{message}")
    await call_tool(tool_at("https://api.example/x", method="GET"), {"phone": "07700900456"})
    logger.remove(sink)
    [line] = [ln for ln in lines if "[TOOL]" in ln]
    assert "lookup" in line and "phone" in line and "200" in line
    assert ("07700900456" in line) is debug
