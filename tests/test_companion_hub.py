from duet.companion import CompanionHub


class Sock:
    def __init__(self, fail=False):
        self.got, self.fail = [], fail

    async def send_json(self, data):
        if self.fail:
            raise RuntimeError("closed")
        self.got.append(data)


async def test_late_page_gets_history_with_streams_collapsed():
    hub = CompanionHub()
    await hub.send({"type": "user", "via": "voice", "text": "hi"})
    await hub.send({"type": "agent", "reply_id": 1, "text": "Hel", "done": False})
    await hub.send({"type": "agent", "reply_id": 1, "text": "Hello there", "done": True})
    await hub.send({"type": "show", "reply_id": 1, "block_id": 1, "content": "1.", "done": False})
    await hub.send({"type": "show", "reply_id": 1, "block_id": 1, "content": "1. Step", "done": True})
    sock = Sock()
    await hub.attach(sock)
    events = sock.got[0]["events"]
    assert [e["type"] for e in events] == ["user", "agent", "show"]
    assert events[1]["text"] == "Hello there" and events[2]["content"] == "1. Step"


async def test_broken_socket_is_dropped_without_breaking_others():
    hub = CompanionHub()
    good, bad = Sock(), Sock()
    await hub.attach(good)
    await hub.attach(bad)
    bad.fail = True
    await hub.send({"type": "image", "image_id": "x"})
    assert good.got[-1]["image_id"] == "x"
    assert hub.connected
    hub.detach(good)
    assert not hub.connected
