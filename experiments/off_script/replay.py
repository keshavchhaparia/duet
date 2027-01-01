"""A recorded call through today's engine with no model and no cost: its notes and words are said again, turn by turn.

    python -m experiments.off_script.replay RESULT ID      (RESULT: a file in data/off_script, without .json)

It shows whether an engine change alone moves a call that went wrong. Where the engine now goes another way than the
recorded call did, the later notes no longer fit, and a helper model that filled details in the recording is not there."""
import asyncio, json, sys
from duet.flows.conversation import FlowConversation
from duet.flows.flow_config import load_flow
from duet.flows.mocks import mock_tool
c = next(c for c in json.load(open(f'data/off_script/{sys.argv[1]}.json')) if c['id'] == sys.argv[2])
turns, cur = [], None
for e in c['events']:
    if e['type'] == 'user': cur = {"said": e['text'], "notes": [], "words": []}; turns.append(cur)
    elif e['type'] == 'notes' and cur: cur["notes"].append(e['notes'])
    elif e['type'] == 'agent' and cur: cur["words"].append(e['text'])
now = {"t": None, "n": 0}
def model(system, messages, m):
    t = now["t"]
    if t is None: reply = "[] Hello."
    else:
        # The last notes of a turn first: they are the ones written after the second look, which is a model and not here.
        notes = t["notes"][-1] if t["notes"] else "[]"
        reply = f"{notes} {(t['words'] or ['Okay.'])[-1]}"; now["n"] += 1
    async def gen():
        yield reply
    return gen()
async def said(p): return "".join([x async for x in p])
events = []
conv = FlowConversation(load_flow(json.load(open(f"experiments/off_script/setups/{c['agent']}.json"))), "chat", stream=model, tool=mock_tool); conv.run.on_event = events.append
asyncio.run(said(conv.start()))
for t in turns:
    now.update(t=t, n=0); k = len(events)
    asyncio.run(said(conv.send(t["said"])))
    new = events[k:]
    print("U", t["said"][:80].replace("\n", " "))
    for e in new:
        if e["type"] == "notes": print("     ", e["notes"][:150], "|", e["mode"], e["why"], "->", e["after"])
        elif e["type"] == "tool": print("     *", e["tool"], str(e["result"])[:60])
print("then:", c["tools_run"] and [t["tool"] for t in c["tools_run"]], "now:", [e["tool"] for e in events if e["type"] == "tool"], "| ends at", conv.state.node)
