---
name: tools-and-function-nodes
description: How to define webhook tools, call them from function nodes or let a conversation node call them, map results into variables, handle failures, and keep simulations safe with mocks. Also what to do when a code node is needed. Use whenever an agent looks something up, books, sends or saves anything.
---

# Tools, function nodes and code nodes

## Which tools
Every system the person names becomes a tool, used by a step, with every argument they listed. A price system they have is asked for the price: never replace it with the rule written in a prompt. If you leave one out all the same, say so when you summarise, and why.

## A tool definition
```
{"id", "description", "url", "method", "headers", "parameters": {name: description},
 "response_variables": {variable: "path.in.reply"}, "timeout_ms", "ask_first", "changes", "mock"}
```
- **description:** what it does and when to use it, for the model. For a tool that passes a message to a person (a call back, a note, a report), say what a second one does: "Sent again with a corrected detail, the new one replaces the earlier message." Without it a caller who corrects their number after it was sent is told it cannot be changed. Then never build a step that says "I've noted the update" in its place: the corrected message has to be sent.
- **parameters:** each argument and what goes in it.
- **response_variables:** copy values out of the JSON reply into variables, such as `"slot_time": "data.slot.start"` or `"0.name"` for a list. Later transitions route on them. Each must be a variable of the agent.
- **ask_first:** true for anything that books, pays or cancels. That is all it takes: the engine asks for the yes with the exact values it is about to send, sends nothing without it whatever step or call leads there, asks again if a value changes, and sends it only once. Don't add a yes/no variable, a confirm step or an instruction to ask: the step that collects the details leads straight to the function node. When a price or another looked-up fact has to be told first, give it a step that only tells it, with an `always_edge` to the function node: the question follows in the same reply, so don't ask there either. When the tool can change only some things (the dates, not the room type), say in a way out where the others go. `question` words it your own way with the tool's arguments in it ("Shall I book {{service}} for {{day}}?"); leave it out otherwise.
- **changes:** say it on every tool without `ask_first`. true for one that changes something and need not ask (a note in the CRM, a text message, a booking already agreed in the conversation): it too is then sent only once. false for one that only looks something up. Left out, a booking is taken for a lookup and may be sent twice when the caller cuts in. Such a tool should answer a refusal with an HTTP error, not a polite 200.
- **url:** never invent a real endpoint. Until the person gives one, use the placeholder url from your instructions with the tool's id, and tell them it must be replaced. Never put credentials in `headers` yourself. The person adds them.

## Function node: the system runs a tool
- `tool`: the tool id.
- `args`: `{param: "{{variable}}"}` or fixed text.
- `speak_during`: a short line said only if the tool is slow.
- Then equation `edges` on the result variables, and an `else_edge`, taken when no equation holds. Without a `failure_edge` it is also taken when the tool fails.
- `failure_edge: {"to": node}` sends a failed call (an error, a timeout, no answer) somewhere of its own: a step that says the system is down and offers a callback or a transfer. Give every function node that books, saves or sends something a failure edge, so a failure is never handled as if the lookup found nothing. A code node can have one too.
- Before a function node, the agent says only a short reaction. The rule `before_system_step` makes sure it never announces a result that hasn't happened.
- After it, the next conversation node gives the result ("you're booked for Tuesday at 10"), using the result variables. In chat or on a screen, a card can show it too.

## A tool on a conversation node
List the tool id in the node's `tools` when the model should decide whether and when to call it, for example a lookup during a free-form question. Use a function node instead when the call must always happen at that point in the flow.

## Code node
- Python that reads `values` (a dict of settled details) and sets `result` to a dict. `response_variables` pick from `result`.
- For small calculations or formatting, never for network calls. A price rule needs none: written in the step's instruction with its numbers, the engine works the sum out again before an amount is said.
- **You cannot write or change a code node's code**: simulations run it, so code you wrote would be code you run. If one is needed, describe what it should compute and ask the person to write it in the builder. You may wire up an existing code node (its edges, response variables, name).

## Simulations and mocks
- In a simulation you run, a tool answers from:
  1. its own `mock`;
  2. the demo mock file its url names (a url ending in /api/mock/<name>);
  3. otherwise an error, so the function node takes its else edge. It never calls the real url.

  Real conversations never use `mock`.
- **Give every tool you create a `mock`**, so tests can reach the paths after it:
  - The plain reply: the JSON the real endpoint would return, shaped so every `response_variables` path finds a value.
  - Or a reply that depends on the arguments:
    ```
    {"cases": [{"when": {"preferred_time": "saturday"}, "reply": {"booked": false, "reason": "full"}}],
     "default": {"booked": true, "slot": {"start": "Tuesday 10am"}}, "delay_ms": 0}
    ```
    The first case whose every argument contains its text (ignoring case) wins.
- **A reply that repeats what was sent takes it from the request:** `{"status": "booked", "slot": "{{slot}}"}`, with the parameter's name in the braces. With a fixed slot in it, the caller picks Friday and is told tomorrow.
- Cover the failure path too. Add a case that returns the "no" answer (fully booked, not found), and a test whose caller triggers it, so the branch after the tool is tested both ways.
- Keep mock values plausible and obviously fake. Never use real customer data.
- **The default reply succeeds.** Key failure cases (full, not found, error) to values only a failure test uses, such as a named day the test's caller asks for, and say which in that test. A failure on an ordinary value (every Saturday is full) sends normal callers down the failure path and makes the agent look broken.
- **A mock is a stand-in, never something the agent mentions.** Write prompts as if the real system were connected: the agent never says a booking is a demo, a test, not real or not saved. That is for the person building it, so say it in your summary. Only add such wording if they ask for it.
- When the person connects the real endpoint, the mock stays for tests. Say that their real replies must have the same shape for the response_variables to work.
- A test that fails only because a tool has no mock is not a flow bug. Add the mock rather than changing the test.
