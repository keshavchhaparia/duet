---
name: building-a-new-agent
description: Step-by-step method for creating a whole agent from a brief - what to ask first, how to lay out nodes, variables, tools, endings, channels and tests, and the order to propose them in so the draft validates. Use whenever asked to build or rebuild an agent. For a pasted single-prompt agent, open turning-a-prompt-into-a-flow first.
---

# Building a new agent

## 1. Make sure the brief is enough
You need answers to these. Ask for at most three missing ones in one message, then stop and wait:
- What the business is, and who gets in touch.
- The main reasons people get in touch (usually 2 to 5).
- What the agent must collect for each reason, and what it does with it (book, look up, take a message, transfer).
- How conversations end: hand over to a person (and the number), end politely, or book and end.
- Where it runs: voice calls, web chat, or both, and whether a call may open a page on the caller's phone.
- Anything the agent must never do or say.

If the person says "just make sensible choices", go ahead and list your assumptions in the summary. If they pasted a prompt, it is the brief: follow turning-a-prompt-into-a-flow.

## 2. Plan before proposing
Write a todo list. Sketch the flow in your notes first:
- **Start:** a greeting node with a fixed line (static_text) and an always transition to the first real step. For an agent that runs in chat too, give the greeting a `chat` wording if the spoken one would read oddly.
- **Understand the need:** one conversation node whose prompt transitions route to one branch per reason.
- **One branch per reason:**
  - collect its details (a conversation node that lists them in `collects`);
  - do the work (a function node calling a tool);
  - give the result;
  - then a closing node.
- **Global nodes** for what can happen at any time: the person wants a human, wants to finish, or is upset. Give each a clear condition.
- **Endings:** at least one end node. Add a transfer node if a person can take over.
- **People you did not expect:** a supplier, a neighbour, someone calling for a relative. "Something else" never leads to an ending: "I can only help with bills. Goodbye." hung up on them. Give it a step that says what the agent can't do, says who can if the brief names anyone, and asks if there is anything else. Where a name or number is recorded, say in the detail's description whose it is ("the parent's, not the person calling for them").
- **Two things in one call**, when the agent does more than one job. Two places carry it, and both are needed (why: `endings-and-transfers`):
  - the global prompt: "When someone asks for two things, do them one after the other, each through its own steps. Never say the second is done, logged, booked or passed on before its own step has run."
  - every step that follows a finished job: "Tell them it is done. If they asked for something else earlier in the call that has not been done yet, say that comes next and start it. Otherwise ask if there is anything else."
- **Channels:** set `channels`, and `screen` when a call may open a page. Where a choice is easier tapped than said (a visit type, a date, a short form), add a component (channels-and-components).
- Read the `collecting-details`, `transitions-and-routing` and `tools-and-function-nodes` skills for each part.

## 3. Propose in an order that validates
Things must exist before anything points at them:
1. `set`: name, global_prompt, channels, screen, and any llm or voice settings asked for.
2. `upsert`: variables.
3. `upsert`: knowledge bases, then `set` knowledge_base_ids.
4. `upsert`: tools, with the placeholder url until the person gives real ones, each with a `mock` reply that covers both success and failure.
5. `upsert`: every node, including terminal nodes. Put their edges and components in the node item, or add edges after with add_edge.
6. `set`: start_node_id.
7. `upsert`: tests. Happy paths first, then difficult callers picked with the difficult-callers skill.

Propose in two or three batches rather than forty single calls, and read the check result after each. Fix every error before moving on.

## 4. Check and simulate
- Run `check` and fix every error. Fix each lint finding or say why it is fine.
- Run `simulate` on all tests, in every channel the agent runs in (the default). For a failure, read the transcript and path, decide whether the flow or the test is wrong, fix it, and run again. Two rounds of fixes are usually enough. Stop and report if not.
- A test that needs a tool's reply passes only if the tool has a `mock`. If one is missing, add it rather than weakening the test.

## 5. Report
In three or four sentences, cover:
- what the agent does, and where it runs;
- the assumptions you made;
- the test results per channel, and what is mocked;
- that it is saved as a new version the person can undo.

Point at the main nodes with show_on_canvas.

## Sizes that work
- 6 to 15 nodes for a typical receptionist agent. More usually means steps that should be merged.
- A conversation node collects at most 3 or 4 related details (a contact block: name, phone, email).
- 5 to 12 tests.
