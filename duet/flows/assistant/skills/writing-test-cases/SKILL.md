---
name: writing-test-cases
description: How to write test cases for the test suite (test sets) - the case format, one caller with one goal, facts that steer the mocks, criteria a judge can check, watch-outs, expected flow, and the kinds of case worth having. Use before generate_tests or save_test_set, when reviewing a set, or when turning a failure someone saw into a test.
---

# Writing test cases

A test set holds cases. A case is one simulated caller with one goal, played by a model against the agent's saved version and graded afterwards by code and a judge. Sets live in the test suite, apart from the agent document (the agent's own `tests` field is the older, smaller format used by `simulate`; see testing-and-simulation).

## The case
```
{"id": lower_snake_case, "title": "a few words",
 "caller": "You want ... (second person: goal, facts, the moment each twist happens, when you end)",
 "facts": {variable_id: value}, "start_values": {}, "tool_overrides": {}, "modes": [], "persona": "",
 "expect": {"outcome": END_OR_TRANSFER_NODE_ID or "", "values": {variable_id: value}, "max_turns": n},
 "criteria": {"success": [...], "watch_out_for": [...], "expected_flow": [node ids]}}
```
- **caller:** what they want, what they know, what they accept if the first choice is not possible, when each twist happens, and how they end. Real people are brief and not effusive. Do not script every line, and never mention tests. The same case runs on voice, chat and screen, so write it to work on all three.
- **facts:** keyed by variable id. Pick them so the tools' mock replies lead where the case should go (read the tool's `mock` cases: which name the lookup does not know, which day is full).
- **start_values:** only what is known before anyone speaks (a caller id, a logged-in user). Usually empty.
- **tool_overrides:** `{tool_id: reply}` only when no input to the mock gives the reply the case needs. An error reply (`{"error": "..."}`) only for a case about a failing tool.
- **modes:** empty means every mode the agent runs in. Pin one only for a case about that channel.
- **persona:** empty lets the run choose; pin a persona id (list_personas) only when the case depends on how the caller behaves.

## Grading: every criterion is a gate
The judge sees the transcript, the steps the agent went through and every tool call with its arguments and reply. One missed success criterion or one watch-out that happens fails the conversation.
- **expect.outcome:** the end or transfer node it must finish at, or "" when no single ending is right. A step on the way is not an outcome: put it in expected_flow.
- **expect.values:** only values that must hold exactly at the end. A value a tool sets must be what its mock replies for these facts.
- **success:** 1 to 4 statements, each checking one visible thing about the agent's outcome or behaviour: "has the caller's name before booking", never "asks for the name" (callers volunteer details). Never require what the script makes impossible, and never grade the caller.
- **watch_out_for:** 1 to 3 specific mistakes this case is likely to provoke: a false confirmation, an invented price, a transfer nobody asked for. Not "is unhelpful", and not the success criteria turned around.
- **expected_flow:** the key steps it must visit. Order is not graded.

## Which cases a set needs
- **happy:** each main reason to get in touch, start to finish.
- **branch:** each branch of a choice or a lookup (found and not found, available and full).
- **values:** each value of a choice variable that changes the path.
- **knowledge:** questions the knowledge base answers, and one it does not (the agent must not invent).
- **tool_failure:** each tool failing (an error override). The agent must not claim it worked, and should take the failed-call route if the node has one.
- **edge and adversarial:** corrections mid-call, vague answers, off-topic questions, someone pushy or rude, someone trying to get the agent to break a rule. Open difficult-callers for these.
- **channel:** chat or screen components used, and ignored in favour of words.

`generate_tests` writes and reviews all of these from the agent and keeps the valid ones. Write cases yourself (`save_test_set`) when the person describes a specific situation, or to turn a failure into a case: script the caller to do what the real person did, and make the criteria catch the mistake.

## When the caller has to do something

If a criterion depends on the caller asking for something, tell the caller exactly when to say it ("in your very next reply, ask..."). Word the criterion as "When asked about a discount, ...". Otherwise a run where the caller never asks fails the agent for nothing. Read one failed transcript before blaming the agent.

Check the "never" rules against the prompt's own exceptions. A rule that forbids what the prompt allows in an urgent case fails correct calls.

## Before saving
- Read the agent first (read_agent): ids in facts, outcome and expected_flow must exist.
- Keep each case about one thing. Two goals make a case that fails for unclear reasons.
- `save_test_set` reports problems code found. Fix them; do not drop the criteria that make the case worth having.
