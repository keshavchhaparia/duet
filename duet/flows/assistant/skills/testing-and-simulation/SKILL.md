---
name: testing-and-simulation
description: How to write good tests (scripts, facts, persona, expected outcome and values), run them through Duet's test harness in voice, chat and screen mode, read the results and the judges, and tell a flow bug from a test bug. Use when adding tests, running them, or fixing a failure.
---

# Testing and simulation

This skill is about the agent's own tests and `simulate`, which play the draft you are editing. The test suite (test sets, personas, eval runs on the saved version) has its own skills: writing-test-cases and running-the-test-suite.

## A test
```
{"id", "caller", "facts": {variable: value}, "persona": {"urgency", "terseness", "politeness"},
 "expect": {"outcome": END_OR_TRANSFER_NODE_ID, "values": {variable: value}, "max_turns": n}}
```
- **caller:** how this person behaves, in the second person: "You want X. You give your name when asked but spell your surname only if asked. Halfway through you change the date. When asked if there's anything else, say no and goodbye." End every script with how they say goodbye, or the conversation runs to the turn limit. Write it so it works on a call and in a chat: the same test runs in every channel.
- **facts:** what the person knows, by variable id. Given when asked, not volunteered unless the script says so.
- **persona** (optional): `urgency` low/normal/high, `terseness` terse/normal/chatty, `politeness` curt/neutral/polite. The default is an ordinary person: brief, civil, not effusive.
- **expect.outcome:** the id of the end or transfer node the conversation should reach.
- **expect.values:** values that must be stored by the end. Compared loosely: case, spaces and punctuation are ignored.
- **max_turns** (optional): fail if the agent needs more of the person's turns.

## What decides a pass
- **Code checks:** the outcome, each expected value, max_turns.
- **A blind judge** reads only the transcript: the agent worked with the latest, corrected values (`latest_used`) and never ignored or talked past the person (`no_ignore`). Its note says the worst problem.
- **A channel judge** counts replies worded for the wrong channel (`wrong_channel_turns`). Reported, not part of pass or fail, but worth fixing.

## Modes
- **voice:** a phone call; the simulated person can only speak.
- **chat:** a web chat; they type, and may tap buttons or fill forms the chat shows.
- **screen:** a voice call with the agent's page open on their phone. They start as an ordinary caller and look at the page only once the agent mentions it. Needs `screen: true`.

`simulate` runs every channel the agent runs in by default. Pass `modes` to run fewer while iterating, and add `screen` for an agent with a screen.

## Which tests to write
- One per main path (each reason to get in touch).
- Difficult callers chosen for this agent. The simulated person is cooperative unless its script says otherwise, so open the difficult-callers skill and follow it for these.
- One per global node.
- For an agent with components, one where the person uses them (chat or screen mode) and one where they ignore them and answer in words.

## Running
- `simulate` runs the draft's tests, or one ad-hoc caller you describe (with the outcome it should reach). Tools answer from their `mock` replies only; a tool without one fails, so the path after it is not reached.
- Each conversation takes 20 to 90 seconds and costs model calls; several run at once. Run the relevant tests in one mode while iterating, and the full set in every mode once at the end.
- Results vary from run to run. If a test fails once on something unrelated to your change, run it again (`runs: 2`) before changing anything.

## Reading a failure
Look at `failed` (which checks), `path` (the nodes it went through), `judge_note`, and the transcript.
- **Wrong outcome, and the path shows a wrong turn:** fix the transition (its condition or order) or the node instruction.
- **Right path, wrong value:** fix the variable's description or type, or the collecting node.
- **Fails in one channel only:** usually wording. Fix it with a per-channel instruction (channels-and-components).
- **The person behaved unrealistically or the script was ambiguous:** fix the test, and say so.
- **The failure comes from a tool with no mock reply:** not a flow bug. Give the tool a `mock` (see tools-and-function-nodes) and run again.

Never change an expectation just to make a test pass. Say what you changed and why.

## Simulations the person ran
`list_simulations` also finds runs from the builder's Simulation panel and stored harness runs. When someone asks about a failure they saw, read that run with `read_simulation` before simulating again.
