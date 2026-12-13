---
name: running-the-test-suite
description: How to run the test suite and read it - test sets, personas, modes and runs, the "never allowed" list, pass rates and scores, why a conversation failed (agent, caller or case), flaky cases, coverage and its gaps, and how this differs from simulate. Use when someone asks to test an agent properly, run its tests, compare before and after, or explain a run.
---

# Running the test suite

## Suite runs or simulate
- **simulate** plays the draft you are editing, with the agent's own tests or a caller you describe. Use it while you change things.
- **The test suite** (start_test_run) plays test sets against the agent's saved version. Starting a run saves your proposed changes first (they must pass check), so it tests them. A loop of run, read the failures, fix, run again works inside one turn, for as long as it takes: when asked to keep going until the tests pass, do rounds of that and say the pass rate after each. Use simulate for a quick look at one change before a full run.

## What a run plays
Every case of the chosen sets, once per persona and per mode (voice, chat, voice + screen), `runs` times each. Default: every set and every mode the agent runs in. A case that pins a persona or a mode runs with that one only. Tools answer from their mocks or a case's overrides; nothing real happens. Voice is played as text, with replies worded for a call.

Runs take minutes and cost model calls. Size them: 20 cases x 2 personas x 3 modes is 120 conversations. While iterating, run one set in one mode; run everything once at the end.

## Personas
list_personas gives the simulated callers (traits such as urgency, terseness, patience). Patient, polite callers make an agent look better than it is: include a brief or hurried one.

## Never allowed
set_never_allowed replaces the agent's list of things it must never do ("confirms a booking the system did not make", "gives medical advice"). The judge checks every conversation; one that happens fails it whatever its score. Keep each item specific and observable. It replaces the whole list, so read it first (list_test_sets) and keep what is there.

## Reading a run
read_test_run waits for the run and gives the pass rate, the mean score, results by mode and by persona, and each failed conversation with its seq, the failed criteria (`failures`, `missed`) and the judge's `cause`:
- **agent:** the agent did something wrong. Read the conversation (read_test_conversation) and its path, find the step, fix the flow.
- **caller:** the simulated caller went off script. Run it again before changing anything.
- **case:** the case asks for something impossible or ambiguous. Fix the case (save_test_set with replace), and say so.
A failure in one mode only is usually wording for that channel (channels-and-components). A case that passes in some runs and fails in others is flaky: look for a vague criterion or a script that leaves too much open.

## Coverage
read_test_set shows what a set's cases aim at and what nothing covers yet: steps, branches, failed calls, choice values and knowledge facts. `generate_tests` with `gaps: true` and the set's id writes cases for exactly those.

## Reporting
Say the pass rate, what failed and why in plain words, what you changed or would change, and what is left. Never change a case's expectations just to make it pass.
