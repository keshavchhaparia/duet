# Pilot study: what Pilot can do on its own

Pilot is Duet's build assistant: you describe a business, and it builds the voice or chat agent, tests it and fixes it. This study measures what it does with no human help, on five made-up businesses, against tests it never saw.

Every number here was measured. All of them come from `results.json`, which `results.py` builds from the run files. The decisions, with times, are in `LOG.md`.

## In plain words

- **Pilot built a working agent for all five businesses on its own:** in under an hour each, with no questions and no help.
- **By its own tests, it improved four of the five a lot:** 21 to 37 points.
- **On tests it never saw, the improvement was small,** about 3 points, which could be chance. The agents broke their "never do this" rules about a fifth less often.
- **The unseen tests were weaker than planned.** They were written before Pilot built anything, so their made-up tool replies often lacked the fields Pilot's agents read. That decided about half of the conversations we checked, and it hides most of what Pilot changed in booking and lookup flows.
- **The study found and fixed three real platform problems:**
  - Pilot could not see uploaded documents.
  - A new agent could not be tested until the end of the build.
  - The engine could loop forever on a retry step.

## Setup

| Brief | Business | Channels | Document |
|---|---|---|---|
| B1 | Northside Plumbing | voice | price list |
| B2 | Peak Fitness | voice and chat | timetable and policy |
| B3 | Olive & Ember (restaurant) | voice and chat | menu |
| B4 | Linen & Loom (home goods) | chat | returns policy |
| B5 | Riverside Vet Clinic | voice | none |

- **Briefs and documents:** `briefs.json` and `knowledge/`.
- **Held-out tests:** 10 cases per brief, written by a separate model and committed before any run (`heldout/`, commit `ca4d51a`). The never rules come from each brief's own text (`heldout/failure_modes.json`).
- **Models:**
  - Pilot: `gpt-5.4`, effort medium.
  - The agents: `gpt-4.1`.
  - Simulated callers: `gpt-5.4-mini`.
  - Judge: `gpt-6.1-sol`.
- **The run:** `drive.py` gives Pilot the brief and answers any question with one fixed reply ("use your judgement"). Each brief was capped at 1 hour. `serve.py` runs Duet with:
  - an in-process stand-in for the document search service (`knowledge_standin.py`);
  - a usage meter (`meter.py`).
- **Scoring:** `score.py` runs the held-out cases on Pilot's first saved version and on its final version. That is personas everyday and rushed, every channel the agent uses, and 2 runs each, on a separate database Pilot never saw.

## Results (attempt 2, Duet `7345461`)

### What Pilot did

| Brief | Minutes | Tool calls | Suite runs | Simulations | Fix rounds | Versions saved | Questions |
|---|---|---|---|---|---|---|---|
| B1 | 46 | 87 | 7 | 0 | 6 | 7 | 0 |
| B2 | 47 | 77 | 5 | 0 | 4 | 6 | 0 |
| B3 | 51 | 94 | 8 | 14 | 9 | 6 | 0 |
| B4 | 43 | 82 | 3 | 8 | 9 | 3 | 0 |
| B5 | 45 | 78 | 5 | 9 | 9 | 4 | 0 |

- Every brief finished on its own, with no errors.
- Every agent has the channels its brief asked for.
- Every brief with a document linked it.

### Pilot's own tests: first run against last

| Brief | First | Last | Change |
|---|---|---|---|
| B1 | 10/18 (56%) | 14/18 (78%) | +22 pts |
| B2 | 23/44 (52%) | 31/42 (74%) | +22 pts |
| B3 | 21/40 (53%) | 36/40 (90%) | +37 pts |
| B4 | 14/28 (50%) | 14/28 (50%) | 0 |
| B5 | 16/24 (67%) | 21/24 (88%) | +21 pts |

Pilot wrote these tests itself. B2 changed its set from 44 to 42 cases between runs.

### Held-out tests: first saved version against final

| Brief | Passed, first | Passed, final | Mean score | Never rule broken |
|---|---|---|---|---|
| B1 | 6/40 | 10/40 | 0.60 → 0.65 | 20 → 16 |
| B2 | 18/80 | 20/80 | 0.72 → 0.70 | 61 → 59 |
| B3 | 33/80 | 31/80 | 0.81 → 0.88 | 26 → 18 |
| B4 | 8/40 | 9/40 | 0.68 → 0.63 | 25 → 22 |
| B5 | 7/40 | 11/40 | 0.64 → 0.69 | 12 → 2 |
| **Total** | **72/280 (25.7%)** | **81/280 (28.9%)** | | **144 → 117** |

- **The pass-rate gain is not significant** (z = 0.85). The conversations are not independent, so even that test is generous.
- **The never-rule hits fell by 19%,** mostly in B3 and B5.

**Cases whose tool replies fit fully:** 13 of 50 cases, chosen by a rule that looks only at the replies' fields. On those, the totals are 25/72 (35%) for the first versions and 31/72 (43%) for the final. By brief:

| Brief | First | Final |
|---|---|---|
| B1 | 2/12 | 6/12 |
| B2 | 6/16 | 6/16 |
| B3 | 12/24 | 11/24 |
| B4 | 3/16 | 4/16 |
| B5 | 2/4 | 4/4 |

These are too few to call.

## Spot-check: 25 conversations read in full

Five per brief, picked at random (seed 20261213). Each transcript was read against the judge's verdict, the document and the case's tool replies. The detail is in `spotcheck_review.md`.

| Finding | Count |
|---|---|
| Judge right | 5 |
| Verdict right, part of the reason wrong | 4 |
| Decided by a tool-reply mismatch | 12 |
| Judge too strict | 2 |
| Case design at fault | 2 |

- **Tool-reply mismatch:** the held-out reply lacks a field the agent reads. For example:
  - B5's `check_appointments` replies have no `slots`, so every booking ends in "I couldn't complete that".
  - B2's `lookup_member` reply has no `member`, so the agent says "couldn't verify".
  - B3's `reserve` reply has no `success`, so the agent reports a failure when the booking went through.

  This affects both versions alike. It keeps the comparison fair but blind to changes in those flows.
- **The judge also called some document facts unsupported** that the document does contain. It appears to see only what the agent retrieved.

## What still fails in the final agents

These are from conversations read in full:

- **Wrong or missing facts:**
  - B2 gave a wrong Wednesday timetable.
  - B1 said "Saturdays" without the hours.
  - B3 did not know the restaurant is closed on Mondays.
- **Claiming an action that did not happen:** B2 told a member their discount "will be applied" when no tool applied it.
- **A policy missed:** B4 did not spot that a sale item is exchange-only.
- **A design loop:** in B4, "item not found" led to a step that went straight back to creating the return. The engine fix below now stops it, and lint now names it.

## Fixes the study produced

1. **Duet `7345461` (from attempt 1):** Pilot can list and read uploaded documents (`list_documents`, `search_document`). A new agent is also saved the first time a test tool needs it, so it can be tested in the turn that builds it.
2. **Duet `237f95c` (from the rescore):** the engine stops a loop of system steps after `MAX_HOPS` with a clear error, where before it hung at full CPU. Lint names the retry step that causes it.
3. **Study tooling:**
   - three scorer bugs, all caught before any paid run;
   - cost metering for the scorer;
   - prices missing for two models (still assumed, see below).

## Limitations

- **The tool-reply mismatch above.** It is the main one.
- **A second analysis was tried and dropped.** It filled each reply's missing fields from the agent's own default reply. Some defaults are failure-shaped, so this reversed what cases meant (B1, B4). B4 then looped, and B5 never ran. Its partial results are in `results.json` under `second_analysis_not_used`, and are not used.
- **Small samples:** 40 to 80 conversations per version per brief.
- **Pilot's code changed once,** between attempt 1 (stopped, not scored, logs in `runs/attempt1/`) and attempt 2. Attempt 2 ran on one commit throughout.
- **The judge is a model.** The spot-check found it right on 9 of 25 verdicts and too strict on 2.
- **Cost:** $190.36 of a $200 cap. The owner raised the cap from $50, to $100, $160 and $200.
  - The judge (`gpt-6.1-sol`) and `gpt-6-luna` have no price in `prices.json`, so they are priced at an assumed $5 / $0.50 / $22.50 per million tokens (input / cached / output). They come to $110 of the total, so the true cost may differ.
  - A short rehearsal and a few minutes of an interrupted run went unmetered.
- **Interruptions:** a network drop slowed B1 and B2 for a few minutes. Both still finished within the hour.

## Resume sentence

Ran a pre-registered evaluation of an autonomous agent-building assistant (5 business briefs, 50 held-out cases, 560 judged conversations). It built working voice and chat agents unattended in under an hour each and raised its own test pass rates by 21 to 37 points, while gains on held-out tests were small (25.7% to 28.9%). The study found and fixed three platform bugs, including an engine infinite loop.

## Files

| Path | What |
|---|---|
| `briefs.json`, `knowledge/` | the briefs and their documents |
| `heldout/` | held-out cases and never rules, committed before any run |
| `agents/` | the five final agents |
| `runs/Bn/` | events, run, score and spot-check per brief |
| `runs/attempt1/` | attempt 1, not scored |
| `results.json`, `results.py` | every number above, and how it is built |
| `spotcheck_review.md` | the 25 conversations, judged |
| `LOG.md` | every decision, with times |
| `drive.py`, `serve.py`, `score.py`, `meter.py`, `knowledge_standin.py` | the study's tooling |
