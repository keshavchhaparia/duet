# Pilot study log

Decisions and events during the study, in order. Times are UTC.

- 2026-12-13 13:05: Pilot's code frozen at `dbf02d2`. Held-out sets committed at `ca4d51a` (amended once before any run to rename a pet in B5), failure modes at `76b2ede`, scorer at `4779aa6`.
- 2026-12-13 13:07: B1 started on a fresh database (seeded agents only), Pilot `openai:gpt-5.4`, effort medium (the defaults).
- 2026-12-13 13:13: Spend was about $2.40 in the first 6 minutes, so the $50 study cap would stop the study around B2 or B3. Owner's decision: keep the $50 cap and cap each brief at 1 hour of wall-clock time instead of 2.5 (`caps.json`). B1, already running under 2.5 hours, is stopped at its 1-hour mark so every brief has the same limit.
- Owner's decision: after the five gpt-5.4 runs, briefs that barely improved are run again with `openai:gpt-6.1-sol` as Pilot, and reported as a separate set, never in place of the first.
- 2026-12-13 13:16: Owner asked to run in parallel. B2 to B5 started together; B1 kept running. The $50 cap is shared, so all briefs stop together if it is reached.
- 2026-12-13 13:20: Owner raised the study cap to $100 and accepted 2 to 3 fix rounds per brief within the 1-hour cap. The drivers were restarted in resume mode (they now re-read caps.json on every check); Pilot's sessions were not interrupted, and the resumed drivers carry on from the last logged event.
- 2026-12-13 13:24: B1 finished on its own after 17 minutes (8 test rounds, 4 saved versions, no questions; its own tests 19/20 to 23/24). Finding: Pilot has no tool to list or link a document uploaded on the Documents page (an agent's knowledge base needs its quarry_kb_id, which only the person can set), so it wrote a placeholder knowledge base and said so. This is a gap in Pilot, not in the study's knowledge stand-in. Briefs B1 to B4 are affected.
- 2026-12-13 13:27: B5 finished after 11 minutes but saved the new agent only once, at the end of its turn (a new agent cannot be saved or run in the suite until then), so its first and final versions are the same and no before/after comparison is possible. With the document gap, the measurement is broken. Owner's decision: stop the run (B2, B3, B4 stopped now), fix Pilot first, then rerun all five briefs from scratch on the fixed commit. This first run is kept and reported as a pilot run, not scored.
