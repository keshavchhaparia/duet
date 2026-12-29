# Callers who go off script

Real callers do not answer one question at a time. They ramble, say everything at once, ask for something the flow never planned for, or name a time before hearing what is open. This plays 20 such callers against four agents, with the real model and pretend tools.

```bash
uv run --env-file .env python -m experiments.off_script.run --tag mine --runs 2
```

`callers.json` holds the callers and what good handling of each one is. A judge model gets the transcript and what really happened (where the call ended, which tools ran), so an agent that only says it transferred someone fails.

## Result, 2026-12-30 (gpt-4.1, each caller twice)

| | Before | After |
|---|---|---|
| Handled well | 28 of 40 | 38 of 40 |
| Said something was happening that was not | 6 | 0 |
| Went in circles or asked again | 10 | 1 |

"After" is the engine and the setup of two agents together: the dental agent got steps for looking up a patient, and the clinic template a way out for people who are not calling about an appointment. The callers were also used to find the problems, so this shows those are fixed, not how a new set would score. One judge model graded every call.

## What was wrong

- **"I'll put you through", and nothing happened.** The model said it and left the move out of its notes. Every reply now has to note whether the call stays or goes. On one such turn the move went from missing 16 of 16 times to present 16 of 16. A transfer still announced without its move is asked about once, instead of only being cut from the reply.
- **Details said at once were lost.** The model kept the first one. With two in the example and "write a set for every one of them", all of them are kept in 16 of 16 replies, from 4 of 16.
- **An answer given before its question was thrown away.** "Tuesday, the first time you have" led to "Which of those times works for you?" with no time ever said. It is now kept.
- **A time nobody checked was booked.** "Tuesday at 3 pm" was booked with 3 pm not open. When a step shows what was just looked up, the model must first say whether what the caller asked for fits. Told only to compare, it went ahead with the closed time 20 of 20 times. Made to answer yes or no, it was right in all 200 samples, for five ways of asking.
- **The greeting was said again** after a question answered on the side.
