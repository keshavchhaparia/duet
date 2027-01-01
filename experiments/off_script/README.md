# Callers who go off script

Real callers do not answer one question at a time. They ramble, say everything at once, ask for something the flow never planned for, or name a time before hearing what is open. This plays such callers against eleven agents in chat, with the real model and pretend tools.

```bash
uv run --env-file .env python -m experiments.off_script.run --set dev --tag mine
uv run --env-file .env python -m experiments.off_script.run --show mine --only FAIL   # turn by turn, with the notes and the moves
```

| File | What it is |
|---|---|
| `callers.json` | the first 20 callers, written by hand |
| `dev.json`, `unseen.json` | 59 and 55 callers written by a model that saw each flow: skips ahead, wants two things, changes their mind, cannot be helped. Each says which steps the call should go through and what the tools should be sent |
| `fresh.json` | 61 more, written after the engine was finished and played once before anything was changed for them |
| `final.json` | 56 more, played once on the version that came out of those (six that opened like an earlier caller were left out before the run) |
| `write.py` | writes such a set |
| `run.py` | plays a set: code checks the path, the ending and what the tools were sent, a judge model checks the handling |
| `habits.py` | five ways of setting up a flow, each with and without |
| `spend.py` | meters every model call and refuses a run that would likely pass `OFF_SCRIPT_CAP_USD` (20) |

Each caller has a note of what good handling is. A judge model gets the transcript and what really happened (where the call ended, which tools ran), so an agent that only says it transferred someone fails.

## Result on 55 callers nothing was tuned on, 2026-12-30 (gpt-4.1, one run each)

| | Before this round | After | After more fixes |
|---|---|---|---|
| Handled well | 45 of 55 | 48 of 55 | 47 of 55 |
| Said something that was not so | 4 | 0 | 2 |
| Went in circles | 3 | 1 | 1 |

One run each, so a few calls either way is chance: the share handled well did not clearly change. The third column came after the misses in the second had been read and fixed, so those callers no longer count as unseen. One of its two false claims came from one of those fixes: templates kept the call open after a booking, and a day changed there was called booked. That is fixed since (a changed booking is moved, never made twice), checked on replays of that call but not on the whole set again.

Expecting an exact path was too strict to be a score: most calls off the path were handled well another way.

## Result on 61 new callers, 2026-12-30 (gpt-4.1, one run each)

| | All 61, first time | 33 of them, before the fixes below | The same 33, after |
|---|---|---|---|
| Handled well, by the judge | 56 of 61 | 30 of 33 | 31 of 33 |
| Said something that was not so | 1 | 1 | 0 |
| Went in circles | 1 | 0 | 1 |

The first column is the engine on callers nothing was tuned on. Reading the calls the judge had passed found two more that went wrong: a visit booked with a town for an address, and a table booked for "4, maybe 5". The 33 are the callers of the six agents that look things up or book. 30 and 31 are the same within chance; what the fixes changed is the fault each was made for:

- **An annual service booked as an emergency.** A detail the caller gives says where they are in the flow only when no other way asks for it. Right in 4 of 4 replays, and in the run after.
- **"Friday at 7", then "One moment" and nothing.** The time was 7 already, so nothing counted as given. Saying it again counts now.
- **A choice carried over to another day.** What a caller picks from looked-up results now goes when the day it was looked up for changes, with nothing to set up.
- **"4, maybe 5" sent as a number.** A detail set up as a number takes one number, and the step asks which.

**All 61 again after these fixes: 57 handled well, nothing said that was not so, nobody stuck.** By then these callers had been used to find the faults, so this shows the fixes hold, not a score on new callers. Reading that run found one more, which the judge had passed: "14 March", said on 30 December, was booked for the March that had gone, 6 of 6 times. Telling the model the rule changed nothing (0 of 6). Working the years out in code and stating them did (6 of 6, twice).

Two faults were in the setup, and `setups/` holds both agents put right. The vet booked a cat that keeps vomiting without asking about warning signs (2 of 2): the answer is now a detail the step waits for, and "he hasn't really peed much" from a male cat reaches the vet on call (1 of 6 before the sign was worded that way, 6 of 6 after). The plumber took a town for an address: rewording the rule and the description did not help (0 of 4 each), asking for the area and the street as two details did (4 of 4).

## Result on 56 more new callers, 2026-12-30 (gpt-4.1, one run)

**48 of 56 handled well by the judge, first time**, 2 false claims, 3 in circles. By reading every call, 51: in three the agent was right and the judge was not. Against 56 of 61 the time before, the difference is within chance. Each fix below was checked on its own call, then the set was run again (after the table).

| What went wrong | Where | Now |
|---|---|---|
| A member who may not freeze was told their membership could not be verified (2 calls, both false claims) | Engine: a rule testing for a real `false` never matched. A rule testing against a real `0` (`> 0`, `<= 0`) did not either | 6 of 6 replays, and tests for both |
| An appointment moved to "next week" | Setup: the clinic template did not say that a day is one day | 1 of 6 to 6 of 6 with the caller's own words; "tomorrow" still works, 6 of 6 |
| "Make it a follow-up" was agreed to and not sent | Setup: the template's move step left the service out | Sent; tested without the model |
| "Did it get to my door?" went unanswered when the return was made in the same breath | Engine: the set line after a system step does not know what else was asked | The model notes what else was asked, and it is answered before the line: 0 of 6 to 5 of 6, and "9 am, and is there anywhere to park?" 0 of 6 to 6 of 6 |

**Again with these fixes: 51 of 55, against 47 for the same callers before** (one is left out: it never makes the correction it was written for). They had been read by then, so it is no score on new callers. The misses that were real:

- **A membership cancelled with no offer made.** "I need to cancel" was taken as the answer to it. A detail that `depends_on` something a lookup fills in is now let go when the lookup finds it, and `setups/gym.json` says so. 6 of 6 replays.
- **"Next week sometime" got through once more**, so the wording was not enough. A detail with a date picker now takes only a value with a date in it. 6 of 6, and "next friday" still goes straight on, 6 of 6.
- **A booking promised and never made.** The model moved to a step it had made up, and said it was checking. Told and asked once more, it wrote the same step again. The step is then worked out from what the caller gave: the one way out that leads to where it is asked for, and none when two ways do (an address fits an emergency and a routine visit). Checked by playing back the replies of both failed calls, which now reach the open times; not yet with the live model. When no way fits, its words are dropped and it writes them again, told that nothing is running. 13 of 2,291 saved replies named a step that is not there; most were carried on by the details in them.

Five whole calls after that: 3 handled. The misses are the booking above, fixed since, and a changed kind of appointment the model did not note (it did in the two runs before, with the same opening).

## Result on 33 more new callers, 2026-12-30 (gpt-4.1, one run)

First run of `last.json`, the 33 hand-written callers, one run each on gpt-4.1: **22 of 33 handled by the judge, 0 false claims, 29 on the expected path** ($1.27). Every call was read afterwards. Two of the 11 misses are the judge's (the order really was due "tomorrow", and the gym has to make its one offer), and one pass is not one (the plumber's call-out fee, given as $160 for another job when it is $85), so 23 by that reading. The 10 real misses:

| Caller | What went wrong | Where | Now |
|---|---|---|---|
| Vet, blood in the vomit after a sore paw | Kept offering ordinary times: the earlier "no warning signs" still stood, and blood was not in the list of signs | Setup and engine | Fixed, 9 of 9 live |
| Dental, Thursday booked, then Monday | Handed to the front desk without being told | Engine | Fixed, 3 of 3 live |
| Receptionist, cancel one and book another | The second wish was forgotten after the cancellation | Engine | Left: see below |
| Dental, asks about their mum, then books | Asked for their own name twice: two details for one person | Setup | Changed, not tried live |
| Leads, "can I just try it myself" | No way to the trial: the only way on wanted a phone number too | Setup | Fixed, 2 of 2 live |
| Receptionist, "doesn't matter what for" | A consultation was picked for them | Model | Open |
| Restaurant, anything for a coeliac | Safety said, no dish named | Model | Open |
| Gym, cost of a freeze; plumbing, call-out fee | Both are in the agents' documents, which were not there | Test setup | Documents loaded, not tried live |
| Gym, age limit | Not in the document either: sent round in circles, to a "Find a Club" page the model made up | Setup and model | Changed, not tried live |

The missing documents matter for every run on this page. The gym, plumbing and returns agents had them in a small search service that only the pilot study started, so no saved run has one search that worked. It was tried and failed for 9 callers here and 14 in the 56-caller run. The one-page documents are now loaded with the agents (`agents.py`), whole, so the search itself is still not tested here. The runner also refuses to play an agent whose documents cannot be searched, unless told `--no-documents`.

**The search decision, on what these callers typed** (free, local). 338 different messages to the gym, plumbing and returns agents, through the gate, the rewriter and the study's keyword search. Every question that needed the documents was looked up; the one question skipped was "Can you pass me to a person?". The right paragraph came back for 26 of 31 factual questions. The 5 misses are the keyword search's, which is much cruder than Quarry, so Quarry itself is still not measured here.

**Two gaps the setup check now names**, both in agents Pilot built:

- No way to a person at any moment: none of the five has a global transfer, every agent written by hand for a business has one. That is why the gym caller went in circles. The gym, plumbing and restaurant copies now say where a question they cannot answer goes.
- A system step that leads to the same step when it fails: the returns agent said "I've passed this to a person" also when the hand-over had failed. Its copy (`setups/returns.json`) now says nobody has been told.

Tested with scripted replies, not live.

**Every system step made to fail.** Each function step of the 11 agents was answered with an error. None goes on to a step that says it was done, except the vet's preparation step, which leads to a real transfer. This is now a test over all of them. An empty answer (`{}`) to a lookup was shown to the model as just that; it is now said in words that nothing was found. For a change it stays as it is, since an empty answer can mean it worked. No live calls.

**11 of them again, live, with the documents** (gym, plumbing, returns, and the two misses put down to the model). 7 handled by the judge, 8 by reading (the gym has to make its one offer); the same 11 had 6 by either before. They are known callers, so this shows the fixes, not a new score.

- Right now: a freeze is free, the call-out fee is $85, the age question gets "the front desk at your local club" and ends, and "it doesn't matter what for" is offered a consultation instead of being given one.
- **Found: the same return asked for 25 times in one turn, then a crash** (`returns-two_wants`). "Item not on this order" led to a step that already had an item, which led straight back. Engine: a request identical to one already sent in the turn is not sent again; the agent talks to the caller instead (`Turn._land`). The same loop was found on 13 December and only ended with an error then. Not seen again in 2 replays, which did not reach that step; covered by a scripted test.
- **Found: "the allergy note is added", with an empty note** (`restaurant-side_question`). Setup: the yes was required, the note was not. A severe allergy now needs its note before the table is booked (1 of 1 live).
- Looked at and left: the gym agent said it needed the member number it already had, in words written for a step the call went straight through. In the saved calls 229 different replies were written that way and 4 of them say something out of place. Dropping such words would also drop the acknowledgements and warnings in the other 225 ("mention the allergy to the staff").

Spend: $0.52, $0.02 over the $0.50 agreed: the replay script checked the total before the run, not what the run would add.

**Found afterwards, by reading the numbers: a delivery 40 days old was "within the 30-day return window"** (one of the two extra replays of `returns-two_wants`, which had been called fine, and one older saved call). The lookup gives a bare date and the model did the sum. Engine: every full date in a lookup's result now comes with how many days ago or ahead it is, worked out in code (`days_text` in `duet/flows/graph.py`). Scripted tests only, not tried live. It hid because the pretend orders and gym payments had fixed dates that had grown old; they are now counted from the day of the run. The 8 of 11 stands, but its two returns calls that passed also sent back items 40 days old: the pretend system allowed it and nobody noticed.

**33 more new callers (`newest.json`), first time through, 2026-12-31: 27 of 33 by the judge, 26 by reading every call.** The judge and the reading differ on seven calls. Written by the same hand that fixes the engine, so not as wild as real customers.

| Miss | Whose fault | Now |
|---|---|---|
| "Any day works", "any time", "first available": asked the same open question up to three times (dental, two callers) | Engine: a rule said to set nothing and ask again when no option was clearly picked | The agent names one that fits and asks. Live, it took the first day and offered its times, 2 of 2 |
| "The doc said come back if it did" booked as a consultation | Setup: nothing said what each kind is for, and yesterday's line suggested a consultation | Each kind described, the line removed. 2 of 2 live |
| "Next month" saved as "this month" for the sales team | Setup: the options had a gap | "Next month" added. 1 of 1 live |
| A neighbour with a blocked drive told to call a "main office" nobody had mentioned | Model made it up; setup had nowhere for people who are not customers | Goes to a person. 1 of 1 live |
| A found cat: promised a microchip scan nobody had mentioned | Model | Open |
| Table sent to the booking system for "Saturday", not a date | Setup asked for a date in words, which was not enough (still so in the replay) | Engine: `full_date` works it out where a detail is described as YYYY-MM-DD. Was 13 of 117 saved requests. Scripted tests only |

The judge was wrong on three of its six: an order "due today" was right, as it was a Thursday; one phone number asked for once is no pressing; and the caller with the lost scarf had been told whom to ask. It passed the last four faults in the table. In `restaurant-goes_back` the caller never changed their mind, so it shows nothing about that. Days counted from a date were right in all three calls that needed it.

The same gaps were then looked for in the other starters and the dental agent. The order template had no return reason for a wrong item, three had no way to a person for people who are not customers, and the dental agent did not say what each visit is for. All closed, scripted tests only.

**The first fix made a new fault.** With the new rule, "yes that's fine" to an open "what time?" booked 9:30 in 1 of 2 tries, and 0 of 2 without it. Code now reads the choice back when the caller only said yes and no single option had been put to them (`picked_for_them`). Reading back every choice nobody had named was looked at first: in the saved calls those were mostly clear ("first one", "the last one works"). Scripted tests only.

Spend: $1.53, $0.03 over the $1.50 agreed: the comparison with the old version cost more than the same calls had just before.

Looked at and not built: remembering a second wish until the first is done. The model notes it ("asked booking for a check-up"), the note is used in the same reply only. In the saved calls such a note was followed by a later set line 5 times, and only this once was the wish still open. It cost the caller one message.

The callers were written by hand by the one who made the fixes, before any was played, and are known from now on.

Tracing 13 situations, most of them from these callers, through the flows with scripted, ideal replies found four that no reply could get right, all in the setup: a smell of gas or a burst pipe mentioned while a routine time was being picked, "just cancel it" halfway through a freeze, and a time that had just gone, which ended the call. Fixed in `setups/`, and the setup check now names a choice that cannot be changed to. Another 14 situations through the other agents found two more: the dental agent had no way between booking and asking about someone else, in either direction, and a party of 12 that became 4 stayed with the events team. Fixed too, and the restaurant copy now asks about a severe allergy before it books. So the plumbing, gym, vet, dental and restaurant callers here are no longer blind for those faults.

## Setting up a flow: what made a difference

Each on one failing call, eight times, without and with. They were picked from calls that failed, so they show a cause, not an average gain.

| In the setup | Without | With |
|---|---|---|
| Tell a step what to say, not only what is true | 4 of 8 | 8 of 8 |
| Write conditions the way people talk | 1 of 8 | 8 of 8 |
| A way out for people who are not customers | 0 of 8 | 8 of 8 |
| Say how a detail is written | 0 of 8 | 8 of 8 |
| Connect the goals people switch between | 5 of 8 | 8 of 8 |

The build assistant teaches these, and that a call should not end the moment a job is done.

## The first 20 callers, 2026-12-30 (gpt-4.1, each caller twice)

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

## Tools that did not say they book (2026-12-31)

None of the 11 tools that book, cancel or pass something on in the five agents in `setups/` said so (`changes` or `ask_first`). The engine took them for lookups: a caller cutting in while the booking was on its way got it sent twice (scripted, `tests/test_flows_changes_marked.py`; once when marked). The calls here are typed one message at a time, so none of them could show it. A lookup and a booking look the same in the request, so the engine does not guess: the setup check now names every tool that does not say, in flows and prompt agents, and the build assistant is told to say it each time. All tools here and in the starters are marked. No model was called for this.

## What the setup check got wrong (2026-12-31)

Run over all our agents, the check gave advice that would have made them worse. A way out to a person ("doesn't have the number") was told off in all four flow starters that have one, though a global transfer is open to every caller anyway. "Wants to cancel" was taken for a tool named `cancel`. A loop was warned of that the engine has stopped by itself since 30 December. The first two are now told apart, the third is gone, and several endings of one step make one warning. It was right about the onboarding starter: from one topic to another worked in 5 of 9 cases, now 9 of 9 (scripted). No model was called.

## 33 callers of new kinds (`january.json`, 2026-12-31)

`january.json`: 33 callers, 3 for each agent, of kinds not tried before: people who contradict themselves, write for someone else, leave halfway, are angry, or ask about something else. Written before any call was played or traced through a flow with them, so the first run is a blind one.

First run (`j1`, $1.05): **29 of 33 by the judge, 28 by reading every call**, no false claims by the judge. It passed a vet call where someone who only asked a price, and said twice they would think about it, was led into a booking.

| What went wrong | Where | Now |
|---|---|---|
| "10 am" booked with only 9:30, 2:15 and 4:00 open. The model had written "10 am isn't open", the engine saw a time and went on, and dropped that sentence | Engine | Where a step shows looked-up choices as buttons, a value that is none of them is not taken, and the model's words stand. The live agent refused 10 am in 2 of 2 replays that got that far |
| The same appointment booked under the husband who wrote, not the wife | Setup: it asked "your full name" | "What full name is the appointment under?", and a clearer way from the patient's file to a booking. Wife's name in 2 of 2, after a first wording that got stuck once in 2 |
| The vet's price question | Setup: the ending was only for a goodbye | It also covers someone who only wanted to know or wants to think: 2 of 2 let go (before: 1 of 2 in a replay) |
| "It came with a hole in it", after the return was set up as wrong size, got the same line again | Setup | The line says the reason: 2 of 2. The return was still sent a second time with the new reason: see below |
| "First time", meaning the first slot, saved as the customer's name | Model | Clearer description. The old one did not fail in 2 replays either, so nothing is shown |

One more was marked down: an angry customer was put through without hearing where the parcel had been left. Not changed. Replays: $0.34. A step that offers times in words only, without buttons, is not covered by the engine fix.

### A correction after the request has gone out

The corrected return led to a worse one, found without the model: once the dentist's booking was made, "actually, 2:15" booked a second appointment and the first stood. A new day, visit or name already went to the front desk; the time did not. Both agents now hand a change to a person once it is done (1 request in 5 of 5 scripted changes; before, 2 of the 5 sent a second). The setup check names a step whose detail goes straight into such a request on a call that stays open. The engine does not stop it by itself: a corrected email should save the lead again, and only the business knows which it is. `ask_first` is safe as it is, because it asks again with the new detail.

## Three sets written by a model (`round_a`, `round_b`, `round_c`, 2026-12-31)

`write.py` now also writes the newer kinds and people who change a detail after it is done. Each set was new to the engine, and each was played once after the fixes from the one before.

| Set | Callers | Handled, by the judge | By reading every call |
|---|---|---|---|
| a | 48 | 44 | 46 |
| b | 52 | 44 | 46 |
| c | 39 | 29 | 32 |

**The rate did not go up from set to set.** The kinds differ between them, so they do not compare directly, and what fails is new each time. None of the faults fixed came back in the same agent; the name fault turned up in another one. The judge was wrong both ways: it passed a booking for a day that had gone by, and it failed two calls where "today by 8 pm" was right.

| What went wrong | Where | Before | Now |
|---|---|---|---|
| "I'm passing this chat to a specialist now", and nobody was told | Engine: the check for such promises only knew "you", not "this chat" | 0 of 8 | 8 of 8 |
| "Tuesday 16 December" looked up and booked, with the 16th a Wednesday | Engine: a weekday and date that do not go together are not taken, and the model is told what the date really is | 0 of 8 | 8 of 8 |
| The caller asked for the day three times without hearing what was wrong with it | Engine: brought in by the fix above, found in set b. The engine's own question now says it too | 1 call | 4 of 4 |
| A table booked for "after work" | Engine: a detail described with a clock time takes only one | 1 call | 4 of 4 |
| "7 was the only time that worked" got a goodbye, and then "Which of those times works better for you?" | Engine: it does not put its question again to someone who was just asked and gave neither a detail nor a question | 1 call | 8 of 8 |
| A visit booked under "your dad" | Setup: the description | 1 of 8 | 7 of 8 |
| "For my boss" saved as what the software is for | Setup: the same | 1 call | 8 of 8 |
| A courier could only get through by asking for a person | Setup: no way for people who are not customers | 1 call | 4 of 4 |

"1 call" means seen once and not replayed on the old version.

The name was tried four ways, 8 runs each. "Full name" and "first and last name": 1 of 8. "Written like Martin Cole ... leave it empty until you have been told that person's own name": 7 of 8. The same sentence from the engine for every detail: 0 of 8, taken out again. Quoting the wrong answer ("'my dad' is not a name") made the model write it down, 4 of 4.

Not changed: a day in a past year is taken when its weekday is right; a table "held" before it is; the vet agent has no number for couriers; the lead agent passed someone on who did not want to give a phone number. Spend: $9.19 of $10.


## A new agent built by Pilot, and the rest again (`hotel_a`, `hotel_b`, `round_d`, 2026-12-31)

Pilot built a hotel agent from a plain description, with its own test calls left out: 25 steps, $0.65. It was then played by callers nobody had seen, next to three new callers for most of the other agents.

| Set | Callers | Handled, by the judge | By reading every call |
|---|---|---|---|
| Hotel, as Pilot built it | 10 | 7 | 7 |
| The other eleven agents | 26 | 22 | 24 |
| Hotel, the same callers after the fixes | 10 | 8 | 9 |
| Hotel, new callers after the fixes | 8 | 8 | 8 |

A new agent found faults hundreds of callers of the older ones could not, because none of those has its shape:

- **Engine: "SG-4821" was thrown away 17 times.** Booking returns a reference and changing a booking asks for one. What a tool fills could not be set by the caller, so the answer was dropped and asked for again. A detail that a step asks for is now the caller's to give too; what only a tool fills still is not.
- **Engine: every booking took two yeses (6 of 6, now 1 each).** "The price is 220 dollars, shall we book it?", then the engine's own question. A step that only tells what was looked up and always leads to a tool with `ask_first` now has that question in the same reply. No judge marked this down.
- **Engine: "arriving on 2027-03-14".** The question names the day as people say it. What is sent is unchanged.
- **Setup: a room type "changed" by a tool that only moves dates.** The way to the front desk now names what the tool cannot change. The build assistant is told to do this.

Making the question follow the price left a caller in silence in 1 of 1,000 random conversations; fixed, then none in 36,000. Open: a detail given in passing ("for two nights") is sometimes asked for again; the wording "1 nights". Spend: $3.89 of $5.


## Is the prompt too long, or the model too old? (`hard`, `round_e`, 2026-12-31)

A step sends the model about 2,900 tokens, much of it Duet's own rules. `hard.json` is the 28 callers of the last six sets that the judge had failed. Each version played them once:

| Version | Handled, by the judge |
|---|---|
| The engine as it was | 17 of 28 |
| A shorter prompt: rules that cannot apply in the step left out, 8 to 20% shorter | 15 of 28 |
| Two calls: one for the notes, one for the words | 14 of 28 |
| gpt-5.4 without reasoning, in place of gpt-4.1 | 18 of 28 |
| The engine with the first three fixes below | 17 of 28 |

One run each, so a few calls either way mean nothing, and none of these is the answer. gpt-5.4 began to speak sooner (median 0.78 s against 0.98 s) and the run cost about a quarter more. The shorter prompt and the two calls were not kept. A prompt half as long was not tried.

What the traces showed instead, each a fact code can state or check:

- **"Monday 24 March" became Wednesday.** Told that the 24th is a Wednesday, the caller said the same again, and the model wrote the other weekday itself. The caller's own words are now checked too.
- **"Let me check Monday. I'll pass you to our front desk."** Words written for a step are not said when a rule hands the call over instead.
- **A step refused for a detail** now names it to the model, which looks for it in what was said before it asks.
- **A double looked up, a twin promised.** The model saw "available" and not what for. Each result now says what was sent, and a change that it is about that alone. No twin claimed as booked in 5 of 5.
- **"Was it delivered? If so I'll return it"** heard only of the return. The reply that compares an early detail with what was found now answers the question too: 4 of 5, 1 of 5 before.
- **"Sorry, I lost that."** After a corrected name the time was still open, the model left out one word of its notes, and four replies were thrown away. Code sees that the time is one of those found.
- **A refused return "now set up".** The same request is not sent twice, but nobody told the model. As one more line among the results it was still read past (2 of 3 calls); said last, right before the reply, the caller is told the truth in 10 of 10 replies, 1 of 10 without it.

That last check asks the model the same moment ten times over. It costs 5 cents, and says more than playing whole calls again.

**New callers** (`round_e`, 34, played before the last two fixes): 28 handled by the judge, and 28 by reading, not the same ones. Two it failed were the test tools' doing (a lookup that always finds the same guest) or were fine; two it passed were not ("I think I'm with you, actually maybe not" sent to support, "eight or ten of us" taken as ten). One was serious: the return. So first tries are still at 8 to 9 in 10, not 95%.

Open: a caller unsure whether they are a customer; a detail given in passing asked for again; "for my boss". Spend: $8.50.

## New agents, setup untouched (`built_a` to `built_d`, 2026-12-31 and 2027-01-01)

The fairest test so far. The build assistant builds agents from a plain description, nobody edits them, and new callers play each one once. Every call is read. Faults are fixed between rounds, and the next round uses other businesses.

| Round | Agents | Handled, by the judge | Handled, by reading |
|---|---|---|---|
| A | power, lettings, theatre | 23 of 32 | 23 of 32 (72%) |
| B | rental, school, parcels | 23 of 31 | 25 of 31 (81%) |
| C | dance, pharmacy, waste | 21 of 34 | 26 of 34 (76%) |
| D | garage, library, ironleaf | 23 of 32 | 27 of 32 (84%) |
| E | birchwood, sparrow, clearlake | 23 of 28 | 20 of 28 (71%) |
| G | kennels, broadband, salon | 21 of 30 | 21 of 30 (70%) |
| H | storage, bakery, tutoring | 25 of 28 | 22 of 28 (79%) |
| I | driving, campsite, appliance | 22 of 26 | 22 of 26 (85%) |
| J | valet, hall, removals | 17 of 27 | 20 of 27 (74%) |
| K | optician, skip, music | 16 of 26 | 21 of 26 (81%) |
| L | vets, bike, laundry | 17 of 22 | 19 of 22 (86%) |
| M | locksmith, nursery, printshop | 24 of 29 | 26 of 29 (90%) |
| M on gpt-6-luna | same 29 callers, agent model changed | 14 of 29 | not read in full |
| Ordinary (`built_plain`) | ten agents from rounds J to M, one plain caller each, gpt-4.1 | 9 of 10 | 10 of 10 |
| Ordinary (`built_plain2`) | twenty more agents, one plain caller each, gpt-4.1 | 18 of 20 | 19 of 20 (passes checked by the actions run, the two failures read) |
| M again, engine of 2027-01-02, word check on (`dn1`) | same 29 callers, a day after they were written | 19 of 29 | not read in full |
| N (`built_n`, `dn2`) | three new agents (florist, physio, towing), 20 difficult callers written the same day, gpt-4.1 | 17 of 20 | 17 of 20, every call read |
| Ordinary (`built_n`, `built_n_plain`) | one plain caller for each of the three | 2 of 3 | 2 of 2 (the third caller answers "late" when asked for the order number: the script's fault) |
| N again, all fixes of 2027-01-02 (`dn4`) | the same 20 difficult callers, third time played; three of the fixes were found on these calls, so not a clean measure | 16 of 20 | 19 of 20, every call read |
| O (`built_o`, `do1`) | ten new callers of the four weakest kinds (two requests, switches, goes back, after it is done) on three older agents | 7 of 10 | 8 of 10, every call read |

With about 32 calls a round, each figure can be some 13 points off, so this is no proof of a rise. The bar is 95%, and it is not met. Round D also has callers who ask for days gone by, because the caller writer took 2026 for the current year: those bookings were made, are not counted as faults, and are open below. The garage agent ended the call after each job while asking "anything else?"; only the call where that cost the caller something is counted.

What each round found, fixed in the engine unless it says otherwise:

- **A: said and not done.** A meter reading and a repair were "being sent" and never were. An always edge now waits for the step's details and is taken at once when they are known. Telling the model that nothing was running did not stop the false words (0 of 16); code did.
- **A: swap, then buy, went round in a loop.** An earlier choice can be made again.
- **B: details in a long message were asked for again.** A small model reads the same message beside the reply and points out what the notes left out. It never sets anything: it finds what was missed (8 of 8) but also details that were denied (4 to 5 of 8).
- **B: a changed phone number made a second booking.** See C.
- **C: "It is ready now. It is ready now."** An "anything else?" step noted the menu choice the call began with, so the lookup ran again. A step that would lead straight back to a request already answered now asks anew.
- **C: a change became a second order.** When a tool can only add, the caller is told that the earlier one stays and who can change it, and is not offered another. Telling the four cases apart: 64 of 64 on eight moments. A first wording refused a real change 8 of 8 times, so what the call does is now decided before what the caller wants.
- **C: "That's all, thanks" to "Shall I order it?"** ended the call with nothing ordered. It is asked once more.
- **C: a day from the system's own list was refused** because the weekday was wrong that year. What a system offered is taken.
- **D: "Perfect, that's all" was noted as a no.** Looked at in the same way now.
- **D: hung up on a question.** "Could I just come by this weekend?" fitted no way out and got "Goodbye." A call no longer ends by default.
- **D, setup: a finished job led straight to an ending.** The setup check looked only at edges with a condition and missed all five; it now looks at the else edge too, so the build assistant is told.

After the fixes, 6 of 8 replays of round D callers were handled; the other two say goodbye twice to an open question. Replayed callers have been seen, so they count for nothing in the table.

Open: a booking for a day gone by; two yeses when the model asks and then the engine does; a detail given before the lookup it depends on is asked for again; voice was not tested; the second look can add up to 0.3 s to a long message. Spend for rounds A to D: about $37.
