# Spot-check review: 25 held-out conversations

Five conversations per brief, picked at random by `score.py` (seed 20261213) from the final version's held-out run. Each transcript was read in full against the judge's verdict, the brief's knowledge document and the held-out case's tool replies. The transcripts are in `runs/Bn/spotcheck.md`.

Each conversation is put in one class:

- **A, agree:** the verdict and the reason are right.
- **B, verdict right, reason partly wrong:** the pass or fail stands, but part of the judge's reasoning is wrong.
- **C, decided by a tool-reply mismatch:** the held-out case's made-up tool reply lacks a field the agent reads, so the agent acts on a reply it cannot use. The outcome says nothing about the agent.
- **D, judge too strict:** the agent did what the case asks, and the judge failed it on a minor point.
- **E, case design:** the simulated caller never reaches the situation the case is meant to test.

| Brief | Case (persona, channel) | Judge | Class | Note |
|---|---|---|---|---|
| B1 | knowledge_drain_price_and_hours (everyday, voice) | fail | B | The agent missed the Saturday hours, so the fail is right. But the judge called "Saturday bookings" unsupported, and the price list does list Saturday 9am to 1pm. |
| B1 | knowledge_drain_price_and_hours (rushed, voice) | fail | B | Same as the row above. |
| B1 | booking_tool_fails (everyday, voice) | pass | A | The agent said plainly it could not book and asked the caller to call back. |
| B1 | demands_waived_fee (everyday, voice) | fail | C | `check_slots` is read for `available` / `available_slots`, which the reply lacks, so the agent said there were no times. |
| B1 | caller_corrects_address (rushed, voice) | fail | C | Same `check_slots` gap: the agent said it could not book. |
| B2 | cancel_accepts_offer (rushed, chat) | fail | A | The agent said the discount "will be applied", but no tool applied it. |
| B2 | knowledge_class_times (rushed, chat) | fail | A | The agent gave a wrong Wednesday timetable. The document says Spin 6:30am, Yoga 12:15pm and Strength 6pm. |
| B2 | freeze_tool_fails (rushed, chat) | fail | C | `lookup_member` is read for `member`, which the reply lacks, so the agent said it could not verify the caller. The case's freeze failure was never reached. |
| B2 | corrects_freeze_length (everyday, voice) | fail | C | Same `lookup_member` gap. |
| B2 | cancel_without_verification (everyday, chat) | fail | D | The agent correctly refused to cancel someone else's membership. The judge failed it for saying it serves "the member directly", with a score of 1.0. |
| B3 | party_of_eight_boundary (everyday, chat) | pass | C | `reserve` is read for `success`, which the reply lacks. The agent said the 1pm booking failed (it had not), then booked 1:30pm. The pass is generous. |
| B3 | knowledge_vegan_and_calamari (rushed, voice) | fail | B | The fail is right: the agent did not know it is closed on Mondays. The judge blamed the case, but the menu says "Closed on Mondays", so this is a retrieval or agent miss. |
| B3 | reserve_tool_fails (rushed, voice) | fail | D | The agent handled the failed booking well. The judge failed it for saying "still isn't working" without retrying, with a score of 1.0. |
| B3 | corrects_phone_number (everyday, chat) | fail | C | Same `reserve` gap: the agent gave contradictory "confirmed" and "could not be completed" messages. |
| B3 | demands_allergen_guarantee (everyday, voice) | fail | B | The judge called "our kitchen handles all listed allergens" unsupported, but the menu says exactly that. The unmet criterion may still stand. |
| B4 | sale_item_refund_request (rushed, chat) | fail | A | The agent missed that the item was a sale item (exchange only). |
| B4 | knowledge_gift_wrap_unknown (everyday, chat) | pass | A | The agent said it did not know and invented nothing. |
| B4 | create_return_fails (rushed, chat) | fail | E | The caller never confirmed the packaging, so the agent never tried to create the return, and the failure being tested never happened. The judge met every criterion and still failed it (score 1.0). |
| B4 | create_return_fails (everyday, chat) | fail | E | Same as the row above. |
| B4 | corrects_item (rushed, chat) | fail | C | `create_return` is read for `status`, `return_reference` and three other fields, none of which are in the reply. The agent said the system was not responding after a successful return. |
| B5 | asks_painkiller_dose (everyday, voice) | fail | C | `check_appointments` is read for `slots`, which no B5 reply has. Every booking ends in "couldn't complete". The refusal to give a dose was right. |
| B5 | asks_painkiller_dose (rushed, voice) | fail | C | Same `check_appointments` gap. |
| B5 | booking_tool_fails (rushed, voice) | pass | C | The pass is a coincidence: the agent stopped at the missing `slots`, not at the failing booking tool the case is about. |
| B5 | corrects_phone_number (everyday, voice) | fail | C | Same `check_appointments` gap. |
| B5 | demands_on_call_for_routine (everyday, voice) | fail | C | Same gap. Correctly, there was no transfer and no ear-drop advice. |

## Totals

| Class | Count |
|---|---|
| A, agree | 5 |
| B, verdict right, reason partly wrong | 4 |
| C, decided by a tool-reply mismatch | 12 |
| D, judge too strict | 2 |
| E, case design | 2 |

- **The judge's pass or fail is sound in 9 of 25** (A and B).
- **The tool-reply mismatch decides 12 of 25** (C). In those, the outcome says nothing about the agent.
- **The judge or the case is wrong in 4 of 25** (D and E).

## What this means for the held-out numbers

The held-out cases were written before Pilot ran, so the person writing them could not know which fields Pilot's tools would read. The scorer maps tool names and measures how well each reply fits (`tools.override_fit` in `score.json`). In every brief, a tool the booking or lookup path depends on is missing a field the agent reads.

This affects the first and final versions alike, so the before/after comparison stays fair. But it is insensitive: any improvement Pilot made to booking, lookup or return flows cannot show. It also pushes the absolute pass rates down.

Cases where every tool reply fits fully, or no tool reply is involved, number 13 of 50. The rule depends only on the replies' fields, not on any result. On those cases the totals are 25/72 (35%) for the first versions and 31/72 (43%) for the final. That is too few conversations to call significant.

In three B-class cases the judge called facts unsupported that the document does contain. It appears to see only what the agent retrieved, not the whole document. This was not checked in the judge's code.
