---
name: collecting-details
description: How to define variables (types, questions, confirmation, start values) and which node collects or checks them, so details are captured reliably and corrections work. Use when an agent asks the caller for anything.
---

# Collecting details

## Define each detail as a variable
- **id:** lower_snake_case, named for what it is (`email`, `service_address`, `preferred_time`).
- **description:** what counts as a valid value, in plain words. The model uses it to decide what to `set`.
  Show a right value ("written like Martin Cole"). Where people may answer beside the question, say when to leave it empty: "Leave it empty until you have been told that person's own name". Never quote a wrong value: "'my dad' is not a name" got "my dad" written down.
  A time of the clock needs an example in its description ("such as 6:30 pm"): the engine then takes no "after work" for it.
  Say how to write it whenever a tool or a rule reads it: "the caller's phone number, written as digits only (5550142)", "how many people, as a number (25)", "the time they picked, written as it was offered". Told only "the caller's phone number", the agent sent "oh seven triple eight..." to the booking system 8 of 8 times.
- **type:**
  - `text`;
  - `number`;
  - `boolean`;
  - `enum`, with `options` when the answer must be one of a few values (the job type, yes or no style choices with more than two answers).

  Routing on an enum is far more reliable than routing on free text.
- **question:** how to ask it, in a natural spoken way. Used when a reply forgets to ask.
- **confirm:** true for anything easy to mishear on a phone line and costly if wrong: names, emails, phone numbers, addresses, reference numbers, and full dates ("the 14th"). A confirmed detail is settled only after the caller says yes to the read-back.
  Leave it false for what cannot really be misheard: a weekday name, a yes/no, an option from a short list (species, visit type), a free-text reason, and a time the caller picked from slots the agent just offered. Every read-back costs the caller a turn; an agent that confirms everything turns a 7-turn booking into 15.
  In chat a typed detail arrives exactly as meant, so the engine reads nothing back there; `confirm` only changes voice conversations.
- **confirm_question:** optional. The default reads the value back and asks if it is right.
- **start_value:** for what is known before the call (the caller's number, an account id, a campaign). It is settled from the start and never asked for.

## Dates, days and times

- The agent only knows today's date if its prompt says so. Put `Today is {{current_time}}.` in the global prompt of any agent that books, schedules or talks about "today" or "tomorrow", and set the agent's `timezone` to the business's own (an IANA name like `America/Toronto`). Without it the model guesses a date, often in the wrong year.
- Let callers say days the way people do ("Friday", "next Tuesday", "the 14th") and have the agent work out the date from today. Never ask a caller for the year, and never make them restate a weekday as a date.
- Say in the description that it is one day: "'next week' or 'sometime in May' is not a day yet, so leave this empty and ask which day". Without it an appointment was moved to "next week".
- Store the form the tools need (say `2026-12-18`) and describe that in the variable's description, but read it back the way a person says it ("this Friday, the 18th"). The engine adds the variable's `confirm_question` when a reply skipped the read-back, filling `{value}` with the stored form, so for a date, time or any reformatted value write a `confirm_question` without `{value}`, such as "Is that the right day?". Otherwise callers hear "is it 2026-12-18?".

## An answer to something the agent says first

When a detail answers an offer or a warning the agent has to make first (a discount before cancelling), set its `depends_on` to something the lookup just before that step fills in, such as `member_id`. What the caller said earlier then does not count as the answer. Without it "I need to cancel" was taken for turning the discount down, and the membership was cancelled with no offer made.

## One fact, one variable

Don't add a second variable for something the agent can work out from the first, such as the weekday of a date or a "has emergency" flag that repeats what an edge condition already checks. Every variable is something the agent may ask the caller for, so a derived one gets asked as its own question ("Which day of the week did you mean?"). Put the rule in the condition or the tool instead.

The exception is a detail with a part the flow decides on. Ask for that part as its own detail: the area a business covers (`service_area`) beside the house number and street (`service_address`). With both in one address, a caller who said "my place in Fairhaven" passed the area check and was never asked for the street, 4 of 4 times, however the description was worded. As two details the street was asked for 4 of 4 times.

## Where details are collected
- A conversation node lists in `collects` the variables it is responsible for. Group related ones (name, phone, email) in one node. Don't spread one detail over several nodes.
- The model may still pick up a detail early, on another node, if the caller volunteers it. That is fine, and the collecting node then skips it.
- Use an **extract** node when the flow must have details settled before it routes (for example, before booking). It adds no model call. It follows its equations once the listed variables are settled, and its else transition otherwise.
- Corrections are automatic. If the caller fixes an earlier detail, the engine goes back to the node that collects it. No back transitions are needed.

## A question that must be asked is a detail

"Ask one follow-up before booking" in an instruction does not hold the call: the step leaves as soon as what it collects is there. A vet's agent told that booked a cat that kept vomiting without asking about warning signs. When the answer matters (safety, eligibility, consent):

- make it a variable (`warning_signs`, a boolean) with a `question`, and collect it in that step;
- wait for it in the way out, and give the answer that matters its own way (`warning_signs` is true: the vet on call);
- say in its description that it is set only from the caller's answer, or when they say it themselves.

The linter names a step that collects a detail and leaves without it.

## Details the system must check

When a code or function node checks a detail (a company email, an order number), collect it in one step, check it in the next, and only then read it back:

- Don't tell the collecting step to read it back. The check may reject it, and the caller has just heard it accepted.
- Have the check set a second detail with the accepted value, and mark that one `confirm`. The engine reads it back.
- The engine drops a sentence that repeats the detail before the check runs (`drop_unchecked_detail`). Fix the wording anyway: the setting is a safety net.

## An answer that is only true of what it was asked about
- "No warning signs", "yes, that address", "under warranty": each is about one problem, one order, one item. List that detail in its `depends_on`. When the caller names another one, the old answer goes and the question is asked again.

## What the options cover, and when a yes needs a detail
- In the description of a detail with options, say what each one is for ("a follow-up when they have been seen about this before"). Callers describe a problem, not an option.
- Leave no gap between options. With "this month" and "this quarter" only, next month was saved as this month.
- People book for a wife, a father, a tenant. Ask "What full name is the appointment under?", not "your name", and say in the description whose name it is. Asked for "your full name", a husband gave his, and his wife's checkup was booked under it.
- Show times or other choices a tool found as buttons with `"options": "{{available_slots}}"`: the engine then takes only one of those. Offered in words alone, a time that is not open can be taken.
- When a yes means something must be passed on (a severe allergy, a gate code), the way out needs the yes and that detail. With the yes alone, the booking goes through without it and the caller is told it was noted.

## Don't
- Don't collect what the flow does not use. Every extra question is friction.
- Don't make the agent confirm everything at the end in one long summary.
- Don't put the list of questions in the node instruction. The variables carry them.
- Don't ask for something a tool can look up from what the caller already gave.

## Tests for details
- Add at least one test where the caller corrects a detail after giving it, and one where they give several details in one breath.
- Put expected values in `expect.values` so the test checks what was stored, not just where the call ended.

## A detail they don't have
- A step that collects something someone may not have to hand, or may not want to give (a phone number, an order number), needs a way on without it: a transition to a person, or to a step that carries on without the detail. With only "has the detail" as the way out, a caller who says "I don't have it" can do nothing but hang up.
- Say in the condition that they still want what they called for. A caller who gives up is for the global ending.
