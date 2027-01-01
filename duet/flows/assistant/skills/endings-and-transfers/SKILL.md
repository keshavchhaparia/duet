---
name: endings-and-transfers
description: How to design end and transfer nodes - fixed line vs prompted ending, destinations, and the words before a handover. Use when adding or changing how calls finish.
---

# Endings and transfers

## End node
- `say`: the closing.
- `say_type`:
  - **line** (default): `say` guides the model's own words, and code says `say` word for word if the model said nothing.
  - **prompt**: `say` is an instruction and the model writes the closing every time. Use it when the closing should reflect the call ("thank them for the details and repeat the booking time").
- Most agents need two endings:
  - a normal goodbye, after checking whether there is anything else;
  - a polite exit for calls that can't be helped (wrong number, out of scope).

- Never end the call the moment a job is done. A booking, a cancellation or a return leads to a step that says what was done and asks if there is anything else, and that step leads to the ending. People ask for two things at once ("cancel this one, and book me a follow-up"); an agent whose cancel step led to an end node said "I can help with both" and hung up after the first. No transitions back are needed for the second thing when it changes a detail the flow collects (what they want to do): the engine takes the call there. The linter names such endings.

- Write the second thing into that step, in the words `building-a-new-agent` gives. Left at "ask if there is anything else", an agent sent the late arrival, told the caller their lost fleece had been logged too, and sent nothing for it. Another asked about the second thing right there, in the step after the first job, and said "your request is in": that step has no system behind it. The second thing is only done when its own steps have run.

- Say what was booked, paid or cancelled in a set line with the details filled in ("You're booked for {{booked_day}} at {{booked_time}}. Your reference is {{booking_reference}}."), not in a prompt. Told to confirm in its own words, an agent once booked the table and only answered "I'll note the allergy": the caller never heard they had a booking.
- A call that stays open after a booking can change that booking, so plan for it. Mark the tool **changes** (or **ask_first**), say what the time depends on (**depends_on**: the day), and before the booking step check whether one was already made (its confirmation number exists): then ask whether to move that one or add another, or hand over. Without this, "no, make it Friday" was told it was booked when nothing had been sent, and another caller ended up with two appointments. A yes to cancelling depends on the booking it was about in the same way.

## Per channel
- In chat, a closing line is read, not heard: an end node's `chat` say can be one short written line. A transfer in chat hands the person to a human in the chat, so its `chat` say should say that, not "putting you through".
- See channels-and-components for `voice` and `chat` overrides.

## Transfer node
- `destination`: the number or address to transfer to. Use only what the person gave you.
- `say`: what the caller hears before being transferred. Tell them who they are going to and that it may take a moment.
- Collect what the person taking over needs before the transfer, but only if it doesn't delay an emergency. An emergency path collects the one or two critical details (the address), then transfers.

## Asking before a transfer
- When the caller should agree to be put through, the flow asks, not the model's judgement: a yes/no detail ("Shall I put you through?") collected by its own step, left by equation edges (`== yes` to the transfer, `== no` to a polite alternative).
- Don't leave for a transfer by a prompt condition such as "the caller said yes". The model takes a yes to anything (an email read-back, "is that right?") as that yes. Rebuilding a sales line's agent with prompt conditions, it transferred without asking in 9 of 20 test calls; the same agent with a yes/no detail did so once. The linter names such edges.
- A tool that must run before the transfer (find the account owner, check opening hours) is a function node on the way, never words in a condition ("the lookup has run"): the model cannot tell whether a tool ran.

## Before a handover
- The rule `before_handoff` makes the reply just before a transfer, an ending or a fixed line acknowledge the caller and say what happens next, without asking anything.
- Don't add "Is there anything else?" right before a transfer.

## Global endings
- A global node "caller wants to end the call", leading to an end node, lets callers leave politely from anywhere.
- Let that ending also cover someone who only wanted to know something, or wants to think it over. With only "says goodbye", a person asking a price was led step by step into a booking.
- A step where the caller picks what they want (cancel, freeze, book) needs a way from each choice to the others, for the caller who says "just cancel it" halfway. Make the first step of each choice global ("the member now wants to cancel instead"), or keep the choice in a detail that equation edges read: changing it then goes back by itself. Always make a safety step global: a smell of gas is often mentioned while a time is being picked.
- When a booking is refused because the time has just gone, lead to a step that offers the other times, not to an ending.
- A global node "caller asks for a person", leading to a transfer or a callback, should exist in almost every agent.
- Give people the flow was not made for somewhere to go too: a delivery, a bill, a supplier, a message for someone on the staff. They do not ask for "a person", so say it in the condition: "the caller asks for a person, or is calling about something other than an appointment (a delivery, a bill, a message for the staff)". Without it a delivery driver was kept on a vet's booking line and asked about their pet, 8 of 8 times; with it they were put through 8 of 8 times. Nothing to transfer to? Then an ending that says plainly what this line is for.
- When nobody can take over at all, say in the global prompt where a question the agent cannot answer should go ("the front desk at their club"), using only what the business gave. Without it a gym's caller got a made-up web page, 14 times over.
- A system step that hands over, books or sends needs its failure to lead somewhere else than its success. With one shared next step, "I've passed this to a person" is said when nobody was told.
- The agent cannot take a message or pass anything on by itself. If callers will want that, add a tool that sends it.
