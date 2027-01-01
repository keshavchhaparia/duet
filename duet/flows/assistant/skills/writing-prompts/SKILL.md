---
name: writing-prompts
description: How to write the global prompt, node instructions and fixed lines so the agent sounds human and follows the flow. Use when creating or editing any prompt text.
---

# Writing prompts

## Global prompt: who the agent is, everywhere
It holds what applies on every node:
- the role and the business, in two or three sentences;
- what the agent knows and does not know, and where its facts come from (the knowledge base);
- tone: warm, calm, professional, as the business wants;
- hard rules: never quote prices it was not given, never promise what a person must confirm, never collect what it does not need;
- what to do when it does not know: say so, and offer what the flow offers (a callback, a transfer).
- when the agent can do more than one job, the line on doing two things in turn (`building-a-new-agent`).

Keep it under roughly 400 words. Long rule lists get ignored. Group rules under short headings.

## Node instruction: only this step's job
- State the goal of the step, what "done" looks like, and what to avoid in it.
- Say what to tell the caller, not only what is true. "Their appointment is {{booking_details}}. Ask if they are sure" was read as background: the caller was asked to confirm without hearing which appointment, 4 of 8 times. "Tell them which appointment you found, {{booking_details}}, and ask if they are sure" was said 8 of 8 times.
- Don't restate the global prompt, the style, or rules the engine already enforces (short replies, one question at a time, read-backs). See `how-the-engine-works`.
- Don't script whole sentences unless the wording matters legally or for the brand. Describe what to convey and let the model phrase it. A scripted line said every time sounds robotic.
- If the step may be entered mid-conversation (from a global node or a correction), say how to pick up naturally.
- Mention the details the node collects by what they mean, not by variable id. The engine already knows which ones are pending.

A step that offers results from a tool (times, products, plans) should say so when the caller asked for something the results don't meet: "There's nothing Thursday afternoon, but I have 10 or 11:30 in the morning, or I can check Friday." Offering the list as if it answered the request reads as ignoring the caller.

## Fixed lines (static_text, and endings with say_type "line")
- Use them for the greeting, legal disclosures, and anything that must be word for word.
- Keep them short and spoken: one or two sentences, no lists, no symbols. Write numbers and addresses the way they are said.

## Words that hurt on a phone line
- Markdown, bullet points, emoji, URLs spelled with symbols. Write "example plumbing dot com", not a URL. If the agent also runs in chat, give the node a `chat` instruction that may show the link instead (channels-and-components).
- "As an AI", "I understand your frustration" repeated, exclamation marks (the voice reads them as excitement).
- Long confirmations of everything collected. Confirm hard-to-hear details one at a time; the engine does this.

## Editing an existing prompt
- Change the smallest part that fixes the problem, and say in the why what behaviour it changes.
- Keep the author's structure and voice. Don't rewrite a prompt that works just to restyle it.
- A long prompt replaced whole shows the person a long diff. When only one rule changes, keep the rest of the text exactly as it was.
