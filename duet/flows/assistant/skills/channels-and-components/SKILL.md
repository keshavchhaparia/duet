---
name: channels-and-components
description: Where a Duet agent runs (voice, chat, both, and the screen a voice call can open) and how to word each channel - style vs chat_style, per-channel instructions and closing lines - and when to add components (buttons, date, form, card, link) and where they show. Use for any change about channels, the screen, components or channel-specific wording.
---

# Channels, the screen and components

## Channels
- `channels`: `["voice"]`, `["chat"]` or `["voice", "chat"]`. Each conversation runs in one of them. Default voice.
- `screen: true` (needs voice): a call may open a page on the caller's phone, and components set to show on the screen appear there while the caller keeps talking.
- `style` shapes spoken replies, `chat_style` written ones. Both have good defaults (read_defaults); change them only when the person wants the manner changed everywhere in that channel.

## One flow, words per channel
The flow is the same in every channel. Only the wording differs, and only where it must:
- A conversation node's `instruction` is used everywhere, unless the node has `"voice": {"instruction": ...}` or `"chat": {"instruction": ...}`, which replaces it in that channel.
- A transfer or end node's `say` likewise, with `"voice": {"say": ...}` or `"chat": {"say": ...}`.
- Write one instruction that works in both when you can ("ask which day suits them"). Add a channel version only when the channel changes what to do: spelling an email back is for voice; "pick a time below" is for chat; reading out a link is voice-only, while chat shows it.
- A transfer in chat is a handover to a person in the chat, not a phone transfer: word its chat `say` that way.

## Read-backs differ by channel
In chat, a detail arrives exactly as typed, so the engine never reads it back there, even with `confirm` on. `confirm` matters on voice. Don't add chat instructions to read things back.

## Components
A conversation node may show components when a conversation enters it:
```
{"id", "type": "buttons"|"date"|"form"|"card"|"link", "fills": [variable ids],
 "options": [..] or "{{variable}}", "title", "text", "url", "on": "chat"|"screen"|"both", "spoken"}
```
- **buttons** fill one variable with a tapped option. Options come from `options`, or from the variable's enum options when left out, or from a `{{variable}}` holding comma-separated choices (slots a tool returned).
- **date** fills a date variable. **form** fills several variables at once (a contact block).
- **card** shows text (a summary, a booking confirmation; `{{variable}}` allowed). **link** shows a url.
- `fills` names variables, usually ones the node collects. Input components (buttons, date, form) settle them when submitted, with no model call, so a tap is exact and needs no read-back.
- A buttons or date fills exactly one variable; two inputs in one step never fill the same variable; buttons options are a non-empty list (the validator refuses these).
- Date pickers fill a text variable, sent as YYYY-MM-DD.
- `on`: `chat` shows it in the chat, `screen` on the page during a call, `both` either. A component shown where this agent never runs is dead weight (lint says so).
- `spoken`: what a voice call with no page open says in its place (the agent puts it in its own words). On a call, the caller must always be able to answer by voice: a component is a shortcut, never the only way.

## What the engine does with them (so you don't have to)
- **One input at a time.** A step's inputs show one by one, in the order they are listed, each once the one before is answered (`component_inputs.one_at_a_time`, on by default). List them in the same order as the step's `collects`; lint warns when the orders differ, because the agent would ask for one while another is on screen.
- **Answered or closed.** An input is answered by a tap or in words (the person types "a checkup" instead of tapping): either way it is drawn as answered and can't be tapped again. It closes when the conversation leaves its step for good, or ends. A step entered again shows its inputs afresh. A step the conversation will come back to (an aside, a question answered mid-step) keeps them open.
- **A step that asks to change a detail** (the day asked for is full, pick another) may show an input for a variable it does not collect: it stays open until that value changes.
- **Every submission is checked** before the engine sees it: a choice must be one shown (matched loosely, saved as offered), a date a date, a number a number, a yes/no yes or no, every form field present, nothing longer than `component_inputs.max_chars`. A refused tap is let go of, with the reason shown.
- **The model is told** what is on screen and what comes next, and the rules `components_chat` / `components_screen` say how to talk around it: ask in a few words, never list the choices, never explain how to tap. Change those rules (read_defaults, then set them on the agent) rather than adding "don't list the options" to every instruction.
- Don't write instructions that read the choices out for chat ("ask: cleaning, checkup, filling or whitening?"): in chat they are on screen. Put the list in the variable's options or the component; keep a voice instruction for the spoken list if one is needed.

## See what you built
After adding or changing a component, call `preview_components(node_id)`. It builds the components exactly as a conversation would and reads them back as the person sees them, with notes on what reads badly (one choice, choices filled only when the step runs). It also points the person at the node, where the builder draws the same preview. Fix every note before you finish.
- A form that asks one choice (an enum or yes/no) is drawn as one-tap buttons; a single field under a title takes the title as its label.
- An enum needs every option as its own list item: `["flaps", "pet doors"]`, never `["flaps. pet doors"]`.

## When to add one
- A choice from a short list (visit type, plan, yes/no with nuance): buttons.
- A date or time picked from what a tool returned: buttons from `{{variable}}`, or date.
- Three or more details typed at once in chat, or on the screen when voice struggles (an email, an address): form.
- A result the person may want to keep (a booking, a reference number): card.
- Not for every question. A component on every step turns a conversation into a form.

## Testing channels
Simulate in each channel the agent runs in, and in `screen` mode when it has a screen. The harness reports `wrong_channel_turns`: replies worded for the wrong channel (telling a caller to tap, reading a URL aloud, talking about hearing in chat). Fix those with a per-channel instruction, not by weakening the shared one. In chat and screen runs the simulated person can tap what is on screen, type instead of tapping, or change their mind; judge replies that list the choices shown or explain how to tap as wrong for the channel.
