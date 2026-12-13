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

## Per channel
- In chat, a closing line is read, not heard: an end node's `chat` say can be one short written line. A transfer in chat hands the person to a human in the chat, so its `chat` say should say that, not "putting you through".
- See channels-and-components for `voice` and `chat` overrides.

## Transfer node
- `destination`: the number or address to transfer to. Use only what the person gave you.
- `say`: what the caller hears before being transferred. Tell them who they are going to and that it may take a moment.
- Collect what the person taking over needs before the transfer, but only if it doesn't delay an emergency. An emergency path collects the one or two critical details (the address), then transfers.

## Before a handover
- The rule `before_handoff` makes the reply just before a transfer, an ending or a fixed line acknowledge the caller and say what happens next, without asking anything.
- Don't add "Is there anything else?" right before a transfer.

## Global endings
- A global node "caller wants to end the call", leading to an end node, lets callers leave politely from anywhere.
- A global node "caller asks for a person", leading to a transfer or a callback, should exist in almost every agent.
