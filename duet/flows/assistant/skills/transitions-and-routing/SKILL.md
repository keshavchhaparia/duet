---
name: transitions-and-routing
description: How to connect nodes - prompt vs equation conditions, else and always transitions, global nodes and go-back asides, logic splits, operators and ordering. Use when adding, changing or debugging any transition.
---

# Transitions and routing

## Kinds of transition
- **Prompt condition:** the model judges it from what the caller said. Use it on conversation nodes for intent:
  - write a short phrase describing the caller, such as "caller wants to book a visit" or "caller asks about an existing order";
  - write one intent per condition, and keep conditions mutually exclusive;
  - don't use "and/or" lists of different intents, and don't use instructions to the agent;
  - cover how people say it, not only the tidy form. "The problem is fixed and it works now" was missed 7 of 8 times when the caller said "it's better now"; "it works now, or it is better or good enough" was taken 8 of 8 times.
- **Connect the goals people switch between.** Someone cancelling may say "actually, can you just move me to the cheaper plan?". If the cancel step has no way to the plan change, the agent says it will do it and nothing happens. Look at each step where the caller decides something, and add a transition for the other thing they are likely to want there.
- **Equation condition:** code checks settled values. `rules` is a list of `[variable, op, value]`, with `match` set to `all` or `any`.
  - Operators: `==`, `!=`, `>`, `>=`, `<`, `<=`, `contains`, `not_contains`, `exists`, `not_exists`. `exists` and `not_exists` take no value.
  - Function, code, extract and logic-split nodes allow only equation conditions.
- **A step that collects details leaves by an equation on them**, such as `[["selected_time", "exists"]]`, not by a prompt condition that restates "the caller has chosen a time and all details are settled". Prompt conditions are for intent. The agent's model forgets to write `go` now and then, and when the way out is a prompt condition the call stalls while the agent keeps saying "let me book that". Where the caller must agree before a system step runs (booking, payment), make the agreement a detail too: a boolean variable such as `booking_approved` that the step collects, with `confirm` off, tested by the equation.
- **else_edge:** where to go when no condition holds. Required on function, code, extract and logic-split nodes. On a function node it is also the path when the tool fails.
- **always_edge:** go on after the caller's reply, whatever it is. Typical after a fixed greeting. On a node that collects details it waits until they are all settled, and is taken at once when they were given earlier.

## Order matters
- Code checks: always, then equations in order, then the prompt condition the model chose, then else. Put narrow conditions before broad ones.
- Global nodes are checked before a node's own transitions. A request for a person wins over a routine step.

## Changing their mind
A choice made as a detail with options, and left by equations on it (`[["reason", "==", "buy tickets"]]`), can be made again from any later step: the engine tells the model what else there is to choose, and setting it takes the call back and down the other way, with everything already given. Prompt transitions out of a menu do not get this, so prefer a choice detail for the menu that decides what the call is about.

## Global nodes
- Any node can be global, with a `global.condition` saying when it applies from anywhere ("caller asks to speak to a person", "caller wants to end the call", "caller is upset or complaining").
- Use globals instead of copying the same transition onto every node.
- **go_back_when** makes a global an aside. After it, the call returns to where it was: when the model says to go back, or by code once the caller gives or confirms a detail there. Use it for short detours (a question about opening hours mid-booking). Leave it empty when the global ends or redirects the call. If set, it needs text.
- Keep global conditions specific. "Caller has a question" would fire constantly.

Word a global condition the way callers behave, not as a count. "Asks for the second time" was missed when the caller answered a question and asked again in the same sentence. Say what they did, give an example in their words, and say that it applies even alongside an answer.

## Logic split
Routes on values alone with no speech (by plan, region, time of day). Equations only, plus else.

## Common mistakes
- Back transitions for corrections. They are not needed: the engine returns to the collecting node, and walks on from there through what is already known.
- Two prompt conditions that overlap, so the model guesses.
- An equation on a detail that needs confirming. It does not hold until confirmed, so the call takes else.
- A conversation node with no way out. The call stays there forever (lint finds it).
- Nodes nothing leads to (lint finds them).
