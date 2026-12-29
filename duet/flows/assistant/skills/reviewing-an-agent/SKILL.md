---
name: reviewing-an-agent
description: A checklist for auditing an existing agent ("what's missing", "is this good", "edge cases") - coverage of caller reasons, safety paths, details, routing, prompts, tools and tests - and how to report it. Use when asked to review, improve or find gaps.
---

# Reviewing an agent

Run `check` first. Lint findings and validator errors come first in the report.

## Checklist
**Paths**
- Is every main reason for calling handled? Is there a sensible path for "something else"?
- Does every path end in an end or transfer node?
- Is there a global node for asking for a person, ending the call, and an upset caller?
- What happens when each tool fails (the else edge)?
- Where does a caller go who is not a customer (a delivery, a bill, a message for the staff)?
- At each step where the caller decides something, what else might they want there, and is there a way to it?

**Details**
- Is every collected detail used by a transition, a tool or the person afterwards?
- Do names, emails, numbers and addresses have confirm on?
- Are known-before-the-call values start values, not questions?

**Routing**
- Are any prompt conditions overlapping or vague?
- Are there equations on unconfirmed details?
- Are there back transitions that corrections already handle?

**Prompts**
- Does the global prompt cover role, business, tone and hard rules, without long fact lists?
- Does each node instruction say only its own job?
- Are there scripted sentences that will sound robotic?

**Channels**
- Does every instruction read right in each channel the agent runs in? Is there a `voice` or `chat` version where one does not?
- Do components show where the agent runs (`on`), fill the right variables, and have a `spoken` fallback for voice?
- With a screen on, does any step actually use it?

**Knowledge**
- Is every fact the agent must state in a knowledge base attached where it's needed?

**Tests**
- Is there one per main path and per global node, plus difficult callers that fit this agent (see difficult-callers)?
- Do the tests check values, not just outcomes?

## Report
- Lead with the two or three issues that would most hurt real callers, each in one sentence with the node named.
- Then the rest, briefly.
- Offer to fix them: propose the changes only if asked, or if the person's request already included fixing.
- Point at the nodes with show_on_canvas.
