---
name: websites-and-app-events
description: How an agent is embedded in a website - sites, keys, allowed origins and the script tag - how the agent sees the page and points at things on it, and app events, the moments the website reports (a signup finished, a step done) that move the flow on. Use for onboarding guides, in-product helpers, or any agent that lives on someone's website.
---

# Websites and app events

## Embedding
An agent runs on a website through one script tag. Each website is a site with its own key and the origins allowed to use it.
- list_websites shows the agent's sites and their tags. add_website(title, origins) creates one; give only origins the person gave you, as `https://host` or `http://localhost:port`, no path.
- The tag's `{DUET_URL}` is where Duet runs. The Website panel in the builder shows the same tag with the address filled in.
- On the page, the person can chat, or talk (a voice call in the panel). Both run the same flow.

## The page
While embedded, the agent gets a short summary of the page the person has open: its title, headings, the buttons and fields on it. The rules `beside_screen`, `point_at_screen` and `screen_grounding` (read_defaults) tell it to answer about what is there, never claim to see what is not, and point the way ("the blue Create project button at the top") rather than click for the person. Write node instructions the same way: name the button or field to use, and what comes next. When the person moves to another page, the agent sees the new one.

## App events
The website can report what the person did: `duet.event("project_created")`. Declare each event the flow uses in the agent's `events` list:
```
"events": [{"id": "project_created", "description": "The person created their first project", "sets": {"has_project": "yes"}}]
```
- `id` is what the website sends; `description` is what the agent is told happened; `sets` stores values (the website may send more), so the flow can branch on them with ordinary transitions.
- Use events for the steps of a guide: each step waits for its event and moves on when it arrives, instead of asking "have you done it yet?".
- Lines starting "App event:" are not the person talking (rule `app_events`); the agent acknowledges the step briefly and goes on.
- After adding events, tell the person the exact `duet.event(...)` lines to add to their website, and where.

## Building a guide
1. One step per thing the person must do, in the order the product needs it.
2. Each step: say what to do and where it is on the page, then wait for its event (an edge on the value the event sets). Allow questions in between.
3. A step the person skips or gets stuck on: offer help, and a way to come back later.
4. End when the last event arrives.
The onboarding guide template in New agent is a worked example of this shape.
