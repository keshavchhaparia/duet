# Duet

A platform for conversational agents that talk, type and show. One agent runs as a voice call, a web chat, or a voice call that opens a page on the caller's phone mid-call, all in one shared conversation.

<!-- VIDEO: replace with a 15 s GIF that links to the full call video -->
<p align="center">
  <a href="VIDEO_URL"><img src="docs/demo.gif" alt="A live support call: the agent opens a page on the caller's phone, the caller sends a photo, the agent reads the error code from it" width="900"></a>
  <br><sub>A live call between two AIs: Duet as the support agent, and Duet as the caller. Nothing is scripted or pre-recorded. <a href="VIDEO_URL">Full video</a></sub>
</p>

On a support call, some things are easier to show than to say: an error code, a set of steps, a photo of the screen. Duet starts as a normal voice call. When showing beats telling, the agent offers a link and a code, the caller opens it on their phone, and the page joins **the same conversation**. The agent keeps talking while it puts buttons, forms, cards and links on the page. The caller can type, tap or send a photo, and the agent sees all of it.

Every agent is a **flow**: a graph of steps, variables, tools and endings, drawn in a builder and versioned. The same flow runs in every channel, is built and edited with an AI assistant, and is tested by simulated callers before a person ever talks to it.

## What it does

| Area | What you get |
|---|---|
| **Agents as flows** | One agent document runs as voice, chat, or voice with a page. Steps collect details, call tools, run code, branch on values, hand off or end. Corrections ("actually it's the 14th") re-route the call. |
| **Components** | Buttons, date pickers, forms, cards and links, shown in the chat or on the caller's page, one input at a time. The engine checks every tap before the flow sees it. |
| **Knowledge** | Knowledge bases are indexed by Quarry, a companion retrieval service. Before a step that uses knowledge replies, a small gate decides whether the turn needs a new lookup, and a distilled rewriter turns the conversation into a search phrase. The whole lookup takes 70-140 ms. |
| **Builder** | A canvas to draw and edit flows, with versions and undo, starter templates, and a Knowledge page for uploading documents. |
| **Pilot, the build assistant** | Builds an agent from a brief or a pasted prompt, makes changes, writes test cases, runs them, reads the failures, fixes the agent and runs them again. A single request can keep this loop going for hours. |
| **Testing** | A harness plays LLM callers against an agent in every channel. A test suite adds test sets, personas, generated cases, judged scores, failure modes and run comparisons. The Talk drawer lets a person play the caller and save the conversation as a test. |
| **Website agents** | An agent can sit inside a web app. The app sends a summary of the page the person has open and reports what they do there ("project created"), and the flow moves on from it. |
| **Demo** | `/demo` plays a whole call between an AI caller and an agent, with the caller's phone and every lookup, tool call and timing beside it. |

## Why it's hard

- **About one second per reply.** A caller notices a gap of more than a second. Speech-to-text, the model and the voice already use most of it, so a knowledge lookup gets 100-200 ms.
- **Callers speak in fragments.** "Yes, the second one", "okay and then what": on its own, a turn is a bad search query. It needs the conversation behind it.
- **Speech-to-text changes what was said.** "E6" arrives as "e six", and a serial number read out digit by digit arrives as words. Anything that searches on it, or reads it back, has to get it exactly right.
- **A flow must not feel like a form.** Callers answer out of order, give three details at once, change their mind and ask side questions. The agent has to follow them while the flow still knows exactly where the call is and what has been settled.
- **Testing a conversation is not testing a function.** The same agent behaves differently each run, in each channel, with each kind of caller. Pass or fail has to come from many conversations, graded consistently.

## How it works

```mermaid
flowchart LR
    mic([Caller's voice]) -->|WebRTC| stt[Flux<br/>speech-to-text]
    stt --> turns[Turn-taking<br/>barge-in, backchannels]
    turns --> conv[(One conversation)]
    chat([Web chat]) -->|AG-UI| conv
    page([Page on the caller's phone]) -->|typed text, taps, photos| conv
    site([Host web app]) -->|page summary, app events| conv
    conv --> gate{Gate<br/>new lookup?}
    gate -->|yes| rw[Rewriter<br/>77M, on CPU] --> kb[(Knowledge base<br/>Quarry)]
    kb --> flow
    gate -->|no| flow[Flow engine<br/>step, model, tools]
    flow -->|speech| tts[Cartesia<br/>text-to-speech] -->|WebRTC| spk([Caller hears it])
    flow -->|text and components| chat
    flow -->|components| page
```

### The flow engine

A flow is a JSON document: variables (text, number, enum, yes/no), steps, edges, tools, knowledge bases, and per-channel rules. Steps are one of seven kinds: `conversation`, `function` (an HTTP tool), `code`, `extract`, `logic_split`, `transfer` and `end`. Edges are either equations over variables (`customer_type == "existing"`) or plain-language conditions the model decides. A step can be global ("the caller asks for a person"), reachable from anywhere.

Each reply is **one model request** for the current step. The prompt carries the step's instructions, what the call has settled so far, and where it can go next. The reply opens with a short bracket of notes, such as `[set name=Ana; go ask_visit]`, which code parses and applies **before a word is spoken**. That keeps the cost at one round trip per turn while the graph, not the model, stays the source of truth:

- **Values have a state.** A value is heard, then confirmed (said back and not corrected). A changed earlier value sends the call back to the step that collected it, so "actually we're existing customers" re-routes the whole call.
- **Side questions are asides.** A step can answer a question and return to where the call was, carrying anything the caller gave on the way.
- **Settled steps are walked through.** A caller who gives three details at once moves past three steps in one turn. Tool and code steps run as soon as their inputs are known.
- **Failures are explicit.** A tool that fails takes its own edge, and the model is told plainly that there is no result, so it cannot invent one.

One `FlowConversation` API (`start`, `send`, `submit`, `event`, `open_screen`) serves the voice call (inside a Pipecat pipeline), the chat (AG-UI over server-sent events, components as A2UI surfaces) and the simulator alike. What passes in a test is what runs in production.

### Knowledge lookup in 70-140 ms

Asking an LLM to decide when to search and what to search for costs a whole model round trip, which is seconds on a call. Duet does it with two small local models instead:

1. **The gate** (MiniLM-L6, int8, ~10 ms) scores whether this turn needs a *new* lookup. "Sorry, go on" and "yes please" don't; "it's showing E6 now" does. Below the bar, the previous lookup stays in context.
2. **The rewriter** (flan-t5-small, 77M parameters, int8, ~20-40 ms) turns the conversation into a short search phrase, and the caller's own words are appended. It was distilled from a large model's rewrites, with training targets chosen by whether they actually retrieved the right passage, not by how they read.
3. **Numbers are handled by code, not models.** Spoken numbers become digits before either model sees them, and any number the rewriter changed is dropped and the caller's own put back.

The lookup runs between the caller's turn and the model request, inside a fixed budget. The agent can still search on its own if it needs more.

### Pilot, the build assistant

Pilot is an agent with tools over the flow document (read, propose changes, validate, simulate), the test suite (write cases, run them, read failed conversations) and the workspace (open or create agents), plus a library of skills on how the engine works and how to debug a conversation. It never writes the document directly: it proposes operations, a validator checks them, and the draft is saved as a new version the person can undo.

It is built for long loops. A turn is driven in stretches and carries on from its last saved step past any step cap, model rate limits and failing tools are waited out and retried, and its conversation is checkpointed to disk so a server restart loses nothing. A test run first saves its pending fixes, so each rerun tests them.

### Testing and evaluation

- **Simulated callers** play a script in a persona (urgent, rambling, terse, correcting themselves) in each channel. In chat they type and tap; on a call with a page they only learn about the page when the agent mentions it; in a web app they can do things on the site. Their prompts give the channel first and the script second, because a caller written the other way round filled a whole form instead of making the correction its script asked for.
- **Code checks** grade what the engine recorded: the outcome reached, the values settled, the turns taken.
- **LLM judges** grade what code can't: whether the agent used the caller's latest values, whether it ignored anything, whether each success criterion was met, and whether any failure mode happened (inventing a fact, claiming an action that never ran). The judge sees the transcript, the steps taken, every tool call and the agent's own instructions, so "unsupported" means unsupported by what the agent was given.
- **Every failure names a cause**: the agent, the simulated caller, or the test case itself. Bad cases show up as bad cases instead of agent failures.
- Runs are stored and compared conversation by conversation, so a prompt change shows exactly which cases it fixed and which it broke.

## Measured results

From live calls, simulated conversations and held-out evaluation sets.

| What | Result |
|---|---|
| Knowledge lookup per turn, end to end | **70-140 ms**: gate 4-10 ms, rewriter 14-42 ms, search 69-99 ms |
| Gate vs hosted LLMs on 836 fresh simulated turns across 3 businesses | AUC **0.968** vs 0.915-0.929, missed lookups **3.9%** vs 10.9-57.8%, at ~10 ms vs ~800 ms |
| Rewriter vs hosted LLMs (rewrite plus the caller's words) | helpful passage in the top 3 on **0.852** of turns vs 0.852-0.867, p95 **47 ms** vs 1.2-1.5 s |
| Barge-in | the agent goes quiet **248 ms** after a real interruption. Backchannels ("okay", "mhm") and the agent's own echo don't cut it off |
| Reply length after the speaking-style rules | **38.5 → 23.8** words per reply |
| Spoken numbers reaching the search exactly | **20% → 100%** |

How the comparisons were run:

- **The gate** was scored against labels from two LLM judges, which agreed on 93.5% of turns. The hosted LLMs were asked the plain question, with P(yes) read from their log-probabilities.
- **Passage helpfulness** was judged per passage and cached, so every rewriter's results were judged identically.
- **Head to head**, wherever two rewriters retrieved different passages, a judge compared them twice with the sides swapped. A side won only if both orders agreed.

The rewriter is level with hosted LLMs overall. It wins clearly in domains like those it was trained on and loses where the guide's vocabulary is unfamiliar. Generalising to unseen domains is the open problem.

## Engineering decisions

- **Every agent is a flow.** One engine runs voice, chat and voice with a page, so an agent is built, versioned and tested once. Duet's first agents were single prompts; they were retired once flows could do everything they did.
- **One model request per turn, with notes.** Routing and value-filling ride along in the same reply as the spoken answer. A separate routing call would double latency; letting the model hold state would lose the guarantees.
- **One agent, and the page is a surface, not a second agent.** Two agents would need to keep each other in sync. One conversation means the agent always knows what the caller just typed, tapped or sent.
- **Components are checked by the engine, one input at a time.** A tap is validated against what was actually shown, so a stale or forged answer can't move the call.
- **Single-shot prefetch over agentic lookup.** A tool call costs a whole extra model round trip. Looking up before the model starts costs 70-140 ms.
- **Replies are spoken by default, even when the caller types.** People talk and type a detail on the side, like an order number or an email, and still expect a spoken answer. Steps and details that are easier to read go to the page as well.
- **Deterministic number handling instead of retraining.** A 77M model miscounts repeated digits ("four four", "double five"), and even the LLM missed "double". Two plain steps fixed every rewriter at once.
- **Simulated callers run through the real engine.** Voice is simulated as text, but every other part (the engine, components, tools, app events) is the production path.
- **The demo caller is Duet too.** An AI caller has no phone of its own, so it runs on Duet: its page opens the link, types the code it hears and sends a photo, through the same page a real caller would use.

## Known limits

- **Agents still state things they were never given.** It is the most common failure the judges find: a price, a refund step, where a button sits on a screen. The tests catch it; the prompts are being hardened against it.
- **Simulated voice is text.** The harness skips speech-to-text and audio. Mis-heard words are covered by targeted tests, not by the simulator.
- **Callers and judges are LLMs.** Treat differences of a point or two as noise.
- **Code-like screenshots.** About 1 time in 5 the agent misreads a code in a photo of a screen.
- **Echo detection covers only the current reply**, and calls were tested on browser audio, not a phone line.

## Quick start

```bash
uv sync --extra assistant      # the extra adds Pilot
cp .env.example .env           # add OPENAI_API_KEY, DEEPGRAM_API_KEY, CARTESIA_API_KEY
uv run python -m duet.server   # http://localhost:7870
uv run pytest -q
```

| Page | What it is |
|---|---|
| `/` | The builder: Agents (each a flow on a canvas, with its tests) and Knowledge base. Pilot opens from the left rail or Ctrl/Cmd+J |
| `/call?flow=<id>` | Call an agent |
| `/flows-chat?agent=<id>` | Chat with an agent |
| `/demo` | A whole simulated call with its timings and lookups |
| `/api/conversations` | Past conversations, turn by turn |

Run the harness from a shell:

```bash
uv run --env-file .env python -m duet.flows.harness run <agent> --modes voice,chat,screen --runs 2
```

Every setting and its default is in `.env.example`. The knowledge base runs on Quarry (`DUET_QUARRY_URL`, `DUET_QUARRY_TOKEN`). The gate and rewriter weights are not in this repository: without them, set `DUET_KB_PREFETCH=off`, and a lookup searches the caller's own words.

## Repository layout

| Path | What |
|---|---|
| `duet/flows/` | The flow engine (`graph.py`, `graph_turn.py`, `flow_config.py`), the conversation API, components, chat (AG-UI), the agent store and the builder's API |
| `duet/flows/voice/` | The flow engine inside a Pipecat voice call |
| `duet/flows/assistant/` | Pilot: tools, prompt, skills, the long-turn runner |
| `duet/flows/harness/` | Simulated callers, the conversation loop, code checks and judges |
| `duet/flows/suite/` | Test sets, case generation, personas, grading, runs and comparisons |
| `duet/knowledge/` | The Quarry client, the gate and rewriter, and the prefetch |
| `duet/` | The server, turn-taking, call sessions, pairing codes and the companion page hub |
| `ui/` | The React chat window (CopilotKit over AG-UI), built into `web/vendor/` |
| `web/` | The builder, call, chat, companion and demo pages |
| `experiments/` | The seed agents and the query-side training and evaluation code |


## Rights

© 2026 Keshav Chhaparia. All rights reserved. This code is shared publicly for review only. No permission is granted to use, copy, modify, or distribute it.
