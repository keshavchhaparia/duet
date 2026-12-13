# ui

Duet's chat window and chat components in React, built into committed files so the server needs no Node:

- `web/vendor/duet-chat.js`: the chat window, CopilotKit's `CopilotChat` speaking AG-UI straight to Duet
  (no CopilotKit runtime: Duet's server keeps the conversation), with Duet's components drawn under the
  replies. `mountChat(host, {agentId, onState, onError, labels})` for the flow chat page
  (`web/flows-chat.js`, `/api/flows/run`), or `mountChat(host, {connect})` for a session of another kind
  (the builder's Talk drawer, `/suite/play/{id}/run`). `mountCall(host, {socket, ...})` is the same window
  fed by a live call's socket (`web/companion.html`).
- `web/vendor/duet-ui.js`: the components alone, for pages that draw them outside a conversation (the
  builder's preview), through `web/flows-components.js`.

The server sends each component's `view` (`duet/flows/a2ui.py` `view()`): labels as they read, links
already checked. The components only draw it and send back `{variable: value}`; the server checks every
value (`duet/flows/components.py`).

| File | What |
|---|---|
| `src/chat.tsx` | `mountChat`: a Duet session, an `HttpAgent` on `/api/flows/run`, taps sent as `forwardedProps.a2uiAction` |
| `src/call.tsx` | `mountCall`: a `CallAgent` that sends typed text and taps on the call's socket and shows what the call sends |
| `src/call-messages.ts` | what a call's window shows, kept by key from the socket's events (no imports: tested under node) |
| `src/chat.css` | the chat window's theme from the page's tokens; hides edit, regenerate and attach |
| `scripts/build-chat.mjs` | builds `duet-chat.js`; swaps CopilotKit's optional extras (code highlighting, diagrams, maths, maps, its inspector) for empty modules, 17 MB to 2.8 MB |
| `src/index.tsx` | `draw(host, view, {submit, busy})` and `forget(host)`; one shadow root per host |
| `src/components/choices.tsx` | buttons: quick replies, or a list when there are many or long options |
| `src/components/date.tsx` | the next days as tiles, or any date |
| `src/components/form.tsx` | fields, segmented choices or a select, one Send; answered as a summary |
| `src/components/show.tsx` | a card of text, a link card |
| `src/components/ui.tsx` | Button, Input, Card, Chosen |
| `src/styles.css` | Tailwind, and the page's colour tokens mapped to the components' names (`--duet-accent` first, inside the chat) |
| `src/lib.ts` | `cn`, and the layout limits (quick replies, days ahead) |

Rebuild after changing anything here (Node 18 or newer):

    cd ui && npm ci && npm run build

`npm run typecheck` checks the types. `package-lock.json` pins every version; `node_modules/` and
`dist/` are not committed.

| Package | License |
|---|---|
| react, react-dom, scheduler | MIT |
| lucide-react | ISC |
| clsx, tailwind-merge | MIT |
| @copilotkit/react-core and its @copilotkit packages, @ag-ui/client | MIT |
| zod, marked, radix-ui, parse5, phoenix | MIT |
| streamdown, @a2ui/web_core | Apache-2.0 |
| tailwindcss, esbuild (build only) | MIT |

The chat bundle is about 770 KB gzipped, most of it CopilotKit's own client.
