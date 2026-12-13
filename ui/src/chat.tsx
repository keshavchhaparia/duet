/*! web/vendor/duet-chat.js: Duet's chat window, CopilotKit's CopilotChat (MIT) talking AG-UI straight to
    Duet's /api/flows/run, with Duet's own components (src/components). Licenses of the bundled packages
    are at the end of the file; versions and the rebuild command are in ui/README.md. */

// One chat per host element, drawn in the element's shadow root:
//
//   const chat = await mountChat(host, {agentId, api, onState})
//   chat.restart()          a new conversation with the same agent
//   chat.end()              close the input: the person ended it here
//   chat.unmount()
//
// Duet's server keeps the conversation, so CopilotKit is used without its runtime: an HttpAgent posts each
// run with the session as its threadId, by default to the web chat's /api/flows/run (chat_api.py). A page
// with its own kind of session passes ``connect``, e.g. the builder's Talk drawer (suite_api.py's
// /suite/play/{id}/run). A component's answer goes back as forwardedProps.a2uiAction (agui.py). The first
// run carries nothing: the server answers with the opening, or with the conversation so far.

import * as React from "react";
import { createRoot, type Root } from "react-dom/client";
import { CopilotChat, CopilotKitProvider, HttpAgent, useCopilotKit } from "@copilotkit/react-core/v2";
import type { AbstractAgent } from "@ag-ui/client";
import copilotCss from "@copilotkit/react-core/v2/styles.css";
import chatCss from "./chat.css";
import { z } from "zod";
import { draw, forget } from "./index";
import type { View } from "./types";

export const AGENT = "duet";
const ACTIVITY_TYPE = "a2ui-surface";   // chat_api.py: every component arrives as this activity
const SUBMIT = "submit";                // a2ui.SUBMIT

export type FlowState = { node?: string; values?: Record<string, unknown>; path?: string[]; ended?: boolean };
export type Session = { threadId: string; url: string };   // where its runs go
type Options = {
  agentId?: string;
  api?: string;                              // where chat_api.py is mounted
  connect?: () => Promise<Session>;          // a new session of another kind; agentId and api are then unused
  onState?: (s: FlowState) => void;          // every STATE_SNAPSHOT: the page's Flow state panel
  onError?: (message: string) => void;       // a run or a session start that failed
  labels?: Record<string, string>;           // CopilotChat's labels, e.g. chatInputPlaceholder
};

// A component under a reply: drawn by Duet's components in their own shadow root, answered through
// the same agent so the reply streams into this chat.
function Component({ content, agent }: { content: { view?: View }; agent: AbstractAgent | undefined }) {
  const { copilotkit } = useCopilotKit();
  const ref = React.useRef<HTMLDivElement>(null);
  const [busy, setBusy] = React.useState(false);
  const view = content.view;
  React.useEffect(() => {
    const host = ref.current;
    if (!host || !view || !agent) return;
    const submit = (context: Record<string, string>) => {
      setBusy(true);
      const userAction = { name: SUBMIT, surfaceId: view.surface, sourceComponentId: view.id, timestamp: new Date().toISOString(), context };
      copilotkit.runAgent({ agent, forwardedProps: { a2uiAction: { userAction } } }).finally(() => setBusy(false));
    };
    draw(host, view, { submit, busy });
  }, [view, agent, busy, copilotkit]);
  React.useEffect(() => () => { if (ref.current) forget(ref.current); }, []);
  return <div ref={ref} className="duet-component" data-kind={view?.kind} />;
}

// The agent speaks first: one run with nothing in it, once.
function Opening({ agent }: { agent: AbstractAgent }) {
  const { copilotkit } = useCopilotKit();
  const started = React.useRef(false);
  React.useEffect(() => {
    if (started.current) return;
    started.current = true;
    copilotkit.runAgent({ agent });
  }, [agent, copilotkit]);
  return null;
}

export type Renderer = { activityType: string; content: z.ZodTypeAny; render: (p: { content: any; agent: unknown }) => React.ReactElement };
type ChatProps = {
  agent: AbstractAgent; sessionId: string; labels?: Record<string, string>; onError?: (m: string) => void;
  renderers?: Renderer[];   // more activity types than Duet's components
  opening?: boolean;        // run once with nothing in it when it mounts (default true)
};

/** CopilotChat on one agent, with Duet's components drawn for every a2ui-surface activity. */
export function Chat({ agent, sessionId, labels, onError, renderers: more = [], opening = true }: ChatProps) {
  const renderers = React.useMemo(() => [{
    activityType: ACTIVITY_TYPE,
    content: z.any(),
    render: ({ content, agent: a }: { content: { view?: View }; agent: unknown }) => <Component content={content} agent={a as AbstractAgent} />,
  }, ...more], [more]);
  return (
    <CopilotKitProvider selfManagedAgents={{ [AGENT]: agent }} agentId={AGENT} renderActivityMessages={renderers}
      showDevConsole={false} enableInspector={false} onError={({ error }) => onError?.(error.message)}>
      {opening ? <Opening agent={agent} /> : null}
      <CopilotChat agentId={AGENT} threadId={sessionId} labels={labels} />
    </CopilotKitProvider>
  );
}

async function chatSession(api: string, agentId: string): Promise<Session> {
  const r = await fetch(`${api}/sessions`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ agent_id: agentId }) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
  return { threadId: data.session_id, url: `${api}/run` };
}

let sheets: CSSStyleSheet[] | null = null;
const sheet = (css: string) => { const s = new CSSStyleSheet(); s.replaceSync(css); return s; };

/** A React root in ``host``'s shadow root, with CopilotKit's styles and Duet's theme (chat.css). */
export function shadowRoot(host: HTMLElement): Root {
  const shadow = host.shadowRoot ?? host.attachShadow({ mode: "open" });
  sheets ??= [sheet(copilotCss), sheet(chatCss)];
  shadow.adoptedStyleSheets = sheets;
  const mountPoint = document.createElement("div");
  mountPoint.className = "duet-chat";
  mountPoint.style.height = "100%";
  shadow.replaceChildren(mountPoint);
  return createRoot(mountPoint);
}

export async function mountChat(host: HTMLElement, { agentId = "", api = "/api/flows", connect, onState, onError, labels }: Options) {
  let root: Root | null = shadowRoot(host);

  async function start() {
    host.removeAttribute("data-ended");
    let session: Session;
    try { session = await (connect ? connect() : chatSession(api, agentId)); }
    catch (e) { onError?.(`Could not start a chat: ${(e as Error).message}`); return; }
    const sessionId = session.threadId;
    const agent = new HttpAgent({ url: session.url, threadId: sessionId, agentId: AGENT });
    agent.subscribe({
      onStateChanged: ({ state }) => {
        const s = state as FlowState;
        host.toggleAttribute("data-ended", Boolean(s.ended));   // chat.css closes the input
        onState?.(s);
      },
      onRunErrorEvent: ({ event }) => onError?.(event.message || "Something went wrong."),
    });
    root?.render(<Chat key={sessionId} agent={agent} sessionId={sessionId} labels={labels} onError={onError} />);
  }
  await start();
  return {
    restart: start,
    end() { host.setAttribute("data-ended", ""); },
    unmount() { root?.unmount(); root = null; },
  };
}

export { mountCall } from "./call";
