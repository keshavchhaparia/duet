// The chat window of a live call's companion page (web/companion.html): the same CopilotChat as the chat
// page, fed by the call instead of by runs.
//
//   const call = mountCall(host, {socket, photoUrl, showHtml, showStyles, onAskPhoto, onNotice})
//   call.take(event)        every event the call's WebSocket sends (duet/companion.py)
//   call.end()              the call ended: the input closes
//   call.unmount()
//
// A call is not request and reply: the agent speaks when the call does. So there is no AG-UI server here.
// CallAgent's run only sends what is new (typed text, or a tap on a component, as forwardedProps.a2uiAction)
// over the call's socket and finishes at once; what the call sends back becomes the window's messages
// (setMessages), which CopilotChat redraws as they change. The socket and the page around the window
// (joining, the photo picker) stay the page's own.

import * as React from "react";
import type { Root } from "react-dom/client";
import { Observable } from "rxjs";
import { AbstractAgent, EventType, type BaseEvent, type Message, type RunAgentInput } from "@ag-ui/client";
import { z } from "zod";
import { Chat, shadowRoot, type Renderer } from "./chat";
import { CallMessages, PHOTO, SHOW, type ChatMessage } from "./call-messages";

type Send = (message: Record<string, unknown>) => void;
type Options = {
  socket: Send;                                   // sends one JSON message on the call's socket
  photoUrl: (photoId: string) => string;          // where a sent photo is shown from
  showHtml: (content: string) => string;          // a <show> card's HTML (render.js renderShow, escaped)
  showStyles?: string[];                          // stylesheets the cards are drawn with, in their own shadow root
  onAskPhoto?: (caption: string, source: string) => void;   // a card's "Take photo" or "Library"
  onNotice?: (text: string) => void;              // a tap the call refused
  labels?: Record<string, string>;
};

const text = (m: Message) => (typeof m.content === "string" ? m.content : "");

/** The call as an AG-UI agent: its messages are what the call has sent (call-messages.ts). */
class CallAgent extends AbstractAgent {
  readonly shown = new CallMessages();

  constructor(private send: Send) { super({ agentId: "duet", threadId: "call" }); }

  run(input: RunAgentInput): Observable<BaseEvent> {
    return new Observable<BaseEvent>((out) => {
      out.next({ type: EventType.RUN_STARTED, threadId: input.threadId, runId: input.runId } as BaseEvent);
      const props = (input.forwardedProps ?? {}) as { a2uiAction?: { userAction?: unknown } };
      const last = input.messages.at(-1);
      if (props.a2uiAction?.userAction) this.send({ type: "action", action: props.a2uiAction.userAction });
      else if (last?.role === "user" && text(last).trim()) {
        this.shown.typed(last as ChatMessage);
        this.send({ type: "text", text: text(last).trim() });
      }
      out.next({ type: EventType.RUN_FINISHED, threadId: input.threadId, runId: input.runId } as BaseEvent);
      out.complete();
    });
  }

  /** CopilotChat connects when it mounts, and keeps what the connection says: what the call has sent so far. */
  protected connect(input: RunAgentInput): Observable<BaseEvent> {
    return new Observable<BaseEvent>((out) => {
      out.next({ type: EventType.RUN_STARTED, threadId: input.threadId, runId: input.runId } as BaseEvent);
      out.next({ type: EventType.MESSAGES_SNAPSHOT, messages: this.shown.all() } as BaseEvent);
      out.next({ type: EventType.RUN_FINISHED, threadId: input.threadId, runId: input.runId } as BaseEvent);
      out.complete();
    });
  }

  take(ev: unknown): void {
    this.shown.take(ev);
    this.setMessages(this.shown.all() as Message[]);
  }
}

// A <show> card: render.js's HTML in its own shadow root, with the page's card styles. A choice is answered
// once, and stays answered when the card is drawn again.
const picked = new Map<string, string>();

function ShowCard({ content, opts }: { content: { key: string; content: string }; opts: Options }) {
  const id = content.key;
  const ref = React.useRef<HTMLDivElement>(null);
  React.useEffect(() => {
    const host = ref.current;
    if (!host) return;
    const shadow = host.shadowRoot ?? host.attachShadow({ mode: "open" });
    // Inside the window CopilotKit's --accent is a hover tint; the card's accent is the page's brand.
    const brand = "<style>:host { --accent: var(--duet-accent); --accent-text: var(--duet-accent-text); }</style>";
    const links = brand + (opts.showStyles ?? []).map((href) => `<link rel="stylesheet" href="${href}">`).join("");
    // .msg.agent.show > .t is what the page's card styles (companion.css) are written for
    shadow.innerHTML = `${links}<div class="msg agent show" style="max-width:none"><div class="t">${opts.showHtml(content.content)}</div></div>`;
    const choice = picked.get(id);
    if (choice) mark(shadow, choice);
    host.onclick = (e) => {   // from inside the card's shadow root, so its real target is the path's first
      const target = e.composedPath()[0] as Element;
      const button = target.closest<HTMLElement>("[data-choice]");
      if (button && !picked.has(id)) {
        picked.set(id, button.dataset.choice!);
        mark(shadow, button.dataset.choice!);
        opts.socket({ type: "choice", text: button.dataset.choice });
      }
      const ask = target.closest<HTMLElement>("[data-photo]");
      if (ask) opts.onAskPhoto?.(ask.dataset.photo!, ask.dataset.src || "camera");
    };
  }, [id, content.content, opts]);
  return <div ref={ref} className="duet-show" />;
}

function mark(shadow: ShadowRoot, choice: string) {
  for (const b of shadow.querySelectorAll<HTMLElement>("[data-choice]")) {
    b.classList.toggle("picked", b.dataset.choice === choice);
    b.closest(".choices")?.classList.add("answered");
  }
}

function renderers(opts: Options): Renderer[] {
  return [
    { activityType: SHOW, content: z.any(), render: ({ content }) => <ShowCard content={content} opts={opts} /> },
    { activityType: PHOTO, content: z.any(), render: ({ content }) =>
      <figure className="duet-photo"><img src={opts.photoUrl(content.photoId)} alt={content.caption || "your photo"} />
        {content.caption ? <figcaption>{content.caption}</figcaption> : null}</figure> },
  ];
}

export function mountCall(host: HTMLElement, opts: Options) {
  host.removeAttribute("data-ended");   // a new call in the same element
  let root: Root | null = shadowRoot(host);
  const agent = new CallAgent(opts.socket);
  const more = renderers(opts);
  root.render(<Chat agent={agent} sessionId="call" labels={opts.labels} renderers={more} opening={false} />);
  return {
    take(ev: any) {
      agent.take(ev);
      if (ev.type === "surfaces" && ev.refused) opts.onNotice?.(ev.refused);
    },
    end() { host.setAttribute("data-ended", ""); },
    unmount() { root?.unmount(); root = null; },
  };
}
