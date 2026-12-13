// What a call's chat window shows, built from what the call's socket sends (duet/companion.py). No imports,
// so tests/test_flows_ui_bundle.py can run it under node.
//
// Each event is kept by its key, in the order it first arrived, so a streamed reply or a re-sent surface
// replaces itself. A message typed here shows at once and gives way to the call's own copy when that
// arrives; "history" (sent when a page joins or reloads) starts over.

export const SHOW = "duet-show";     // a <show> card (render.js draws its HTML)
export const PHOTO = "duet-photo";   // a photo the person sent

export type ChatMessage =
  | { id: string; role: "user" | "assistant"; content: string }
  | { id: string; role: "activity"; activityType: string; content: Record<string, unknown> };

const activity = (id: string, activityType: string, content: Record<string, unknown>): ChatMessage =>
  ({ id, role: "activity", activityType, content });

export class CallMessages {
  private byKey = new Map<string, ChatMessage>();
  private pending: ChatMessage[] = [];   // typed here, not yet sent back by the call

  /** A message typed in the window, sent to the call. */
  typed(message: ChatMessage): void { this.pending.push(message); }

  all(): ChatMessage[] { return [...this.byKey.values(), ...this.pending]; }

  /** One event from the call. */
  take(ev: any): void {
    if (ev.type === "history") {
      this.byKey.clear();
      this.pending = [];
      for (const e of ev.events) this.keep(e);
      return;
    }
    if (ev.type === "user" && ev.via === "text" && this.pending.length) this.pending.shift();
    this.keep(ev);
  }

  private keep(ev: any): void {
    const put = (key: string, m: ChatMessage) => this.byKey.set(key, m);
    switch (ev.type) {
      case "user":
        if (ev.photo_id) put(`photo:${ev.photo_id}`, activity(`photo-${ev.photo_id}`, PHOTO, { photoId: ev.photo_id, caption: ev.text || "" }));
        else put(`user:${this.byKey.size}`, { id: `user-${this.byKey.size}`, role: "user", content: ev.text || "" });
        break;
      case "agent":
        put(`agent:${ev.reply_id}`, { id: `agent-${ev.reply_id}`, role: "assistant", content: ev.text || "" });
        break;
      case "show":
        put(`show:${ev.reply_id}:${ev.block_id}`,
          activity(`show-${ev.reply_id}-${ev.block_id}`, SHOW, { key: `${ev.reply_id}:${ev.block_id}`, content: ev.content }));
        break;
      case "surfaces":
        for (const item of ev.items) put(`surface:${item.message_id}`, activity(item.message_id, item.activity_type, item.content));
        break;
    }
  }
}
