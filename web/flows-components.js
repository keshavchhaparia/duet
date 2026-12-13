// What a flow agent puts in the chat besides its words. The server sends each component as an AG-UI
// ACTIVITY_SNAPSHOT (duet/flows/a2ui.py): A2UI operations for any AG-UI client, and a view for our own
// pages, which web/vendor/duet-ui.js draws (React, built from ui/). This module keeps track of what is
// shown and turns a tap into the A2UI user action the server reads (a2ui.answer).
//
//   const surfaces = new Surfaces(onAction)
//   surfaces.show(activity) -> {el, isNew}   activity: an ACTIVITY_SNAPSHOT with activityType "a2ui-surface"
//   surfaces.hold(surfaceId)                 inert while its answer is being sent
//   surfaces.release(surfaceId)              usable again, as it was, when the answer was refused
//   surfaces.reopen(surfaceId, previous)     drawn from earlier content, when a run failed
//   surfaces.contentOf(surfaceId)
//   surfaces.clear()                         a new chat
//
// onAction(action) gets {name: "submit", surfaceId, sourceComponentId, timestamp, context: {variable: value}},
// which the page sends back as forwardedProps.a2uiAction.userAction.

import { draw, forget } from "/static/vendor/duet-ui.js";

export const ACTIVITY_TYPE = "a2ui-surface";
const SUBMIT = "submit";   // a2ui.SUBMIT

export class Surfaces {
  constructor(onAction) {
    this.onAction = onAction;
    this.views = new Map();   // surfaceId -> {el, content, busy}
  }

  // Draws a component, or draws it again when its content changed (answered, or closed).
  show(activity) {
    const content = activity.content || {};
    const surfaceId = content.view?.surface;
    if (!surfaceId) return { el: null, isNew: false };
    let view = this.views.get(surfaceId);
    const isNew = !view;
    if (isNew) {
      view = { el: document.createElement("div") };
      view.el.className = "surface";
      this.views.set(surfaceId, view);
    }
    view.content = content;
    view.busy = false;
    this.draw(surfaceId, view);
    return { el: view.el, isNew };
  }

  draw(surfaceId, view) {
    const shown = view.content.view;
    view.el.dataset.kind = shown.kind;
    const submit = (context) => this.onAction({
      name: SUBMIT, surfaceId, sourceComponentId: shown.id, timestamp: new Date().toISOString(), context,
    });
    draw(view.el, shown, { submit, busy: view.busy });
  }

  hold(surfaceId) {
    const view = this.views.get(surfaceId);
    if (!view) return;
    view.busy = true;
    this.draw(surfaceId, view);
  }

  release(surfaceId) {
    const view = this.views.get(surfaceId);
    if (!view) return;
    view.busy = false;
    this.draw(surfaceId, view);
  }

  // A run that failed after re-sending a surface as answered: draw it open again.
  reopen(surfaceId, previous) {
    const view = this.views.get(surfaceId);
    if (!view || !previous) return;
    view.content = previous;
    view.busy = false;
    this.draw(surfaceId, view);
  }

  contentOf(surfaceId) {
    return this.views.get(surfaceId)?.content;
  }

  clear() {
    for (const view of this.views.values()) forget(view.el);
    this.views.clear();
  }
}
