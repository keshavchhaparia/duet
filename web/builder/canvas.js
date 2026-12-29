// The canvas: node cards in a pannable, zoomable world, SVG edges between them, a minimap, and the
// layout tools (organize into columns, fit to screen). Drag a card's header to move it, a transition's
// dot to another card to connect it, and empty space to pan; ctrl/cmd + wheel zooms.
import { $, $$, fill, h, s } from "./dom.js";
import { CARD_WIDTH, card, fitText } from "./cards.js";
import { addNode, changed, deleteSelected, select, selectQuiet } from "./edit.js";
import { closeMenu } from "./menu.js";
import { isSelected, nodeById, parseKey, state, terminal, ways } from "./state.js";

const ZOOM = { min: 0.25, max: 2, step: 1.2, readable: 0.7 };
const LAYOUT = { column: 420, row: 340, globalGap: 420, globalColumn: 380 };   // organize's grid, in world px
const FIT_MARGIN = { gap: 24, right: 40, top: 30, bottom: 90 };   // room kept clear of floating panels (left: the palette + gap)
const CARD_HEIGHT_GUESS = 160;    // for the minimap and bounds, which do not measure cards
const START_OFFSET = { x: 96, y: 10 };

let els = null;

export function mountCanvas(root) {
  els = {
    canvas: root,
    world: $("#world", root),
    edges: $("#edges", root),
    nodes: $("#nodes", root),
    minimap: $("#minimap svg", root),
    zoomPct: $("#zoomPct", root),
  };
  bindInput();
  keepCentreOnResize();
}

// The side panel opening, widening or closing changes the canvas width. Keep what was in the middle in the
// middle, so the flow moves left with the page instead of disappearing under the panel.
function keepCentreOnResize() {
  let last = els.canvas.clientWidth;
  new ResizeObserver(() => {
    const now = els.canvas.clientWidth;
    if (now === last) return;
    state.view.x += (now - last) / 2;
    last = now;
    applyView();
  }).observe(els.canvas);
}

export function renderCanvas() {
  if (!state.flow?.nodes) return;
  const start = nodeById(state.flow.start_node_id);
  fill(els.nodes,
    start ? h("div", { class: "begin", id: "begin", style: { left: `${start.position.x - START_OFFSET.x}px`, top: `${start.position.y + START_OFFSET.y}px` } }, "Start") : null,
    state.flow.nodes.map(card));
  for (const ta of $$("textarea.inline", els.nodes)) fitText(ta);
  drawEdges();
  drawMinimap();
}

/** Selection changed without a redraw (typing in a card): move the highlight only. */
export function markSelection() {
  for (const el of $$(".node", els.nodes)) el.classList.toggle("sel", isSelected("node", el.dataset.id) || state.selected?.node === el.dataset.id);
  drawEdges();
}

/** Problems changed: badge the cards without rebuilding them (a field may be mid-edit). */
export function markErrors() {
  for (const el of $$(".node", els.nodes)) {
    el.classList.toggle("err", state.errors.some((e) => e.startsWith(`node ${el.dataset.id}:`)));
  }
}

// ---- edges ---------------------------------------------------------------------------------------

function anchor(el, side) {
  const w = els.world.getBoundingClientRect(), r = el.getBoundingClientRect();
  const x = side === "left" ? r.left : r.left + r.width / 2;
  return { x: (x - w.left) / state.view.k, y: (r.top + r.height / 2 - w.top) / state.view.k };
}

function curve(a, b) {
  const dx = Math.max(50, Math.abs(b.x - a.x) / 2);
  return `M${a.x},${a.y} C${a.x + dx},${a.y} ${b.x - dx},${b.y} ${b.x},${b.y}`;
}

export function drawEdges(extra = null) {
  if (!state.flow?.nodes) return;
  const paths = [s("defs", {}, s("marker", { id: "arr", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" },
    s("path", { d: "M0,0 L10,5 L0,10 z", class: "arrowhead" })))];
  const begin = $("#begin", els.nodes), start = $(`.node[data-id="${CSS.escape(state.flow.start_node_id || "")}"] .in`, els.nodes);
  if (begin && start) {
    const b = anchor(begin, "mid");
    b.x += begin.offsetWidth / 2;
    paths.push(s("path", { class: "begin-edge", d: curve(b, anchor(start, "left")), "marker-end": "url(#arr)" }));
  }
  for (const n of state.flow.nodes) {
    for (const w of terminal(n) ? [] : ways(n)) {
      const to = w.e?.to && $(`.node[data-id="${CSS.escape(w.e.to)}"] .in`, els.nodes);
      const from = $(`.node[data-id="${CSS.escape(n.id)}"] .out[data-key="${w.key}"]`, els.nodes);
      if (!to || !from) continue;
      const cls = isSelected("edge", n.id, w.key) ? "sel" : state.hotEdges.has(`${n.id}>${w.e.to}`) ? "hot" : "";
      paths.push(s("path", { class: `e ${cls} ${w.kind === "failure" ? "fail" : ""}`, dataset: { node: n.id, key: String(w.key) },
        d: curve(anchor(from, "mid"), anchor(to, "left")), "marker-end": "url(#arr)" }));
    }
  }
  if (extra) paths.push(extra);
  fill(els.edges, paths);
}

// ---- view: pan, zoom, fit, minimap, organize ----------------------------------------------------------

export function applyView() {
  const { x, y, k } = state.view;
  els.world.style.transform = `translate(${x}px,${y}px) scale(${k})`;
  els.zoomPct.textContent = `${Math.round(k * 100)}%`;
  drawMinimap();
}

function bounds() {
  const xs = state.flow.nodes.map((n) => n.position.x), ys = state.flow.nodes.map((n) => n.position.y);
  return { x0: Math.min(...xs) - START_OFFSET.x - 40, y0: Math.min(...ys) - 40,
    x1: Math.max(...xs) + CARD_WIDTH.conversation + 40, y1: Math.max(...ys) + CARD_HEIGHT_GUESS * 2 };
}

export function fit() {
  if (!state.flow?.nodes?.length) return;
  const c = els.canvas.getBoundingClientRect(), b = bounds();
  // The palette floats on the left and is narrower on a narrow canvas, so measure it rather than assume.
  const pal = $("#palette", els.canvas);
  const left = (pal ? pal.offsetLeft + pal.offsetWidth : 0) + FIT_MARGIN.gap;
  const room = c.width - left - FIT_MARGIN.right;
  const k = Math.max(ZOOM.min, Math.min(1, room / (b.x1 - b.x0), (c.height - FIT_MARGIN.top - FIT_MARGIN.bottom) / (b.y1 - b.y0)));
  const spare = Math.max(0, room - (b.x1 - b.x0) * k);   // a flow narrower than the room sits in its middle
  state.view = { k, x: left + spare / 2 - b.x0 * k, y: FIT_MARGIN.top - b.y0 * k };
  applyView();
  drawEdges();
}

function zoomAt(k, mx, my) {
  const v = state.view;
  k = Math.min(ZOOM.max, Math.max(ZOOM.min, k));
  v.x = mx - (mx - v.x) * (k / v.k);
  v.y = my - (my - v.y) * (k / v.k);
  v.k = k;
  applyView();
}

/** Put this step in the middle of the canvas, large enough to read. */
export function reveal(id) {
  const n = nodeById(id), el = $(`.node[data-id="${CSS.escape(id)}"]`, els.nodes);
  const c = els.canvas.getBoundingClientRect();
  if (!n || !el || !c.width) return;     // no such step, or the canvas is not on screen
  const k = Math.max(state.view.k, ZOOM.readable);
  state.view = { k, x: (c.width - el.offsetWidth * k) / 2 - n.position.x * k,
    y: Math.max(FIT_MARGIN.top, (c.height - el.offsetHeight * k) / 2) - n.position.y * k };
  applyView();
  drawEdges();
}

export function zoom(factor) {
  const c = els.canvas.getBoundingClientRect();
  zoomAt(state.view.k * factor, c.width / 2, c.height / 2);
}
export const zoomIn = () => zoom(ZOOM.step);
export const zoomOut = () => zoom(1 / ZOOM.step);

export function drawMinimap() {
  if (!state.flow?.nodes?.length || !els) return;
  const box = els.minimap.getBoundingClientRect();
  const W = box.width || 200, H = box.height || 120;
  const b = bounds(), sc = Math.min(W / (b.x1 - b.x0), H / (b.y1 - b.y0));
  const c = els.canvas.getBoundingClientRect(), v = state.view;
  fill(els.minimap,
    state.flow.nodes.map((n) => s("rect", { class: `n ${isSelected("node", n.id) ? "sel" : ""} ${state.hot.has(n.id) ? "hot" : ""}`,
      x: (n.position.x - b.x0) * sc, y: (n.position.y - b.y0) * sc, rx: 2,
      width: (n.type === "conversation" ? CARD_WIDTH.conversation : CARD_WIDTH.other) * sc, height: CARD_HEIGHT_GUESS * sc })),
    s("rect", { class: "view", x: (-v.x / v.k - b.x0) * sc, y: (-v.y / v.k - b.y0) * sc,
      width: (c.width / v.k) * sc, height: (c.height / v.k) * sc }));
}

/** Columns by distance from the start node; global nodes in a row underneath. */
export function organize() {
  const flow = state.flow;
  const depth = { [flow.start_node_id]: 0 }, queue = [flow.start_node_id];
  while (queue.length) {
    const id = queue.shift(), n = nodeById(id);
    if (!n) continue;
    for (const w of terminal(n) ? [] : ways(n)) {
      if (w.e?.to && !(w.e.to in depth) && nodeById(w.e.to) && !nodeById(w.e.to).global) {
        depth[w.e.to] = depth[id] + 1;
        queue.push(w.e.to);
      }
    }
  }
  const cols = {}, rest = [];
  for (const n of flow.nodes) (n.id in depth ? (cols[depth[n.id]] ||= []) : rest).push(n);
  let maxY = 0;
  for (const [d, list] of Object.entries(cols)) {
    list.forEach((n, i) => { n.position = { x: d * LAYOUT.column, y: i * LAYOUT.row }; maxY = Math.max(maxY, i * LAYOUT.row); });
  }
  rest.forEach((n, i) => { n.position = { x: i * LAYOUT.globalColumn, y: maxY + LAYOUT.globalGap }; });
  changed(true);
  fit();
}

/** Where a new node goes when added by click: the middle of what is on screen. */
export function centerPosition() {
  const c = els.canvas.getBoundingClientRect(), v = state.view;
  return { x: Math.round((c.width / 2 - CARD_WIDTH.other / 2 - v.x) / v.k), y: Math.round((c.height / 2 - 100 - v.y) / v.k) };
}

// ---- input ----------------------------------------------------------------------------------------

function bindInput() {
  const { canvas } = els;
  let drag = null;

  canvas.addEventListener("wheel", (ev) => {
    if (ev.target.closest(".float")) return;
    ev.preventDefault();
    if (!ev.ctrlKey && !ev.metaKey) {   // a two-finger scroll pans
      state.view.x -= ev.deltaX;
      state.view.y -= ev.deltaY;
      return applyView();
    }
    const r = canvas.getBoundingClientRect();
    zoomAt(state.view.k * Math.exp(-ev.deltaY * 0.01), ev.clientX - r.left, ev.clientY - r.top);
  }, { passive: false });

  canvas.addEventListener("mousedown", (ev) => {
    if (ev.button !== 0 || ev.target.closest(".float") || ev.target.closest("button, input, textarea, select")) return;
    closeMenu();
    const out = ev.target.closest(".out"), cardEl = ev.target.closest(".node"), path = ev.target.closest("path.e");
    if (out) {
      drag = { kind: "connect", node: out.dataset.node, key: parseKey(out.dataset.key), from: anchor(out, "mid") };
      return;
    }
    if (path) return select({ kind: "edge", node: path.dataset.node, key: parseKey(path.dataset.key) });
    if (cardEl) {
      const n = nodeById(cardEl.dataset.id), way = ev.target.closest(".way");
      if (way) return select({ kind: "edge", node: n.id, key: parseKey(way.dataset.way) });
      if (!isSelected("node", n.id)) select({ kind: "node", id: n.id });
      if (ev.target.closest(".nh")) {
        drag = { kind: "node", n, sx: ev.clientX, sy: ev.clientY, ox: n.position.x, oy: n.position.y, moved: false };
      }
      return;
    }
    drag = { kind: "pan", sx: ev.clientX, sy: ev.clientY, ox: state.view.x, oy: state.view.y };
    canvas.classList.add("panning");
    if (state.selected) select(null);
  });

  window.addEventListener("mousemove", (ev) => {
    if (!drag) return;
    if (drag.kind === "pan") {
      state.view.x = drag.ox + ev.clientX - drag.sx;
      state.view.y = drag.oy + ev.clientY - drag.sy;
      applyView();
    } else if (drag.kind === "node") {
      const p = drag.n.position;
      p.x = Math.round(drag.ox + (ev.clientX - drag.sx) / state.view.k);
      p.y = Math.round(drag.oy + (ev.clientY - drag.sy) / state.view.k);
      const el = $(`.node[data-id="${CSS.escape(drag.n.id)}"]`, els.nodes);
      el.style.left = `${p.x}px`;
      el.style.top = `${p.y}px`;
      if (drag.n.id === state.flow.start_node_id && $("#begin", els.nodes)) {
        Object.assign($("#begin", els.nodes).style, { left: `${p.x - START_OFFSET.x}px`, top: `${p.y + START_OFFSET.y}px` });
      }
      drag.moved = true;
      drawEdges();
    } else if (drag.kind === "connect") {
      const w = els.world.getBoundingClientRect();
      const to = { x: (ev.clientX - w.left) / state.view.k, y: (ev.clientY - w.top) / state.view.k };
      drawEdges(s("path", { class: "temp", d: curve(drag.from, to) }));
      $$(".node.drop", els.nodes).forEach((el) => el.classList.remove("drop"));
      document.elementFromPoint(ev.clientX, ev.clientY)?.closest(".node")?.classList.add("drop");
    }
  });

  window.addEventListener("mouseup", (ev) => {
    if (!drag) return;
    canvas.classList.remove("panning");
    if (drag.kind === "node" && drag.moved) { changed(false); drawMinimap(); }
    if (drag.kind === "connect") {
      const target = document.elementFromPoint(ev.clientX, ev.clientY)?.closest(".node");
      $$(".node.drop", els.nodes).forEach((el) => el.classList.remove("drop"));
      if (target && target.dataset.id !== drag.node) {
        const n = nodeById(drag.node);
        if (drag.key === "else") n.else_edge = { to: target.dataset.id };
        else if (drag.key === "failure") n.failure_edge = { to: target.dataset.id };
        else if (drag.key === "always") n.always_edge = { to: target.dataset.id };
        else n.edges[drag.key].to = target.dataset.id;
        select({ kind: "edge", node: n.id, key: drag.key });
        changed(true);
      } else drawEdges();
    }
    drag = null;
  });

  canvas.addEventListener("dragover", (ev) => ev.preventDefault());
  canvas.addEventListener("drop", (ev) => {
    ev.preventDefault();
    const type = ev.dataTransfer.getData("text/node-type");
    if (!type) return;
    const r = canvas.getBoundingClientRect(), v = state.view;
    addNode(type, { x: Math.round((ev.clientX - r.left - v.x) / v.k), y: Math.round((ev.clientY - r.top - v.y) / v.k) });
  });

  // Focus inside a card (keyboard or click) shows its settings without rebuilding it.
  els.nodes.addEventListener("focusin", (ev) => {
    const cardEl = ev.target.closest(".node");
    if (!cardEl) return;
    const edgeKey = ev.target.dataset.edgeText;
    selectQuiet(edgeKey !== undefined ? { kind: "edge", node: cardEl.dataset.id, key: Number(edgeKey) }
      : { kind: "node", id: cardEl.dataset.id });
  });

  window.addEventListener("keydown", (ev) => {
    const typing = ev.target.closest?.("input, textarea, select, [contenteditable]");
    if ((ev.key === "Delete" || ev.key === "Backspace") && !typing && state.selected && !document.querySelector("dialog[open]")) {
      ev.preventDefault();
      deleteSelected();
    }
  });
  window.addEventListener("resize", () => { drawEdges(); drawMinimap(); });
}
