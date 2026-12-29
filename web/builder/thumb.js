// A flow drawn small: each step a short bar in its type's colour, links as curves. Used on the Agents page,
// from the shape the agents list sends (store.flow_shape): {nodes: [[type, x, y]], links: [[from, to]], start}.
// The start step is outlined.
import { s } from "./dom.js";

/** A prompt agent's picture: a few lines of writing, since it has no steps to draw. */
export function promptThumb(width = 300, height = 128) {
  const lines = [0.5, 0.62, 0.56, 0.34], gap = 16, top = (height - gap * (lines.length - 1)) / 2;
  return s("svg", { class: "flow-thumb", viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true" },
    lines.map((share, i) => s("rect", { x: width * 0.19, y: top + i * gap - 3, width: width * share, height: 6, rx: 3, class: "writing" })));
}

const PAD = 16;
const STEP_W = 26, STEP_H = 10;
// The canvas colours (builder.css --c-*); extract_variables shares the code colour's variable name.
const colour = (type) => `var(--c-${type === "extract_variables" ? "extract" : type}, var(--dim))`;

export function flowThumb(shape, width = 300, height = 128) {
  const nodes = shape?.nodes || [];
  const svg = s("svg", { class: "flow-thumb", viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true" });
  if (!nodes.length) return svg;
  const xs = nodes.map((n) => n[1]), ys = nodes.map((n) => n[2]);
  const [x0, y0] = [Math.min(...xs), Math.min(...ys)];
  const spanX = Math.max(1, Math.max(...xs) - x0), spanY = Math.max(1, Math.max(...ys) - y0);
  const k = Math.min((width - 2 * PAD) / spanX, (height - 2 * PAD) / spanY);
  // Centre the drawing: a wide flow fills the width, a tall one the height.
  const ox = (width - spanX * k) / 2, oy = (height - spanY * k) / 2;
  const at = nodes.map(([, x, y]) => [ox + (x - x0) * k, oy + (y - y0) * k]);
  for (const [a, b] of shape.links || []) {
    if (!at[a] || !at[b]) continue;
    const [[ax, ay], [bx, by]] = [at[a], at[b]], mx = (ax + bx) / 2;
    svg.append(s("path", { class: "link", d: `M${ax},${ay} C${mx},${ay} ${mx},${by} ${bx},${by}` }));
  }
  nodes.forEach(([type], i) => svg.append(s("rect", {
    x: at[i][0] - STEP_W / 2, y: at[i][1] - STEP_H / 2, width: STEP_W, height: STEP_H, rx: 3, class: i === shape.start ? "step first" : "step",
    style: `fill: ${colour(type)}` })));
  return svg;
}
