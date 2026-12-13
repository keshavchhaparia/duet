// Renders the agent's <show> content: a small, safe markdown subset plus
// three interactive lines the prompt teaches the model:
//   [[link: https://... | Label]]   [[choices: A | B]]   [[photo: what to photograph]]
// Everything is escaped first; only these constructs become HTML.

export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function inline(s) {
  return esc(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
}

// The prompt asks for each interactive line on its own line, but models often end a sentence
// with one ("Which is it? [[choices: A | B]]"). Move each onto its own line, and hide one still
// being streamed at the end of a line, so neither shows as raw brackets.
const COMPONENT = /[ \t]*(\[\[(?:link|choices|photo):[^\]]*\]\])[ \t]*/g;
const UNFINISHED = /\s*\[\[[^\]]*$/;

const CAMERA = `<svg width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"><path d="M2.5 6h3l1.5-2.5h6L14.5 6h3v10.5h-15z"/><circle cx="10" cy="11" r="3"/></svg>`;

// A lead-in the photo card already says ("Take or choose a photo:") is dropped.
const PHOTO_LEAD_IN = /^\s*(please\s+)?(take|send|choose)[^\n]{0,40}photo[^\n]{0,20}:\s*$/i;

export function renderShow(src) {
  let html = "", list = null;
  const closeList = () => { if (list) { html += `</${list}>`; list = null; } };
  const lines = String(src).replace(COMPONENT, "\n$1\n").split("\n").map((l) => l.replace(UNFINISHED, ""));
  const hasPhoto = lines.some((l) => /^\s*\[\[photo:/.test(l));
  if (hasPhoto) for (let i = 0; i < lines.length; i++) if (PHOTO_LEAD_IN.test(lines[i])) lines[i] = "";
  for (const line of lines) {
    const link = line.match(/^\s*\[\[link:\s*(https?:\/\/[^\s|\]]+)\s*(?:\|\s*([^\]]+?))?\s*\]\]\s*$/);
    const choices = line.match(/^\s*\[\[choices:\s*([^\]]+?)\s*\]\]\s*$/);
    const photo = line.match(/^\s*\[\[photo:\s*([^\]]*?)\s*\]\]\s*$/);
    const bullet = line.match(/^\s*[-*]\s+(.*)$/);
    const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
    if (link) {
      closeList();
      html += `<a class="linkcard" href="${esc(link[1])}" target="_blank" rel="noopener noreferrer"><span class="lbl">${esc(link[2] || "Open link")}</span><span class="url">${esc(link[1])}</span></a>`;
    } else if (choices) {
      closeList();
      const opts = choices[1].split("|").map((c) => c.trim()).filter(Boolean).slice(0, 4);
      html += `<div class="choices">${opts.map((o) => `<button type="button" data-choice="${esc(o)}">${esc(o)}</button>`).join("")}</div>`;
    } else if (photo) {
      closeList();
      // A request card, not a button: the description is its text, the buttons stay short.
      // "Please take a photo of your terminal's screen." -> "Your terminal's screen"
      const bare = photo[1].replace(/^(please\s+)?((take|send)(\s+me)?\s+(a\s+)?(clear\s+)?(photo|picture)\s+of\s+)?/i, "").replace(/[.\s]+$/, "");
      const what = bare.charAt(0).toUpperCase() + bare.slice(1);
      html += `<div class="photo-ask"><span class="ico" aria-hidden="true">${CAMERA}</span>` +
        `<div class="what"><b>Photo requested</b>${what ? `<span>${esc(what)}</span>` : ""}</div>` +
        `<div class="acts"><button type="button" class="primary" data-photo="${esc(photo[1])}" data-src="camera">Take photo</button>` +
        `<button type="button" data-photo="${esc(photo[1])}" data-src="library">Library</button></div></div>`;
    } else if (/^\s*\[\[/.test(line)) {
      // an unfinished interactive line while streaming: show nothing yet
    } else if (bullet || numbered) {
      const kind = bullet ? "ul" : "ol";
      if (list !== kind) { closeList(); html += `<${kind}>`; list = kind; }
      html += `<li>${inline((bullet || numbered)[1])}</li>`;
    } else if (line.trim()) {
      closeList();
      html += `<p>${inline(line)}</p>`;
    } else {
      closeList();
    }
  }
  closeList();
  return html;
}
