"""Split markdown into retrieval chunks.

Follows Quarry's tested recipe (its retrieval notes):
split at headings, pack paragraphs up to about ``max_words``, and prefix each
chunk with its heading path so the heading's words count for both search arms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from duet.images import image_ids_in

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    heading: str
    text: str  # what the agent reads, heading included
    image_ids: list[str] = field(default_factory=list)  # local catalog images (markdown KBs)
    figures: list[dict] = field(default_factory=list)   # Quarry figures: {id, description, url}
    # Dense cosine similarity to the query, from Quarry; None for keyword-only hits and the
    # in-process retriever. Shown on the demo page; it never changes what the agent is given.
    similarity: float | None = None


def chunk_markdown(source: str, markdown: str, max_words: int) -> list[Chunk]:
    sections = _sections(markdown)
    chunks: list[Chunk] = []
    for heading, paragraphs in sections:
        for body in _pack(paragraphs, max_words):
            text = f"{heading}\n\n{body}" if heading else body
            chunks.append(Chunk(f"{source}#{len(chunks)}", source, heading, text, image_ids_in(body)))
    return chunks


def _sections(markdown: str) -> list[tuple[str, list[str]]]:
    """[(heading path, paragraphs)] in document order."""
    path: list[str] = []
    sections: list[tuple[str, list[str]]] = [("", [])]
    paragraph: list[str] = []

    def end_paragraph():
        if paragraph:
            sections[-1][1].append("\n".join(paragraph).strip())
            paragraph.clear()

    for line in markdown.splitlines():
        match = HEADING.match(line)
        if match:
            end_paragraph()
            level = len(match.group(1))
            path[:] = path[: level - 1] + [match.group(2).strip()]
            sections.append((" > ".join(path), []))
        elif line.strip():
            paragraph.append(line)
        else:
            end_paragraph()
    end_paragraph()
    return [(h, p) for h, p in sections if p]


def _pack(paragraphs: list[str], max_words: int) -> list[str]:
    """Greedy: keep adding whole paragraphs while under ``max_words``."""
    packed: list[str] = []
    current: list[str] = []
    words = 0
    for p in paragraphs:
        n = len(p.split())
        if current and words + n > max_words:
            packed.append("\n\n".join(current))
            current, words = [], 0
        current.append(p)
        words += n
    if current:
        packed.append("\n\n".join(current))
    return packed
