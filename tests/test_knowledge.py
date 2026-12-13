import numpy as np

from duet.knowledge.chunking import chunk_markdown
from duet.knowledge.retriever import HybridRetriever, _rrf

DOC = """# Errors

Intro line.

## E4: communication error

The units cannot talk. Check the isolator switch.

![Outdoor unit](images/outdoor-unit.svg)

## E5: high pressure

Clear around the outdoor unit.
"""


def test_chunks_carry_heading_path_and_images():
    chunks = chunk_markdown("errors.md", DOC, max_words=200)
    assert [c.heading for c in chunks] == ["Errors", "Errors > E4: communication error", "Errors > E5: high pressure"]
    assert chunks[1].text.startswith("Errors > E4: communication error\n\n")
    assert chunks[1].image_ids == ["outdoor-unit"]


def test_long_section_is_packed_by_paragraph():
    doc = "# H\n\n" + "\n\n".join(["word " * 60] * 5)
    chunks = chunk_markdown("d.md", doc, max_words=130)
    assert len(chunks) == 3  # 2 + 2 + 1 paragraphs of 60 words


def test_rrf_ranks():
    assert np.allclose(_rrf(np.array([0.1, 0.9, 0.5])), [1 / 63, 1 / 61, 1 / 62])


class BagEmbedder:
    """Deterministic fake: a vector of word counts over a tiny vocabulary."""
    VOCAB = ["filter", "clean", "error", "e4", "isolator", "warm", "air", "remote"]

    async def embed(self, texts):
        return np.array([[t.lower().count(w) + 0.01 for w in self.VOCAB] for t in texts], dtype=np.float32)


async def test_hybrid_search_finds_exact_code(tmp_path):
    (tmp_path / "errors.md").write_text(DOC)
    (tmp_path / "filters.md").write_text("# Filters\n\nClean the filter every two weeks.\n")
    r = await HybridRetriever.build(tmp_path, BagEmbedder(), chunk_words=200, dense_weight=0.5)
    top = await r.search("what does E4 mean", k=1)
    assert "E4" in top[0].heading
    top = await r.search("how do I clean the filter", k=1)
    assert top[0].source == "filters.md"
