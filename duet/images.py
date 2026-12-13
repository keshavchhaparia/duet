"""Images in knowledge base text and from the user.

* ``image_ids_in``: the images a markdown KB passage refers to (``![description](images/file.svg)``
  gives the id ``file``), kept on each chunk.
* ``prepare_photo``: a photo the user uploads, downscaled to JPEG for the model.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

from PIL import Image, ImageOps

IMAGE_REF = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")


def image_ids_in(text: str) -> list[str]:
    """Image ids referenced by a piece of KB text, in order."""
    return [Path(ref).stem for _, ref in IMAGE_REF.findall(text)]


def prepare_photo(data: bytes, max_side: int, quality: int = 80) -> tuple[bytes, tuple[int, int]]:
    """Any uploaded image -> upright, downscaled JPEG bytes and its size."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), img.size
