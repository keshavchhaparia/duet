"""Text compared by what it says: the one place that decides which characters count, in any script."""

from __future__ import annotations

import unicodedata


def words(text, also: str = "") -> list[str]:
    """The runs of letters and digits in ``text``, in lower case; the characters in ``also`` count too. So do marks: the
    vowel signs of Hindi and the accent of a decomposed "é" are not ``\\w``, and without them different names were equal."""
    whole = unicodedata.normalize("NFKC", "" if text is None else str(text)).lower()
    return "".join(c if unicodedata.category(c)[0] in "LMN" or c in also else " " for c in whole).split()


def letters(text, also: str = "") -> str:
    """``words`` run together: two spellings of one thing, whatever the spacing and punctuation."""
    return "".join(words(text, also))


def norm(text) -> str:
    """A value, to compare it loosely ("Check-up" matches "checkup"): @ and . count too, as in an email address."""
    return letters(text, also="@.")


def says(text: str, part: str) -> bool:
    """Whether ``text`` says ``part``: whole words of it, in that order and with nothing between."""
    wanted, said = letters(part), words(text)
    return bool(wanted) and any("".join(said[i:j]) == wanted for i in range(len(said)) for j in range(i + 1, len(said) + 1))
