"""Spoken forms back to how the knowledge base and systems write them, and numbers kept exact.

Speech-to-text writes what the caller reads out as words: "e six", "four four seven one
nine nine zero two". Two problems follow:

* Search: the KB says "E6", and neither keyword nor embedding search matches "e six".
* Rewriting: the distilled rewriters turn digit words into digits themselves, and a
  small model miscounts repeats ("four four seven one nine nine zero two" came out as
  "4741909" on a live call). Writing the digits before the rewriter leaves it only to
  copy them, which its span-copy decoding does reliably; `keep_numbers` then makes sure
  no changed or invented number reaches the search query anyway.
"""
from __future__ import annotations

import re

_ONES = "zero one two three four five six seven eight nine".split()
_TEENS = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUMBER_WORDS = _ONES + _TEENS + ["twenty"]

# A short code: one letter and a number up to twenty, "e six" / "E 6" -> "E6".
# The letter must stand alone ("it's fourteen" is not "S14"). "a" and "i" are words far
# more often than codes, and "o" is read for zero ("o four").
_SPOKEN_CODE = re.compile(
    rf"(?<![\w'’])([b-hj-np-z])[\s-]+({'|'.join(_NUMBER_WORDS)}|\d{{1,2}})\b(?![\s-]*(?:{'|'.join(_NUMBER_WORDS)}|\d))",
    re.IGNORECASE)

# A read-out number: 3+ number words or digit groups in a row, "four four seven one",
# "five double five, oh three one", "fifteen o six two six", "4471 nine nine 02".
_DIGIT_WORD = rf"(?:{'|'.join(_ONES + _TEENS + _TENS)}|oh|o|double|triple|\d+)"
_READ_OUT = re.compile(rf"\b{_DIGIT_WORD}(?:[\s,.-]+{_DIGIT_WORD}){{2,}}\b", re.IGNORECASE)
_DIGIT_RUN = re.compile(r"\d(?:[\s-]?\d){2,}")   # 3+ digits, possibly grouped: "4471 9902"


def written_codes(text: str) -> str:
    def code(m: re.Match) -> str:
        n = m.group(2).lower()
        return m.group(1).upper() + (str(_NUMBER_WORDS.index(n)) if n in _NUMBER_WORDS else n)
    return _SPOKEN_CODE.sub(code, text)


def _digits(run: str) -> str | None:
    """'five double five oh three' -> '55503'; None if the run is not a read-out number."""
    tokens = re.findall(r"[a-z]+|\d+", run.lower())
    if all(t.isdigit() for t in tokens):
        return None                                   # already written: leave its grouping alone
    out, repeat, i = [], 1, 0
    while i < len(tokens):
        t = tokens[i]
        if t in ("double", "triple"):
            repeat = 2 if t == "double" else 3
        elif t.isdigit() or t in _ONES or t in ("oh", "o") or t in _TEENS:
            d = t if t.isdigit() else str(_ONES.index(t)) if t in _ONES else "0" if t in ("oh", "o") \
                else str(10 + _TEENS.index(t))
            out.append(d * repeat)
            repeat = 1
        elif t in _TENS:                              # "twenty one" -> 21, "twenty" -> 20
            tens = str(2 + _TENS.index(t))
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            if nxt in _ONES[1:]:
                out.append(tens + str(_ONES.index(nxt)))
                i += 1
            else:
                out.append(tens + "0")
        i += 1
    return "".join(out) if sum(map(len, out)) >= 3 else None


def written_numbers(text: str) -> str:
    def number(m: re.Match) -> str:
        d = _digits(m.group())
        return d if d else m.group()
    return _READ_OUT.sub(number, text)


def written_form(text: str) -> str:
    """How a turn is written for the gate, the rewriter and search."""
    return written_codes(written_numbers(text))


def _runs(text: str) -> list[str]:
    return [re.sub(r"\D", "", m.group()) for m in _DIGIT_RUN.finditer(text)]


def keep_numbers(query: str, turns: list[dict]) -> str:
    """The query with every number exactly as the conversation has it.

    A number of 3+ digits in the query that is not a whole number from some turn was
    changed, cut short or made up by the rewriter ("07771616" for "077716168"): it is
    removed, since a wrong order number is worse than none. Numbers in the caller's last
    turn that the query lost are appended.
    """
    said = {r for t in turns for r in _runs(t["content"])}
    kept = _DIGIT_RUN.sub(lambda m: m.group() if re.sub(r"\D", "", m.group()) in said else "",
                          written_form(query))         # a rewrite may spell part of a number out
    kept = re.sub(r"\s{2,}", " ", kept).strip()
    have = re.sub(r"\D", "", kept)
    missing = [r for r in _runs(turns[-1]["content"]) if r not in have] if turns else []
    # A comma, so two numbers side by side are not read as one grouped number
    return ", ".join([kept, *missing]).strip(", ")
