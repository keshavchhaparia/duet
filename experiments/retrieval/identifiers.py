"""Identifier retention: how many of the caller turn's codes and numbers survive into a search query."""
import re

IDENT = re.compile(r"\b(?=[\w-]*\d)[a-z0-9]+(?:-[a-z0-9]+)*\b", re.I)
_ONES = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine".split())} | {"oh": "0", "o": "0"}
# Real ASR writes most numbers as words ("o four one five ...", "fifteen o six two six"): a run of 3+ number
# words is an identifier too, compared as digits where every word is a single digit.
_NUMWORD = r"(?:zero|oh|o|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|" \
           r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|double|triple)"
SPOKEN = re.compile(rf"\b{_NUMWORD}(?:[ ,-]+{_NUMWORD}){{2,}}\b", re.I)


def _spoken_digits(run):
    """Single-digit words become digits ('double eight' -> '88'); other number words stay words."""
    out, rep = [], 1
    for w in re.findall(r"[a-z]+", run.lower()):
        if w in ("double", "triple"):
            rep = 2 if w == "double" else 3
        else:
            out.append(_ONES.get(w, w) * (rep if w in _ONES else 1))
            rep = 1
    return "".join(out)


def _norm(text):
    """Lowercase alphanumerics, spoken single digits as digits, no separators: 'O four-one 5' -> 'o415'-ish."""
    t = SPOKEN.sub(lambda m: f" {_spoken_digits(m.group())} ", text.lower())
    return re.sub(r"[^a-z0-9]", "", t)


def identifiers(text):
    """Tokens a KB may document verbatim: anything with a digit (codes, model, part, order numbers), 2+ chars,
    plus runs of 3+ spoken number words. Compared without case, spaces or hyphens."""
    ids = {m.group().lower().replace("-", "") for m in IDENT.finditer(text) if len(m.group()) >= 2}
    return ids | {re.sub(r"[^a-z0-9]", "", _spoken_digits(m.group())) for m in SPOKEN.finditer(text)}


def retention(query, raw):
    """Share of the caller turn's identifiers found in the query (None when the turn has none). Spoken and
    written forms match each other ('o four one five' == '0415')."""
    ids = identifiers(raw)
    if not ids:
        return None
    q = _norm(query)
    return sum(i in q for i in ids) / len(ids)
