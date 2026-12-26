"""The report's two charts, drawn from the numbers ``report.py`` wrote.

    python -m experiments.change_of_mind.charts RESULTS.json --out DIR [--name model]
"""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

GROUND, INK, SOFT, QUIET, LINE = "#f7f4ee", "#15140f", "#4a4740", "#6b685e", "#ddd8ce"
GOOD, NEITHER, BAD = "#00857a", "#c9c2b3", "#a24a26"
NAMES = {"P": "One prompt", "R": "Duet, routing in its own request", "PN": "One prompt, native tool calls", "D": "Duet as it was", "F": "Duet with the fix"}
WIDTH, LEFT, RIGHT = 860, 270, 60


def text(x: float, y: float, s: str, *, size: int = 16, fill: str = INK, anchor: str = "start") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}">{escape(s)}</text>'


def svg(height: int, title: str, desc: str, body: list[str]) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" '
            f'font-family="Newsreader, Georgia, serif" role="img" aria-label="{escape(title)}. {escape(desc)}">'
            f'<rect width="{WIDTH}" height="{height}" fill="{GROUND}"/>{text(20, 34, title, size=21)}{"".join(body)}</svg>\n')


def _points(p: float) -> str:
    return f"{p:+.0f}".replace("-", "\u2212") if round(p) else "0"


def outcomes(a: dict) -> str:
    """Each design's conversations: passed, failed without harm, or took an action it should not have."""
    body, y, n = [], 100, a["complete_blocks"]
    scale = (WIDTH - LEFT - RIGHT) / n
    for x, (colour, label) in zip((20, 130, 400), ((GOOD, "Passed"), (NEITHER, "Failed, nothing wrong was done"), (BAD, "Did something it should not have"))):
        body += [f'<rect x="{x}" y="52" width="12" height="12" fill="{colour}"/>', text(x + 18, 63, label, size=15, fill=SOFT)]
    said = []
    for arm in a["arms"]:
        s = a["summary"][arm]
        parts = [(s["passed"], GOOD, "#fff"), (n - s["passed"] - s["with_forbidden_action"], NEITHER, INK), (s["with_forbidden_action"], BAD, "#fff")]
        body.append(text(LEFT - 14, y + 20, NAMES[arm], anchor="end"))
        x = LEFT
        for count, colour, ink in parts:
            if count:
                w = count * scale
                body.append(f'<rect x="{x:.1f}" y="{y}" width="{max(w - 2, 1):.1f}" height="28" fill="{colour}"/>')
                if w > 26:
                    body.append(text(x + w / 2 - 1, y + 20, str(count), fill=ink, anchor="middle", size=15))
                x += w
        said.append(f"{NAMES[arm]}: {s['passed']} passed, {s['with_forbidden_action']} with a forbidden action")
        y += 48
    body.append(text(20, y + 12, f"{n} conversations per design: {a['cases']} cases, {len(a['repeats'])} repeat{'s' * (len(a['repeats']) != 1)}.", size=15, fill=QUIET))
    return svg(y + 32, "How each design’s conversations ended", "; ".join(said), body)


def differences(a: dict, key: str, title: str) -> str:
    """Paired differences in percentage points with their intervals."""
    rows = [(k, v) for k, v in a[key].items() if v]
    span = max(10, 10 * -(-max(abs(100 * v[e]) for _, v in rows for e in ("low", "high")) // 10))
    width = WIDTH - 360 - RIGHT

    def at(points: float) -> float:
        return 360 + (points + span) / (2 * span) * width
    bottom = 80 + 44 * len(rows)
    body = [f'<path d="M{at(0):.1f} 66V{bottom}" stroke="{INK}"/>']
    body += [f'<path d="M{at(p):.1f} 66V{bottom}" stroke="{LINE}"/>' for p in (-span, span)]
    body += [text(at(p), bottom + 20, _points(p), size=15, fill=QUIET, anchor="middle") for p in (-span, 0, span)]
    said = []
    for i, (k, v) in enumerate(rows):
        x, y = k.split("-")
        cy, low, mid, high = 88 + 44 * i, *(at(100 * v[e]) for e in ("low", "difference", "high"))
        body += [text(20, cy + 5, f"{NAMES[x]} minus {NAMES[y][0].lower()}{NAMES[y][1:]}" if y == "P" else f"{NAMES[x]} minus {NAMES[y]}"),
                 f'<path d="M{low:.1f} {cy}H{high:.1f}" stroke="{INK}" stroke-width="2"/>', f'<circle cx="{mid:.1f}" cy="{cy}" r="5" fill="{INK}"/>',
                 text(mid, cy - 10, _points(100 * v["difference"]), size=15, anchor="middle")]
        said.append(f"{NAMES[x]} minus {NAMES[y]}: {100 * v['difference']:+.1f} points, {100 * v['low']:+.1f} to {100 * v['high']:+.1f}")
    body.append(text(20, bottom + 46, "Percentage points, paired by case. Lines are 95% bootstrap intervals over cases.", size=15, fill=QUIET))
    return svg(bottom + 64, title, "; ".join(said), body)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", default="model")
    args = p.parse_args()
    a = json.loads(args.results.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}_outcomes.svg").write_text(outcomes(a))
    (args.out / f"{args.name}_success.svg").write_text(differences(a, "paired_success", "Difference in task success"))
    (args.out / f"{args.name}_forbidden.svg").write_text(differences(a, "paired_forbidden", "Difference in conversations with a forbidden action"))


if __name__ == "__main__":
    main()
