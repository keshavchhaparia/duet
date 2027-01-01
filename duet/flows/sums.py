"""Sums in a reply: the model writes each one out in its notes ("[sum (40+15*2)*2=140]"), and code works it out again
before a word is said.

Told a price rule (40 a visit, 15 a bedroom, 10 a bathroom), gpt-4.1 said the wrong price for most homes. Asked to write the
sum first, what it wrote was the right sum, with the wrong result behind it (2027-01-01). A customer writes their prices
in the prompt, as they would for a person, so nothing here has to be set up.
"""

from __future__ import annotations

import ast
import operator
import re

RULE = ("Before you say any figure you have to work out (a price, a total, a discount), write the whole sum in your notes, with "
        "numbers only: [sum (20+5*3)*2=70]. Then say that result. A figure you were given needs no sum.")

_WORKS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_SUM = re.compile(r"(?:^|[;\n])\s*(?:sum\s+)?([-+*/().,%$£€×x\d\s]*\d[-+*/().,%$£€×x\d\s]*)=([^;\n=]*)")
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
# Not part of a time, a date, a code or a longer row of digits, and with a currency sign or too big for a day or an hour.
_AMOUNT = re.compile(r"(?<![\w:/.,+-])(?<!\d )(?!0\d)(?P<sign>[$£€₹]\s?)?(?P<n>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,5}(?:\.\d+)?)(?![\w:/-]|[.,]\d| \d)")
LAST_OF_A_MONTH = 31
_JSON_LETTER = re.compile(r"\\u[0-9a-fA-F]{4}")
HALF_A_CENT = 0.005


def _value(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _WORKS:
        return _WORKS[type(node.op)](_value(node.left), _value(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_value(node.operand)
    raise ValueError("not a plain sum")


def worked_out(written: str) -> float | None:
    """What a sum comes to, or None when it is not one that can be read for certain."""
    plain = re.sub(r"[$£€,\s]", "", written).replace("×", "*").replace("x", "*")
    plain = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100)", plain)
    try:
        return _value(ast.parse(plain, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def corrections(notes: str) -> list[str]:
    """The sums in a pair of brackets whose result is not what they come to, each with the right one."""
    found = []
    for written, result in _SUM.findall(notes):
        value, said = worked_out(written), _NUMBER.search(result)
        if value is not None and said and abs(float(said.group().replace(",", "")) - value) > HALF_A_CENT + 1e-9:
            found.append(f"{written.strip()}={value:.2f}".removesuffix(".00"))
    return found


def unfounded(sentence: str, *given: str) -> list[str]:
    """The amounts in a sentence that stand in nothing the model was given. Left to itself it gave a price with no sum behind it
    in 23 of 24 replies to a caller's last detail, each of them wrong (2027-01-01). Days, hours and the digits of a phone number or a
    code are written in many ways, so only what can be nothing but an amount is looked at."""
    # A tool's answer is shown as JSON, where a pound sign is "\\u00a3": its last digit is no part of the price after it.
    known = {float(n.replace(",", "")) for text in given
             for n in _NUMBER.findall(_JSON_LETTER.sub(" ", text.replace(RULE, "")).replace("-", " "))}

    def is_amount(m: re.Match, value: float) -> bool:
        return bool(m.group("sign")) or (value > LAST_OF_A_MONTH and not re.fullmatch(r"(?:19|20)\d\d", m.group("n")))    # a year
    return [m.group() for m in _AMOUNT.finditer(sentence)
            if is_amount(m, value := float(m.group("n").replace(",", ""))) and value not in known]


def number(amount: str) -> float:
    """"$1,250" as a number."""
    return float(_NUMBER.search(amount).group().replace(",", ""))


def read_sum(reply: str) -> float | None:
    """The result of the one sum a model was asked for, whatever result it put behind it itself."""
    return worked_out(reply.strip().strip("[]`").removeprefix("sum ").split("=")[0]) if re.search(r"\d", reply) else None


def put_right(sentence: str, amount: str, value: float) -> str:
    """The sentence with the amount code worked out in place of the made-up one."""
    figure = f"{value:,.2f}".removesuffix(".00")
    return sentence.replace(amount, _NUMBER.sub(figure, amount, count=1))


def missing_rules(amounts: list[str]) -> str:
    """Added to the prompt when a reply is written once more because an amount in it came from nowhere and no sum gives it."""
    return (f"# An amount you do not have\nYou were about to say {', '.join(amounts)}, which is in nothing above and cannot be worked out from it. "
            "Write your reply without it, and say that you do not know that amount if they asked for it.")


def again_rules(right: list[str]) -> str:
    """Added to the prompt when a reply is written once more because a sum in it was wrong."""
    return (f"# Worked out for you\nA calculator gives: {'; '.join(right)}. Write these sums in your notes exactly like this, use them in "
            "any sum that builds on them, and say these figures.")
