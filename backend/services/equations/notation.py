"""The ways to write a differential equation, brought into the one the playground calculates with.

    u'' + u = 0,   u_t = u_xx,   du/dt = -u,   ∂²u/∂x² = 0,   u'(0) = 1,   u(x, 0) = sin(pi*x)

Slopes become diff(…), and a value at a place becomes at(…).
"""

import re
from dataclasses import dataclass, field

from core.errors import InvalidInput
from core.script import RESERVED, Line

LETTERS = "xyzrst"
NAME = r"[^\W\d_][^\W_]*"
# A number may stand in front without a sign, as in 0.6u'.
FRONT = r"(?<![^\W\d])(?<![^\W\d]\d)"
HIGH = r"(?:\s*\^\s*(\d))?"
SIGNS = str.maketrans({"²": "^2", "³": "^3", "⁴": "^4", "′": "'", "’": "'", "″": "''", "‴": "'''"})
FRACTION = re.compile(rf"{FRONT}[d∂]{HIGH}\s*({NAME})\s*/\s*[d∂]\s*({NAME}){HIGH}(?!\w)")
PRIMES = re.compile(rf"{FRONT}({NAME})\s*('(?:\s*')*)")
BELOW = re.compile(rf"{FRONT}({NAME})_([{LETTERS}]+)(?!\w)")
SLOPE = re.compile(rf"diff\(\s*({NAME})\s*,\s*({NAME})\s*\)")


def slope(name: str, by) -> str:
    for one in by:
        name = f"diff({name}, {one})"
    return name


def sides_of(text: str) -> list[str]:
    return re.split(r"(?<![<>])=", text)


def _fractions(text: str) -> str:
    def spelled(match):
        above, name, by, below = match.groups()
        order, below = int(above or 1), int(below or 1)
        if order != below:
            raise InvalidInput(f"{match[0].strip()} has two different orders")
        return slope(name, [by] * order)

    return FRACTION.sub(spelled, text.translate(SIGNS))


def meet(text: str) -> tuple[list[str], list[str]]:
    """The unknown functions of a text, and what they depend on, by the way they are written."""
    text = _fractions(text)
    found = [(m.start(), m[1], ()) for m in PRIMES.finditer(text)]
    found += [(m.start(), m[1], tuple(m[2])) for m in BELOW.finditer(text)]
    found += [(m.start(), m[1], (m[2],)) for m in SLOPE.finditer(text)]
    # diff(diff(u, x), t) depends on t as well.
    outer = re.findall(rf"\)\s*,\s*({NAME})\s*\)", text) if "diff(" in text else []
    unknowns = list(dict.fromkeys(name for _, name, _ in sorted(found)))
    by = dict.fromkeys(one for _, _, letters in sorted(found) for one in letters)
    by |= dict.fromkeys(name for name in outer if name in LETTERS)
    if not by and unknowns:
        # u'' alone does not say what it depends on.
        words = set(re.findall(NAME, text))
        by = {"x": None} if "x" in words - {*unknowns} and "t" not in words else {"t": None}
    # The time comes last, as in u(x, t).
    return unknowns, sorted(by, key=lambda one: (one == "t", LETTERS.find(one), one))


def spelled(text: str, unknowns, variables) -> str:
    """The text with diff(…) and at(…) only."""
    text = _fractions(text)

    def by_primes(match):
        if match[1] not in unknowns:
            return match[0]
        if len(variables) != 1:
            raise InvalidInput(
                f"{match[0]} does not say in which direction. Write {match[1]}_{variables[-1]}"
            )
        return slope(match[1], [variables[0]] * match[2].count("'"))

    def by_letters(match):
        name, letters = match[1], [match[2]] if match[2] in variables else list(match[2])
        good = name in unknowns and all(one in variables for one in letters)
        return slope(name, letters) if good else match[0]

    return _places(BELOW.sub(by_letters, PRIMES.sub(by_primes, text)), unknowns, variables)


def _places(text: str, unknowns, variables) -> str:
    """u(0) and diff(u, t)(0) are values at a place, but u(1 - u) is a product."""
    if not unknowns:
        return text
    word = "|".join(map(re.escape, unknowns))
    core = rf"(?:{word})"
    begin = re.compile(rf"{FRONT}((?:diff\(\s*)*)({core})((?:\s*,\s*{NAME}\s*\))*)\s*\(")
    at = 0
    while match := begin.search(text, at):
        opened, closed = match[1].count("diff("), match[3].count(")")
        end = _closing(text, match.end() - 1)
        if closed != opened and closed:
            # A part of a longer slope: diff(diff(u, x)(…), t). Look at the inner one.
            keep = closed
            inner = match[1].rfind("diff(")
            for _ in range(keep - 1):
                inner = match[1].rfind("diff(", 0, inner)
            start = match.start(1) + max(inner, 0)
        else:
            start = match.start(1) if closed else match.start(2)
        what = text[start : match.end() - 1].rstrip()
        given = _parts(text[match.end() : end])
        inside = text[match.end() : end]
        if len(given) != len(variables) or re.search(rf"{FRONT}{core}(?!\w)", inside):
            text = f"{text[:start]}{what}*{text[match.end() - 1 :]}"
            at = start + len(what) + 1
            continue
        new = what
        for name, value in zip(variables, given, strict=True):
            if value.strip() != name:
                new = f"at({new}, {name}, {value.strip()})"
        text = text[:start] + new + text[end + 1 :]
        at = start + len(new)
    return text


def _closing(text: str, at: int) -> int:
    depth = 0
    for k in range(at, len(text)):
        depth += (text[k] in "([") - (text[k] in ")]")
        if not depth:
            return k
    raise InvalidInput("A bracket is not closed")


def _parts(text: str) -> list[str]:
    parts, depth, begin = [], 0, 0
    for k, sign in enumerate(text):
        depth += (sign in "([") - (sign in ")]")
        if sign == "," and not depth:
            parts.append(text[begin:k])
            begin = k + 1
    return [*parts, text[begin:]]


# ---- What an equation says


@dataclass
class Told:
    """The slopes an equation uses, as (unknown, letters), and the places where it holds."""

    text: str
    tree: tuple
    slopes: set = field(default_factory=set)
    # Of a condition: every variable that has a fixed value, with the tree of the value.
    places: dict = field(default_factory=dict)
    # Whether an unknown is used at no fixed place. Then it is a law and no condition.
    free: bool = False
    names: dict = field(default_factory=dict)


def understood(text: str, unknowns, what: str = "equation") -> Told:
    """An equation that is spelled out, taken apart. Its tree is the left side minus the right."""
    sides = sides_of(text)
    if len(sides) > 2:
        raise InvalidInput(f"The {what} has more than one =")
    trees = [Line(side, what, frozenset({"p"})).tree for side in sides]
    told = Told(text, ("-", *trees) if len(trees) > 1 else trees[0])

    def walk(node, by, places):
        kind, *parts = node
        if kind == "name":
            if parts[0] not in unknowns:
                told.names[parts[0]] = None
                return
            told.slopes.add((parts[0], tuple(sorted(by))))
            told.places |= places
            told.free |= not places
        elif kind == "diff":
            walk(parts[0], (*by, parts[1][1]), places)
        elif kind == "at":
            walk(parts[0], by, {**places, parts[1][1]: parts[2]})
            walk(parts[2], (), {})
        else:
            for part in parts:
                if isinstance(part, tuple):
                    walk(part, by, places)

    walk(told.tree, (), {})
    return told


def renamed(text: str, new: dict[str, str]) -> str:
    """The same text with other names, in every way of writing a slope: y', y_x, dy/dx, u_yy."""
    if not new:
        return text
    text = _fractions(text)

    def below(match):
        name = new.get(match[1], match[1])
        return f"{name}_{''.join(new.get(one, one) for one in match[2])}"

    word = re.compile(rf"{FRONT}{NAME}(?!\w)")
    parts = re.split(rf"({FRONT}{NAME}_[{LETTERS}]+(?!\w))", text)
    return "".join(
        BELOW.sub(below, part) if k % 2 else word.sub(lambda m: new.get(m[0], m[0]), part)
        for k, part in enumerate(parts)
    )


def allowed(name: str) -> bool:
    return name not in RESERVED and not re.fullmatch(r"x\d*", name)
