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
DEFINED = re.compile(
    rf"\s*(?P<name>{NAME})\s*(?:\((?P<given>[^()]*)\))?\s*=(?!=)\s*(?P<rest>.+)", re.DOTALL
)
WRAPPED = re.compile(rf"diff\(\s*{NAME}\(\s*({NAME})\s*\)\s*,\s*([{LETTERS}])\s*\)")
# y, or yu for the unknown u if there are several.
MEASURED = re.compile(r"(?<![^\W\d])y[^\W\d_]?(?!\w)")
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
    # diff(W(u), t) is a slope of whatever u is.
    found += [(m.start(), m[1], (m[2],)) for m in WRAPPED.finditer(text) if m[1] not in LETTERS]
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
            last = variables[-1]
            along = f"{match[1]}_{last}" if len(last) == 1 else f"diff({match[1]}, {last})"
            raise InvalidInput(f"{match[0]} does not say in which direction. Write {along}")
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
    # How somebody wrote it.
    wrote: str = ""
    slopes: set = field(default_factory=set)
    # Of a condition: every variable that has a fixed value, with the tree of the value.
    places: dict = field(default_factory=dict)
    # Whether an unknown is used at no fixed place. Then it is a law and no condition.
    free: bool = False
    names: dict = field(default_factory=dict)


def understood(text: str, unknowns, what: str = "equation", known: dict | None = None) -> Told:
    """An equation that is spelled out, taken apart. Its tree is the left side minus the right.

    `known` are the functions and short names of somebody's own. They are written out.
    """
    sides = sides_of(text)
    if len(sides) > 2:
        raise InvalidInput(f"The {what} has more than one =")
    trees = [Line(side, what, frozenset({"p", *(known or ())})).tree for side in sides]
    if known:
        trees = [written_out(tree, known) for tree in trees]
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
            # A slope in the unknown itself, as in diff(K(u), u), is no slope of the unknown.
            walk(parts[0], by if parts[1][1] in unknowns else (*by, parts[1][1]), places)
        elif kind == "at":
            walk(parts[0], by, {**places, parts[1][1]: parts[2]})
            walk(parts[2], (), {})
        else:
            for part in parts:
                if isinstance(part, tuple):
                    walk(part, by, places)

    walk(told.tree, (), {})
    return told


# ---- Functions and short names of somebody's own


def defined(lines) -> tuple[dict, list[str]]:
    """Lines such as K(u) = k*exp(u) or q = -K(u) u_x, and the lines that are left.

    What compares with measurements, as u = y does, is an equation. So is a value at one place, as
    in u(0) = 1, and everything with a slope in front of the =.
    """
    known, rest = {}, []
    for line in lines:
        match = DEFINED.fullmatch(line)
        given = match["given"] if match else None
        letters = tuple(one.strip() for one in given.split(",")) if given is not None else ()
        if (
            not match
            or match["name"] == "y"
            or MEASURED.search(match["rest"])
            or not all(re.fullmatch(NAME, one) for one in letters)
        ):
            rest.append(line)
            continue
        name = match["name"]
        if name in RESERVED or any(one in RESERVED for one in letters):
            odd = name if name in RESERVED else next(one for one in letters if one in RESERVED)
            raise InvalidInput(f"{odd} already has a meaning. Give your function another name")
        if name in known:
            raise InvalidInput(f"Two lines say what {name} is")
        known[name] = (letters, match["rest"])
    return known, rest


def read_known(known: dict, unknowns, variables) -> dict:
    """The same with trees instead of texts."""
    functions = frozenset(known)
    return {
        name: (
            letters,
            Line(spelled(text, unknowns, variables), f"line for {name}", functions).tree,
        )
        for name, (letters, text) in known.items()
    }


def written_out(node: tuple, known: dict, now: dict | None = None, inside: tuple = ()) -> tuple:
    """The tree with everything of one's own replaced by what it stands for."""
    now = now or {}

    def again(one, more=None):
        return written_out(one, known, {**now, **(more or {})}, inside)

    def use(name, given):
        letters, tree = known[name]
        if len(given) != len(letters):
            wanted = f"{len(letters)} value{'s' * (len(letters) != 1)}"
            raise InvalidInput(f"{name} takes {wanted}, not {len(given)}")
        if name in inside:
            raise InvalidInput(f"The line for {name} uses itself")
        return written_out(tree, known, dict(zip(letters, given, strict=True)), (*inside, name))

    kind, *parts = node
    if kind == "name":
        if parts[0] in now:
            return now[parts[0]]
        return use(parts[0], ()) if parts[0] in known else node
    if kind == "apply" and parts[0] in known:
        return use(parts[0], [again(one) for one in parts[1:]])
    if kind in ("sum", "prod", "int"):
        # The letter that counts gets a name nobody else can have.
        name, low, high, body = parts
        own = f"{name}·{len(inside)}"
        return (kind, own, again(low), again(high), again(body, {name: ("name", own)}))
    if kind in ("diff", "at"):
        body, by, *value = map(again, parts)
        if by[0] != "name":
            raise InvalidInput("A derivative needs a variable after the comma, as in diff(K(u), u)")
        return (kind, body, by, *value)
    return (kind, *(again(one) if isinstance(one, tuple) else one for one in parts))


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
