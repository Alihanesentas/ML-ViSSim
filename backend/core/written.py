"""The steps of a formula written out as Python, for formulas calculated thousands of times.

A training asks for the same steps again and again. Going through the list takes longer than the
small tables in it, so the list is turned into the lines somebody would write by hand. They
calculate the same in the same order, so no digit changes. Only numbers and lists go through
here, no jets.
"""

from math import isfinite

import numpy as np


def write(steps: list[tuple], functions: dict, pairs: dict, compare: dict, wanted=None, marks=()):
    """A function of the values that gives the result, and its slope in every `wanted` name by going
    back. Without any `wanted` it gives the result and what stands at the `marks`."""
    known = {"np": np, "real": np.asarray}
    lines, needed = [], []

    def tool(sign: str, one) -> str:
        """The name under which a function is known in the written lines."""
        for name, other in known.items():
            if other is one:
                return name
        name = f"{sign}{len(known)}"
        known[name] = one
        return name

    def put(at: int, line: str) -> None:
        lines.append(f"v{at} = {line}")

    for at, (kind, *parts) in enumerate(steps):
        if kind == "number":
            known[f"v{at}"] = np.float64(parts[0])
            needed.append(False)
            continue
        if kind == "name":
            put(at, f"values[{parts[0]!r}]")
            lines.append(f"if isinstance(v{at}, float | int): v{at} = np.float64(v{at})")
            needed.append(parts[0] in (wanted or ()))
            continue
        given = [f"v{a}" for a in (parts[1:] if kind in ("call", "if") else parts)]
        needed.append(any(needed[a] for a in (parts[1:] if kind in ("call", "if") else parts)))
        if kind == "if":
            left, right, then, other = given
            put(at, f"np.where({tool('c', compare[parts[0]])}({left}, {right}), {then}, {other})")
        elif kind == "call" and parts[0] in pairs:
            first = f"{tool('c', pairs[parts[0]])}({given[0]}, {given[1]})"
            put(at, f"np.where({first}, {given[0]}, {given[1]})")
        elif kind == "call":
            put(at, f"{tool('f', functions[parts[0]][0])}({given[0]})")
        elif kind == "^":
            put(at, f"np.power(real({given[0]}, float), {given[1]})")
        else:
            put(at, f"{given[0]} {kind} {given[1]}")

    if wanted is None:
        seen = ", ".join("None" if at is None else f"v{at}" for at in marks)
        return _ready([*lines, f"return v{len(steps) - 1}, [{seen}]"], known)

    pulled, found = {len(steps) - 1}, {}
    lines.append(f"p{len(steps) - 1} = 1.0")

    def pull(part: int, line: str) -> None:
        if needed[part]:
            lines.append(f"p{part} = p{part} + {line}" if part in pulled else f"p{part} = {line}")
            pulled.add(part)

    for at in range(len(steps) - 1, -1, -1):
        if at not in pulled or not needed[at]:
            continue
        kind, *parts = steps[at]
        p, v = f"p{at}", f"v{at}"
        if kind == "name":
            found[parts[0]] = p
        elif kind in ("if", "call") and (kind == "if" or parts[0] in pairs):
            signs, (*_, a, b) = compare if kind == "if" else pairs, parts
            left, right = parts[1:3]
            lines.append(f"first = real({tool('c', signs[parts[0]])}(v{left}, v{right}))")
            pull(a, f"{p} * (first * 1.0)")
            pull(b, f"{p} * (~first * 1.0)")
        elif kind == "call":
            pull(parts[1], f"{p} * {tool('s', functions[parts[0]][1])}(v{parts[1]})")
        else:
            a, b = parts
            if kind == "+":
                pull(a, p)
                pull(b, p)
            elif kind == "-":
                pull(a, p)
                pull(b, f"{p} * -1.0")
            elif kind == "*":
                pull(a, f"{p} * v{b}")
                pull(b, f"{p} * v{a}")
            elif kind == "/":
                pull(a, f"{p} * (1 / v{b})")
                pull(b, f"{p} * (-{v} / v{b})")
            else:
                known["power"] = _power
                fixed = steps[b][1] if steps[b][0] == "number" else 0
                if fixed and isfinite(fixed):
                    pull(a, f"{p} * (v{b} * np.power(real(v{a}, float), {fixed - 1.0!r}))")
                else:
                    pull(a, f"{p} * power(v{a}, v{b})")
                pull(b, f"{p} * ({v} * np.log(v{a}))")
    slopes = ", ".join(f"{name!r}: {p}" for name, p in found.items())
    lines.append(f"return v{len(steps) - 1}, {{{slopes}}}")
    return _ready(lines, known)


def _ready(lines: list[str], known: dict):
    # A name that somebody typed in only stands in the lines as a text. All else is written here.
    body = "\n".join(f"    {line}" for line in lines)
    exec(f"def go(values):\n{body}\n", known)
    return known["go"]


def _power(u, v):
    """The slope of u^v in u. Written so that 0^2 has the slope 0 and not 0/0."""
    safe = np.where(v == 0, 1.0, np.asarray(v, float) - 1)
    return np.where(v == 0, 0.0, v * np.power(np.asarray(u, float), safe))
