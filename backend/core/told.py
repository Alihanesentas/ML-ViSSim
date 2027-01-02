"""The equations of a step, with the numbers it was calculated with, for the screen Math of the lab.

Nothing is calculated here. A line gets the formula as it stands in the literature, the numbers that
go into it, and what the calculation of the step itself has made of them. `tests/unit/test_told.py`
puts the numbers into every formula and compares: a formula that is not the one that was calculated
fails.
"""

from collections.abc import Callable, Iterable

import numpy as np

DIGITS = 6  # as many as are sent. The page shows three or four


def line(text: str, value, **given) -> dict:
    """`K = P/(P + R)` with the numbers of P and R, and K. Without `given` it is only named."""
    row = {"text": text, "value": float(value)}
    return row | {"given": {name: float(one) for name, one in given.items()}} if given else row


def about(told: dict, *places, line: str | None = None, **part) -> dict:
    """A line, or an equation with all its lines, and what it speaks of. The page lights it up.

    `places` are places of its picture, `line` is the name of a line in its charts, and `part` is
    what the page calls a part of the picture, such as `point=3`, counted from 0.
    """
    mark = {"at": [[float(v) for v in place] for place in places]} if places else {}
    mark |= {"line": line} if line else {}
    mark |= {"part": {name: int(k) for name, k in part.items()}} if part else {}
    if "rows" in told:
        return told | {"rows": [row | {"mark": mark | row.get("mark", {})} for row in told["rows"]]}
    return told | {"mark": mark | told.get("mark", {})}


def note(text: str, value) -> dict:
    """A number that is told in words, such as how many were accepted."""
    return {"text": text, "value": float(value), "words": True}


def inside(row: dict, *equations: dict) -> dict:
    """A line that can be opened. Every equation in it has lines and a total."""
    return row | {"below": [{"rows": one["rows"], "total": one.get("total")} for one in equations]}


def equation(lead: str, *rows: dict | Iterable[dict], total=None, best=None) -> dict:
    """Lines below each other. With a `total` they are the terms of a sum: (what it is, its value).

    `best`: "max" or "min" if the lines are answers to choose from, or the number of the chosen one.
    """
    rows = [one for row in rows for one in ([row] if isinstance(row, dict) else row)]
    told = {"lead": lead, "rows": rows}
    if total is not None:
        told["total"] = {"text": total[0], "value": float(total[1])}
    if best is not None:
        values = [row["value"] for row in rows]
        at = best if isinstance(best, int) else int(getattr(np, f"arg{best}")(values))
        rows[at] = rows[at] | {"best": True}
        told["choice"] = True
    return told


def largest(rows: list[dict], most: int, total: float) -> list[dict]:
    """The `most` largest lines of a sum in their order, and the others as one line."""
    order = sorted(range(len(rows)), key=lambda k: -abs(rows[k]["value"]))
    kept = [rows[k] for k in sorted(order[:most])]
    rest = len(rows) - len(kept)
    if not rest:
        return kept
    left = float(total) - sum(row["value"] for row in kept)
    return [*kept, note(f"{rest} more term{'s' * (rest > 1)}", left)]


def terms(
    lead: str,
    text: str,
    pairs: Iterable[tuple],
    total: tuple,
    most: int = 40,
    plus=None,
    below: Callable[..., list[dict]] | None = None,
    at=None,
) -> dict:
    """A sum of products `w*x`: `text` names both with {} for the number of the term, which is given
    before the two values or counted from 1. `plus` is one more line that belongs to the total.
    `below` gives the equations that a term opens into, by the number of the term. `at` are the
    places in the picture that the terms come from, one for each, as a list."""
    a, b = text.split("*")
    rows = []
    for k, pair in enumerate(pairs, 1):
        name, u, v = pair if len(pair) == 3 else (k, *pair)
        given = {a.replace("{}", str(name)): u, b.replace("{}", str(name)): v}
        row = line(text.replace("{}", str(name)), float(u) * float(v), **given)
        row = row if at is None else about(row, at[k - 1])
        rows.append(inside(row, *below(name)) if below else row)
    products = total[1] - (plus["value"] if plus else 0)
    return equation(lead, largest(rows, most, products), [plus] if plus else [], total=total)


def mean_of(
    lead: str, name: str, each: Iterable[tuple], value, below=None, most: int = 400
) -> dict:
    """A mean as the sum of its parts `name_i/n`, with (number of the row, value) in `each`."""
    each = list(each)
    rows = []
    for at, one in each:
        row = line(f"{name}_{at}/n", one / len(each), **{f"{name}_{at}": one, "n": len(each)})
        rows.append(inside(row, *below(at)) if below else row)
    return equation(lead, largest(rows, most, value), total=("mean", value))


def packed(equations: list[dict]) -> list[dict]:
    """The same with as many digits as the page can use. What is not a number is sent as nothing."""

    def fewer(one):
        if isinstance(one, dict):
            return {name: fewer(more) for name, more in one.items()}
        if isinstance(one, list):
            return [fewer(more) for more in one]
        if isinstance(one, float):
            return float(f"{one:.{DIGITS}g}") if np.isfinite(one) else None
        return one

    return fewer(equations)


def relative(name: str, found, right, value) -> dict:
    """The error against a known answer as a part of its size: `value`, with both of its sums."""
    found, right = np.asarray(found, float), np.asarray(right, float)
    sums = {"S": float(((found - right) ** 2).sum()), "S_0": float((right**2).sum())}
    return line(f"{name} = sqrt(S/S_0)", value, **sums)
