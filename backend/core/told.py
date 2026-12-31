"""The equations of a step, with the numbers it was calculated with, for the screen Math of the lab.

Nothing is calculated here. A line gets the formula as it stands in the literature, the numbers that go
into it, and what the calculation of the step itself has made of them. `tests/unit/test_told.py` puts the
numbers into every formula and compares: a formula that is not the one that was calculated fails.
"""

from collections.abc import Iterable

import numpy as np

DIGITS = 6  # as many as are sent. The page shows three or four


def line(text: str, value, **given) -> dict:
    """`K = P/(P + R)` with the numbers of P and R, and K. Without `given` it is only named."""
    row = {"text": text, "value": float(value)}
    return row | {"given": {name: float(one) for name, one in given.items()}} if given else row


def note(text: str, value) -> dict:
    """A number that is told in words, such as how many were accepted."""
    return {"text": text, "value": float(value), "words": True}


def inside(row: dict, *equations: dict) -> dict:
    """A line that can be opened. Every equation in it has lines and a total."""
    return row | {"below": [{"rows": one["rows"], "total": one.get("total")} for one in equations]}


def equation(lead: str, *rows: dict | Iterable[dict], total=None, best=None) -> dict:
    """Lines below each other. With a `total` they are the terms of a sum: (what it is, its value).

    `best`: "max" or "min" if the lines are answers to choose from, or the number of the one chosen."""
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


def terms(lead: str, text: str, pairs: Iterable[tuple], total: tuple, most: int = 40) -> dict:
    """A sum of products `w*x`: `text` names both with {} for the number of the term. Only the `most`
    largest are sent one by one, and the others as one line."""
    a, b = text.split("*")
    all_ = [
        (k, float(u), float(v)) if len(pair) == 2 else (pair[0], float(pair[1]), float(pair[2]))
        for k, pair in enumerate(pairs, 1)
        for u, v in [pair[-2:]]
    ]
    large = sorted(sorted(all_, key=lambda one: -abs(one[1] * one[2]))[:most])
    rows = [
        line(
            text.replace("{}", str(k)),
            u * v,
            **{a.replace("{}", str(k)): u, b.replace("{}", str(k)): v},
        )
        for k, u, v in large
    ]
    rest = len(all_) - len(large)
    if rest:
        rows.append(
            note(
                f"{rest} smaller term{'s' * (rest > 1)}",
                total[1] - sum(row["value"] for row in rows),
            )
        )
    return equation(lead, rows, total=total)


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
