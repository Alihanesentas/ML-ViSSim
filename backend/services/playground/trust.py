"""Whether the answer of a network that solves an equation is to be trusted.

A low cost alone is no proof. A network can fall down to a wrong solution that fulfils the law
nearly everywhere, and only a few places near the beginning complain. Four signs tell without a
solution to compare with. All of them can be silent, and the answer is wrong all the same.

    law        at its worst place a law is broken by a good part of its own largest terms
    condition  a value at the beginning or at an edge is missed by a part of the largest value
    between    the cost is far higher at new places than at those the network was asked at
    others     networks with other first weights fulfil the law as well, and say something else
"""

import numpy as np

from core.errors import InvalidInput
from services.playground import walks
from services.playground.own_data import Rows
from services.playground.own_model import OwnModel

# The limits were set on 24 laws and ranges and then tried on 8 others, see docs/exactness.md.
BROKEN, MISSED = 0.2, 0.05
BETWEEN, TINY = 10, 1e-4
APART = 0.05
# A network whose cost is up to so many times as high fulfils the law about as well.
AS_WELL = 3
# More networks trained in the same way, and in the other one: all at once, or piece by piece.
SAME, OTHER, PIECES = 2, 2, 5
# Only the ends are of interest here, so a step costs about half of one that is shown.
MOST_WORK = 2 * walks.MOST_WORK
# How far first weights are moved that no equation gives anew.
MOVED = 0.5


def signs(model: OwnModel, seen: Rows, new: Rows, w: np.ndarray) -> dict:
    """What the equations themselves say about an answer: where they are broken most, how far."""
    cost, fresh = model.calculate_cost(seen, w), model.calculate_cost(new, w)
    worst, missed, place = 0.0, 0.0, {}
    highest = float(np.abs(model.predict(new, w)).max())
    for kind, off, terms in model.breaks(new, w):
        largest = terms.max()
        if kind == "condition":
            largest = max(largest, highest)
            missed = max(missed, float(off.max() / largest) if largest > 0 else 0.0)
            continue
        part = off / largest if largest > 0 else off
        k = int(np.argmax(part))
        if part[k] > worst:
            worst, place = float(part[k]), {n: float(x[k]) for n, x in new.columns.items()}
    found = [
        name
        for name, bad in (
            ("law", worst > BROKEN),
            ("condition", missed > MISSED),
            ("between", fresh > TINY and fresh > BETWEEN * cost),
        )
        if bad
    ]
    numbers = {"broken": worst, "missed": missed, "cost": cost, "fresh": fresh}
    return numbers | {"place": place, "signs": found}


def others(model, seen, new, algorithm, found, starts, steps, batch, growing) -> dict:
    """More networks for the same law, and whether they say the same as the one that was `found`.

    `growing` has for every start how its range grows, or None for all at once.
    """
    if steps * len(starts) * (seen.size + walks.EXTRA) * model.formulas.work > MOST_WORK:
        raise InvalidInput("This is too much work to check: use fewer steps, rows or neurons")
    answer, cost = model.predict(new, found), model.calculate_cost(new, found)
    told = []
    for start, grows in zip(starts, growing, strict=True):
        w = walks.arrive(model, seen, algorithm(), start, steps, batch, grows)
        if w is None:
            continue
        says = model.predict(new, w)
        size = max(np.linalg.norm(says), np.linalg.norm(answer), 1e-300)
        told.append(
            {
                "pieces": grows.pieces if grows else 1,
                "cost": model.calculate_cost(new, w),
                "far": float(np.linalg.norm(says - answer) / size),
                "weights": dict(zip(model.learned, w.tolist(), strict=True)),
            }
        )
    for one in told:
        one["against"] = one["far"] > APART and one["cost"] <= AS_WELL * cost
    return {"cost": cost, "others": told}


def other_start(given: np.ndarray, learned: tuple[str, ...], made: dict, seed: int) -> np.ndarray:
    """First weights for another network. What no equation gives is moved by chance."""
    moved = given + MOVED * np.random.default_rng(seed).normal(size=given.size) * np.maximum(
        np.abs(given), 1
    )
    return np.array([made.get(name, x) for name, x in zip(learned, moved, strict=True)])
