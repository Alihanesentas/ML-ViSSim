"""What somebody can ask about a model they have built: is it calculated right, and is it luck?"""

import numpy as np

from core.errors import InvalidInput
from services.playground import fair_test, walks
from services.playground.own_data import Rows
from services.playground.own_model import OwnModel

STEP = 1e-5
STARTS = 6
# A matrix for more weights than this takes longer than anybody waits.
MOST_BENT = 200
# So many numbers tell two answers apart.
MARKS = 6
# By these parts of its own value every weight is moved.
MOVES = (-0.1, -0.01, 0.01, 0.1)
# For more weights than this nobody reads a list.
MOST_MOVED = 500


def slope(model: OwnModel, data: Rows, at: np.ndarray) -> dict:
    """The exact slope against the difference of two costs, for every weight."""
    exact = model.calculate_gradient_at_point(data, at)
    steps = np.diag(STEP * np.maximum(1, np.abs(at)))
    up, down = model.costs_at(data, at + steps), model.costs_at(data, at - steps)
    measured = (up - down) / (2 * np.diag(steps))
    off = np.abs(exact - measured)
    # What the last digits of the cost alone can do to such a difference.
    cost = abs(model.calculate_cost(data, at))
    noise = np.finfo(float).eps * max(1.0, cost) / np.diag(steps)
    good = np.isfinite(off)
    k = int(np.argmax(np.where(good, off, -1)))
    return {
        "weights": len(at),
        "size": float(np.linalg.norm(exact)),
        "off": float(off[k]) if good.any() else None,
        "worst": model.learned[k],
        "exact": float(exact[k]),
        "measured": float(measured[k]),
        "noise": float(noise.max()),
        "without": int((~good).sum()),
    }


def starts(model, seen: Rows, new: Rows, algorithm, start, at, steps: int, batch: int) -> dict:
    """The same training from other first weights, drawn as widely as the given ones lie."""
    if steps * STARTS * (seen.size + walks.EXTRA) * model.formulas.work > walks.MOST_WORK:
        raise InvalidInput("This is too much work to check: use fewer steps or rows")
    wide = max(float(np.sqrt(np.mean(start**2))), 0.5)
    answer, told = model.predict(new, at), []
    size = np.linalg.norm(answer - answer.mean()) or 1.0
    for seed in range(STARTS):
        first = np.random.default_rng(seed + 1).normal(scale=wide, size=start.size)
        w = walks.arrive(model, seen, algorithm(), first, steps, batch, None)
        if w is None:
            told.append(None)
            continue
        told.append(
            {
                "cost": float(model.calculate_cost(seen, w)),
                "new": float(model.calculate_cost(new, w)),
                # How far its answers lie from the first ones, as a part of their ups and downs.
                "off": float(np.linalg.norm(model.predict(new, w) - answer) / size),
            }
        )
    own = {
        "cost": float(model.calculate_cost(seen, at)),
        "new": float(model.calculate_cost(new, at)),
    }
    return {"own": own, "others": told}


def plane_of(directions, count: int) -> np.ndarray:
    """Two directions in the space of all weights, as the page has sent them."""
    try:
        plane = np.array(directions, dtype=float)
    except (TypeError, ValueError):
        plane = np.empty(0)
    if plane.shape != (2, count) or not np.isfinite(plane).all():
        raise InvalidInput("directions must be two lists with a number for every weight")
    return plane


def bend(model: OwnModel, data: Rows, at: np.ndarray, directions=None) -> dict:
    """The eigenvalues of the exact Hessian, and of the same matrix within a plane."""
    if len(at) > MOST_BENT:
        raise InvalidInput(f"The curvature is calculated for up to {MOST_BENT} weights")
    whole = model.calculate_hessian(data, at)
    if not np.isfinite(whole).all():
        raise InvalidInput("The cost has no curvature here")
    whole = (whole + whole.T) / 2
    found = {"values": np.linalg.eigvalsh(whole)[::-1].tolist()}
    if directions is not None:
        plane = plane_of(directions, len(at))
        size, ways = np.linalg.eigh(plane @ whole @ plane.T)
        found["plane"] = {"values": size[::-1].tolist(), "ways": ways[:, ::-1].T.tolist()}
    return found


def effects(model: OwnModel, data: Rows, at: np.ndarray) -> dict:
    """What every weight alone does to the cost: its slope, its bend, and the change of the cost
    when it moves by a part of its own value. None where that is no number."""
    count = len(at)
    if count > MOST_MOVED:
        raise InvalidInput(f"The effects are calculated for up to {MOST_MOVED} weights")
    if count * len(MOVES) * data.size * max(model.formulas.work, 1) > walks.MOST_WORK:
        raise InvalidInput("This is too much work: use fewer rows or weights")
    cost = model.calculate_cost(data, at)
    steps = (
        np.array(MOVES)[None, :, None] * at[:, None, None] * np.eye(count)[:, None, :]
    ).reshape(-1, count)
    changes = (model.costs_at(data, at + steps) - cost).reshape(count, len(MOVES))
    # The matrix of all weights is only made where it is quick enough, as for its eigenvalues.
    bends = np.diag(model.calculate_hessian(data, at)) if count <= MOST_BENT else [np.nan] * count
    return {
        "weights": list(model.learned),
        "cost": _finite([cost])[0],
        "moves": list(MOVES),
        "slope": _finite(model.calculate_gradient_at_point(data, at)),
        "bend": _finite(bends) if count <= MOST_BENT else None,
        "changes": [_finite(one) for one in changes],
    }


def _finite(values) -> list[float | None]:
    return [float(v) if np.isfinite(v) else None for v in values]


def pulls(model: OwnModel, seen: Rows, places: np.ndarray) -> list[list[float | None]]:
    """For every term of a written cost how hard it pulls at the weights, at some places."""
    counted = [(1.0, one) for one in model.formulas.terms()]
    if len(places) * seen.size * max(model.formulas.work, 1) > walks.MOST_WORK:
        raise InvalidInput("This is too much work: use fewer rows or weights")
    found = [model.slopes_of(counted, seen, w) for w in places]
    return [[v if np.isfinite(v) else None for v in one] for one in zip(*found, strict=True)]


def arrivals(model: OwnModel, seen: Rows, algorithm, places: np.ndarray, steps, batch) -> list:
    """Where a training ends from each place: its cost, and a mark that equal answers share.

    Two sets of weights can be the same model, as when two neurons change places. So the mark comes
    from what the model says, and not from its weights.
    """
    if steps * len(places) * (seen.size + walks.EXTRA) * model.formulas.work > walks.MOST_WORK:
        raise InvalidInput("This is too much work for a map: use fewer steps, rows or weights")
    looks = np.random.default_rng(0).normal(size=(MARKS, seen.size)) / np.sqrt(seen.size)
    told = []
    for place in places:
        w, cost, moving = fair_test.learned(model, algorithm, place, steps, batch, seen)
        if w is None:
            told.append(None)
            continue
        said = np.broadcast_to(model.predict(seen, w), seen.size)
        told.append({"cost": cost, "mark": (looks @ said).tolist(), "moving": bool(moving)})
    return told
