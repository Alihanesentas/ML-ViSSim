"""How sure a prediction is: an interval that holds a new row as often as it says.

Two ways lead there. The first works for every model and asks nothing of the noise: the model is
trained once without each fold, and how far off it is on the rows it has not seen becomes the width
(CV+, Barber, Candès, Ramdas and Tibshirani 2021). It holds at least 1 - 2a of the new rows, and
close to 1 - a in practice, as long as they come from where the others came from. The second is the
formula for least squares. It is exact if the model is right and the noise is normal and even.

For two classes there is no interval. There the question is whether a chance of 70 % comes true in
70 % of the cases, also measured on rows that the model has not seen.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from core.errors import InvalidInput
from services.playground import fair_test
from services.playground.own_data import Rows
from services.playground.own_model import OwnModel

FOLDS = 10
PLACES = 41
BINS = 10
# A longer table adds nothing to a quantile.
MOST = 2000


@dataclass(frozen=True)
class Band:
    """`around` gives the lower and the upper end for some columns."""

    around: Callable[[dict], tuple[np.ndarray, np.ndarray]]
    sure: str


def _some(rows: Rows) -> Rows:
    """Not more rows than needed, from everywhere: the end of a table may differ from its start."""
    if rows.size <= MOST:
        return rows
    order = np.random.default_rng(0).permutation(rows.size)
    if fair_test.two_classes(rows.y):
        # Both classes keep their share, and the rarer one at least a row.
        order = order[np.argsort(rows.y[order], kind="stable")]
        order = order[np.linspace(0, rows.size - 1, MOST).round().astype(int)]
    return rows.take(np.sort(order[:MOST]))


def _folds(model: OwnModel, learning, rows: Rows, seed: int) -> list[tuple]:
    """The weights learned without each fold, and the rows of that fold."""
    test = fair_test.Test(folds=min(FOLDS, rows.size), rounds=1, seed=seed, scaled=False)
    found = []
    algorithm, first, steps, batch = learning
    for seen, left in fair_test.splits(rows.y, test):
        w, _cost, _moving = fair_test.learned(
            model, algorithm, first, steps, batch, rows.take(seen)
        )
        if w is None:
            raise InvalidInput("The training diverged on a part of the rows. Use a smaller step.")
        found.append((w, left))
    return found


def cross(model: OwnModel, learning, rows: Rows, level: float, seed: int = 0) -> Band:
    """CV+: the quantiles of what the models without a row say, moved by how far off they were."""
    rows, count = _some(rows), min(rows.size, MOST)
    low, high = np.floor((1 - level) * (count + 1)), np.ceil(level * (count + 1))
    if low < 1:
        raise InvalidInput(
            f"An interval of {100 * level:g} % needs at least {int(np.ceil(1 / (1 - level)))} rows"
        )
    folds = _folds(model, learning, rows, seed)
    off, fold = np.empty(count), np.empty(count, dtype=int)
    for k, (w, left) in enumerate(folds):
        off[left], fold[left] = np.abs(model.predict(rows.take(left), w) - rows.y[left]), k
    if not np.isfinite(off).all():
        raise InvalidInput("The model gives no number for some of the rows")

    def around(columns: dict) -> tuple[np.ndarray, np.ndarray]:
        size = len(next(iter(columns.values())))
        there = Rows(columns, np.zeros(size))
        said = np.array([np.broadcast_to(model.predict(there, w), size) for w, _left in folds])
        below, above = said[fold] - off[:, None], said[fold] + off[:, None]
        ends = np.partition(below, int(low) - 1, 0), np.partition(above, int(high) - 1, 0)
        return ends[0][int(low) - 1], ends[1][int(high) - 1]

    return Band(around, "any model and any noise, if new rows come from the same source")


def exact(model: OwnModel, rows: Rows, level: float) -> Band:
    """The interval of least squares, for a model that is linear in its weights."""
    from scipy.special import stdtrit

    size, none = len(model.learned), np.zeros(len(model.learned))

    def design(there: Rows) -> tuple[np.ndarray, np.ndarray]:
        rest = np.broadcast_to(model.predict(there, none), there.size)
        return np.column_stack([model.predict(there, one) - rest for one in np.eye(size)]), rest

    (x, rest), free = design(rows), rows.size - size
    if free < 1:
        raise InvalidInput(f"This interval needs more rows than the {size} weights")
    # Columns of very different sizes are brought to the same one.
    wide = np.sqrt((x**2).mean(axis=0))
    if not (wide > 0).all() or np.linalg.matrix_rank(x / wide) < size:
        raise InvalidInput("The weights are not determined by the rows, so there is no formula")
    q, r = np.linalg.qr(x / wide)
    w = np.linalg.solve(r, q.T @ (rows.y - rest))
    spread = np.sqrt(((rows.y - rest - x / wide @ w) ** 2).sum() / free)
    far = stdtrit(free, 0.5 + level / 2) * spread

    def around(columns: dict) -> tuple[np.ndarray, np.ndarray]:
        size = len(next(iter(columns.values())))
        x, rest = design(Rows(columns, np.zeros(size)))
        middle = rest + x / wide @ w
        pull = np.linalg.solve(r.T, (x / wide).T)
        half = far * np.sqrt(1 + (pull**2).sum(axis=0))
        return middle - half, middle + half

    return Band(around, "a model that is right, with normal noise of the same size everywhere")


def covered(band: Band, rows: Rows) -> dict:
    """In how many of the rows the truth lies inside."""
    low, high = band.around(rows.columns)
    inside = (rows.y >= low) & (rows.y <= high)
    return {"rows": rows.size, "inside": int(inside.sum()), "width": float(np.mean(high - low))}


def along(band: Band, rows: Rows, held: dict[str, float]) -> dict:
    """The interval over each column, with the others held."""
    told = {}
    for name, x in rows.columns.items():
        places = np.linspace(x.min(), x.max(), PLACES)
        low, high = band.around(
            {one: places if one == name else np.full(PLACES, held[one]) for one in rows.columns}
        )
        told[name] = {"places": places.tolist(), "low": low.tolist(), "high": high.tolist()}
    return told


def calibration(model: OwnModel, learning, rows: Rows, chance, seed: int = 0) -> dict:
    """How often a chance comes true, for rows that the model has not learned from."""
    rows = _some(rows)
    said = np.empty(rows.size)
    for w, left in _folds(model, learning, rows, seed):
        said[left] = chance(model.predict(rows.take(left), w))
    if not (np.isfinite(said).all() and said.min() >= 0 and said.max() <= 1):
        raise InvalidInput("The model gives no chance between 0 and 1")
    bins, y = np.minimum((said * BINS).astype(int), BINS - 1), rows.y
    told = []
    for k in range(BINS):
        here = bins == k
        if not here.any():
            continue
        n, share = int(here.sum()), float(y[here].mean())
        # Wilson: where the true share can be, with 95 %.
        z = 1.959964
        middle = (share + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z / (1 + z**2 / n) * np.sqrt(share * (1 - share) / n + z**2 / (4 * n**2))
        told.append(
            {
                "said": float(said[here].mean()),
                "true": share,
                "rows": n,
                "low": float(max(0, middle - half)),
                "high": float(min(1, middle + half)),
            }
        )
    off = sum(one["rows"] * abs(one["said"] - one["true"]) for one in told) / rows.size
    return {"bins": told, "off": off, "brier": float(np.mean((said - y) ** 2)), "rows": rows.size}
