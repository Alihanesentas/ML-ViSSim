"""The data on the desk of the lab, for a page that would otherwise make up its own.

The rows are those to learn from, never the test rows. The pages draw in a fixed field, so every
column is moved and stretched to fill it. What a page needs and does not get is said, and nothing
is ever made up in its place.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from core.errors import InvalidInput

MOST, FEWEST, MOST_COLUMNS = 3000, 5, 12
EDGE = 1.5  # a scaled column goes from -EDGE to EDGE
HELD_BACK = 0.25  # of the rows, to say how well a method does on new ones


@dataclass(frozen=True, eq=False)
class Scale:
    middle: np.ndarray
    half: np.ndarray

    def into(self, x, edge=EDGE) -> np.ndarray:
        return (x - self.middle) / self.half * edge


@dataclass(frozen=True)
class Given:
    """`x` holds a row for every row and a number for every column. Equal data are the same key."""

    names: tuple[str, ...]
    rows: tuple[tuple[float, ...], ...]
    target: str = ""
    y: tuple[float, ...] = ()

    @cached_property
    def x(self) -> np.ndarray:
        return np.array(self.rows, float)

    @cached_property
    def answer(self) -> np.ndarray:
        return np.array(self.y, float)

    def scaled(self, edge: float = EDGE) -> np.ndarray:
        """All columns, each over the whole width of the field."""
        return scale_of(self.x, self.names).into(self.x, edge)

    def plane(self, edge: float = EDGE) -> np.ndarray:
        if self.x.shape[1] != 2:
            raise InvalidInput("This needs two columns with numbers")
        return self.scaled(edge)

    def curve(self, edge: float = EDGE) -> tuple[np.ndarray, np.ndarray]:
        """One column and the target, both over the field."""
        if self.x.shape[1] != 1 or not self.y:
            raise InvalidInput("This needs one column and a target y")
        y = self.answer[:, None]
        return self.scaled(edge)[:, 0], scale_of(y, (self.target or "y",)).into(y, edge)[:, 0]

    @cached_property
    def unit(self) -> float:
        """How much of y one unit of a curve is."""
        return float(np.ptp(self.answer)) / 2 / EDGE

    def classes(self, edge: float = EDGE) -> tuple[np.ndarray, np.ndarray]:
        """Two columns, and the class of every row: 0 or 1."""
        y = self.answer
        if not y.size or not np.isin(y, (0, 1)).all() or np.ptp(y) == 0:
            raise InvalidInput("This needs a target with two classes, 0 and 1")
        if min((y == 0).sum(), (y == 1).sum()) < FEWEST:
            raise InvalidInput(f"This needs at least {FEWEST} rows of each class")
        return self.plane(edge), y.astype(int)

    def held(self, seed: int) -> np.ndarray:
        """Which rows are kept back to measure a method, with the same share of both classes."""
        count, rng = len(self.rows), np.random.default_rng([seed, 5])
        kept = np.zeros(count, bool)
        two = bool(self.y) and len(set(self.y)) == 2
        for side in sorted(set(self.y)) if two else (None,):
            some = np.arange(count) if side is None else np.flatnonzero(self.answer == side)
            kept[rng.permutation(some)[: max(1, round(HELD_BACK * some.size))]] = True
        return kept


def spread(count: int, most: int) -> np.ndarray:
    """At most so many of `count` rows, evenly over all of them.

    The first rows of a table are often of one kind: it may be sorted."""
    return np.linspace(0, count - 1, min(count, most)).round().astype(int)


def scale_of(x: np.ndarray, names) -> Scale:
    low, high = x.min(axis=0), x.max(axis=0)
    for name, a, b in zip(names, low, high, strict=True):
        if a == b:
            raise InvalidInput(f"{name} has the same value in every row")
    return Scale((low + high) / 2, (high - low) / 2)


def given_in(body: dict) -> Given | None:
    """`given` in the body of a request: {names, rows, target, y}."""
    own = body.get("given")
    if own is None:
        return None
    try:
        names = tuple(str(name)[:40] for name in own["names"])
        x = np.array(own["rows"], dtype=float)
        y = np.array(own.get("y") or [], dtype=float)
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        raise InvalidInput("given needs names, and rows with one number for each") from None
    if x.ndim != 2 or x.shape[1] != len(names) or not 1 <= len(names) <= MOST_COLUMNS:
        raise InvalidInput("given needs names, and rows with one number for each")
    if y.size and y.shape != (len(x),):
        raise InvalidInput("given needs one y for every row")
    if not FEWEST <= len(x) <= MOST:
        raise InvalidInput(f"This needs {FEWEST} to {MOST} rows, and there are {len(x)}")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise InvalidInput("Every value in given has to be a number")
    return Given(
        names, tuple(map(tuple, x.tolist())), str(own.get("target") or "")[:40], tuple(y.tolist())
    )
