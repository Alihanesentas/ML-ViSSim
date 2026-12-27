"""Trees that cut the plane in two, again and again, and what is built of many of them."""

from dataclasses import dataclass, field

import numpy as np

SAME = 1e-12  # a cut has to gain more than this


@dataclass
class Leaf:
    """A part of the plane: the points in it, and what it answers."""

    rows: np.ndarray
    depth: int
    box: list  # [[left, right], [bottom, top]]
    cut: tuple | None = None  # (axis, place) of its best cut, and what that gains
    gain: float = 0.0


@dataclass
class Cut:
    axis: int
    at: float
    box: list
    gain: float
    rows: int


@dataclass
class Tree:
    cuts: list[Cut] = field(default_factory=list)
    leaves: list[Leaf] = field(default_factory=list)


def best_cut(x, target, weight, least=1, axes=(0, 1)) -> tuple[tuple | None, float]:
    """The cut after which the squared error of the two averages is smallest.

    For targets of 0 and 1 this is the same as the cut with the least Gini impurity.
    """
    best, gain = None, SAME
    if len(x) < 2 * least:
        return best, 0.0
    whole, total = weight.sum(), (weight * target).sum()
    for axis in axes:
        order = np.argsort(x[:, axis], kind="stable")
        places = x[order, axis]
        left, summed = np.cumsum(weight[order])[:-1], np.cumsum((weight * target)[order])[:-1]
        right = whole - left
        with np.errstate(divide="ignore", invalid="ignore"):
            gains = summed**2 / left + (total - summed) ** 2 / right - total**2 / whole
        allowed = (places[1:] > places[:-1]) & (left > 0) & (right > 0)
        allowed[: least - 1] = False
        allowed[len(x) - least :] = False
        gains = np.where(allowed, gains, -np.inf)
        # Of cuts that are equally good the first is taken, whatever the last digits of a processor say.
        k = int(np.argmax(gains >= gains.max() - SAME))
        if gains[k] > gain + SAME:
            best, gain = (axis, (places[k] + places[k + 1]) / 2), float(gains[k])
    return best, gain if best else 0.0


def grow(x, target, weight, depth, least, reach, axes_of=lambda: (0, 1)):
    """Cuts the plane, the most useful cut first. Yields the tree after every cut."""

    def leaf(rows, level, box):
        made = Leaf(rows, level, box)
        if level < depth:
            made.cut, made.gain = best_cut(x[rows], target[rows], weight[rows], least, axes_of())
        return made

    tree = Tree(leaves=[leaf(np.arange(len(x)), 0, [[-reach, reach], [-reach, reach]])])
    yield tree
    while True:
        old = max(tree.leaves, key=lambda one: one.gain)
        if old.cut is None:
            return
        axis, at = old.cut
        tree.cuts.append(Cut(axis, float(at), old.box, old.gain, len(old.rows)))
        parts = []
        for low in (True, False):
            rows = old.rows[(x[old.rows, axis] <= at) == low]
            box = [list(side) for side in old.box]
            box[axis][1 if low else 0] = float(at)
            parts.append(leaf(rows, old.depth + 1, box))
        place = next(i for i, one in enumerate(tree.leaves) if one is old)
        tree.leaves[place : place + 1] = parts
        yield tree


def inside(places: np.ndarray, box: list, reach: float) -> np.ndarray:
    """Which places lie in a part of the plane. The parts at the edge have no end."""
    held = np.ones(len(places), dtype=bool)
    for axis, (low, high) in enumerate(box):
        if low > -reach:
            held &= places[:, axis] > low
        if high < reach:
            held &= places[:, axis] <= high
    return held


def answers(tree: Tree, places: np.ndarray, reach: float, value) -> np.ndarray:
    """What the tree says at every place; `value` turns the rows of a leaf into its answer."""
    said = np.zeros(len(places))
    for one in tree.leaves:
        said[inside(places, one.box, reach)] = value(one.rows)
    return said


def last(steps):
    """The last thing that steps yield."""
    for one in steps:  # noqa: B007
        pass
    return one
