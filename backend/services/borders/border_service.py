"""Learns a border between two classes and keeps its steps, with a picture of the plane."""

from dataclasses import dataclass

import numpy as np

from core.errors import InvalidInput
from core.packing import packed, packed_bytes
from core.told import packed as short_math
from services.borders import border_steps as steps
from services.borders.border_steps import Learner
from services.data.given import Given
from services.data.plane_data import SHAPES, make_points

KINDS = {name: label for name, (label, _) in SHAPES.items()} | {"own": "Own points only"}
SMOOTH, CUT = 65, 81  # places along each side of the pictures; straight cuts need more
SMALL = 41
EMPTY = ("perceptron", "street", "tree", "gradient")  # these begin before their first step
MOST_KEPT = 100  # of more steps, some are left out, more of the late ones


@dataclass(frozen=True)
class Mix:
    """What the points are made of. The same mix gives the same points."""

    kind: str = "moons"
    rows: int = 200
    noise: float = 0.2
    wrong: float = 0.0
    seed: int = 0
    apart: float = 0.3  # share of the points that are kept for the test
    added: tuple[tuple[float, float, int], ...] = ()
    given: Given | None = None  # rows of a table, in place of made ones


@dataclass(frozen=True, eq=False)
class Classes:
    x: np.ndarray
    y: np.ndarray  # 0 or 1
    test: np.ndarray  # which points are not learned from
    reach: float


def make_classes(mix: Mix) -> Classes:
    x, y, test = np.empty((0, 2)), np.empty(0), np.empty(0, dtype=bool)
    if mix.given:
        x, y = mix.given.classes()
        y, test = y.astype(float), mix.given.held(mix.seed)
    elif mix.kind != "own":
        made = make_points(mix.kind, mix.rows, mix.noise, mix.wrong, mix.seed)
        x, y = made.x, made.y
        test = np.arange(mix.rows) >= mix.rows - round(mix.apart * mix.rows)
    if mix.added:
        added = np.array(mix.added, dtype=float)
        x, y = np.concatenate([x, added[:, :2]]), np.concatenate([y, added[:, 2]])
        test = np.concatenate([test, np.zeros(len(added), dtype=bool)])
    reach = max(2.0, np.ceil(np.abs(x).max(initial=0) * 5 + 0.25) / 5)
    return Classes(x, y, test, float(reach))


def learn(classes: Classes, learner: Learner) -> dict:
    """The steps of one method. All of them up to a hundred, otherwise a hundred of them."""
    side = CUT if learner.method in ("tree", "forest", "ada", "gradient", "nearest") else SMOOTH
    kept, count = _run(classes, learner, side, MOST_KEPT)
    rows, field = len(classes.x), side * side
    # The equations are about the first test point, or about the first of all.
    one = int(classes.test.argmax())
    name = f"Test point {one + 1}" if classes.test.any() else "Point 1"
    names = np.flatnonzero(~classes.test) + 1
    first = 0 if learner.method in EMPTY else 1
    frames, weights = [], []
    for k, score, told in kept:
        told = dict(told)
        written = told.pop("math", None)
        if "weights" in told:
            weights.append(told.pop("weights"))
        frames.append({"step": k + first, **_marks(classes, score[:rows]), **told})
        if written:
            frames[-1]["math"] = short_math(written(one, name, names))
    if weights and len(weights) < len(kept):  # gradient boosting begins without a tree
        weights.insert(0, np.ones(len(weights[0])))
    scores = np.array([score for _, score, _ in kept])
    return {
        "points": classes.x.tolist(),
        "made": classes.y.astype(int).tolist(),
        "test": classes.test.astype(int).tolist(),
        "reach": classes.reach,
        "side": side,
        "steps": count + first,
        "frames": frames,
        "scores": _short(scores[:, :rows]),
        "field": _short(scores[:, rows : rows + field]),
        "weights": packed(weights),
    }


def judge(classes: Classes, learner: Learner) -> dict:
    """Only how it ends: for comparing many methods, or many values of one setting."""
    kept, _ = _run(classes, learner, SMALL, 1)
    _, score, _ = kept[-1]
    rows = len(classes.x)
    return {
        "side": SMALL,
        "reach": classes.reach,
        "field": _short(score[rows:]),
        **_marks(classes, score[:rows]),
    }


def _run(classes: Classes, learner: Learner, side: int, most: int):
    learned = ~classes.test
    x, y = classes.x[learned], classes.y[learned]
    if len(np.unique(y)) < 2:
        raise InvalidInput("There must be points of both classes to learn from")
    places = np.concatenate([classes.x, field(classes.reach, side)])
    walk = steps.METHODS[learner.method][1](x, y, places, learner, classes.reach)
    taken = list(enumerate(walk))
    if not taken:
        raise InvalidInput("Each class needs at least three points to estimate its shape")
    kept = _kept(len(taken), most)
    # Pictures are made only of the steps that are shown.
    return [
        (k, score() if callable(score) else score, told)
        for k, (score, told) in (taken[k] for k in kept)
    ], len(taken) - 1


def _kept(count: int, most: int) -> list[int]:
    """All steps, or as many as fit: the first ones, and then with wider and wider gaps."""
    if most == 1:
        return [count - 1]
    if count <= most:
        return list(range(count))
    chosen = np.unique(np.round(np.geomspace(1, count, most)).astype(int) - 1)
    return chosen.tolist()


def _marks(classes: Classes, score: np.ndarray) -> dict:
    """The share of points on the right side of the border."""
    right = (score > 0) == (classes.y > 0)
    test = classes.test
    return {
        "train": float(right[~test].mean()),
        "test": float(right[test].mean()) if test.any() else None,
    }


def field(reach: float, side: int) -> np.ndarray:
    """Places from the top left to the bottom right, as a picture is drawn, edges included."""
    line = np.linspace(-reach, reach, side)
    a, b = np.meshgrid(line, -line)
    return np.stack([a.ravel(), b.ravel()], axis=1)


def _short(scores: np.ndarray) -> str:
    """Scores between -1 and 1 in two bytes each. What is just above 0 stays above it."""
    whole = np.clip(scores, -1, 1) * 32767
    whole = np.where(whole > 0, np.ceil(whole), np.floor(whole))
    return packed_bytes(whole.astype("<i2"))
