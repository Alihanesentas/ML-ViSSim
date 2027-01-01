"""Points on a plane without labels, made from known groups, and points a person added."""

from dataclasses import dataclass

import numpy as np

from core.errors import InvalidInput
from services.data.plane_data import SHAPES, make_points

KINDS = {"blobs": "Blobs", **{name: label for name, (label, _) in SHAPES.items()}}
KINDS["own"] = "Own points only"
FIELD = 1.8  # stray points lie between -FIELD and FIELD on both axes
STRAY, ADDED = -1, -2


@dataclass(frozen=True)
class Recipe:
    """What the points are made of. The same recipe gives the same points."""

    kind: str = "blobs"
    rows: int = 300
    noise: float = 0.08  # how far the points of a shape are moved
    groups: int = 4  # the rest is for blobs only
    spread: float = 0.2
    uneven: float = 0.0  # 0: all blobs are as large, 1: the last has a tenth of the first
    unlike: float = 0.0  # 0: all blobs are as wide, 1: the widest is six times as wide
    stretch: float = 1.0  # how many times longer than wide a blob is
    strays: float = 0.0  # share of the points that belong to no group
    seed: int = 0
    added: tuple[tuple[float, float], ...] = ()
    given: tuple[tuple[float, float], ...] = ()  # rows of a table, in place of made ones


@dataclass(frozen=True, eq=False)
class Cloud:
    x: np.ndarray  # (rows, 2)
    made: np.ndarray  # the group each point was made from, STRAY or ADDED
    reach: float  # all points lie between -reach and reach


def make_cloud(recipe: Recipe) -> Cloud:
    rng = np.random.default_rng(recipe.seed)
    x, made = np.empty((0, 2)), np.empty(0, dtype=int)
    if recipe.given:
        x, made = np.array(recipe.given, float), np.full(len(recipe.given), ADDED)
    elif recipe.kind != "own":
        strays = round(recipe.strays * recipe.rows)
        rows = recipe.rows - strays
        if recipe.kind == "blobs":
            x, made = _blobs(recipe, rows, rng)
        else:
            points = make_points(recipe.kind, rows, recipe.noise, 0, recipe.seed)
            x, made = points.x, points.y.astype(int)
        x = np.concatenate([x, rng.uniform(-FIELD, FIELD, (strays, 2))])
        made = np.concatenate([made, np.full(strays, STRAY)])
    reach = max(2.0, np.ceil(np.abs(x).max(initial=0) * 5 + 0.25) / 5)
    if recipe.added:
        added = np.array(recipe.added, dtype=float)
        reach = max(reach, np.abs(added).max())
        x = np.concatenate([x, added])
        made = np.concatenate([made, np.full(len(added), ADDED)])
    if not len(x):
        raise InvalidInput("There are no points yet: click into the plane to add some")
    return Cloud(x, made, float(reach))


def _blobs(recipe: Recipe, rows: int, rng) -> tuple[np.ndarray, np.ndarray]:
    count = recipe.groups
    if rows < count:
        raise InvalidInput("There must be at least one point for every blob")
    middles = _apart(count, rng)
    weights = np.linspace(1, 1 - 0.9 * recipe.uneven, count)
    # One point for every blob, and the rest by weight, rounded so that the sum is right.
    until = np.round(np.cumsum(weights) / weights.sum() * (rows - count)).astype(int)
    sizes = 1 + np.diff(until, prepend=0)
    # The large blobs are not always the wide ones.
    wide = rng.permutation(np.linspace(-0.5, 0.5, count) if count > 1 else np.zeros(1))
    widths = recipe.spread * 6 ** (wide * recipe.unlike)
    angles = rng.uniform(0, np.pi, count)
    made = rng.permutation(np.repeat(np.arange(count), sizes))
    long = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    across = np.stack([-np.sin(angles), np.cos(angles)], axis=1)
    drawn = rng.normal(size=(rows, 2)) * widths[made, None]
    root = np.sqrt(recipe.stretch)
    x = middles[made] + drawn[:, :1] * root * long[made] + drawn[:, 1:] / root * across[made]
    return x, made


def _apart(count: int, rng) -> np.ndarray:
    """Places for the blobs. Of a few random places, the one furthest from the others is taken."""
    places = rng.uniform(-1.3, 1.3, (1, 2))
    while len(places) < count:
        tried = rng.uniform(-1.3, 1.3, (8, 2))
        near = np.linalg.norm(tried[:, None] - places, axis=2).min(axis=1)
        places = np.concatenate([places, tried[[near.argmax()]]])
    return places
