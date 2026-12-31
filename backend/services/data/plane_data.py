"""Points with two features, each of one of two classes."""

from dataclasses import dataclass

import numpy as np

from core.errors import InvalidInput


@dataclass(frozen=True, eq=False)
class Points:
    x: np.ndarray  # (rows, 2)
    y: np.ndarray  # 0 or 1


def _moons(rng, side):
    angle = np.pi * rng.random(side.size)
    up = side == 0
    return np.stack(
        [np.cos(angle) * np.where(up, 1, -1) + np.where(up, -0.5, 0.5),
         np.sin(angle) * np.where(up, 1, -1) + np.where(up, -0.25, 0.25)], axis=1
    )  # fmt: skip


def _circles(rng, side):
    angle, radius = 2 * np.pi * rng.random(side.size), np.where(side == 0, 1.3, 0.55)
    return radius[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)


def _squares(rng, side):
    x = rng.uniform(0.1, 1.3, (side.size, 2)) * rng.choice([-1, 1], (side.size, 1))
    x[:, 1] *= np.where(side == 0, 1, -1)
    return x


def _spirals(rng, side):
    turn = np.sqrt(rng.random(side.size))
    angle = 3.5 * np.pi * turn + np.pi * side
    return (1.45 * turn)[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)


def _clouds(rng, side):
    return rng.normal(size=(side.size, 2)) * 0.25 + np.where(side == 0, -0.6, 0.6)[:, None]


SHAPES = {
    "moons": ("Two moons", _moons),
    "circles": ("Circle in a ring", _circles),
    "squares": ("Four corners (XOR)", _squares),
    "spirals": ("Two spirals", _spirals),
    "clouds": ("Two Gaussians", _clouds),
}


def make_points(shape: str, rows: int, noise: float, wrong: float, seed: int) -> Points:
    """`noise` moves the points, `wrong` is the share of them with the label of the other class."""
    if shape not in SHAPES:
        raise InvalidInput(f"shape must be one of {', '.join(SHAPES)}")
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.arange(rows) % 2)
    x = SHAPES[shape][1](rng, y) + noise * rng.normal(size=(rows, 2))
    turned = rng.permutation(rows)[: round(wrong * rows)]
    y = y.copy()
    y[turned] = 1 - y[turned]
    return Points(x, y.astype(float))
