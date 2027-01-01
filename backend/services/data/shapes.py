"""Shapes made of strokes, and points spread evenly along them."""

from dataclasses import dataclass, field

import numpy as np

from core.errors import InvalidInput
from services.data.letters import write

SIZE = 1.7  # shapes reach from -SIZE to SIZE along their longer side
WIDE = 2.4  # a line of text may be wider
DOT = 0.05  # a dot counts as a stroke of this length
ANGLE = np.linspace(0, 2 * np.pi, 361)


def _polar(radius, angle=ANGLE):
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)


def _spiral():
    turn = np.linspace(0.04, 1, 500)
    return [_polar(turn, 4.4 * np.pi * turn)]


def _heart():
    x = 16 * np.sin(ANGLE) ** 3
    y = 13 * np.cos(ANGLE) - 5 * np.cos(2 * ANGLE) - 2 * np.cos(3 * ANGLE) - np.cos(4 * ANGLE)
    return [np.stack([x, y], axis=1)]


def _butterfly():
    angle = np.linspace(0, 12 * np.pi, 2000)
    radius = np.exp(np.sin(angle)) - 2 * np.cos(4 * angle) + np.sin((2 * angle - np.pi) / 24) ** 5
    return [_polar(radius, angle) @ np.array([[0.0, 1.0], [1.0, 0.0]])]


def _star():
    corners = _polar(np.where(np.arange(11) % 2, 0.42, 1), np.pi / 2 + np.arange(11) * np.pi / 5)
    return [corners]


def _smile():
    mouth = np.radians(np.linspace(205, 335, 200))
    eyes = [_polar(0.09) + place for place in ((-0.36, 0.3), (0.36, 0.3))]
    return [_polar(1), _polar(0.58, mouth), *eyes]


def _moons():
    half = np.linspace(0, np.pi, 180)
    return [_polar(1, half) + (-0.5, -0.25), _polar(1, half + np.pi) + (0.5, 0.25)]


def _flower():
    angle = np.linspace(0, 4 * np.pi, 1200)
    return [_polar(np.cos(2.5 * angle), angle)]


def _ring():
    corners = _polar(1, np.arange(8) * np.pi / 4)
    return [np.stack([corner, corner]) for corner in corners]


def _dots():
    return [np.array([[x, y], [x, y]], dtype=float) for x in (-1, 0, 1) for y in (-1, 0, 1)]


SHAPES = {
    "spiral": ("Spiral", _spiral),
    "heart": ("Heart", _heart),
    "butterfly": ("Butterfly", _butterfly),
    "star": ("Star", _star),
    "smile": ("Smile", _smile),
    "rings": ("Three rings", lambda: [_polar(0.2), _polar(0.6), _polar(1)]),
    "flower": ("Flower", _flower),
    "moons": ("Two moons", _moons),
    "ring": ("Eight clusters in a ring", _ring),
    "dots": ("Nine clusters in a grid", _dots),
    "text": ("Text", None),
    "drawing": ("Own drawing", None),
}


@dataclass(frozen=True)
class Shape:
    """What the real points look like. `noise` is how thick the strokes are."""

    name: str = "spiral"
    text: str = ""
    # The strokes of an own drawing: every stroke is a row of (x, y).
    drawing: tuple[tuple[tuple[float, float], ...], ...] = ()
    noise: float = 0.02
    # Points of a table: what is drawn from them is one of them, moved by the noise.
    cloud: tuple[tuple[float, float], ...] = ()
    _pieces: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "_pieces", _cut(self._strokes()))

    def _strokes(self) -> list[np.ndarray]:
        if self.cloud:
            return [np.array([place]) for place in self.cloud]
        if self.name == "drawing":
            if not self.drawing:
                raise InvalidInput("drawing must hold at least one stroke")
            # A drawing stays where it was drawn, all other shapes fill the field.
            return [np.array(stroke) for stroke in self.drawing]
        strokes = write(self.text) if self.name == "text" else SHAPES[self.name][1]()
        every = np.concatenate(strokes)
        low, high = every.min(axis=0), every.max(axis=0)
        half = np.maximum((high - low) / 2, 1e-9)
        size = min((WIDE if self.name == "text" else SIZE) / half[0], SIZE / half[1])
        return [(stroke - (low + high) / 2) * size for stroke in strokes]

    def points(self, count: int, rng) -> np.ndarray:
        """New points, evenly spread over the length of all strokes: shape (count, 2)."""
        if self.cloud:
            some = np.array(self.cloud)[rng.integers(0, len(self.cloud), count)]
            return some + self.noise * rng.normal(size=(count, 2))
        begin, step, share = self._pieces
        piece = np.searchsorted(share, rng.random(count) * share[-1], side="right")
        piece = np.minimum(piece, share.size - 1)
        places = begin[piece] + rng.random((count, 1)) * step[piece]
        return places + self.noise * rng.normal(size=(count, 2))

    def away(self, points: np.ndarray) -> np.ndarray:
        """How far every point is from the nearest stroke."""
        return self.nearest(points)[0]

    def nearest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How far every point is from the strokes, and where on them the nearest place is.

        The place is a share of the length of all strokes, from 0 to 1.
        """
        begin, step, share = self._pieces
        length, square = np.diff(share, prepend=0), (step**2).sum(axis=1)
        dots, points = square == 0, np.asarray(points, float)
        away, places = [], []
        for i in range(0, len(points), 200):
            p = points[i : i + 200]
            # The square of a length as |p|^2 - 2 p b + |b|^2 needs only one product of matrices.
            off = (p**2).sum(axis=1)[:, None] - 2 * p @ begin.T + (begin**2).sum(axis=1)
            ahead = p @ step.T - (begin * step).sum(axis=1)
            along = np.clip(ahead / np.where(dots, 1, square), 0, 1)
            off += along * (along * square - 2 * ahead)
            piece, rows = off.argmin(axis=1), np.arange(len(p))
            nearest = begin[piece] + along[rows, piece, None] * step[piece]
            away.append(np.sqrt(((p - nearest) ** 2).sum(axis=1)))
            # A dot has no direction, so its points count for its middle.
            part = np.where(dots[piece], 0.5, along[rows, piece])
            places.append(share[piece] - (1 - part) * length[piece])
        return np.concatenate(away), np.concatenate(places) / share[-1]

    @property
    def dots(self) -> int:
        """How many dots the shape consists of, or 0 if it has lines."""
        _begin, step, share = self._pieces
        return 0 if step.any() or self.cloud else share.size


def _cut(strokes: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All straight pieces: where they begin, where they lead, and their length added up."""
    begin = np.concatenate([s[:-1] if len(s) > 1 else s for s in strokes])
    step = np.concatenate([np.diff(s, axis=0) if len(s) > 1 else 0 * s for s in strokes])
    length = np.linalg.norm(step, axis=1)
    at = 0
    for stroke in strokes:
        pieces = slice(at, at + max(len(stroke) - 1, 1))
        if length[pieces].sum() < DOT:
            length[pieces] = DOT / (pieces.stop - pieces.start)
        at = pieces.stop
    return begin, step, np.cumsum(length)
