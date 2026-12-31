"""The grounds on which evolution and swarms look for the lowest place, and how they are drawn.

A place has two numbers, or several pairs of them. The picture shows the first pair, and the height is the
average of what every pair has on the same ground.
"""

import numpy as np

from core.told import line
from labs.lab import SQUARE, Choice, Dial, cells, dots, lines, number

EDGE = 2.0
NEAR = 0.05  # so close to a lowest place a search has arrived


def _valley(x, y):
    return (1 - x) ** 2 + 100 * (y - x**2) ** 2


TURN = np.radians(35)


def _ditch(x, y):
    x, y = x - 0.6, y + 0.4
    return (x * np.cos(TURN) + y * np.sin(TURN)) ** 2 + 100 * (
        y * np.cos(TURN) - x * np.sin(TURN)
    ) ** 2


def _bowls(x, y):
    x, y = 1.5 * (x - 0.7), 1.5 * (y + 0.5)
    return 20 + x**2 + y**2 - 10 * np.cos(2 * np.pi * x) - 10 * np.cos(2 * np.pi * y)


def _four(x, y):
    x, y = 2.5 * x, 2.5 * y
    return (x**2 + y - 11) ** 2 + (x + y**2 - 7) ** 2


def _trap(x, y):
    wide = 0.8 * np.exp(-((x + 0.7) ** 2 + (y + 0.6) ** 2) / 0.9)
    deep = np.exp(-((x - 1.2) ** 2 + (y - 1.1) ** 2) / 0.04)
    return 1 - np.maximum(wide, deep)


FOUR = np.array([(3, 2), (-2.805118, 3.131313), (-3.779310, -3.283186), (3.584428, -1.848127)])
GROUNDS = {
    "valley": ("Rosenbrock (curved valley)", _valley, [(1, 1)]),
    "ditch": ("Rotated ellipsoid (narrow valley)", _ditch, [(0.6, -0.4)]),
    "bowls": ("Rastrigin (many local minima)", _bowls, [(0.7, -0.5)]),
    "four": ("Himmelblau (four equal minima)", _four, FOUR / 2.5),
    "trap": ("Deceptive (wide valley, narrow minimum)", _trap, [(1.2, 1.1)]),
}
GROUND = Choice("ground", "Cost function", {name: one[0] for name, one in GROUNDS.items()})
PAIRS = Dial("pairs", "Pairs of coordinates", 1, 1, 5, whole=True)
SEED = Dial("seed", "Seed", 1, 0, 99, whole=True)


class Ground:
    """`moved` shifts everything, so that the lowest place is somewhere else."""

    def __init__(self, name, pairs=1, moved=(0.0, 0.0)):
        _label, self.shape, lowest = GROUNDS[name]
        self.lowest = np.array(lowest, dtype=float) + moved
        self.moved, self.size = np.array(moved), 2 * pairs

    def heights(self, places):
        pairs = (
            np.reshape(places, (*np.shape(places)[:-1], np.shape(places)[-1] // 2, 2)) - self.moved
        )
        return self.shape(pairs[..., 0], pairs[..., 1]).mean(axis=-1)

    def far(self, places):
        """How far the worst pair of every place is from the nearest lowest one."""
        pairs = np.reshape(places, (*np.shape(places)[:-1], -1, 2))
        away = np.linalg.norm(pairs[..., None, :] - self.lowest, axis=-1)
        return away.min(axis=-1).max(axis=-1)

    def found(self, places, near=0.15):
        """How many of the lowest places have a point nearby."""
        away = np.linalg.norm(np.asarray(places)[:, None, :2] - self.lowest, axis=-1)
        return int((away.min(axis=0) < near).sum())

    def picture(self, side=112):
        """Low ground is blue. The heights are shown by their logarithm."""
        line = EDGE * ((np.arange(side) + 0.5) / side * 2 - 1)
        x, y = np.meshgrid(line, line[::-1])
        tall = np.log10(self.heights(np.stack([x, y], axis=-1)) + 0.02)
        shade = (tall.max() - tall) / (tall.max() - tall.min())
        return [
            cells(shade**1.5, SQUARE, smooth=True, alpha=0.85, relief=-1),
            dots(self.lowest, 2, size=1.6, ring=True, alpha=0.9),
        ]


class Search:
    """Asks for heights, counts how often, and remembers the best place."""

    def __init__(self, ground, rng, most):
        self.ground, self.rng, self.most = ground, rng, most
        self.tries, self.best, self.at, self.path = 0, np.inf, None, []
        self.telling = False  # whether somebody wants the equations of every step

    def ask(self, places):
        heights = self.ground.heights(places)
        if not len(heights):
            return heights
        self.tries += len(heights)
        k = int(np.argmin(heights))
        if heights[k] < self.best:
            self.best, self.at = float(heights[k]), np.array(places[k])
            self.path.append(self.at[:2])
        return heights

    def anywhere(self, count):
        return self.rng.uniform(-EDGE, EDGE, (count, self.ground.size))

    @property
    def over(self):
        """No tries are left, or there is nothing left to find."""
        return self.tries >= self.most or self.best < 1e-13


OTHERS = 20  # so many other seeds show whether it is chance


def outcomes(make, seed):
    """How the same search ends with other seeds: how many arrive, the height in the middle, and how
    many of the lowest places have somebody at the end, on average. `make` begins one."""
    there, heights, valleys = 0, [], []
    for k in range(OTHERS):
        search, course = make(1000 + seed + k)
        last = next(one for one in course if search.over)
        there += int(search.ground.far(search.at) < NEAR)
        heights.append(search.best)
        valleys.append(search.ground.found(last.after))
    return there, float(np.median(heights)), float(np.mean(valleys))


def held(places):
    """Nobody leaves the picture."""
    return np.clip(places, -EDGE, EDGE)


def within_edge(name, text, value, **given):
    """A new coordinate, and where it is put if it lies beyond the edge of the ground."""
    if abs(value) <= EDGE:
        return [line(f"{name} = {text}", value, **given)]
    free, edge = f"{name}_free", f"{EDGE:g}"
    held_ = f"{name} = max(-{edge}, min({edge}, {free}))"
    return [line(f"{free} = {text}", value, **given), line(held_, held(value), **{free: value})]


def by_chance(value, name="x"):
    """A coordinate that was thrown anywhere on the ground."""
    return line(f"{name} = -{EDGE:g} + {2 * EDGE:g}*u", value, u=(value + EDGE) / (2 * EDGE))


def crosses(places, size=0.035, color="bad", **more):
    places = np.array(places)[:, :2] if len(places) else []
    a, b = np.array([size, size]), np.array([size, -size])
    paths = [path for p in places for path in ([p - a, p + a], [p - b, p + b])]
    return lines(paths, color, **{"width": 1.6, "alpha": 0.8, **more})


def ways(starts, ends, color, **more):
    """A line from every start to its end."""
    pairs = zip(np.asarray(starts)[:, :2], np.asarray(ends)[:, :2], strict=True)
    return lines([[a, b] for a, b in pairs], color, **more)


def rounds(centres, widths, color=4, **more):
    """Circles, or with a matrix for each centre the ellipses that a Gaussian cloud has."""
    angle = np.linspace(0, 2 * np.pi, 41)
    ring, paths = np.column_stack([np.cos(angle), np.sin(angle)]), []
    for centre, width in zip(np.asarray(centres)[:, :2], widths, strict=True):
        paths.append(
            centre + (ring @ np.asarray(width)[:2, :2].T if np.ndim(width) else width * ring)
        )
    return lines(paths, color, **{"width": 1.4, "alpha": 0.7, **more})


def power(height):
    """The height as a power of ten, for a chart."""
    return float(np.log10(max(height, 1e-12)))


def low(height):
    return "0" if height < 1e-12 else number(height)
