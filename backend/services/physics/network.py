"""Many small networks of the same shape at once, with every slope of what they say.

One network gives all unknown functions. Its inputs are scaled to −1 … 1, and what it says is
stretched to the size of the unknown. The slopes in place and time are no differences: they come
from the rules for power series, carried through the layers. The slopes in the weights go the same
way back. All arrays begin with the network, so that a hundred of them cost little more than one.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import factorial, prod

import numpy as np

# How far the inputs of a neuron run at the start, for one variable and for several.
STEEP = 3.0, 1.5


@dataclass(frozen=True)
class Scales:
    """The range of every variable, and the middle and the size of every unknown.

    The last two are (networks or 1, 1, unknowns), as each network may have seen other numbers.
    """

    lows: np.ndarray
    highs: np.ndarray
    middles: np.ndarray
    sizes: np.ndarray

    def take(self, which) -> "Scales":
        middles, sizes = (x if len(x) == 1 else x[which] for x in (self.middles, self.sizes))
        return Scales(self.lows, self.highs, middles, sizes)


@lru_cache(maxsize=256)
def plan(orders: frozenset) -> tuple:
    """Which parts of a power series are needed for some slopes, and what each is made of.

    For y = tanh(z) and w = 1 − y² every part of y with an order above 0 is a sum of parts of z
    and w with lower ones, because the slope of y is w times the slope of z.
    """
    size = len(next(iter(orders)))
    wanted, waiting = set(), [*orders, (0,) * size]
    while waiting:
        one = waiting.pop()
        if one in wanted:
            continue
        wanted.add(one)
        waiting += [
            tuple(n - (k == i) for k, n in enumerate(one)) for i in range(size) if one[i] > 0
        ]
    ways = []
    for one in sorted(wanted, key=lambda some: (sum(some), some)):
        below = [
            some for some in sorted(wanted) if all(a <= b for a, b in zip(some, one, strict=True))
        ]
        rest = {some: tuple(b - a for a, b in zip(some, one, strict=True)) for some in below}
        by = next((i for i, n in enumerate(one) if n), None)
        up = [] if by is None else [(s[by] / one[by], s, rest[s]) for s in below if s[by] > 0]
        ways.append((one, up, [(some, rest[some]) for some in below]))
    return tuple(ways)


class Network:
    """The shape of the networks: `layers` hidden ones with `neurons` each and tanh behind them."""

    def __init__(self, inputs: int, neurons: int, layers: int, outputs: int):
        self.sizes = [inputs, *[neurons] * layers, outputs]
        self.parts, at = [], 0
        for a, b in zip(self.sizes, self.sizes[1:], strict=False):
            self.parts.append((slice(at, at + a * b), (a, b), slice(at + a * b, at + a * b + b)))
            at += a * b + b
        self.count = at
        # Only what multiplies is made small by a penalty, not the shifts.
        self.multiplies = np.zeros(at, bool)
        for weights, _shape, _shifts in self.parts:
            self.multiplies[weights] = True

    def start(self, seed: int) -> np.ndarray:
        """First weights by chance, with the bends of the first layer spread over the range."""
        rng, found = np.random.default_rng(seed), np.zeros(self.count)
        inputs, neurons = self.sizes[:2]
        steep = STEEP[inputs > 1] * rng.uniform(0.5, 1.5, (inputs, neurons))
        steep *= rng.choice([-1, 1], steep.shape)
        middles = rng.uniform(-1, 1, (inputs, neurons))
        for k, (weights, (a, b), shifts) in enumerate(self.parts):
            if k == 0:
                found[weights], found[shifts] = steep.ravel(), -(steep * middles).sum(axis=0)
            else:
                found[weights] = rng.normal(size=a * b) / a**0.5
        return found

    def _layers(self, theta):
        for weights, shape, shifts in self.parts:
            yield theta[:, weights].reshape(-1, *shape), theta[:, None, shifts]

    def forward(self, theta: np.ndarray, x: np.ndarray, orders: frozenset, scales: Scales):
        """All wanted slopes, each of the shape (networks, rows, unknowns), and the way back.

        `x` has the shape (networks or 1, rows, variables). `orders` has for every slope how often
        it is taken in each variable. The way back turns slopes of a cost in these numbers into
        its slopes in `theta`, added up over the rows, or with `each` for every row alone.
        """
        lows, highs = scales.lows, scales.highs
        half, ways = (highs - lows) / 2, plan(orders)
        layers = list(self._layers(theta))
        matrix, shift = layers[0]
        z = {ways[0][0]: (x - (lows + highs) / 2) / half @ matrix + shift}
        for one, _up, _all in ways[1:]:
            if sum(one) == 1:
                z[one] = matrix[:, one.index(1), None, :]
        kept = []
        for matrix, shift in layers[1:]:
            y, w = _through(z, ways)
            kept.append((z, y, w))
            z = {one: part @ matrix for one, part in y.items()}
            z[ways[0][0]] = z[ways[0][0]] + shift
        stretch = {
            one: prod(map(factorial, one)) / np.prod(half ** np.array(one)) * scales.sizes
            for one in orders
        }
        found = {one: z[one] * stretch[one] for one in orders}
        zero = ways[0][0]
        if zero in found:
            found[zero] = found[zero] + scales.middles

        def back(slopes: dict, each: bool = False) -> np.ndarray:
            size = next(iter(slopes.values())).shape[1]
            total = np.zeros((len(theta), size, self.count) if each else theta.shape)

            def product(a, b):
                """The slope in a matrix that has turned the rows of `a` into those of `b`."""
                if each:
                    both = a[..., None] * b[..., None, :]
                    return np.broadcast_to(both, (len(theta), size, *both.shape[2:]))
                return np.swapaxes(a, 1, 2) @ b

            def added(b):
                return b if each else b.sum(axis=1)

            pull = {one: slope * stretch[one] for one, slope in slopes.items()}
            for k in range(len(kept), 0, -1):
                z, y, w = kept[k - 1]
                weights, _shape, shifts = self.parts[k]
                # A matrix product and its slope: the rows of all parts of the series add up.
                found = sum(product(y[one], slope) for one, slope in pull.items())
                total[..., weights] = found.reshape(*total.shape[:-1], -1)
                if zero in pull:
                    total[..., shifts] = added(pull[zero])
                turned = np.swapaxes(layers[k][0], 1, 2)
                pull = _back_through({o: s @ turned for o, s in pull.items()}, z, y, w, ways)
            weights, (inputs, neurons), shifts = self.parts[0]
            first = np.zeros((*total.shape[:-1], inputs, neurons))
            if zero in pull:
                scaled = np.broadcast_to(
                    (x - (lows + highs) / 2) / half, (len(theta), *x.shape[1:])
                )
                first += product(scaled, pull[zero])
                total[..., shifts] = added(pull[zero])
            for one, slope in pull.items():
                if sum(one) == 1:
                    first[..., one.index(1), :] += added(slope)
            total[..., weights] = first.reshape(*total.shape[:-1], -1)
            return total

        return found, back


def _through(z: dict, ways: tuple) -> tuple[dict, dict]:
    """The power series of y = tanh(z) and of w = 1 − y²."""
    y, w = {}, {}
    for one, up, every in ways:
        if not up:
            y[one] = np.tanh(z[one])
            w[one] = 1 - y[one] * y[one]
            continue
        y[one] = sum(much * z[a] * w[b] for much, a, b in up if a in z)
        w[one] = -sum(y[a] * y[b] for a, b in every)
    return y, w


def _back_through(pull: dict, z: dict, y: dict, w: dict, ways: tuple) -> dict:
    """From the slopes of a cost in the series of y to those in the series of z."""
    of_y, of_w, of_z = dict(pull), {}, {}

    def add(to, one, slope):
        to[one] = to[one] + slope if one in to else slope

    for one, up, every in reversed(ways):
        if one in of_w:
            for a, b in every:
                add(of_y, a, -of_w[one] * y[b])
                add(of_y, b, -of_w[one] * y[a])
        if one not in of_y:
            continue
        slope = of_y[one]
        if not up:
            add(of_z, one, slope * (1 - y[one] * y[one]))
            continue
        for much, a, b in up:
            if a in z:
                add(of_z, a, much * slope * w[b])
                add(of_w, b, much * slope * z[a])
    return of_z
