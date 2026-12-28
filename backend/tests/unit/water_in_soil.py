"""Water in soil, solved without anything of the app: the yardstick for a hard typed-in equation.

    d theta(h) / dt = d/dx [ K(h) (dh/dx - 1) ] - sink(x, t, h)        x is the depth

The mixed form of Celia, Bouloutas and Zarba (Water Resources Research 26, 1990) in finite volumes
with backward Euler: what one cell loses the next one gets, so no water is lost on the way.
"""

import numpy as np
from scipy.linalg import solve_banded


class VanGenuchten:
    """van Genuchten (1980) with the conductivity of Mualem. Lengths in m and times in days."""

    def __init__(self, dry, full, a, n, fast):
        self.dry, self.full, self.a, self.n, self.fast = dry, full, a, n, fast
        self.m = 1 - 1 / n

    def wet(self, h):
        return (1 + (self.a * np.maximum(-h, 0)) ** self.n) ** -self.m

    def theta(self, h):
        return self.dry + (self.full - self.dry) * self.wet(h)

    def capacity(self, h):
        s = self.a * np.maximum(-h, 0)
        steep = self.a * self.m * self.n * s ** (self.n - 1) * (1 + s**self.n) ** (-self.m - 1)
        return (self.full - self.dry) * steep

    def flow(self, h):
        s = self.wet(h)
        return self.fast * s**0.5 * (1 - (1 - s ** (1 / self.m)) ** self.m) ** 2


# Loam: Carsel and Parrish, Water Resources Research 24 (1988), table of mean values.
LOAM = dict(dry=0.078, full=0.43, a=3.6, n=1.56, fast=0.2496)


class Gardner:
    """Exponential curves, for which the equation becomes a linear one."""

    def __init__(self, dry, full, a, fast):
        self.dry, self.full, self.a, self.fast = dry, full, a, fast

    def theta(self, h):
        return self.dry + (self.full - self.dry) * np.exp(self.a * h)

    def capacity(self, h):
        return self.a * (self.full - self.dry) * np.exp(self.a * h)

    def flow(self, h):
        return self.fast * np.exp(self.a * h)


def solve(soil, first, depth, end, rain, sink=None, below="drain", cells=200, steps=400):
    """Heads at the middles of the cells after every step, and how much water is unexplained.

    `rain(t)` flows in at the top. Below the water drains freely, or `below` is a fixed head.
    """
    dx, dt = depth / cells, end / steps
    x = (np.arange(cells) + 0.5) * dx
    h = np.asarray(first(x), float) * np.ones(cells)
    kept, worst, brought = [h], 0.0, 0.0
    stock = soil.theta(h).sum() * dx
    for step in range(1, steps + 1):
        t, old = step * dt, soil.theta(h)
        push = rain(t - dt / 2)
        for _ in range(200):
            k = soil.flow(h)
            between = (k[1:] + k[:-1]) / 2
            c = soil.capacity(h)
            taken = np.zeros(cells) if sink is None else sink(x, t, h)
            # The flow downward through every wall, with the head of now.
            q = np.empty(cells + 1)
            q[0] = push
            q[1:-1] = -between * ((h[1:] - h[:-1]) / dx - 1)
            q[-1] = k[-1] if below == "drain" else -k[-1] * ((below - h[-1]) / (dx / 2) - 1)
            off = (soil.theta(h) - old) / dt + (q[1:] - q[:-1]) / dx + taken
            bands = np.zeros((3, cells))
            bands[1] = c / dt
            bands[1, :-1] += between / dx**2
            bands[1, 1:] += between / dx**2
            bands[0, 1:] = bands[2, :-1] = -between / dx**2
            if below != "drain":
                bands[1, -1] += 2 * k[-1] / dx**2
            move = solve_banded((1, 1), bands, -off)
            h = h + move
            if np.abs(move).max() < 1e-10:
                break
        else:
            raise ArithmeticError("no rest after 200 tries")
        brought += (q[0] - q[-1] - taken.sum() * dx) * dt
        worst = max(worst, abs(soil.theta(h).sum() * dx - stock - brought))
        kept.append(h)
    return x, np.linspace(0, end, steps + 1), np.array(kept), worst
