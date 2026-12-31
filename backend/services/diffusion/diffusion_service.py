"""A diffusion model for points: noise is added step by step, and a network learns to take it away.

Adding noise:   x[t] = sqrt(a[t]) x[0] + sqrt(1 - a[t]) noise, where a falls from 1 to almost 0
Taking it away: DDPM (Ho et al. 2020) and DDIM (Song et al. 2021)
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from models.denoiser import Denoiser
from models.layers import Adam
from services.data.shapes import Shape
from services.diffusion import diffusion_equations as math

MOMENTS = 8
ENOUGH = 4000  # points on which the loss is measured
GRID = (33, 21)
REACH = (4.0, 2.5)  # of the grid of arrows
SCHEDULES = {"linear": "Linear", "cosine": "Cosine"}
# How much of the noise that DDPM adds in every step is added.
WALKS = {"ddim": ("DDIM (deterministic)", 0.0), "ddpm": ("DDPM (stochastic)", 1.0)}


@dataclass(frozen=True)
class Plan:
    """Everything that decides how a training goes. The same plan gives the same numbers."""

    shape: Shape = Shape()
    rows: int = 4000
    data_seed: int = 0
    schedule: str = "linear"
    noise_steps: int = 100
    layers: int = 3
    neurons: int = 64
    waves: int = 3
    steps: int = 3000
    batch: int = 256
    rate: float = 0.01
    seed: int = 0

    @property
    def work(self) -> float:
        return float(self.net().count) * self.batch * self.steps

    def net(self) -> Denoiser:
        return Denoiser((self.neurons,) * self.layers, self.waves)

    def points(self) -> np.ndarray:
        """The points the network learns from."""
        return self.shape.points(self.rows, np.random.default_rng([self.data_seed, 0]))


@dataclass(frozen=True)
class Walk:
    """How points go from noise to the shape."""

    kind: str = "ddim"
    steps: int = 100
    points: int = 1000
    seed: int = 1


def kept(schedule: str, steps: int) -> np.ndarray:
    """a[t] for t = 0 ... steps: the share of the squared size that is still the clean point."""
    if schedule == "cosine":
        bend = np.cos((np.arange(steps + 1) / steps + 0.008) / 1.008 * np.pi / 2) ** 2
        lost = 1 - bend[1:] / bend[:-1]
    else:
        # Ho et al. go from 0.0001 to 0.02 in 1000 steps. Fewer steps lose more each.
        lost = np.linspace(0.1, 20, steps) / steps
    return np.concatenate([[1.0], np.cumprod(1 - np.minimum(lost, 0.999))])


Lesson = tuple[np.ndarray, np.ndarray, np.ndarray]


def prepare(plan: Plan) -> tuple[np.ndarray, Iterator[Lesson]]:
    """The first numbers of the network, and what it is shown in every step: noisy points, their
    time from 0 to 1, and the noise in them. All chance of a training is in here."""
    rng = np.random.default_rng([plan.seed, 1])
    begin = plan.net().begin(rng)

    def lessons():
        data = plan.points().astype(np.float32)
        left = kept(plan.schedule, plan.noise_steps)
        clean, noisy = (np.sqrt(part).astype(np.float32)[:, None] for part in (left, 1 - left))
        for _ in range(plan.steps):
            x = data[rng.integers(0, len(data), plan.batch)]
            t = rng.integers(1, plan.noise_steps + 1, plan.batch)
            noise = rng.standard_normal(x.shape, dtype=np.float32)
            yield clean[t] * x + noisy[t] * noise, t / plan.noise_steps, noise

    return begin, lessons()


def train(plan: Plan) -> Iterator[tuple[int, float | None, np.ndarray | None]]:
    """Trains the network, step by step: yields the step, its loss and sometimes the network.

    The network is a copy of the averaged one. It is given before the first step and after some of
    the others. A training whose numbers become too large ends before its last step.
    """
    net, wanted = plan.net(), moments(plan.steps)
    begin, lessons = prepare(plan)
    adam = Adam(begin)
    yield 0, None, adam.mean.copy()
    for step, (x, time, noise) in enumerate(lessons, 1):
        with np.errstate(over="ignore", invalid="ignore"):
            loss, slope = net.slope(adam.numbers, x, time, noise)
            if not np.isfinite(loss) or loss > 1e6:
                return
            # The steps become shorter evenly, down to a twentieth at the end.
            adam.step(slope, plan.rate * (1 - 0.95 * (step - 1) / plan.steps))
        yield step, loss, adam.mean.copy() if step in wanted else None


def moments(steps: int) -> list[int]:
    """The steps after which the network is kept. Most happens early."""
    early = np.geomspace(max(steps / 100, 1), steps, MOMENTS - 1)
    return sorted({0, *early.round().astype(int).tolist()})


def levels(noise_steps: int, steps: int) -> np.ndarray:
    """The noise steps a walk stands at, from the noise (noise_steps) to the shape (0)."""
    even = np.linspace(noise_steps, 0, min(steps, noise_steps) + 1)
    return even.round().astype(int)


def add_noise(plan: Plan, count: int, tell: list | None = None) -> np.ndarray:
    """Real points on their way into the noise, one step after the other: (steps + 1, count, 2).
    `tell` gets the equations of every step for the first point."""
    rng = np.random.default_rng([plan.data_seed, 2])
    left = kept(plan.schedule, plan.noise_steps)
    path = [plan.points()[:count]]
    for t, part in enumerate(left[1:] / left[:-1], 1):
        fresh = rng.normal(size=path[0].shape)
        path.append(np.sqrt(part) * path[-1] + np.sqrt(1 - part) * fresh)
        if tell is not None:
            tell.append(math.noised(part, path[-2][0], fresh[0], path[-1][0], t))
    return np.array(path)


def take_noise_away(
    noise_in: Callable[[np.ndarray, int], np.ndarray],
    left: np.ndarray,
    walk: Walk,
    most: float,
    tell: list | None = None,
) -> np.ndarray:
    """The whole way of every point, from pure noise to the shape: (steps + 1, points, 2).

    `noise_in(x, t)` is the noise somebody sees in the points at step t. The guess of the clean
    point stays between -most and most, the range of the real points, as is usual. `tell` gets the
    equations of every step for the first point.
    """
    rng = np.random.default_rng([walk.seed, 3])
    share = WALKS[walk.kind][1]
    x = rng.standard_normal((walk.points, 2))
    path, stands = [x], levels(left.size - 1, walk.steps)
    for t, after in zip(stands, stands[1:], strict=False):
        now, then = left[t], left[after]
        before, seen, fresh = x, noise_in(x, t), None
        guess = (x - np.sqrt(1 - now) * seen) / np.sqrt(now)
        guess = np.clip(guess, -most, most)
        noise = (x - np.sqrt(now) * guess) / np.sqrt(1 - now)
        spread = share * np.sqrt((1 - then) / (1 - now) * (1 - now / then))
        x = np.sqrt(then) * guess + np.sqrt(max(1 - then - spread**2, 0)) * noise
        if share:
            fresh = rng.standard_normal(x.shape)
            x = x + spread * fresh
        path.append(x)
        if tell is not None:
            first = [
                None if one is None else one[0] for one in (before, seen, guess, noise, fresh, x)
            ]
            tell.append(math.denoised(now, then, most, spread, *first, t))
    return np.array(path)


def seen_by(plan: Plan, numbers: np.ndarray) -> Callable[[np.ndarray, int], np.ndarray]:
    """The noise that a trained network sees in points at step t."""
    net = plan.net()

    def noise_in(x: np.ndarray, t: int) -> np.ndarray:
        time = np.full(len(x), t / plan.noise_steps)
        return net.noise(numbers, x.astype(np.float32), time).astype(float)

    return noise_in


def best_noise(x: np.ndarray, left: np.ndarray, data: np.ndarray) -> np.ndarray:
    """The best possible answer if the points come from `data`, as a formula.

    Every known point could be behind a noisy one. The mean of the noise over all of them, each
    counted by how likely it is, has the lowest squared error. `left` is a[t] of every row.
    """
    x, left, data = (np.asarray(part, dtype=np.float32) for part in (x, left, data))
    scale, lost, best = np.sqrt(left)[:, None], (1 - left)[:, None], []
    for i in range(0, len(x), 500):
        part = slice(i, i + 500)
        away = ((x[part, None] - scale[part, None] * data) ** 2).sum(axis=2) / (-2 * lost[part])
        chance = np.exp(away - away.max(axis=1, keepdims=True))
        middle = chance @ data / chance.sum(axis=1, keepdims=True)
        best.append((x[part] - scale[part] * middle) / np.sqrt(lost[part]))
    return np.concatenate(best)


class Exam:
    """Measures every network with the same noise, on its own points and on new ones."""

    def __init__(self, plan: Plan):
        rng = np.random.default_rng([plan.data_seed, 4])
        data = plan.points()
        t = rng.integers(1, plan.noise_steps + 1, ENOUGH)
        left = kept(plan.schedule, plan.noise_steps)[t]
        self._net, self._time, self._noise = (
            plan.net(),
            t / plan.noise_steps,
            rng.normal(size=(ENOUGH, 2)),
        )
        own = data[rng.integers(0, len(data), ENOUGH)]
        self._x = [
            np.sqrt(left)[:, None] * clean + np.sqrt(1 - left)[:, None] * self._noise
            for clean in (own, plan.shape.points(ENOUGH, rng))
        ]
        # No network can do better on its own points, up to the luck of this sample.
        self.lowest = self._error(best_noise(self._x[0], left, data))

    def _error(self, noise: np.ndarray) -> float:
        return float(((noise - self._noise) ** 2).mean())

    def losses(self, numbers: np.ndarray) -> tuple[float, float]:
        own, new = (
            self._error(self._net.noise(numbers, x.astype(np.float32), self._time)) for x in self._x
        )
        return own, new


def arrows(plan: Plan, numbers: np.ndarray, stands: np.ndarray) -> np.ndarray:
    """The noise the network sees at every place of the grid, for every step but the last."""
    noise_in = seen_by(plan, numbers)
    return np.array([noise_in(grid(), t) for t in stands[:-1]])


def grid() -> np.ndarray:
    a, b = np.meshgrid(*(np.linspace(-r, r, n) for r, n in zip(REACH, GRID, strict=True)))
    return np.stack([a.ravel(), b.ravel()], axis=1)
