"""The algorithms that can train a network. Most are those of the first page, number by number.

Four of them treat a layer or a network as a whole. Those are written here, because two numbers have
no layers.
"""

from dataclasses import dataclass

import numpy as np

from algorithms import ALGORITHMS
from algorithms.schedules import share

TINY = 1e-8


@dataclass(frozen=True)
class Optimizer:
    label: str
    # A learning rate that suits most trainings of a small network.
    rate: float
    # The algorithm of the first page that does the steps, or None for one of this file.
    algorithm: str | None = None
    settings: tuple[tuple[str, float], ...] = ()
    # Whether the penalty shrinks the weights by itself instead of being a part of the slope.
    apart: bool = False
    # Whether it only works when every step reads all points.
    whole: bool = False


OPTIMIZERS = {
    "sgd": Optimizer("Gradient descent", 0.3),
    "momentum": Optimizer("Momentum", 0.05),
    "nesterov": Optimizer("Nesterov momentum", 0.05, "Nesterov"),
    "sam": Optimizer("Sharpness-aware (SAM)", 0.3),
    "adagrad": Optimizer("AdaGrad", 0.1, "AdaGrad"),
    "rmsprop": Optimizer("RMSProp", 0.01, "RMSProp"),
    "adadelta": Optimizer("Adadelta", 1.0, "Adadelta"),
    "rprop": Optimizer("Rprop", 0.05, "RProp", whole=True),
    "adam": Optimizer("Adam", 0.01),
    "adamw": Optimizer("AdamW", 0.01, "Adam", apart=True),
    "nadam": Optimizer("Nadam", 0.01, "Nadam"),
    "amsgrad": Optimizer("AMSGrad", 0.01, "AMSGrad"),
    "adamax": Optimizer("Adamax", 0.01, "Adamax"),
    "radam": Optimizer("RAdam", 0.01, "RAdam"),
    "adabelief": Optimizer("AdaBelief", 0.01, "AdaBelief"),
    "lion": Optimizer("Lion", 0.002, "Lion", apart=True),
    "lamb": Optimizer("LAMB", 0.01),
    "adafactor": Optimizer("Adafactor", 0.1),
    "muon": Optimizer("Muon", 0.02),
    "ftrl": Optimizer("FTRL-Proximal", 0.3, "FTRL"),
}


def points_per_step(plan, rows: int) -> int:
    """How many points a step reads: as many as asked for, or all if the algorithm needs them."""
    return rows if OPTIMIZERS[plan.optimizer].whole else min(plan.batch, rows)


class _Asked:
    """The loss as the algorithms of the first page see it: a question gives the slope."""

    def __init__(self, slope_at):
        self._slope_at = slope_at

    def calculate_gradient_at_point(self, _data, w):
        return self._slope_at(w)


class Steps:
    """The steps of one training, or of many that go side by side: `w` has the shape (..., count).

    `most` is the number of steps of the whole training, over which the learning rate changes.
    """

    def __init__(self, plan, net, most: int):
        self.plan, self.net, self.most = plan, net, max(most, 1)
        self.taken, self.speed, self.size, self.memory = 0, 0.0, 0.0, {}
        # Whether the next step is kept with everything it was calculated with, and the one that was.
        self.keep, self.kept = False, None
        self.chosen = OPTIMIZERS[plan.optimizer]
        self.shrinking = plan.penalty * net.is_weight
        name = self.chosen.algorithm
        self.kind = ALGORITHMS.get(name) if name else None

    def rate(self) -> float:
        return self.plan.rate * share(self.plan.schedule, self.taken, self.most)

    def __call__(self, w: np.ndarray, loss_slope) -> np.ndarray:
        """One step. `loss_slope` gives the slope of the loss anywhere, without the penalty."""
        rate = self.rate()
        if self.keep:
            return self._kept(w, loss_slope, rate)
        return self._step(w, loss_slope, rate)

    def _kept(self, w, loss_slope, rate):
        asked = []

        def slope(at):
            asked.append(loss_slope(at))
            return asked[-1]

        speed, size, memory = self.speed, self.size, dict(self.memory)
        new_w = self._step(w, slope, rate)
        self.kept = {
            "w": w,
            "new": new_w,
            "rate": rate,
            # Some algorithms ask at two places. The last one is what the step is made of.
            "slope": asked[-1] + (0 if self.chosen.apart else self.shrinking * w),
            "speed": (speed, self.speed),
            "size": (size, self.size),
            "memory": (memory, dict(self.memory)),
            "taken": self.taken,
        }
        return new_w

    def _step(self, w: np.ndarray, loss_slope, rate: float) -> np.ndarray:
        if self.chosen.apart:
            new_w = self._move(w, loss_slope, rate)
            return new_w - rate * self.shrinking * w
        return self._move(w, lambda at: loss_slope(at) + self.shrinking * at, rate)

    def _move(self, w, slope_at, rate):
        if self.kind:
            name = "first" if self.kind.name == "RProp" else "learning_rate"
            algorithm = self.kind({**dict(self.chosen.settings), name: rate})
            new_w = algorithm.step(_Asked(slope_at), None, w, self.taken, self.memory)
            self.taken += 1
            return new_w
        self.taken += 1
        return getattr(self, f"_{self.plan.optimizer}")(w, slope_at, rate)

    def _sgd(self, w, slope_at, rate):
        return w - rate * slope_at(w)

    def _momentum(self, w, slope_at, rate):
        self.speed = 0.9 * self.speed + slope_at(w)
        return w - rate * self.speed

    def _sam(self, w, slope_at, rate, reach=0.05):
        """Looks a little uphill first, and takes the slope from there."""
        slope = slope_at(w)
        length = np.linalg.norm(slope, axis=-1, keepdims=True)
        return w - rate * slope_at(w + reach * slope / np.maximum(length, 1e-300))

    def _adam(self, w, slope_at, rate):
        slope = slope_at(w)
        self.speed = 0.9 * self.speed + 0.1 * slope
        self.size = 0.999 * self.size + 0.001 * slope**2
        even = np.sqrt(self.size / (1 - 0.999**self.taken)) + TINY
        return w - rate * self.speed / (1 - 0.9**self.taken) / even

    def _lamb(self, w, slope_at, rate):
        """Adam whose step is a part of the length of every layer."""
        step = (w - self._adam(w, slope_at, 1.0)).copy()
        for weights, steps in zip(self._layers(w), self._layers(step), strict=True):
            axes = tuple(range(w.ndim - 1, weights.ndim))
            length = np.sqrt((weights**2).sum(axis=axes, keepdims=True))
            long = np.sqrt((steps**2).sum(axis=axes, keepdims=True))
            steps *= np.where((length > 0) & (long > 0), length / np.maximum(long, 1e-300), 1.0)
        return w - rate * step

    def _adafactor(self, w, slope_at, rate):
        """RMSProp that keeps one number per row and per column of a layer, not one per weight."""
        slope = slope_at(w)
        step = np.empty_like(slope)
        new = self.taken**-0.8  # the first slope counts fully, so nothing has to be corrected
        for k, (part, steps) in enumerate(
            zip(self._layers(slope), self._layers(step), strict=True)
        ):
            now = squares = part**2 + 1e-30
            if part.ndim == w.ndim + 1:
                now = np.stack(
                    np.broadcast_arrays(
                        squares.mean(-1, keepdims=True), squares.mean(-2, keepdims=True)
                    )
                )
            now = self.memory[k] = (1 - new) * self.memory.get(k, 0) + new * now
            if part.ndim == w.ndim + 1:
                now = now[0] * now[1] / now[0].mean(-2, keepdims=True)
            steps[...] = part / np.sqrt(now)
            # No step of a layer may be much longer than usual.
            axes = tuple(range(w.ndim - 1, part.ndim))
            steps /= np.maximum(1.0, np.sqrt((steps**2).mean(axis=axes, keepdims=True)))
        return w - rate * step

    def _muon(self, w, slope_at, rate):
        """Momentum, with every weight matrix turned into the nearest one that stretches nothing.

        So every direction of a layer is learned equally fast. The shifts are no matrix and go on
        with plain momentum.
        """
        slope = slope_at(w)
        self.speed = 0.95 * self.speed + slope
        step = 0.95 * self.speed + slope
        for part in self._layers(step):
            if part.ndim == w.ndim + 1:
                u, _, v = np.linalg.svd(np.where(np.isfinite(part), part, 0.0), full_matrices=False)
                into, out = part.shape[-2:]
                part[...] = u @ v * np.sqrt(max(1.0, out / into))
        return w - rate * step

    def _layers(self, numbers):
        """The weights and shifts of every layer, as views that can be written to."""
        return [part for pair in self.net.parts(numbers) for part in pair]
