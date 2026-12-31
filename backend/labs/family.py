"""Networks that take a number of the equation as an input: trained once, they answer for every value of it."""

from functools import lru_cache

import numpy as np

from core.told import equation, relative
from labs.lab import (
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    band,
    curve,
    lines,
    number,
    percent,
    shown,
)
from services.physics.equations import told
from services.physics.loss import Equations, Loss, Term, alike
from services.physics.network import Network, Scales
from services.physics.training import train

FAR, MOST = 6.0, 3.0  # the time runs from 0 to 6, and k from 0 to at most 3
FRAMES, ALL_K = 40, 21
START_WEIGHT, STARTS = 10, 30  # how much the beginning counts, and for how many k it is asked
CLOSE = 0.05  # a network with a smaller error has found the solution
T = np.linspace(0, FAR, 151)


def spring(t, k):
    turn = np.sqrt(4 - k * k / 4 + 0j)
    return (np.exp(-k / 2 * t) * (np.cos(turn * t) + k / 2 * t * np.sinc(turn * t / np.pi))).real


def growth(t, k):
    return 1 / (1 + 9 * np.exp(-k * t))


def swing(t, k):
    """What is left of the beginning, and what the push from outside keeps going."""
    long = (k * np.sin(2 * t) - 2 * np.cos(2 * t)) / (k * k + 4)
    return long + (1 + 2 / (k * k + 4)) * np.exp(-k * t)


# The law, how it begins, the solution as a formula, and how high the picture goes.
LAWS = {
    "spring": (
        "diff(diff(u, t), t) + k*diff(u, t) + 4*u = 0",
        ("at(u, t, 0) = 1", "at(diff(u, t), t, 0) = 0"),
        spring,
        (-1.1, 1.2),
    ),
    "growth": ("diff(u, t) = k*u*(1 - u)", ("at(u, t, 0) = 0.1",), growth, (-0.1, 1.2)),
    "swing": ("diff(u, t) + k*u = sin(2*t)", ("at(u, t, 0) = 1",), swing, (-1.1, 2.1)),
}

WRITTEN = {
    "spring": "u″ + k u′ + 4u = 0",
    "growth": "u′ = k u(1 − u)",
    "swing": "u′ + k u = sin(2t)",
}


class Task:
    """One network. `knows` says from what it learns: the law for all k, for one k, or solutions."""

    def __init__(self, law, knows, top, neurons, points, seed):
        self.law, begin, self.solution, self.heights = LAWS[law]
        self.takes_k = knows != "one"
        spans = [("t", 0, FAR), ("k", 0, top)] if self.takes_k else [("t", 0, FAR)]
        numbers = {} if self.takes_k else {"k": top}
        self.equations = Equations(("u",), spans, {}, numbers)
        self.network = Network(len(spans), neurons, 1, 1)
        lows, highs = np.zeros(len(spans)), np.array([high for _name, _low, high in spans], float)
        self.scales = Scales(lows, highs, np.zeros((1, 1, 1)), np.ones((1, 1, 1)))
        self.law_term = self.equations.read(Term("law", self.law, 1, points))
        if isinstance(knows, int):
            # So many finished solutions, for k that lie evenly between 0 and the top.
            self.given = np.linspace(0, top, knows)
            t, k = (some.ravel() for some in np.meshgrid(np.linspace(0, FAR, 40), self.given))
            reads = [self.equations.read(Term("solutions", "u = y", 1, 0))]
            rows, weights = [alike({"t": t, "k": k, "y": self.solution(t, k)})], [1.0]
        else:
            starts = [self.equations.read(Term("start", text, 1, STARTS)) for text in begin]
            reads = [self.law_term, *starts]
            rows = [alike(self.equations.points(one, one.term.points, seed)) for one in reads]
            weights = [1.0, *[START_WEIGHT] * len(starts)]
        self.loss = self._loss(reads, rows, weights)
        self.theta = self.loss.start([seed])

    def _loss(self, reads, rows, weights) -> Loss:
        return Loss(
            self.equations, self.network, self.scales, reads, rows, np.array([weights]), np.zeros(1)
        )

    def says(self, theta, every_k) -> np.ndarray:
        """What the network answers for some k, one row for each."""
        x = np.array([(t, k) for k in every_k for t in T]) if self.takes_k else T[:, None]
        none = (0,) * x.shape[1]
        found = self.network.forward(theta, x[None], frozenset({none}), self.scales)[0][none]
        return np.broadcast_to(found.reshape(-1, len(T)), (len(every_k), len(T)))

    def broken(self, theta, k) -> np.ndarray:
        """The left side of the law minus the right one, for one k."""
        columns = {"t": T, "k": np.full(len(T), k)} if self.takes_k else {"t": T}
        return self._loss([self.law_term], [alike(columns)], [1.0]).off(0, theta)[0][0]


@lru_cache(maxsize=32)
def _learned(steps, *settings):
    """A training and the weights after some of its steps. Asked again, it is only looked up."""
    task, wanted, kept = Task(*settings), shown(steps, FRAMES), []
    train(
        task.loss,
        task.theta,
        steps,
        "Gauss-Newton",
        onstep=lambda step, theta: kept.append((step, theta.copy())) if step in wanted else None,
    )
    return task, kept


def _off(found, truth) -> np.ndarray:
    """The error of every row, as a part of the size of the solution."""
    return np.linalg.norm(found - truth, axis=1) / np.linalg.norm(truth, axis=1)


def _frames(s, knows, say):
    top = s.k if knows == "one" else s.top
    task, kept = _learned(s.steps, s.law, knows, top, s.neurons, s.points, s.seed)
    low, high = task.heights
    strip = 0.28 * (high - low)
    foot = low - 0.93 * strip
    every = np.linspace(0, s.top, ALL_K)
    truth, truths = task.solution(T, s.k), task.solution(T, every[:, None])
    right_answer = lines([np.column_stack([T, truth])], "ink", width=5, alpha=0.3)
    ends = f"0 to {number(s.top)}"
    for step, theta in kept:
        found, for_all = task.says(theta, [s.k])[0], task.says(theta, every)
        off = task.broken(theta, s.k)
        here = float(_off(found[None], truth[None])[0])
        average = float(_off(for_all, truths).mean())
        hill = foot + 0.9 * strip * np.abs(off) / (1 + np.abs(off))
        layers = [
            right_answer,
            band(T, np.full(len(T), foot), hill, 1),
            curve(T, hill, 1, width=1.6),
        ]
        if task.takes_k:
            others = np.linspace(0, s.top, 6) if knows == "all" else task.given
            paths = [np.column_stack([T, y]) for y in task.says(theta, others)]
            layers.append(lines(paths, shade=others / MOST, width=1.2, alpha=0.6))
        layers.append(curve(T, found, 0, width=2.8))
        yield Frame(
            step,
            say(here, step == s.steps),
            layers,
            [(percent(here), f"error at k = {number(s.k)}"), (percent(average), f"mean error for k from {ends}")],
            {
                "error, in %": {"at this k": 100 * here, f"over k from {ends}": 100 * average},
                "residual at this k (log10)": float(np.log10(max((off**2).mean(), 1e-16))),
            },
            {
                "Equation": WRITTEN[s.law],
                "Training steps for this k alone": str(step if knows == "one" else 0),
                "Trained on": {"one": f"the residual at k = {number(s.k)}", "all": f"the residual for k from {ends}"}.get(
                    knows, f"{knows} solutions"
                ),
                "Weights of the network": str(task.network.count),
            },
            (0, low - strip, FAR, high),
            [*told(task.loss, theta), equation(f"Error at k = {number(s.k)}", relative("E", found, truth, here))],
        )  # fmt: skip


def together(s):
    def say(off, over):
        if s.k > s.top:
            return f"It was trained for k up to {number(s.top)}. Beyond that it extrapolates, and the orange area shows the residual growing."
        if off < CLOSE:
            return "Move k: the same weights give the solution for every value, without retraining."
        return (
            "After all steps the error at this k is still large. More steps or neurons help."
            if over
            else "It is trained on all values of k at the same time."
        )

    yield from _frames(s, "all", say)


def alone(s):
    def say(off, over):
        if off < CLOSE:
            return "It has converged for this one k. Any other value needs a full training run."
        if over:
            return "This training has failed. See the page PINN failure modes for the reasons."
        return "This network is trained for a single k."

    yield from _frames(s, "one", say)


def copied(s):
    def say(off, over):
        if s.k > s.top:
            return f"No solution with k above {number(s.top)} was in the training data."
        if not over:
            return "It is fitted to the given solutions."
        if off < CLOSE:
            return "Close to a training solution the error is small."
        return "Between the training solutions it interpolates, with no equation to correct it."

    yield from _frames(s, s.shown, say)


FAMILY = Lab(
    "Parametric PINN",
    "The coefficient k is an input of the network, next to time. After one training run you can move k and read off the solution. Wide line: exact solution for this k. Thin lines: predictions for other values of k. Orange area: size of the residual.",
    {
        "together": Method(
            "PINN with k as an input",
            "The residual is evaluated at many pairs (t, k). No solution data is used.",
            together,
        ),
        "alone": Method(
            "One PINN per k",
            "The standard way: k is a constant, and every change of k means training again.",
            alone,
        ),
        "copied": Method(
            "Fit to known solutions",
            "The same network without the residual. It is trained on exact solutions for a few values of k and has to interpolate.",
            copied,
            (Dial("shown", "Training solutions", 4, 2, 12, whole=True),),
        ),
    },
    (
        Dial("k", "Coefficient k", 0.6, 0, MOST),
        Choice("law", "Equation", {
            "spring": "Spring with friction k",
            "growth": "Logistic growth with rate k",
            "swing": "Decay k with periodic forcing",
        }),
        Dial("top", "Trained for k from 0 to", 2, 0.5, MOST),
        Dial("neurons", "Neurons", 40, 8, 48, whole=True),
        Dial("points", "Collocation points", 300, 50, 500, whole=True),
        Dial("steps", "Training steps", 300, 20, 400, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "One network for all k",
            "Move k between 0 and 2. The motion goes from undamped to strongly damped without a single training step. The residual was minimized for many values of k together, so the network represents the whole family of solutions.",
            "together",
        ),
        Example(
            "One network for one k",
            "The same spring, with a network trained only for this k. It is more accurate here. If you move the slider, all 300 steps run again. For other values of k it is wrong, as the mean error shows.",
            "alone",
        ),
        Example(
            "Extrapolation in k",
            "Trained for k from 0 to 2, evaluated at k = 2.6. The curve still looks plausible and is wrong. The residual reveals it, without knowing the exact solution.",
            "together",
            {"k": 2.6},
        ),
        Example(
            "Supervised, with four solutions",
            "This network does not use the equation. It has been fitted to exact solutions for four values of k and interpolates badly between them. With twelve solutions it matches the PINN, but all twelve have to be computed first.",
            "copied",
            {"k": 1.0},
        ),
        Example(
            "Growth rate as the input",
            "Here k is the rate of logistic growth. At k = 0 nothing grows. One network covers all of these curves.",
            "together",
            {"law": "growth", "k": 1.2},
        ),
    ),
    equal=False,
)  # fmt: skip
