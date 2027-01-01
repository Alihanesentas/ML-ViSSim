"""Networks that learn an equation and end somewhere else, and two ways to help them."""

from math import erf, sqrt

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
    dots,
    lines,
    number,
    percent,
    shown,
)
from services.physics.equations import told as loss_told
from services.physics.loss import Loss, alike, padded
from services.physics.network import Scales
from services.physics.plan import Choices, Plan, told
from services.physics.training import train

STARTS, ROUNDS, FRAMES = 10, 10, 50
START_WEIGHT = 10  # how much the beginning counts beside the law, as in the playground
CLOSE = 0.05  # a network with a smaller error has found the solution
KICK, WIDE = 6, 0.1  # how strong the push is, and how long it lasts


def growth(t, _far):
    return 1 / (1 + 9 * np.exp(-2 * t))


def spring(t, _far):
    turn = sqrt(4 - 0.3**2)
    return np.exp(-0.3 * t) * (np.cos(turn * t) + 0.3 / turn * np.sin(turn * t))


def push(t, far):
    """What was there dies away, and so does what every part of the push has added."""
    middle = far / 2 + WIDE**2 / 2
    size = KICK * WIDE * sqrt(np.pi) / 2 * np.exp(far / 2 - t + WIDE**2 / 4)
    so_far = [erf((one - middle) / WIDE) + erf(middle / WIDE) for one in t]
    return np.exp(-t) + size * np.array(so_far)


# The equation with its beginning, the solution as a formula, and how high the picture goes.
LAWS = {
    "growth": ("u' = 2u(1 - u)\nu(0) = 0.1", growth, (-0.1, 1.2)),
    "push": (f"u' + u = {KICK} exp(-((t - far/2)/{WIDE})^2)\nu(0) = 1", push, (-0.3, 1.6)),
    "spring": ("u'' + 0.6u' + 4u = 0\nu(0) = 1\nu'(0) = 0", spring, (-1, 1.2)),
}

WRITTEN = {
    "growth": "u′ = 2u(1 − u)",
    "push": "u′ + u = push",
    "spring": "u″ + 0.6u′ + 4u = 0",
}


def evenly(count, far):
    return (np.arange(count) + 0.5) / count * far


class Task:
    """Ten networks of the same shape with other first weights, and one equation for all of them."""

    def __init__(self, s):
        text, self.solution, self.heights = LAWS[s.law]
        self.far = s.far
        own = told(text.replace("far/2", f"{s.far / 2}"), (("t", 0, s.far),))
        terms = [one for one in own.terms() if one.name != "Measurements"]
        self.plan = Plan(own, terms, {}, (), Choices(neurons=s.neurons), None)
        ends = np.array([0.0]), np.array([float(s.far)])
        self.scales = Scales(*ends, np.zeros((1, 1, 1)), np.ones((1, 1, 1)))
        self.kinds = self.plan.kinds()
        self.fine = np.tile(evenly(20 * s.points, s.far), (STARTS, 1))

    def loss(self, places) -> Loss:
        """The cost with the law asked at these places, a row of them for every network."""
        law = padded([{"t": row} for row in places])
        rows = [law if kind == "law" else alike({"t": np.zeros(1)}) for kind in self.kinds]
        weights = [1.0 if kind == "law" else START_WEIGHT for kind in self.kinds]
        many = np.tile(weights, (STARTS, 1))
        plan = self.plan
        return Loss(
            plan.equations, plan.network, self.scales, plan.reads, rows, many, np.zeros(STARTS)
        )

    def broken(self, theta):
        """The left side of the law minus the right one, at many places."""
        return self.loss(self.fine).off(self.kinds.index("law"), theta)[0]

    def says(self, theta, t):
        none = (0,)
        found, _back = self.plan.network.forward(
            theta, t[None, :, None], frozenset({none}), self.scales
        )
        return found[none][..., 0]


def _frames(s, places):
    """`places(task, theta, round)`: where the law is asked in one of ten rounds, and how far they go."""
    task, wanted, kept = Task(s), shown(s.steps, FRAMES), []
    theta = task.loss(task.fine).start([10 * s.seed + k for k in range(STARTS)])
    ends = [round(s.steps * (k + 1) / ROUNDS) for k in range(ROUNDS)]
    for k, (begin, end) in enumerate(zip([0, *ends], ends, strict=False)):
        asked, until = places(task, theta, k)

        def keep(step, now, begin=begin, asked=asked, until=until):
            if begin + step in wanted and (step or not begin):
                kept.append((begin + step, now.copy(), asked, until))

        theta = train(task.loss(asked), theta, end - begin, s.algorithm, onstep=keep).theta

    t = np.linspace(0, s.far, 201)
    truth, one, (low, high) = task.solution(t, s.far), s.start - 1, task.heights
    strip = 0.28 * (high - low)
    box = (0, low - strip, s.far, high)
    line, tall = np.column_stack([t, truth]), low - 0.93 * strip
    others = np.arange(STARTS) != one
    right_answer = lines([line], "ink", width=5, alpha=0.3)
    for step, theta, asked, until in kept:
        found, off = task.says(theta, t), task.broken(theta)[one]
        errors = np.linalg.norm(found - truth, axis=1) / np.linalg.norm(truth)
        here, between = task.loss(asked).value(theta)[one], task.loss(task.fine).value(theta)[one]
        hill = np.abs(off).reshape(-1, 5).max(axis=1)
        middles, foot = task.fine[one].reshape(-1, 5).mean(axis=1), np.full(len(hill), tall)
        hill = foot + 0.9 * strip * hill / (1 + hill)
        right = int((errors < CLOSE).sum())
        layers = [
            right_answer,
            band(middles, foot, hill, 1),
            curve(middles, hill, 1, width=1.6),
            lines([np.column_stack([t, y]) for y in found[others]], 0, width=1.2, alpha=0.5),
            curve(t, found[one], 0, width=2.8),
            dots(np.column_stack([asked[one], np.full(s.points, tall)]), 2, size=0.7),
        ]
        if until < s.far:
            layers.append(lines([[[until, tall], [until, high]]], "soft", dash=True))
        yield Frame(
            step,
            _say(errors[one], here, between, until if until < s.far else None),
            layers,
            [(f"{right} of {STARTS}", "networks converged to the solution"), (percent(errors[one]), "error of the selected network")],
            {
                "loss (log10)": {"at the collocation points": _power(here), "everywhere": _power(between)},
                "error, in %": {"selected network": 100 * errors[one], "median of all ten": 100 * float(np.median(errors))},
            },
            {
                "Equation": WRITTEN[s.law],
                "Loss at the collocation points": number(here),
                "Loss on a dense grid": number(between),
                "Weights per network": str(task.plan.network.count),
            },
            box,
            [*loss_told(task.loss(asked), theta, one), equation("Error against the solution", relative("E", found[one], truth, errors[one]))],
        )  # fmt: skip


def _power(cost: float) -> float:
    return float(np.log10(max(cost, 1e-16)))


def _say(error, here, between, until):
    if until:
        return f"So far the residual is only sampled up to t = {number(until)}. Later times are not trained yet."
    if error < CLOSE:
        return "The selected network has converged to the solution."
    if between > 10 * here:
        return "The residual is small at the collocation points and large between them. The training loss does not show this."
    if between < 0.02 and error > 0.5:
        return "The loss is low everywhere, but this is not the solution. Only a comparison with a reference shows it."
    if between < 0.02:
        return f"The loss is low, but the network is still {percent(error)} off the solution."
    return "The residual is still large in many places."


def at_once(s):
    yield from _frames(s, lambda _task, _theta, _k: (_same(s.points, s.far), s.far))


def longer(s):
    def places(_task, _theta, k):
        until = s.far * min(1, (k + 1) / s.pieces)
        return _same(s.points, until), until

    yield from _frames(s, places)


def moving(s):
    move = round(s.moved * s.points)
    stay, parts = evenly(s.points - move, s.far), evenly(move, 1)

    def places(task, theta, k):
        if not k or not move:
            return _same(s.points, s.far), s.far
        # As many of them lie in a place as it has of the whole violation.
        sums = np.cumsum(task.broken(theta) ** 2, axis=1)
        sums /= np.maximum(sums[:, -1:], 1e-300)
        there = [np.interp(parts, one, at) for one, at in zip(sums, task.fine, strict=True)]
        return np.array([np.concatenate([stay, one]) for one in there]), s.far

    yield from _frames(s, places)


def _same(count, until):
    """The same places for all networks."""
    return np.tile(evenly(count, until), (STARTS, 1))


ASTRAY = Lab(
    "PINN failure modes",
    "Ten networks with different initial weights are trained on the same equation. Wide line: exact solution. Bold line: the selected network. The orange area is the size of the residual over time, the dots are the collocation points.",
    {
        "at_once": Method(
            "Fixed collocation points",
            "Standard PINN training: the residual is evaluated at the same evenly spaced times in every step.",
            at_once,
        ),
        "longer": Method(
            "Curriculum in time",
            "Training starts with collocation points near t = 0, where the initial condition fixes the solution. The end of the interval (dashed line) moves outwards in every round.",
            longer,
            (Dial("pieces", "Rounds until the full interval (of 10)", 5, 1, 10, whole=True),),
        ),
        "moving": Method(
            "Residual-based sampling",
            "After every tenth of the training, some of the points move to where the residual is largest. The rest stay evenly spaced so that no region is dropped.",
            moving,
            (Dial("moved", "Share of points that move", 0.5, 0.1, 0.9),),
        ),
    },
    (
        Choice("law", "Equation", {
            "growth": "Logistic growth",
            "push": "Short pulse",
            "spring": "Damped spring",
        }),
        Dial("far", "From t = 0 to", 8, 2, 20),
        Dial("points", "Collocation points", 40, 10, 120, whole=True),
        Dial("neurons", "Neurons", 16, 4, 24, whole=True),
        Dial("steps", "Training steps", 100, 20, 600, whole=True),
        Choice("algorithm", "Optimizer", {
            "Gauss-Newton": "Gauss–Newton",
            "L-BFGS": "L-BFGS",
            "Adam": "Adam",
        }),
        Dial("start", "Selected network", 1, 1, STARTS, whole=True),
        Dial("seed", "Seed of the initial weights", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Convergence to the trivial solution",
            "u = 0 also solves u′ = 2u(1 − u). Most networks drop to it shortly after t = 0, where only a few points penalize it. The final loss is low at the collocation points and everywhere else, so it gives no warning.",
            "at_once",
        ),
        Example(
            "Same problem with a curriculum",
            "Same networks, same number of steps. While only the first part of the interval is trained, u = 0 is too expensive, and the correct solution is extended from there. With five other seeds this converged in 49 of 50 runs, fixed points in 18 of 50.",
            "longer",
        ),
        Example(
            "A pulse between the points",
            "The forcing is a very short pulse in the middle, and only two or three points fall on it. The residual is almost zero at the collocation points. Compare the two losses: here the one on the dense grid does show the problem.",
            "at_once",
            {"law": "push", "far": 6, "start": 4},
        ),
        Example(
            "Resampling where the residual is large",
            "Same number of points, but half of them move to where the residual is largest. They collect at the pulse, and most networks get past it. A curriculum in time would hardly help here.",
            "moving",
            {"law": "push", "far": 6, "start": 4},
        ),
        Example(
            "When a curriculum hurts",
            "A damped spring has no second solution to fall into. With a curriculum, the steps are spent on the first oscillations and too few are left for the last ones. Fixed points do better here, and more neurons do better still.",
            "longer",
            {"law": "spring", "far": 20, "points": 60},
        ),
    ),
    equal=False,
)  # fmt: skip
