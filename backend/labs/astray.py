"""Networks that learn an equation and end somewhere else, and two ways to help them."""

from math import erf, sqrt

import numpy as np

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
            [(f"{right} of {STARTS}", "starts have found the solution"), (percent(errors[one]), "off, the start in bold")],
            {
                "cost, as a power of ten": {"where it is asked": _power(here), "everywhere": _power(between)},
                "off the solution, in %": {"in bold": 100 * errors[one], "the middle of all ten": 100 * float(np.median(errors))},
            },
            {
                "The law": WRITTEN[s.law],
                "Cost where the law is asked": number(here),
                "Cost everywhere": number(between),
                "Weights of a network": str(task.plan.network.count),
            },
            box,
        )  # fmt: skip


def _power(cost: float) -> float:
    return float(np.log10(max(cost, 1e-16)))


def _say(error, here, between, until):
    if until:
        return f"So far the law is only asked up to t = {number(until)}. What comes later is not learned yet."
    if error < CLOSE:
        return "The network in bold has found the solution."
    if between > 10 * here:
        return "Where the law is asked it nearly holds. Between those places it is broken, and the cost of the training does not see that."
    if between < 0.02 and error > 0.5:
        return "The cost is low everywhere, and still this is not the solution. No cost tells that, only a comparison."
    if between < 0.02:
        return f"The cost is low, and the network is still {percent(error)} off the solution."
    return "The law is still broken in many places."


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
    "When a PINN goes wrong",
    "Ten networks with different first weights learn the same equation. The wide line is its solution, one of them is drawn in bold. The orange hill below shows how badly the law is broken at every time, and the dots the times at which it is asked.",
    {
        "at_once": Method(
            "All at once",
            "The usual way: the law is asked at the same evenly spread times from the first step to the last.",
            at_once,
        ),
        "longer": Method(
            "Longer piece by piece",
            "At first the law is only asked near the beginning, where the solution is known. In every round of training the end moves on, up to the dashed line. So what is right spreads from the beginning.",
            longer,
            (Dial("pieces", "Pieces, in ten rounds", 5, 1, 10, whole=True),),
        ),
        "moving": Method(
            "Ask where the law is broken",
            "After every tenth of the training a part of the times moves to where the law is broken most. The others stay evenly spread, so that nothing is forgotten.",
            moving,
            (Dial("moved", "Part of the times that moves", 0.5, 0.1, 0.9),),
        ),
    },
    (
        Choice("law", "Equation", {
            "growth": "Growth",
            "push": "Short push",
            "spring": "Spring",
        }),
        Dial("far", "From t = 0 to", 8, 2, 20),
        Dial("points", "Times at which the law is asked", 40, 10, 120, whole=True),
        Dial("neurons", "Neurons", 16, 4, 24, whole=True),
        Dial("steps", "Steps", 100, 20, 600, whole=True),
        Choice("algorithm", "Algorithm", {
            "Gauss-Newton": "Gauss–Newton",
            "L-BFGS": "L-BFGS",
            "Adam": "Adam",
        }),
        Dial("start", "Start in bold", 1, 1, STARTS, whole=True),
        Dial("seed", "Seed of the first weights", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Stuck at zero",
            "Nothing at all is a solution of u′ = 2u(1 − u) as well. Most networks fall down to it right after the beginning, where only a few times complain. The cost ends low, at the times that are asked and everywhere else, so it gives no warning.",
            "at_once",
        ),
        Example(
            "Free again, piece by piece",
            "The same networks with as many steps. While only the first part is asked, zero costs too much. From there the right solution grows on. With five other seeds this found it 49 times in 50, and all at once 18 times.",
            "longer",
        ),
        Example(
            "A push that nobody sees",
            "In the middle something pushes for a very short time, and only two or three times lie there. At the times that are asked the law holds nearly exactly. Look at the two costs: here the one everywhere does give a warning.",
            "at_once",
            {"law": "push", "far": 6, "start": 4},
        ),
        Example(
            "Ask where it is broken",
            "As many times as before, but half of them move to where the law is broken. They gather at the push, and most networks get over it. A longer range piece by piece would hardly help here.",
            "moving",
            {"law": "push", "far": 6, "start": 4},
        ),
        Example(
            "The same help does harm",
            "A spring has no second solution to get stuck at. Piece by piece, the networks spend their steps on the first swings and have too few left for the last ones. All at once is better here, and more neurons are better still.",
            "longer",
            {"law": "spring", "far": 20, "points": 60},
        ),
    ),
    equal=False,
)  # fmt: skip
