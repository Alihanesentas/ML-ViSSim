"""A network that takes a whole curve and answers with a whole curve: what follows from a push that you draw."""

from functools import lru_cache

import numpy as np

from core.told import equation, largest, line, relative, terms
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
    words,
)
from labs.slopes import Adam, Layers, Value

FAR, HIGH = 5.0, 3.0  # the curves run from 0 to 5, and a push goes up to 3
EYES = np.linspace(0, FAR, 41)  # where the network looks at the push
T = np.linspace(0, FAR, 51)  # where it answers
FINE = 4  # steps of the calculation between two answers
# How long the bends are in the pushes it learns from, and how strong they are.
BENDS, USUAL = (0.4, 0.6, 1.0, 1.5), 2.0
FRESH = 200


class Spring:
    """u″ + 0.3 u′ + 2 u + 2 u³ = f(t), from rest: a weight on a spring that gets stiffer."""

    written = "u″ + 0.3 u′ + 2 u + 2 u³ = f"

    def solve(self, pushes):
        """Runge–Kutta for many pushes at once, one in every row."""
        h = T[1] / FINE
        state, found = np.zeros((2, len(pushes))), [np.zeros(len(pushes))]

        def push(t):
            at = min(t / EYES[1], len(EYES) - 1.0)
            low = min(int(at), len(EYES) - 2)
            return pushes[:, low] + (at - low) * (pushes[:, low + 1] - pushes[:, low])

        def change(s, now):
            return np.stack([s[1], now - 0.3 * s[1] - 2 * s[0] - 2 * s[0] ** 3])

        for k in range((len(T) - 1) * FINE):
            begin, middle, end = push(k * h), push((k + 0.5) * h), push((k + 1) * h)
            a = change(state, begin)
            b = change(state + h / 2 * a, middle)
            c = change(state + h / 2 * b, middle)
            state = state + h / 6 * (a + 2 * b + 2 * c + change(state + h * c, end))
            if (k + 1) % FINE == 0:
                found.append(state[0])
        return np.array(found).T


class Rod:
    """u″ = u − f(x), and 0 at both ends: warmth along a rod that is heated and cooled along its way."""

    written = "u″ = u − f"

    def solve(self, pushes):
        """The formula: what one heated place does to all others, added up with the rule of Simpson."""
        fine = np.linspace(0, FAR, 401)
        near, far = np.minimum(T[:, None], fine), np.maximum(T[:, None], fine)
        reach = np.sinh(near) * np.sinh(FAR - far) / np.sinh(FAR)
        parts = np.full(401, 2.0)
        parts[1::2], parts[[0, -1]] = 4, 1
        dense = np.array([np.interp(fine, EYES, one) for one in pushes])
        return dense @ (reach * parts * fine[1] / 3).T


TASKS = {"spring": Spring(), "rod": Rod()}


def _alike(bend):
    """How much two places of a push have in common, if its bends are so long."""
    return np.exp(-((EYES[:, None] - EYES) ** 2) / (2 * bend**2)) + 1e-6 * np.eye(len(EYES))


def usual(count, rng):
    """Smooth pushes by chance, some with short bends and some with long ones."""
    some = USUAL * rng.normal(size=(count, len(EYES)))
    for k, bend in enumerate(BENDS):
        some[k :: len(BENDS)] = some[k :: len(BENDS)] @ np.linalg.cholesky(_alike(bend)).T
    return some


def unlike(push):
    """How far a push is from the usual ones: 1 is usual."""
    size, ways = np.linalg.eigh(np.mean([_alike(bend) for bend in BENDS], axis=0))
    # Below this size a bend never came up in what it has learned from.
    parts = push @ ways / USUAL / np.sqrt(np.maximum(size, 1e-3))
    return float(np.sqrt((parts**2).sum() / (size > 1e-3).sum()))


SHAPES, HIDDEN, ROUNDS = 24, 48, 40


def _times(a, b):
    """a b', with the slopes of both."""
    x, y = a.data, b.data
    return Value(x @ y.T, ((a, lambda g: g @ y), (b, lambda g: g.T @ x)))


class DeepONet:
    """The branch reads the push, the trunk reads the place. Their answers are multiplied and added up."""

    def __init__(self, rng, size):
        self.branch = Layers((len(EYES), HIDDEN, HIDDEN, SHAPES), rng)
        self.trunk = Layers((1, HIDDEN, HIDDEN, SHAPES), rng)
        self.trunk.weights[0].data *= 3
        self.shift, self.size = Value(np.zeros(len(T))), size
        self.weights = [*self.branch.weights, *self.trunk.weights, self.shift]
        self.places = (2 * T / FAR - 1)[:, None]

    def parts(self, pushes):
        return self.branch(pushes / USUAL), self.trunk(self.places)

    def __call__(self, pushes):
        much, shapes = self.parts(pushes)
        return _times(much, shapes) * (1 / np.sqrt(SHAPES)) + self.shift


def _lost(found, right):
    """The error of every answer, as a part of its size."""
    return np.linalg.norm(found - right, axis=1) / np.linalg.norm(right, axis=1)


@lru_cache(maxsize=8)
def _fresh(task):
    """Pushes that nobody has learned from, and what follows from them."""
    pushes = usual(FRESH, np.random.default_rng(10**6))
    return pushes, TASKS[task].solve(pushes)


@lru_cache(maxsize=8)
def _known(task, rows, seed):
    pushes = usual(rows, np.random.default_rng([seed, 1]))
    return pushes, TASKS[task].solve(pushes)


BATCH, RATE = 64, 0.01
SHOWN = 7  # the fresh push that is shown at first


@lru_cache(maxsize=16)
def _trained(task, rows, steps, seed):
    """A training, and the weights after some of its steps. Asked again, it is only looked up."""
    pushes, right = _known(task, rows, seed)
    rng = np.random.default_rng([seed, 2])
    net = DeepONet(rng, right.std())
    adam, kept, wanted = (
        Adam(net.weights, RATE),
        [],
        set(np.linspace(0, steps, ROUNDS + 1).astype(int)),
    )
    for step in range(steps + 1):
        if step in wanted:
            kept.append((step, [w.data for w in net.weights]))
        if step == steps:
            break
        adam.rate = RATE * (1 - step / steps) + 1e-4
        some = rng.integers(rows, size=BATCH)
        off = net(pushes[some]) - right[some] / net.size
        adam.step((off * off).mean())
    return net, kept


def _deep(s, push, fresh):
    net, kept = _trained(s.task, s.rows, s.steps, s.seed)
    for step, weights in kept:
        for one, data in zip(net.weights, weights, strict=True):
            one.data = data
        much, shapes = (part.data for part in net.parts(push[None]))
        parts = much * shapes * net.size / np.sqrt(SHAPES)
        some = parts[:, np.argsort(-np.abs(parts).max(axis=0))[:6]].T
        answer = net(push[None]).data[0] * net.size
        # Rounded, because an untrained network answers nothing but the last digit of a zero.
        at = int(np.abs(answer).round(9).argmax())
        scale = net.size / np.sqrt(SHAPES)
        rows = [
            line(
                f"c*b_{k}*τ_{k}",
                parts[at, k - 1],
                **{"c": scale, f"b_{k}": much[0, k - 1], f"τ_{k}": shapes[at, k - 1]},
            )
            for k in range(1, SHAPES + 1)
        ]
        shift = line("u_0", net.shift.data[at] * net.size)
        math = equation(
            f"Branch b times trunk τ, at t = {number(T[at])}",
            [*largest(rows, 8, parts[at].sum()), shift],
            total=("u(t)", answer[at]),
        )
        yield step, answer, net(fresh).data * net.size, some, math


def _growing(rows):
    """After how many examples the answer is shown."""
    return np.unique(np.geomspace(1, rows, ROUNDS).round().astype(int))


def _matrix(s, push, fresh):
    pushes, right = _known(s.task, s.rows, s.seed)
    for count in _growing(s.rows):
        x, y = pushes[:count], right[:count]
        table = np.linalg.solve(x.T @ x + 1e-4 * count * np.eye(len(EYES)), x.T @ y)
        answer = push @ table
        at = int(np.abs(answer).argmax())
        pairs = zip(push, table[:, at], strict=True)
        lead = f"Input f times the matrix W, at t = {number(T[at])}"
        math = terms(lead, "f_{}*W_{}", pairs, ("u(t)", answer[at]), 10)
        yield int(count), answer, fresh @ table, None, math


def _nearest(s, push, fresh):
    pushes, right = _known(s.task, s.rows, s.seed)
    away = ((np.vstack([push, fresh])[:, None] - pushes) ** 2).sum(axis=2)
    for count in _growing(s.rows):
        best = away[:, :count].argmin(axis=1)
        there = pushes[best[0]]
        rows = [
            line(f"(f_{k} - g_{k})^2", (f - g) ** 2, **{f"f_{k}": f, f"g_{k}": g})
            for k, (f, g) in enumerate(zip(push, there, strict=True), 1)
        ]
        away_ = away[0, best[0]]
        lead = f"Distance to the closest input, training example {best[0] + 1}"
        math = equation(lead, largest(rows, 8, away_), total=("d^2", away_))
        yield int(count), right[best[0]], right[best[1:]], pushes[best[:1]], math


def _push(s):
    """The push that was drawn, or one of the ready ones."""
    if s.added:
        x, y = np.array(sorted(s.added)).T
        # Where nothing was drawn, nobody pushes.
        x = np.concatenate([[x[0] - 0.2], x, [x[-1] + 0.2]])
        push = np.interp(EYES, x, np.concatenate([[0], y, [0]]), left=0, right=0)
        return np.clip(push, -HIGH, HIGH)
    ready = {
        "smooth": _fresh(s.task)[0][SHOWN],
        "knock": 2.5 * np.exp(-(((EYES - 1) / 0.35) ** 2)),
        "wave": 2 * np.sin(1.6 * EYES),
        "block": np.where((EYES > 1) & (EYES < 3), 2.0, 0.0),
        "shaking": 2.5 * np.sin(7 * EYES),
    }
    return np.clip(s.strong * ready[s.push], -HIGH, HIGH)


ABOVE, TALL = 7.2, 1.9  # where the answer is drawn, and how much larger


def _frames(s, way, say):
    push, (fresh, right) = _push(s), _fresh(s.task)
    truth = TASKS[s.task].solve(push[None])[0]
    strange = unlike(push)

    def high(u):
        return ABOVE + np.clip(TALL * u, -HIGH - 0.3, HIGH + 0.3)

    ground = [
        lines([[(0, 0), (FAR, 0)], [(0, ABOVE), (FAR, ABOVE)]], "soft", width=1, alpha=0.4),
        lines([[(0, y), (FAR, y)] for y in (-HIGH, HIGH)], "soft", width=1, dash=True, alpha=0.4),
        words([(FAR / 2, -HIGH - 0.6), (FAR / 2, ABOVE - HIGH - 0.6)], ["input: the forcing. Draw your own here", "output: the response"], color="soft", size=12),
        band(EYES, np.minimum(push, 0), np.maximum(push, 0), 1),
        curve(EYES, push, 1, width=2.4),
        dots(np.column_stack([EYES, push]), 1, size=0.6),
        curve(T, high(truth), "ink", width=6, alpha=0.3),
    ]  # fmt: skip
    found = list(way(s, push, fresh))
    for step, answer, answers, more, math in found:
        off = float(_lost(answer[None], truth[None])[0]) if truth.any() else 0.0
        whole = float(np.median(_lost(answers, right)))
        layers = [*ground]
        if more is not None and more.shape[1] == len(T):
            layers.append(
                lines([np.column_stack([T, high(one)]) for one in more], "soft", width=1, alpha=0.5)
            )
        elif more is not None:
            layers.append(curve(EYES, more[0], 2, width=1.6, alpha=0.8))
        layers.append(curve(T, high(answer), 0, width=2.8))
        yield Frame(
            step,
            say(off, whole, strange, step == found[-1][0]),
            layers,
            [
                (percent(off), "error for this input"),
                (percent(whole), "mean error on unseen inputs of the training kind"),
            ],
            {"error, in %": {"this input": 100 * min(off, 3), "unseen training kind": 100 * min(whole, 3)}},
            {
                "Equation": TASKS[s.task].written,
                "Distance from the training data (1 = typical)": number(strange),
                "Training examples": str(s.rows),
            },
            (0, -HIGH - 1.0, FAR, ABOVE + HIGH + 0.4),
            [math] + [equation("Error for this input", relative("E", answer, truth, off))] * bool(truth.any()),
        )  # fmt: skip


def deep(s):
    def say(off, _whole, strange, over):
        if not over:
            return "It is trained on pairs of input and response. The equation is not given."
        if strange > 3 and off > 0.2:
            return "This input is far from the training data, so the prediction is not reliable."
        if off < 0.12:
            return (
                "Draw another input. The prediction is a single forward pass, without retraining."
            )
        return "The overall shape is right. More training pairs or more steps reduce the error."

    yield from _frames(s, _deep, say)


def matrix(s):
    def say(off, _whole, _strange, over):
        if not over:
            return "Every new example improves the estimate of the matrix a little."
        if off < 0.03:
            return "This equation is linear: twice the input gives twice the response. A single matrix is enough."
        return "A linear map can only scale the response with the input. This spring gets stiffer when stretched, so the map does not fit."

    yield from _frames(s, _matrix, say)


def nearest(s):
    def say(_off, _whole, _strange, over):
        if over:
            return "The green curve is the closest input in the training data. The prediction is its response."
        return "It returns the response of the closest training input. More examples mean a closer match."

    yield from _frames(s, _nearest, say)


OPERATOR = Lab(
    "Operator learning (DeepONet)",
    "Bottom: a forcing over time. Top: the response of the system. The network has been trained on many such pairs. Draw your own forcing in the lower half. The prediction (blue) appears without retraining. The wide pale line is the reference solution.",
    {
        "deep": Method(
            "DeepONet",
            "A branch network reads the forcing at 41 points, a trunk network reads the time. Their outputs are multiplied and summed. The thin lines are the largest terms of that sum.",
            deep,
            (Dial("steps", "Training steps", 3000, 200, 4000, whole=True),),
        ),
        "matrix": Method(
            "Linear map",
            "The best matrix from input to response, fitted by least squares. For a linear equation nothing can do better.",
            matrix,
        ),
        "nearest": Method(
            "Nearest neighbour",
            "No training. It finds the most similar input in the data and returns its response.",
            nearest,
        ),
    },
    (
        Choice("push", "Input", {
            "smooth": "Smooth",
            "knock": "Single pulse",
            "wave": "Sine wave",
            "block": "Square wave",
            "shaking": "High frequency",
        }),
        Dial("strong", "Amplitude", 1, 0.1, 1.5),
        Choice("task", "System", {"spring": "Stiffening spring", "rod": "Heated rod"}),
        Dial("rows", "Training pairs", 1000, 20, 1000, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Training a DeepONet",
            "It is trained on 1000 pairs of forcing and response. With every step the blue line gets closer to the reference, for this input and for all others of the same kind. Afterwards draw your own input: the prediction is immediate.",
            "deep",
        ),
        Example(
            "A square wave as input",
            "All training inputs were smooth, this one has jumps. The prediction still has the right shape, with an error of about 12 % over 8 seeds. The network has learned the operator rather than the individual inputs.",
            "deep",
            {"push": "block"},
        ),
        Example(
            "Out of distribution",
            "A high-frequency forcing hardly moves the heavy mass. The network has never seen such an input and predicts a large oscillation that does not happen. Nothing in the output warns you. Only the distance from the training data on the right does.",
            "deep",
            {"push": "shaking", "seed": 1},
        ),
        Example(
            "Too few training pairs",
            "The same network trained on 50 pairs. It fits them well, but on a new input the error is 38 %, no better than the nearest neighbour out of 1000. All training pairs have to be computed first, which is the main cost of this method.",
            "deep",
            {"rows": 50},
        ),
        Example(
            "A linear problem",
            "The temperature along a rod depends linearly on the heating. The solution operator is a matrix, exact and without a network. Switch to the stiffening spring, and the same linear map is 38 % off.",
            "matrix",
            {"task": "rod"},
        ),
    ),
    clicks="Draw a forcing in the lower half",
    draws=(-HIGH, HIGH),
    equal=False,
    rules=False,
)  # fmt: skip
