"""A network that takes a whole curve and answers with a whole curve: what follows from a push that you draw."""

from functools import lru_cache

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
        yield step, net(push[None]).data[0] * net.size, net(fresh).data * net.size, some


def _growing(rows):
    """After how many examples the answer is shown."""
    return np.unique(np.geomspace(1, rows, ROUNDS).round().astype(int))


def _matrix(s, push, fresh):
    pushes, right = _known(s.task, s.rows, s.seed)
    for count in _growing(s.rows):
        x, y = pushes[:count], right[:count]
        table = np.linalg.solve(x.T @ x + 1e-4 * count * np.eye(len(EYES)), x.T @ y)
        yield int(count), push @ table, fresh @ table, None


def _nearest(s, push, fresh):
    pushes, right = _known(s.task, s.rows, s.seed)
    away = ((np.vstack([push, fresh])[:, None] - pushes) ** 2).sum(axis=2)
    for count in _growing(s.rows):
        best = away[:, :count].argmin(axis=1)
        yield int(count), right[best[0]], right[best[1:]], pushes[best[:1]]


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
        words([(FAR / 2, -HIGH - 0.6), (FAR / 2, ABOVE - HIGH - 0.6)], ["the push: draw your own here", "what follows from it"], color="soft", size=12),
        band(EYES, np.minimum(push, 0), np.maximum(push, 0), 1),
        curve(EYES, push, 1, width=2.4),
        dots(np.column_stack([EYES, push]), 1, size=0.6),
        curve(T, high(truth), "ink", width=6, alpha=0.3),
    ]  # fmt: skip
    found = list(way(s, push, fresh))
    for step, answer, answers, more in found:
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
                (percent(off), "off for this push"),
                (percent(whole), "off for new pushes of the usual kind"),
            ],
            {"off, in %": {"this push": 100 * min(off, 3), "usual pushes": 100 * min(whole, 3)}},
            {
                "The law": TASKS[s.task].written,
                "Unusual, 1 is normal": number(strange),
                "Examples": str(s.rows),
            },
            (0, -HIGH - 1.0, FAR, ABOVE + HIGH + 0.4),
        )  # fmt: skip


def deep(s):
    def say(off, _whole, strange, over):
        if not over:
            return "It learns from pushes and what followed. Nobody shows it the law."
        if strange > 3 and off > 0.2:
            return "This push is unlike all it has learned from, and the answer is only a guess."
        if off < 0.12:
            return "Draw another push. The answer comes at once, and nothing is trained again."
        return "The rough shape is right. More pushes to learn from or more steps make it better."

    yield from _frames(s, _deep, say)


def matrix(s):
    def say(off, _whole, _strange, over):
        if not over:
            return "Every new example makes the table of numbers a little better."
        if off < 0.03:
            return "This law is linear: twice the push, twice the answer. Then one table of numbers is all it takes."
        return "It can only double the answer when the push is doubled. This spring gets stiffer, and does not do that."

    yield from _frames(s, _matrix, say)


def nearest(s):
    def say(_off, _whole, _strange, over):
        if over:
            return "The green curve is the most similar push it knows. It repeats what followed from that one."
        return "It looks for the most similar push, and with more examples it finds a better one."

    yield from _frames(s, _nearest, say)


OPERATOR = Lab(
    "Draw it, solved at once",
    "Below is a push over time, above is what follows from it. The network has seen many pushes and learned how the one leads to the other. Draw your own push into the lower half. The answer comes without any new training: the blue line is the network, the wide pale one is right.",
    {
        "deep": Method(
            "DeepONet",
            "One network reads the push at 41 places, another one the time. What they say is multiplied and added up. The thin lines are the largest parts of that sum.",
            deep,
            (Dial("steps", "Steps of the training", 3000, 200, 4000, whole=True),),
        ),
        "matrix": Method(
            "One table of numbers",
            "The best straight way from the push to the answer, found with least squares. For a linear law nothing can be better.",
            matrix,
        ),
        "nearest": Method(
            "The most similar one",
            "It learns nothing. It looks for the most similar push that it knows, and repeats what followed.",
            nearest,
        ),
    },
    (
        Choice("push", "Push", {
            "smooth": "Smooth",
            "knock": "One knock",
            "wave": "Wave",
            "block": "On and off",
            "shaking": "Fast shaking",
        }),
        Dial("strong", "Strength", 1, 0.1, 1.5),
        Choice("task", "What is pushed", {"spring": "Stiff spring", "rod": "Heated rod"}),
        Dial("rows", "Pushes to learn from", 1000, 20, 1000, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Watch it learn",
            "It sees 1000 pushes and what followed from each. With every step the blue line comes nearer to the pale one, for this push and for all others of its kind. At the end draw your own: the training is over, and the answer is there at once.",
            "deep",
        ),
        Example(
            "Suddenly on and off",
            "All pushes it has learned from were smooth. This one jumps. It still finds the rough shape, with 8 seeds about 12 % off. That is what one hopes for: it has not learned the pushes by heart, but what they do.",
            "deep",
            {"push": "block"},
        ),
        Example(
            "Unlike all it knows",
            "Fast shaking hardly moves the heavy weight. The network has never seen anything like it, and answers with a large swing that does not happen. Nothing in its answer warns you. Only the number on the right says how unusual the push is.",
            "deep",
            {"push": "shaking", "seed": 1},
        ),
        Example(
            "Too few examples",
            "The same network has only seen 50 pushes. It knows them well, but a new one is 38 % off, no better than repeating the most similar one of 1000. Somebody has to calculate all these examples first, and that is the price of this way.",
            "deep",
            {"rows": 50},
        ),
        Example(
            "Where a table is enough",
            "Warmth along a rod obeys a linear law: twice the heating, twice the warmth. Then the right answer is one table of numbers, exact and without any network. Change to the stiff spring, and the same table is 38 % off.",
            "matrix",
            {"task": "rod"},
        ),
    ),
    clicks="Draw a push into the lower half",
    draws=(-HIGH, HIGH),
    equal=False,
    rules=False,
)  # fmt: skip
