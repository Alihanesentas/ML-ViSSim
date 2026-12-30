"""Active learning: answers are dear, so the learner says itself which point it wants to know."""

from functools import lru_cache

import numpy as np

from labs.flat import Flat, Steps
from labs.lab import (
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    cells,
    dots,
    lines,
    percent,
)

POINTS, NEW = 300, 1500
SQUARE = 2.2
ISLAND = np.array([-1.4, 1.5])


def moons(rng, n):
    y, t = rng.integers(0, 2, n), np.pi * rng.random(n)
    x = np.column_stack([np.cos(t), np.sin(t)])
    x[y == 1] = np.column_stack([1 - np.cos(t[y == 1]), 0.5 - np.sin(t[y == 1])])
    return 1.2 * (x + 0.12 * rng.normal(size=(n, 2)) - [0.5, 0.25]), y


def island(rng, n):
    """Two groups side by side, and a small piece of the one far out behind the other."""
    y = rng.integers(0, 2, n)
    x = np.where(y[:, None], [1.0, 0], [-1.0, 0]) + rng.normal(size=(n, 2)) * [0.33, 0.5]
    far = rng.random(n) < 0.12
    x[far], y[far] = ISLAND + 0.15 * rng.normal(size=(far.sum(), 2)), 1
    return x, y


def fog(rng, n):
    """On the right nobody can know the answer: it is drawn by lot."""
    x = rng.uniform(-1.9, 1.9, (n, 2))
    y = (x[:, 1] > 0.8 * np.sin(2 * x[:, 0])).astype(int)
    lost = x[:, 0] > 0.6
    y[lost] = rng.integers(0, 2, lost.sum())
    return x, y


GROUNDS = {"moons": moons, "island": island, "fog": fog}
HILLS = np.stack(np.meshgrid(np.linspace(-2, 2, 7), np.linspace(-2, 2, 7)), -1).reshape(-1, 2)


def seen(x):
    """49 soft hills. Far from all points their weights stay zero, and the answer is: I do not know."""
    away = ((x[:, None] - HILLS) ** 2).sum(axis=2)
    return np.column_stack([np.exp(-away / 0.72), np.full(len(x), 0.3)])


def chance(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


class Hills:
    """Logistic regression on the soft hills. It knows how unsure its weights are (Laplace)."""

    hold = 0.05

    def __init__(self, x, y, _seed):
        table = seen(x)
        w = np.zeros(table.shape[1])
        for _ in range(25):
            p = chance(table @ w)
            self.bend = (table * (p * (1 - p))[:, None]).T @ table + self.hold * np.eye(len(w))
            step = np.linalg.solve(self.bend, table.T @ (p - y) + self.hold * w)
            w = w - step
            if np.abs(step).max() < 1e-9:
                break
        self.w = w

    def says(self, x):
        return chance(seen(x) @ self.w)

    def voices(self, x, count, rng):
        """What it would say with other weights that fit the answers nearly as well."""
        root = np.linalg.cholesky(np.linalg.inv(self.bend))
        return chance(seen(x) @ (self.w[:, None] + root @ rng.normal(size=(len(self.w), count))))


class Net:
    """A small network. It is sure of itself also where it has never been."""

    def __init__(self, x, y, seed):
        self.x, self.y = x, y
        self.net = self._learned(seed)

    def _learned(self, seed):
        net = Flat((2, 16, 1), np.random.default_rng([seed, 51]), steep=1.5, last=1.0)
        adam = Steps(len(net.w), 0.05)
        for _ in range(150):
            through = net.through(self.x)
            pull = (chance(through[-1][:, 0]) - self.y)[:, None] / len(self.x)
            net.w = net.w + adam.step(net.slopes(through, pull) + 1e-4 * net.w)
        return net

    def says(self, x):
        return chance(self.net(x)[:, 0])

    def voices(self, x, count, rng):
        return np.column_stack([chance(self._learned(k)(x)[:, 0]) for k in range(1, 6)])


LEARNERS = {"hills": Hills, "net": Net}


def in_doubt(p):
    """How many bits are missing."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def wish(way, model, x, asked, rng):
    """How much the learner wants to know each point."""
    if way == "chance" or (way == "mixed" and len(asked) % 4 == 0):
        return rng.random(len(x))
    if way == "far":
        return ((x[:, None] - x[asked]) ** 2).sum(axis=2).min(axis=1)
    if way == "voices":
        # Doubt that all voices share is in the thing itself. What counts is where they differ.
        each = model.voices(x, 24, rng)
        return in_doubt(each.mean(axis=1)) - in_doubt(each).mean(axis=1)
    return in_doubt(model.says(x))


def world(name, seed):
    rng = np.random.default_rng([seed, 52])
    x, y = GROUNDS[name](rng, POINTS)
    x = np.clip(x, -SQUARE, SQUARE)
    new_x, new_y = GROUNDS[name](rng, NEW)
    if name == "fog":
        # Where the answers are drawn by lot nobody can be right.
        clear = new_x[:, 0] <= 0.6
        new_x, new_y = new_x[clear], new_y[clear]
    # It begins with one of each kind, not from the island.
    usual = np.linalg.norm(x - ISLAND, axis=1) > 0.8 if name == "island" else np.full(POINTS, True)
    first = [int(rng.choice(np.flatnonzero((y == k) & usual))) for k in (0, 1)]
    return x, y, new_x, new_y, first


@lru_cache(maxsize=64)
def answers(way, name, kind, count, seed, own=()):
    """After every answer: (the asked points, the learner, how much is right, how much it wants each)."""
    x, y, new_x, new_y, asked = world(name, seed)
    rng, out = np.random.default_rng([seed, 53]), []
    while True:
        model = LEARNERS[kind](x[asked], y[asked], seed)
        good = float(((model.says(new_x) > 0.5) == new_y).mean())
        free = np.ones(POINTS, bool)
        free[asked] = False
        if own:
            k = len(asked) - 2
            want = -((x - np.array(own[min(k, len(own) - 1)])) ** 2).sum(axis=1)
        else:
            want = wish(way, model, x, asked, rng) + 1e-9 * rng.random(POINTS)
        want = np.where(free, want, -np.inf)
        after = int(want.argmax())
        out.append((list(asked), model, good, after))
        if len(asked) - 2 >= (len(own) or count):
            return out
        asked = [*asked, after]


@lru_cache(maxsize=16)
def by_chance(name, kind, count, seed):
    """The middle of nine learners that ask by lot."""
    runs = [answers("chance", name, kind, count, seed + 100 + k) for k in range(9)]
    return [float(np.median([run[k][2] for run in runs])) for k in range(count + 1)]


NET = np.linspace(-SQUARE, SQUARE, 45)
MAP = np.stack(np.meshgrid(NET, NET[::-1]), axis=-1).reshape(-1, 2)


def _frames(way):
    def run(s):
        own = tuple((round(float(a), 3), round(float(b), 3)) for a, b in s.added)
        steps = answers(way, s.ground, s.kind, s.count, s.seed, own)
        usual = by_chance(s.ground, s.kind, len(steps) - 1, s.seed)
        x, y, *_ = world(s.ground, s.seed)
        at_home = np.linalg.norm(x - ISLAND, axis=1) < 0.8
        for k, (asked, model, good, after) in enumerate(steps):
            said = 2 * model.says(MAP) - 1
            free = np.ones(POINTS, bool)
            free[asked] = False
            over = k == len(steps) - 1
            known = np.array(asked)
            layers = [
                cells(said.reshape(45, 45), [-SQUARE, -SQUARE, SQUARE, SQUARE], smooth=True, alpha=0.42),
                dots(x[free], "soft", size=0.75, alpha=0.75),
                dots(x[known], np.where(y[known] == 1, 0, 1), size=1.6),
            ]  # fmt: skip
            if not over:
                layers += [
                    dots(x[[after]], "ink", ring=True, size=1.7),
                    lines([[x[asked[-1]], x[after]]], "ink", width=1, dash=True, alpha=0.5),
                ]
            facts = {
                "By chance, in the middle of 9": f"{percent(usual[k])} right",
                "Answers it has": f"{k + 2} of {POINTS}",
            }
            if s.ground == "island":
                facts["Asked on the island"] = str(int(at_home[known].sum()))
            if s.ground == "fog":
                facts["Asked in the fog"] = percent(
                    float((x[known][2:, 0] > 0.6).mean()) if k else 0.0
                )
            yield Frame(
                k,
                _say(way, s, k, over, good, usual[k], int(at_home[known].sum())),
                layers,
                [
                    (percent(good), "of new points are right" if s.ground != "fog" else "of new points outside the fog are right"),
                    (str(k), "questions asked"),
                ],
                {"new points right in %": {"this way": 100 * good, "by chance": 100 * usual[k]}},
                facts,
                (-SQUARE, -SQUARE, SQUARE, SQUARE),
            )  # fmt: skip

    return run


def _say(way, s, k, over, good, usual, home):
    if k == 0:
        return "It knows one point of each colour. All others are gray: they are there, but nobody has said what they are."
    if s.added:
        return (
            "You choose. The ring is the point it asks next."
            if not over
            else "These were your questions."
        )
    if not over:
        return "The ring is the point it wants to know next."
    if s.ground == "island" and home == 0:
        return "It has never asked at the upper left. It is sure of what is there, and it is wrong."
    if good > usual + 0.015:
        return "With the same number of answers it is ahead of asking by chance."
    if good < usual - 0.015:
        return "Asking by chance would have been better."
    return "In the end it is about as good as asking by chance."  # fmt: skip


ASKING = Lab(
    "Which one to ask",
    "Points are easy to get, answers are dear. The learner sees all points, but only knows the colour of those it has asked about. The background is what it would say, stronger where it is surer. The ring is its next question. Click to ask your own.",
    {
        "unsure": Method(
            "Where it is least sure",
            "It asks about the point for which both answers seem equally likely. That is nearly always at the border it has drawn.",
            _frames("unsure"),
        ),
        "voices": Method(
            "Where many voices differ",
            "Several learners that fit all answers so far. It asks where they disagree most with each other, not where all of them are in doubt.",
            _frames("voices"),
        ),
        "far": Method(
            "Where it has never been",
            "The point that is furthest from everything it has asked. It does not look at its own answers at all.",
            _frames("far"),
        ),
        "mixed": Method(
            "Least sure, now and then by chance",
            "Every fourth question is drawn by lot, in case it is wrong about where it is sure.",
            _frames("mixed"),
        ),
        "chance": Method(
            "By chance",
            "Any point. This is what one does without thinking about it.",
            _frames("chance"),
        ),
    },
    (
        Choice("ground", "The points", {"moons": "Two moons", "island": "A small island", "fog": "Fog on the right"}),
        Choice("kind", "Who learns", {"hills": "One who knows where it knows nothing", "net": "A small network"}),
        Dial("count", "Questions", 25, 3, 60, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Half the questions",
            "It asks where its border runs, and so the border gets sharp quickly. After 13 questions 99 % of new points are right, by chance 93 % (mean of 20 tries). By chance even 25 are not enough for that.",
            "unsure",
        ),
        Example(
            "An island it never visits",
            "The small group at the upper left is blue. This network is sure that everything on the left is orange, so it never asks there. In 15 of 20 tries it does not find the island with 25 questions, and by chance everybody does.",
            "unsure",
            {"ground": "island", "kind": "net"},
        ),
        Example(
            "Somebody who knows where it knows nothing",
            "The same points and the same rule, but this learner is unsure wherever it has not been. It finds the island every time. The rule is only as good as the doubt it is given.",
            "unsure",
            {"ground": "island"},
        ),
        Example(
            "Lost in the fog",
            "On the right the colours are drawn by lot. There one is always in doubt, and asking does not help. In 5 of 20 tries the network goes on asking there and learns nothing about the left side.",
            "unsure",
            {"ground": "fog", "kind": "net", "seed": 4},
        ),
        Example(
            "Doubt that can be helped",
            "Five networks. In the fog all of them are in doubt alike, and there is nothing to be gained. On the left they contradict each other, so it asks there: 95 % right on average, against 88 % by chance.",
            "voices",
            {"ground": "fog", "kind": "net", "seed": 4},
        ),
    ),
    clicks="Click a point to ask about it",
)  # fmt: skip
