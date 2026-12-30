"""The error that falls twice: with as many weights as points a network is at its worst, with many more it is good again."""

from functools import lru_cache

import numpy as np

from labs.lab import (
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    curve,
    dots,
    lines,
    percent,
    within,
    words,
)

X = np.linspace(-1, 1, 161)
MOST, STEEP = 1000, 8.0  # the largest network, and how steep its neurons are on average
OTHERS = 20  # so many other collections of points show whether it is chance
SIZE = 0.62  # how far the right curve goes from its middle on average


def right(x):
    return 0.8 * np.sin(4.5 * x) + 0.4 * np.cos(8 * x)


def widths(points):
    """How many neurons are tried: every number up to a little beyond the points, then in growing steps."""
    near = np.arange(1, round(1.6 * points) + 1)
    return np.unique(np.concatenate([near, np.geomspace(near[-1], MOST, 26).round().astype(int)]))


class Draw:
    """One collection of points, and one row of neurons. A larger network has the smaller one inside."""

    def __init__(self, points, noise, seed):
        rng = np.random.default_rng([seed, points])
        gap = 2 / points
        places = np.linspace(-1, 1, points) + 0.4 * gap * rng.uniform(-1, 1, points)
        self.x = np.clip(places, -1, 1)
        self.y = right(self.x) + noise * rng.normal(size=points)
        self.steep = STEEP * rng.normal(size=MOST)
        self.shift = -self.steep * rng.uniform(-1.05, 1.05, MOST)
        self.seen, self.whole = self.says(self.x), self.says(X)

    def says(self, x):
        return np.tanh(np.outer(x, self.steep) + self.shift)


def fitted(table, y, penalty=0.0, steps=None, rate=None):
    """The last weights. The table is taken apart into ways that do not disturb each other (SVD).

    Without anything else these are the smallest weights that miss the points least. A penalty or
    few steps of gradient descent both leave the ways out that the points hardly tell about.
    """
    left, size, ways = np.linalg.svd(table, full_matrices=False)
    keep = size > 1e-13 * size[0]
    left, size, ways = left[:, keep], size[keep], ways[keep]
    if steps is not None:
        part = -np.expm1(steps * np.log1p(-np.minimum(rate * size**2, 1 - 1e-12))) / size
    else:
        part = size / (size**2 + penalty)
    return ways.T @ (part * (left.T @ y))


def _error(found, wanted):
    return float(np.sqrt(((found - wanted) ** 2).mean()))


@lru_cache(maxsize=512)
def _straight(way, much, points, noise, seed):
    """For every width: the curve, the error at new places and at the points, and the size of the weights."""
    draw, found = Draw(points, noise, seed), []
    for width in widths(points):
        table = draw.seen[:, :width]
        if way == "descent":
            # The largest rate that does not run away, as somebody would choose it.
            rate = 1 / np.linalg.norm(table, 2) ** 2
            last = fitted(table, draw.y, steps=much, rate=rate)
        else:
            last = fitted(table, draw.y, penalty=much if way == "penalty" else 0.0)
        says = draw.whole[:, :width] @ last
        found.append(
            (says, _error(says, right(X)), _error(table @ last, draw.y), np.linalg.norm(last))
        )
    return draw, tuple(zip(*found, strict=True))


TRAINED = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 17, 20, 24, 28, 34, 40, 50, 64, 80])
RATE = 0.02


@lru_cache(maxsize=64)
def _whole(steps, points, noise, seed):
    """Networks of all widths at once, and every weight of them is trained with Adam."""
    draw, most, count = Draw(points, noise, seed), TRAINED[-1], len(TRAINED)
    there = (np.arange(most) < TRAINED[:, None]).astype(float)
    weights = [there * draw.steep[:most], there * draw.shift[:most], np.zeros((count, most))]
    first, second = ([np.zeros_like(w) for w in weights] for _ in range(2))
    x = draw.x[None, :, None]

    def inner(x):
        return np.tanh(x * weights[0][:, None] + weights[1][:, None])

    def outer(y):
        return (y @ weights[2][..., None])[..., 0]

    for k in range(1, steps + 1):
        y = inner(x)
        off = (outer(y) - draw.y) * 2 / points
        bent = off[..., None] * (1 - y * y) * weights[2][:, None]
        slopes = [(bent * x).sum(axis=1), bent.sum(axis=1), (off[..., None] * y).sum(axis=1)]
        rate = RATE if k < 0.7 * steps else 0.2 * RATE
        for i, slope in enumerate(slopes):
            first[i] += 0.1 * (slope * there - first[i])
            second[i] += 0.001 * ((slope * there) ** 2 - second[i])
            size = np.sqrt(second[i] / (1 - 0.999**k)) + 1e-8
            weights[i] = weights[i] - rate * first[i] / (1 - 0.9**k) / size
    says, seen = outer(inner(X[None, :, None])), outer(inner(x))
    return draw, (
        tuple(says),
        tuple(_error(one, right(X)) for one in says),
        tuple(_error(one, draw.y) for one in seen),
        tuple(np.linalg.norm(weights[2], axis=1)),
    )


LOW, HIGH = -2.2, 2.2  # the picture of the curves
FOOT, TALL = -5.6, 2.8  # the strip below it, with the errors
ENDS = (0.004, 30.0)  # which errors have a place in the strip


def _strip(error):
    low, high = np.log(ENDS)
    return FOOT + TALL * (np.clip(np.log(np.maximum(error, 1e-9)), low, high) - low) / (high - low)


def _frames(s, way, much, count):
    if way == "whole":
        wide = TRAINED
        runs = [_whole(much, s.points, s.noise, s.seed + k) for k in range(count)]
    else:
        wide = widths(s.points)
        runs = [_straight(way, much, s.points, s.noise, s.seed + k) for k in range(count)]
    draw, (curves, errors, missed, sizes) = runs[0]
    middle = np.median([run[1][1] for run in runs], axis=0)
    # The width goes in even steps from 1 to the largest: its logarithm.
    across = -1 + 2 * np.log(wide) / np.log(wide[-1])
    # With so many neurons there are as many weights to learn as points. A whole neuron has three of them.
    enough = s.points / 3 if way == "whole" else s.points
    edge = -1 + 2 * np.log(enough) / np.log(wide[-1])
    marks = [k for k in (1, 3, 10, 30, 100, 300, 1000) if k <= wide[-1]]
    places = -1 + 2 * np.log(marks) / np.log(wide[-1])
    levels = [0.01, 0.1, 1, 10]
    ground = [
        curve(X, right(X), "ink", width=5, alpha=0.3),
        lines([[(-1, _strip(v)), (1, _strip(v))] for v in levels], "soft", width=1, alpha=0.25),
        lines([[(edge, FOOT), (edge, FOOT + TALL + 0.15)]], "bad", width=1.5, dash=True, alpha=0.8),
        words([(edge, FOOT + TALL + 0.38)], ["as many weights as points"], color="bad", size=12),
        words(np.column_stack([places, np.full(len(marks), FOOT - 0.28)]), [str(k) for k in marks], color="soft", size=12),
        words([(0, FOOT - 0.62)], ["neurons"], color="soft", size=12),
    ]  # fmt: skip
    points = dots(np.column_stack([draw.x, draw.y]), "ink", size=1.2)
    best = int(np.argmin(errors))
    peak = max(one for one, width in zip(errors, wide, strict=True) if width >= 0.7 * enough)
    drawn = []
    for k, width in enumerate(wide):
        if k:
            # Every step adds a piece to the lines in the strip. What was drawn before is sent only once.
            piece = slice(k - 1, k + 1)
            drawn += [
                curve(across[piece], _strip(np.array(missed[piece])), "soft", width=1.6),
                curve(across[piece], _strip(np.array(errors[piece])), 1, width=2),
            ]
        others = [run[1][0][k] for run in runs[1:8]]
        layers = [
            *ground,
            lines(within(X, others, LOW, HIGH), 0, width=0.8, alpha=0.22),
            lines(within(X, [curves[k]], LOW, HIGH), 0, width=2.6),
            points,
            curve(across[: k + 1], _strip(middle[: k + 1]), 1, width=4, alpha=0.35),
            *drawn,
            dots([(across[k], _strip(errors[k]))], 1, size=1.6),
        ]
        yield Frame(
            k,
            _say(width / enough, errors[k], peak, errors[-1], k == len(wide) - 1),
            layers,
            [
                (percent(errors[k] / SIZE), "off at new places"),
                (str(width), f"neurons, for {s.points} points"),
            ],
            {
                "error, as a power of ten": {
                    "new places": float(np.log10(errors[k])),
                    "the points": float(np.log10(max(missed[k], 1e-6))),
                },
                "length of the last weights, as a power of ten": float(np.log10(max(sizes[k], 1e-6))),
            },
            {
                "Error at the points": percent(missed[k] / SIZE),
                f"In the middle of {count} collections": f"{percent(middle[k] / SIZE)} off",
                "Best so far": f"{wide[int(np.argmin(errors[: k + 1]))]} neurons",
                "Best of all": f"{wide[best]} neurons",
            },
            (-1, FOOT - 0.8, 1, HIGH),
        )  # fmt: skip


def _say(part, now, peak, end, over):
    """`part` is how many weights there are for each point."""
    if part < 0.45:
        return "Too few neurons. The curve cannot follow the points."
    if peak < 3 * end:
        if over:
            return "No peak this time. Whatever keeps the weights small takes it away."
        return (
            "It has weights enough to hit every point, and is held back from doing so at any price."
        )
    if part < 0.8:
        return "About right, one would say. This is where one used to stop."
    if part <= 1.3 and now < 2 * end:
        return "Just enough weights to hit every point, and hardly a choice how. Here it still goes well."
    if part <= 1.3:
        return "Just enough weights to hit every point, and hardly a choice how. Between the points the curve goes wild."
    if over:
        return "Many times more weights than points, and the curve is calm again."
    return "Now there are many ways to hit all points, and the one with the smallest weights is taken. It is a calmer one."


def smallest(s):
    yield from _frames(s, "smallest", 0.0, OTHERS)


def penalty(s):
    yield from _frames(s, "penalty", 10.0**s.much, OTHERS)


def descent(s):
    yield from _frames(s, "descent", round(10**s.long), OTHERS)


def whole(s):
    yield from _frames(s, "whole", s.steps, 1)


TWICE = Lab(
    "The error that falls twice",
    "The same points, and networks with more and more neurons. Above you see the curve that each one draws, below its error at new places. First it falls, then it rises, as everybody expects. Then it falls a second time. The pale lines are other collections of points.",
    {
        "smallest": Method(
            "Smallest weights that fit",
            "The inner weights stay as they began, and the last ones are calculated: they hit the points as well as they can, and if there are many ways to do so, the smallest ones are taken.",
            smallest,
        ),
        "penalty": Method(
            "With a penalty",
            "Large weights cost something (ridge). Then it need not hit every point exactly.",
            penalty,
            (Dial("much", "Penalty, as a power of ten", -2, -8, 1),),
        ),
        "descent": Method(
            "Gradient descent",
            "The last weights walk downhill from zero. Few steps leave them small. After very many it hits every point, and the peak is there.",
            descent,
            (Dial("long", "Steps, as a power of ten", 3, 1, 12),),
        ),
        "whole": Method(
            "All weights trained",
            "An ordinary training with Adam, in which also the inner weights learn. Up to 80 neurons, with three weights each.",
            whole,
            (Dial("steps", "Steps", 2000, 100, 4000, whole=True),),
        ),
    },
    (
        Dial("points", "Points", 20, 8, 40, whole=True),
        Dial("noise", "Noise", 0.1, 0, 0.5),
        Dial("seed", "Seed", 17, 0, 99, whole=True),
    ),
    (
        Example(
            "Down, up, and down again",
            "With 12 neurons the curve is good, and one would stop here. With 20 neurons for 20 points it has to hit every point in the only way there is, and goes wild between them. With 1000 neurons it hits them all as well, and is calm. In the middle of 20 collections it is 15 % off, then 380 %, then 17 %.",
            "smallest",
        ),
        Example(
            "Without noise",
            "The points now lie exactly on the curve. The second valley is much deeper than the first: 1 % off with 1000 neurons, and at best 6 % with fewer neurons than points. Here larger is simply better.",
            "smallest",
            {"noise": 0, "seed": 26},
        ),
        Example(
            "A small penalty",
            "Large weights now cost a little. It need not hit every point any more, and the peak is gone. This is why one seldom meets it: most trainings hold the weights small in some way, often without anybody having asked for it.",
            "penalty",
        ),
        Example(
            "How long it learns",
            "Gradient descent, for ten billion steps. The peak is back. With only 1000 steps there is none, and 1000 neurons are 12 % off, better than anything else here. Move the steps and watch. To stop early does the same as a penalty.",
            "descent",
            {"long": 10, "seed": 5},
        ),
        Example(
            "An ordinary training",
            "Now every weight learns, with Adam, as one would really do it. The error falls once and then hardly changes: no peak, in the middle of 20 collections 14 % with 7 neurons and 17 % with 80. The training ends long before the weights grow large.",
            "whole",
        ),
    ),
    equal=False,
    rules=False,
)  # fmt: skip
