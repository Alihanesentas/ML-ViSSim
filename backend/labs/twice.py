"""The error that falls twice: with as many weights as points a network is at its worst, with many more it is good again."""

from functools import lru_cache

import numpy as np

from core.told import equation, line, terms
from labs.lab import (
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    curve,
    dots,
    lines,
    of_desk,
    percent,
    within,
    words,
)

X = np.linspace(-1, 1, 161)
AT = 40  # the place whose sum is shown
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

    def __init__(self, points, noise, seed, own=None):
        rng = np.random.default_rng([seed, points])
        gap = 2 / points
        places = np.linspace(-1, 1, points) + 0.4 * gap * rng.uniform(-1, 1, points)
        self.x = np.clip(places, -1, 1)
        self.y = right(self.x) + noise * rng.normal(size=points)
        # Where a curve is tested: at the right one, or of a table at the rows kept back.
        self.at, self.right = X, right(X)
        if own:
            (x, y), held = own.curve(1.0), own.held(0)
            some = rng.permutation(np.flatnonzero(~held))[:points]
            self.x, self.y, self.at, self.right = x[some], y[some], x[held], y[held]
        self.steep = STEEP * rng.normal(size=MOST)
        self.shift = -self.steep * rng.uniform(-1.05, 1.05, MOST)
        self.seen, self.whole, self.new = self.says(self.x), self.says(X), self.says(self.at)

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
    # The smallest direction whose share can still be told from nothing.
    at = int(np.flatnonzero(size > 1e-3 * size[0])[-1])
    kept = {"steps": steps, "rate": rate, "penalty": penalty, "size": size[at], "part": part[at]}
    return ways.T @ (part * (left.T @ y)), kept


def _error(found, wanted):
    return float(np.sqrt(((found - wanted) ** 2).mean()))


@lru_cache(maxsize=512)
def _straight(way, much, points, noise, seed, own=None):
    """For every width: the curve, the error at new places and at the points, and the size of the weights."""
    draw, found = Draw(points, noise, seed, own), []
    for width in widths(points):
        table = draw.seen[:, :width]
        if way == "descent":
            # The largest rate that does not run away, as somebody would choose it.
            rate = 1 / np.linalg.norm(table, 2) ** 2
            last, ends = fitted(table, draw.y, steps=much, rate=rate)
        else:
            last, ends = fitted(table, draw.y, penalty=much if way == "penalty" else 0.0)
        says = draw.whole[:, :width] @ last
        found.append(
            (
                says,
                _error(draw.new[:, :width] @ last, draw.right),
                _error(table @ last, draw.y),
                np.linalg.norm(last),
                (last, draw.whole[AT, :width], ends),
            )
        )
    return draw, tuple(zip(*found, strict=True))


TRAINED = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 17, 20, 24, 28, 34, 40, 50, 64, 80])
RATE = 0.02


@lru_cache(maxsize=64)
def _whole(steps, points, noise, seed, own=None):
    """Networks of all widths at once, and every weight of them is trained with Adam."""
    draw, most, count = Draw(points, noise, seed, own), TRAINED[-1], len(TRAINED)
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
    new = outer(inner(draw.at[None, :, None]))
    return draw, (
        tuple(says),
        tuple(_error(one, draw.right) for one in new),
        tuple(_error(one, draw.y) for one in seen),
        tuple(np.linalg.norm(weights[2], axis=1)),
        tuple(
            zip(
                [w[:n] for w, n in zip(weights[2], TRAINED, strict=True)],
                [h[AT, :n] for h, n in zip(inner(X[None, :, None]), TRAINED, strict=True)],
                [None] * count,
                strict=True,
            )
        ),
    )


LOW, HIGH = -2.2, 2.2  # the picture of the curves
FOOT, TALL = -5.6, 2.8  # the strip below it, with the errors
ENDS = (0.004, 30.0)  # which errors have a place in the strip


def _strip(error):
    low, high = np.log(ENDS)
    return FOOT + TALL * (np.clip(np.log(np.maximum(error, 1e-9)), low, high) - low) / (high - low)


def _frames(s, way, much, count):
    count_of, size = s.points, SIZE
    if of_desk(s):
        count_of = min(s.points, int((~of_desk(s).held(0)).sum()))
        size = float(np.std(of_desk(s).curve(1.0)[1]))
    if way == "whole":
        wide = TRAINED
        runs = [_whole(much, count_of, s.noise, s.seed + k, of_desk(s)) for k in range(count)]
    else:
        wide = widths(count_of)
        runs = [
            _straight(way, much, count_of, s.noise, s.seed + k, of_desk(s)) for k in range(count)
        ]
    draw, (curves, errors, missed, sizes, ends) = runs[0]
    middle = np.median([run[1][1] for run in runs], axis=0)
    # The width goes in even steps from 1 to the largest: its logarithm.
    across = -1 + 2 * np.log(wide) / np.log(wide[-1])
    # With so many neurons there are as many weights to learn as points. A whole neuron has three of them.
    enough = count_of / 3 if way == "whole" else count_of
    edge = -1 + 2 * np.log(enough) / np.log(wide[-1])
    marks = [k for k in (1, 3, 10, 30, 100, 300, 1000) if k <= wide[-1]]
    places = -1 + 2 * np.log(marks) / np.log(wide[-1])
    levels = [0.01, 0.1, 1, 10]
    ground = [
        dots(np.column_stack([draw.at, draw.right]), "soft", size=0.8, alpha=0.7) if of_desk(s)
        else curve(X, right(X), "ink", width=5, alpha=0.3),
        lines([[(-1, _strip(v)), (1, _strip(v))] for v in levels], "soft", width=1, alpha=0.25),
        lines([[(edge, FOOT), (edge, FOOT + TALL + 0.15)]], "bad", width=1.5, dash=True, alpha=0.8),
        words([(edge, FOOT + TALL + 0.38)], ["weights = points"], color="bad", size=12),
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
                (percent(errors[k] / size), "error on held-out rows" if of_desk(s) else "test error"),
                (str(width), f"neurons, for {count_of} {'training rows' if of_desk(s) else 'points'}"),
            ],
            {
                "error (log10)": {
                    "test": float(np.log10(errors[k])),
                    "train": float(np.log10(max(missed[k], 1e-6))),
                },
                "norm of the output weights (log10)": float(np.log10(max(sizes[k], 1e-6))),
            },
            {
                "Training error": percent(missed[k] / size),
                f"Median of {count} datasets": f"{percent(middle[k] / size)}",
                "Best so far": f"{wide[int(np.argmin(errors[: k + 1]))]} neurons",
                "Best overall": f"{wide[best]} neurons",
            },
            (-1, FOOT - 0.8, 1, HIGH),
            _told(way, curves[k], errors[k], *ends[k], draw if of_desk(s) else None),
        )  # fmt: skip


def _told(way, says, error, last, inner, ends, own=None):
    pairs = zip(last, inner, strict=True)
    lead = f"Prediction at x = {X[AT]:.3g}"
    found = [terms(lead, "w_{}*h_{}", pairs, ("y(x)", says[AT]), 8)]
    if ends:
        text = {
            "penalty": "f = s/(s^2 + λ)",
            "descent": "f = (1 - (1 - η*s^2)^t)/s",
        }.get(way, "f = 1/s")
        names = {
            "penalty": {"λ": ends["penalty"]},
            "descent": {"η": ends["rate"], "t": ends["steps"]},
        }
        smallest = line(text, ends["part"], s=ends["size"], **names.get(way, {}))
        found.append(equation("Factor of a small singular value s", smallest))
    off, many = ((says - right(X)) ** 2).sum(), len(X)
    if own:
        off, many = error**2 * len(own.at), len(own.at)
    return [*found, equation("Test error", line("E = sqrt(S/n)", error, S=off, n=many))]


def _say(part, now, peak, end, over):
    """`part` is how many weights there are for each point."""
    if part < 0.45:
        return "Underfitting: too few neurons to follow the points."
    if peak < 3 * end:
        if over:
            return "No peak this time. The regularization removes it."
        return "Enough weights to fit every point, but the penalty keeps it from doing so exactly."
    if part < 0.8:
        return "The first minimum. Classical advice says to stop here."
    if part <= 1.3 and now < 2 * end:
        return "Interpolation threshold: just enough weights to fit every point, with almost no freedom left. Here the result is still good."
    if part <= 1.3:
        return "Interpolation threshold: just enough weights to fit every point, with almost no freedom left. Between the points the curve oscillates."
    if over:
        return "Many more weights than points, and the curve is smooth again."
    return "Overparametrized: many solutions fit all points, and the one with the smallest norm is taken. It is smoother."


def smallest(s):
    yield from _frames(s, "smallest", 0.0, OTHERS)


def penalty(s):
    yield from _frames(s, "penalty", 10.0**s.much, OTHERS)


def descent(s):
    yield from _frames(s, "descent", round(10**s.long), OTHERS)


def whole(s):
    yield from _frames(s, "whole", s.steps, 1)


TWICE = Lab(
    "Double descent",
    "The same points, fitted by networks with more and more neurons. Top: the fitted curve. Bottom: the test error, which falls, rises to a peak, and falls a second time. The pale lines are other datasets.",
    {
        "smallest": Method(
            "Minimum-norm least squares",
            "The hidden weights stay random. The output weights are solved by least squares, and if many solutions fit, the one with the smallest norm is used.",
            smallest,
        ),
        "penalty": Method(
            "Ridge regression",
            "An L2 penalty on the output weights. The points no longer have to be fitted exactly.",
            penalty,
            (Dial("much", "Penalty (log10)", -2, -8, 1, least=-14, most=6),),
        ),
        "descent": Method(
            "Gradient descent",
            "The output weights are trained from zero by gradient descent. After few steps they are small. After very many steps the points are fitted exactly and the peak appears.",
            descent,
            (Dial("long", "Steps (log10)", 3, 1, 12),),
        ),
        "whole": Method(
            "All weights trained",
            "Ordinary training with Adam, including the hidden weights. Up to 80 neurons with three weights each.",
            whole,
            (Dial("steps", "Steps", 2000, 100, 4000, whole=True),),
        ),
    },
    (
        Dial("points", "Points", 20, 8, 40, whole=True),
        Dial("noise", "Noise", 0.1, 0, 0.5, most=5),
        Dial("seed", "Seed", 17, 0, 99, whole=True),
    ),
    (
        Example(
            "Double descent",
            "With 12 neurons the fit is good. With 20 neurons for 20 points there is exactly one way to fit them all, and the curve oscillates between them. With 1000 neurons all points are fitted too, by a smooth curve. Median test error over 20 datasets: 15 %, then 380 %, then 17 %.",
            "smallest",
        ),
        Example(
            "Without noise",
            "The points lie exactly on the true curve. The second minimum is now much lower: 1 % error with 1000 neurons, against 6 % for the best network with fewer neurons than points.",
            "smallest",
            {"noise": 0, "seed": 26},
        ),
        Example(
            "A small penalty",
            "With a small L2 penalty the points are no longer fitted exactly and the peak is gone. This is why it is rarely seen in practice: most training includes some regularization, often implicit.",
            "penalty",
        ),
        Example(
            "Early stopping",
            "Gradient descent for ten billion steps: the peak is back. After only 1000 steps there is none, and 1000 neurons give 12 % error, the best result here. Early stopping acts like a penalty. Change the number of steps to see it.",
            "descent",
            {"long": 10, "seed": 5},
        ),
        Example(
            "Ordinary training",
            "All weights are trained with Adam. The error falls once and then hardly changes, without a peak: median 14 % with 7 neurons and 17 % with 80 over 20 datasets. Training ends long before the weights become large.",
            "whole",
        ),
    ),
    equal=False,
    rules=False,
    own=True,
)  # fmt: skip
