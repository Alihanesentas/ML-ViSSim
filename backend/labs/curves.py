"""Curves through noisy points, and how sure they are."""

import numpy as np

from core.errors import InvalidInput
from labs.lab import Choice, Dial, Example, Frame, Lab, Method, band, curve, dots, number, shown
from services.borders.border_trees import answers, grow, last

WIDE = 1.6
LINE = np.linspace(-WIDE, WIDE, 161)
BOX = (-WIDE, -2.2, WIDE, 2.2)
TRUTHS = {
    "wave": lambda x: np.sin(3 * x),
    "line": lambda x: 0.8 * x,
    "bump": lambda x: 1.8 * np.exp(-((3 * x) ** 2)) - 0.6,
    "step": lambda x: np.where(x < 0, -0.8, 0.8),
}


def _points(s):
    """The points in the order in which they become known."""
    rng = np.random.default_rng(s.data_seed)
    x = rng.uniform(-1.5, 1.5, s.rows)
    # The gap lies right of the middle: its points go to the left of it.
    x = np.where((x > 0.1) & (x < 0.1 + s.gap), 0.1 - (x - 0.1) / max(s.gap, 1e-9) * 1.4, x)
    y = TRUTHS[s.truth](x) + s.noise * rng.normal(size=s.rows)
    if s.added:
        more = np.array(s.added)
        x, y = np.append(x, more[:, 0]), np.append(y, more[:, 1])
    if not len(x):
        raise InvalidInput("There must be at least one point")
    return x, y


def _away(s, fit) -> float:
    """How far the curve is from the true one, on average over the width of the points."""
    inner = np.abs(LINE) <= 1.5
    return float(np.sqrt(np.mean((fit - TRUTHS[s.truth](LINE))[inner] ** 2)))


def _truth(s):
    return curve(LINE, TRUTHS[s.truth](LINE), "soft", dash=True, width=1.5)


def _sure(s, prior, solve):
    """Curves that know how sure they are: one more point in every frame."""
    x, y = _points(s)
    truth, z = _truth(s), np.random.default_rng(s.seed).normal(size=(len(LINE), 5))
    count = len(x)
    for k in sorted(shown(count, 60)):
        mean, spread = solve(x[:k], y[:k]) if k else (np.zeros(len(LINE)), prior)
        wide = np.sqrt(np.maximum(np.diag(spread), 0))
        # Five curves drawn from the belief itself.
        size, way = np.linalg.eigh(spread)
        some = mean[:, None] + way * np.sqrt(np.maximum(size, 0)) @ z
        inside = np.abs(TRUTHS[s.truth](LINE) - mean) <= 2 * wide + 1e-9
        layers = [band(LINE, mean - 2 * wide, mean + 2 * wide, 0), truth]
        layers += [curve(LINE, one, 0, alpha=0.35, width=1) for one in some.T]
        layers += [curve(LINE, mean, 0, width=2.5), dots(np.column_stack([x[:k], y[:k]]), 1)]
        if k:
            layers.append(dots([[x[k - 1], y[k - 1]]], 1, ring=True))
        away = _away(s, mean)
        say = "Before the first point every curve of this kind is possible."
        if k:
            say = f"{k} points are known. The band holds each place with 95 % by its own belief."
        yield Frame(
            k,
            say.replace("1 points are", "1 point is"),
            layers,
            [
                (number(away), "away from the true curve"),
                (number(4 * wide.mean()), "width of the band"),
            ],
            {"away from the true curve": away, "width of the band": 4 * wide.mean()},
            {
                "Points known": f"{k} of {count}",
                "True curve inside the band": f"{100 * inside.mean():.0f} %",
            },
            BOX,
        )


def bayes(s):
    """Bayesian regression with powers of x: a Gaussian belief about every weight."""

    def powers(x):
        return x[:, None] ** np.arange(s.degree + 1)

    line, noise = powers(LINE), max(s.believed, 1e-3) ** 2

    def solve(x, y):
        a = powers(x)
        spread = np.linalg.inv(np.eye(s.degree + 1) / s.prior**2 + a.T @ a / noise)
        return line @ (spread @ a.T @ y / noise), line @ spread @ line.T

    yield from _sure(s, s.prior**2 * line @ line.T, solve)


def _smooth(far, s):
    return np.exp(-(far**2) / (2 * s.length**2))


KERNELS = {
    "smooth": _smooth,
    "rough": lambda far, s: np.exp(-far / s.length),
    "again": lambda far, s: np.exp(-2 * np.sin(np.pi * far / s.period) ** 2 / s.length**2),
}


def gaussian_process(s):
    """A belief about the curve itself: places that lie close together have similar values."""

    def kernel(a, b):
        return s.height**2 * KERNELS[s.kernel](np.abs(a[:, None] - b[None]), s)

    prior = kernel(LINE, LINE)

    def solve(x, y):
        known = kernel(x, x) + (s.believed**2 + 1e-8) * np.eye(len(x))
        cross = kernel(LINE, x)
        return cross @ np.linalg.solve(known, y), prior - cross @ np.linalg.solve(known, cross.T)

    yield from _sure(s, prior, solve)


def _path(s, solve, least):
    """The same curve with a weaker and weaker penalty."""
    x, y = _points(s)
    powers = np.arange(1, s.degree + 1)
    table, line = x[:, None] ** powers, LINE[:, None] ** powers
    middle, wide = table.mean(axis=0), table.std(axis=0)
    if np.any(wide < 1e-9):
        raise InvalidInput("The points must lie at two places at least")
    table, line = (table - middle) / wide, (line - middle) / wide
    truth, cloud = _truth(s), dots(np.column_stack([x, y]), 1)
    weights = np.zeros(s.degree)
    for k, price in enumerate(np.geomspace(s.most, least, 61)):
        weights = solve(table, y - y.mean(), price, weights)
        fit = y.mean() + line @ weights
        away, error = _away(s, fit), float(np.std(y - y.mean() - table @ weights))
        yield Frame(
            k,
            f"Penalty {number(price)}: {np.count_nonzero(weights)} of {s.degree} weights are not zero.",
            [truth, cloud, curve(LINE, fit, 0, width=2.5)],
            [(number(away), "away from the true curve"), (number(error), "away from the points")],
            {
                "weights": {
                    f"x^{p}" if p > 1 else "x": w for p, w in zip(powers, weights, strict=True)
                }
            },
            {"Penalty": number(price), "Size of all weights": number(np.abs(weights).sum())},
            BOX,
        )


def ridge(s):
    """Least squares with a price on the squares of the weights."""

    def solve(table, y, price, _):
        return np.linalg.solve(table.T @ table + price * np.eye(table.shape[1]), table.T @ y)

    yield from _path(s, solve, 1e-4)


def lasso(s):
    """Least squares with a price on the size of the weights: one weight after the other."""

    def solve(table, y, price, weights):
        weights, rest = weights.copy(), y - table @ weights
        for _ in range(3000):
            most = 0.0
            for j in range(len(weights)):
                # Every column has the length √rows, so one weight alone is solved at once.
                wish = weights[j] + table[:, j] @ rest / len(y)
                new = np.sign(wish) * max(abs(wish) - price / len(y), 0.0)
                if new != weights[j]:
                    rest -= (new - weights[j]) * table[:, j]
                    most, weights[j] = max(most, abs(new - weights[j])), new
            if most < 1e-6:
                break
        return weights

    yield from _path(s, solve, 1e-2)


def tube(s):
    """Support vector regression: only points outside of a tube pull at the curve (SMO)."""
    x, y = _points(s)
    n = len(x)

    def kernel(a, b):
        return np.exp(-s.narrow * (a[:, None] - b[None]) ** 2)

    known, cross = kernel(x, x), kernel(LINE, x)
    # Two weights for each point: one pulls up, one pulls down.
    side, rows = np.repeat([1.0, -1.0], n), np.tile(np.arange(n), 2)
    pull, slope = np.zeros(2 * n), s.tube - side * np.tile(y, 2)
    seen, truth, most = shown(4000, 70), _truth(s), 4000
    for step in range(most + 1):
        wish = -side * slope
        up = np.where(side > 0, pull < s.cost, pull > 0)
        down = np.where(side > 0, pull > 0, pull < s.cost)
        i, j = np.argmax(np.where(up, wish, -np.inf)), np.argmin(np.where(down, wish, np.inf))
        gap = wish[i] - wish[j]
        done = gap < 1e-3 or step == most
        if step in seen or done:
            weights = pull[:n] - pull[n:]
            free = (pull > 1e-9 * s.cost) & (pull < s.cost * (1 - 1e-9))
            shift = wish[free].mean() if free.any() else (wish[i] + wish[j]) / 2
            fit, held = cross @ weights + shift, np.abs(weights) > 1e-9 * s.cost
            away = _away(s, fit)
            yield Frame(
                step,
                "Done: only the marked points hold the curve."
                if done
                else f"{held.sum()} points pull at the curve. All others lie inside the tube.",
                [
                    band(LINE, fit - s.tube, fit + s.tube, 0),
                    truth,
                    curve(LINE, fit, 0, width=2.5),
                    dots(np.column_stack([x, y]), 1),
                    dots(np.column_stack([x, y])[held], 1, ring=True),
                ],
                [(number(away), "away from the true curve"), (str(held.sum()), "points hold it")],
                {"away from the true curve": away},
                {"Furthest disagreement": number(max(gap, 0)), "Points": str(n)},
                BOX,
            )
        if done:
            return
        a, b = rows[i], rows[j]
        move = gap / max(known[a, a] + known[b, b] - 2 * known[a, b], 1e-12)
        move = min(move, s.cost - pull[i] if side[i] > 0 else pull[i])
        move = min(move, pull[j] if side[j] > 0 else s.cost - pull[j])
        pull[i] += side[i] * move
        pull[j] -= side[j] * move
        slope += side * move * (known[a] - known[b])[rows]


def boosting(s):
    """Small trees in a row, each for what is still missing."""
    x, y = _points(s)
    flat, line = np.column_stack([x, 0 * x]), np.column_stack([LINE, 0 * LINE])
    fit, own = np.full(len(LINE), y.mean()), np.full(len(x), y.mean())
    truth, cloud, seen = _truth(s), dots(np.column_stack([x, y]), 1), shown(s.trees, 70)
    for k in range(s.trees + 1):
        rest = y - own
        if k in seen:
            away, error = _away(s, fit), float(np.sqrt(np.mean(rest**2)))
            pulls = [
                curve([a, a], [b, b + r], "bad", alpha=0.5, width=1)
                for a, b, r in zip(x, own, rest, strict=True)
            ]
            yield Frame(
                k,
                f"{k} trees added up. The next one learns the red distances."
                if k
                else "It begins with the average of all points.",
                [truth, *pulls, cloud, curve(LINE, fit, 0, width=2.5)],
                [
                    (number(away), "away from the true curve"),
                    (number(error), "away from the points"),
                ],
                {"distance": {"to the true curve": away, "to the points": error}},
                {"Trees": f"{k} of {s.trees}"},
                BOX,
            )
        if k == s.trees:
            return
        tree = last(grow(flat, rest, np.ones(len(x)), s.depth, 1, WIDE, lambda: (0,)))
        value = lambda leaf: rest[leaf].mean()  # noqa: B023, E731 - used in this round only
        fit = fit + s.rate * answers(tree, line, WIDE, value)
        own = own + s.rate * answers(tree, flat, WIDE, value)


DEGREE = Dial("degree", "Highest power of x", 9, 1, 12, whole=True)
BELIEVED = Dial("believed", "Noise it believes in", 0.2, 0.01, 1, fine=True)
MOST = Dial("most", "Penalty at the beginning", 300, 1, 1000, fine=True)
DRAWS = Dial("seed", "Seed of the five curves", 0, 0, 99, whole=True)

CURVES = Lab(
    "Curves and doubt",
    "One curve through noisy points, found in six ways. Two of them also know how sure they are. The dashed line is the truth, which no method sees.",
    {
        "gp": Method(
            "Gaussian process",
            "A belief about whole curves. Places close to a known point must have a similar value, so the band is narrow there and wide where nothing is known.",
            gaussian_process,
            (
                Choice(
                    "kernel",
                    "Kernel",
                    {
                        "smooth": "Smooth (RBF)",
                        "rough": "Rough (exponential)",
                        "again": "Repeats itself",
                    },
                ),
                Dial("length", "How far a point reaches", 0.4, 0.05, 3, fine=True),
                Dial("period", "Length of a repeat", 2.1, 0.2, 4),
                Dial("height", "Height it expects", 1, 0.1, 3),
                BELIEVED,
                DRAWS,
            ),
        ),
        "bayes": Method(
            "Bayesian regression",
            "Every weight is a Gaussian instead of one number. With each point the belief becomes narrower.",
            bayes,
            (
                Dial("degree", "Highest power of x", 5, 1, 12, whole=True),
                Dial("prior", "Width of the first belief", 2, 0.1, 10, fine=True),
                BELIEVED,
                DRAWS,
            ),
        ),
        "ridge": Method(
            "Ridge",
            "Powers of x with a price on the squares of the weights. The price falls from step to step: the curve goes from too stiff to too free.",
            ridge,
            (DEGREE, MOST),
        ),
        "lasso": Method(
            "Lasso",
            "The same with a price on the size of the weights. It keeps most of them at exactly zero and lets them in one by one.",
            lasso,
            (DEGREE, MOST),
        ),
        "tube": Method(
            "Support vector regression",
            "Lays a tube around the curve. Points inside of it cost nothing, and only those at its edge or outside hold the curve.",
            tube,
            (
                Dial("tube", "Half the width of the tube", 0.2, 0, 1),
                Dial("cost", "Price of a mistake (C)", 10, 0.1, 100, fine=True),
                Dial("narrow", "Narrowness (gamma)", 3, 0.1, 50, fine=True),
            ),
        ),
        "boosting": Method(
            "Gradient boosting",
            "Adds up small trees. Each learns the distances that are left, and only a part of its answer is added.",
            boosting,
            (
                Dial("trees", "Trees", 60, 1, 200, whole=True),
                Dial("depth", "Cuts in a row at most", 2, 1, 6, whole=True),
                Dial("rate", "Learning rate", 0.2, 0.01, 1, fine=True),
            ),
        ),
    },
    (
        Choice(
            "truth", "True curve", {"wave": "Wave", "line": "Line", "bump": "Bump", "step": "Step"}
        ),
        Dial("rows", "Points", 25, 0, 80, whole=True),
        Dial("noise", "Noise", 0.2, 0, 1),
        Dial("gap", "Gap without points", 0.6, 0, 1.2),
        Dial("data_seed", "Seed of the points", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "It knows what it does not know",
            "The band closes around every new point and stays wide in the gap. Click a point into the gap and see what happens to it.",
            "gp",
        ),
        Example(
            "Too free, and sure of it",
            "A point reaches only a very short way. The curve falls back to zero between the points, and the band opens.",
            "gp",
            {"length": 0.05},
        ),
        Example(
            "One weight after the other",
            "The penalty falls, and the powers of x come in one by one. Compare it with ridge, where all of them are there from the beginning.",
            "lasso",
            {"gap": 0},
        ),
        Example(
            "Few points hold the curve",
            "Only the ringed points matter. All others lie inside the tube and could be taken away.",
            "tube",
            {"noise": 0.1, "gap": 0, "rows": 50},
        ),
        Example(
            "Trees that learn the rest",
            "The red lines are what is still missing. A tree is good at a step and makes stairs out of everything else.",
            "boosting",
            {"truth": "step", "gap": 0, "rows": 60},
        ),
    ),
    clicks="Click to add a point",
    equal=False,
)
