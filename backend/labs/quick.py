"""Learning to learn: a network that has practised on many waves needs only a few points of a new one."""

from functools import lru_cache

import numpy as np

from core.losses import mean_square
from core.told import equation, line, relative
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
)

FAR = 5.0  # the waves go from -5 to 5
X = np.linspace(-FAR, FAR, 161)
WIDTH, WAVES = 32, 16  # neurons in each of two layers, and waves in one round of practice
RATE = 0.003  # how fast the beginning moves
HEIGHTS, OTHERS = (0.4, 2.0), 100
STEP = 0.05  # how fast a single wave is learned


class Many:
    """Networks of one shape side by side, one row of weights for each. Two hidden layers with tanh."""

    shapes = ((1, WIDTH), (WIDTH, WIDTH), (WIDTH, 1))
    count = sum(a * b + b for a, b in shapes)

    @classmethod
    def begin(cls, rng):
        parts = []
        for k, (a, b) in enumerate(cls.shapes):
            parts.append(rng.normal(size=a * b) / np.sqrt(a))
            parts.append(rng.uniform(-2, 2, b) if k == 0 else np.zeros(b))
        return np.concatenate(parts)

    @classmethod
    def parts(cls, w):
        out, at = [], 0
        for a, b in cls.shapes:
            out.append(
                (w[:, at : at + a * b].reshape(-1, a, b), w[:, None, at + a * b : at + a * b + b])
            )
            at += a * b + b
        return out  # fmt: skip

    @classmethod
    def through(cls, w, x):
        """`x` holds a row of places for each network."""
        x = x[..., None] / (FAR / 2)
        seen = [x]
        for k, (table, shift) in enumerate(cls.parts(w)):
            x = x @ table + shift
            x = np.tanh(x) if k < 2 else x
            seen.append(x)
        return seen

    @classmethod
    def says(cls, w, x):
        return cls.through(w, x)[-1][..., 0]

    @classmethod
    def slopes(cls, w, x, y):
        """How the mean squared error of each network changes with its weights."""
        seen, tables, out = cls.through(w, x), cls.parts(w), []
        pull = 2 * (seen[-1] - y[..., None]) / x.shape[1]
        for k in (2, 1, 0):
            into = seen[k]
            table = (into.transpose(0, 2, 1) @ pull).reshape(len(w), -1)
            out = [table, pull.sum(axis=1), *out]
            if k:
                pull = pull @ tables[k][0].transpose(0, 2, 1) * (1 - into * into)
        return np.concatenate(out, axis=1)


def waves(rng, count, pitch=1.0):
    """How high, how far moved, how fast."""
    return np.stack(
        [rng.uniform(*HEIGHTS, count), rng.uniform(0, np.pi, count), np.full(count, pitch)]
    )


def height(wave, x):
    high, moved, pitch = wave
    return high[..., None] * np.sin(pitch[..., None] * x - moved[..., None])


def learned(w, x, y, steps):
    """The weights after each of some steps of plain gradient descent on these points."""
    out = [w]
    for _ in range(steps):
        out.append(out[-1] - STEP * Many.slopes(out[-1], x, y))
    return out


def through_the_step(w, slope, x, y):
    """What a slope after a step means before it. This needs the bend of the cost, which is measured
    here along the slope alone, by two more slopes close to each other."""
    small = 1e-4 / (np.linalg.norm(slope, axis=1, keepdims=True) + 1e-12)
    bend = Many.slopes(w + small * slope, x, y) - Many.slopes(w - small * slope, x, y)
    return slope - STEP * bend / (2 * small)


def practice(way, w, rng, points):
    """Where the beginning should go after a round with new waves."""
    wave = waves(rng, WAVES)
    x = rng.uniform(-FAR, FAR, (WAVES, 2 * points))
    y = height(wave, x)
    all_w = np.repeat(w[None], WAVES, axis=0)
    if way == "average":
        return Many.slopes(all_w, x, y).mean(axis=0)
    if way == "reptile":
        ends = all_w
        for k in range(5):
            part = slice(None, points) if k % 2 == 0 else slice(points, None)
            ends = ends - STEP * Many.slopes(ends, x[:, part], y[:, part])
        return (w - ends.mean(axis=0)) / STEP
    # One step on some points of every wave, and then: how good is it on the others?
    first, other = (x[:, :points], y[:, :points]), (x[:, points:], y[:, points:])
    slope = Many.slopes(all_w - STEP * Many.slopes(all_w, *first), *other)
    if way == "maml":
        slope = through_the_step(all_w, slope, *first)
    return slope.mean(axis=0)


SEEN = 24  # so many pictures of the practice


def prepared(way, points, rounds, seed):
    """The beginning after some rounds of practice: {round: weights}."""
    return _prepared(way, points, rounds, seed)[0]


@lru_cache(maxsize=16)
def _prepared(way, points, rounds, seed):
    """The same, and the equation of the step in each of these rounds: {round: equation}."""
    rng = np.random.default_rng([seed, 41])
    w = Many.begin(rng)
    if way == "none":
        return {0: w}, {}
    keep = {0, *(int(k) for k in np.geomspace(1, rounds, SEEN).round())}
    kept, first, second, math = {0: w}, np.zeros(len(w)), np.zeros(len(w)), {}
    for k in range(1, rounds + 1):
        slope = practice(way, w, rng, points)
        first += 0.1 * (slope - first)
        second += 0.001 * (slope * slope - second)
        old = w
        w = w - RATE * first / (1 - 0.9**k) / (np.sqrt(second / (1 - 0.999**k)) + 1e-8)
        if k in keep:
            kept[k], i = w, int(np.abs(slope).argmax())
            m, v = first[i] / (1 - 0.9**k), second[i] / (1 - 0.999**k)
            step = line(
                "w = w_old - η*m/(sqrt(v) + 0.00000001)", w[i], w_old=old[i], η=RATE, m=m, v=v
            )
            lead = f"Meta-update {k} of the initialization (Adam), weight {i + 1} with the largest gradient"
            math[k] = equation(lead, step)
    return kept, math


@lru_cache(maxsize=64)
def usually(way, points, rounds, seed, steps, pitch):
    """How far it is off on many other new waves, after every step."""
    rng = np.random.default_rng(97)
    w = prepared(way, points, rounds, seed)
    w = np.repeat(w[max(w)][None], OTHERS, axis=0)
    wave = waves(rng, OTHERS, pitch)
    x = rng.uniform(-FAR, FAR, (OTHERS, points))
    wide = np.repeat(X[None], OTHERS, axis=0)
    right = height(wave, wide)
    size = np.sqrt((right**2).mean(axis=1))
    found = []
    for one in learned(w, x, height(wave, x), steps):
        wrong = np.sqrt(((Many.says(one, wide) - right) ** 2).mean(axis=1))
        found.append(float(np.median(wrong / size)))
    return found


TOP = 2.7
BOX = (-FAR, -3.1, FAR, 3.1)


def _frames(way):
    def run(s):
        wave = np.array([[s.high], [s.moved], [s.pitch]])
        own = sorted(float(np.clip(x, -FAR, FAR)) for x, _ in s.added)
        rng = np.random.default_rng([s.seed, 42])
        x = np.array([own or np.sort(rng.uniform(-FAR, FAR, s.points))])
        y = height(wave, x)
        right = height(wave, X[None])[0]
        size = float(np.sqrt((right**2).mean()))
        ways, math = _prepared(way, s.points, s.rounds, s.seed)
        others = usually(way, s.points, s.rounds, s.seed, s.steps, s.pitch)
        ground = [curve(X, right, "ink", width=6, alpha=0.25)]
        points = dots(np.column_stack([x[0], y[0]]), "ink", size=1.6)

        def off(w):
            return float(np.sqrt(((Many.says(w, X[None])[0] - right) ** 2).mean()) / size)

        def worked(path, k):
            """The loss on the known points after k steps, the last step and the error on the sine."""
            now, wide = path[k], Many.says(path[k], X[None])[0]
            lead = f"Loss on the known points after {_count(k, 'step')} (mean squared error)"
            found = [mean_square(Many.says(now, x)[0], y[0], lead)]
            if k:
                slope = Many.slopes(path[k - 1], x, y)[0]
                i = int(np.abs(slope).argmax())
                names = {"u_old": path[k - 1][0, i], "α": STEP, "g": slope[i]}
                lead = f"Adaptation step {k}, weight {i + 1} with the largest gradient"
                found.append(equation(lead, line("u = u_old - α*g", now[0, i], **names)))
            lead = "Error on the whole sine: S sums the squared errors, S_0 the squares of the sine"
            return [*found, equation(lead, relative("E", wide, right, off(now)))]

        def picture(before, now, more=()):
            return [
                *ground,
                lines(within(X, [Many.says(before, X[None])[0]], -TOP, TOP), 1, width=1.8, dash=True),
                *more,
                lines(within(X, [Many.says(now, X[None])[0]], -TOP, TOP), 0, width=3.2),
                points,
            ]  # fmt: skip

        rounds = [k for k in ways if k]
        for n, k in enumerate(rounds[:-1]):
            path = learned(ways[k][None], x, y, s.steps)
            yield Frame(
                n,
                _practice(way, k),
                picture(path[0], path[-1]),
                [
                    (percent(off(path[-1])), f"error on this sine after {_count(s.steps, 'step')}"),
                    (str(k), "meta-training iterations"),
                ],
                {"error on this sine, in %": {"after all steps": 100 * off(path[-1]), "per step": None}},
                {"Sines seen in meta-training": str(k * WAVES), "Before the first step": percent(off(path[0]))},
                BOX,
                [math[k], *worked(path, s.steps)],
            )  # fmt: skip
        last = max(ways)
        path = learned(ways[last][None], x, y, s.steps)
        said = []
        for k, w in enumerate(path):
            if k:
                said.append(Many.says(path[k - 1], X[None])[0])
            faint = lines(within(X, said[1:][-6:], -TOP, TOP), 0, width=1, alpha=0.3)
            yield Frame(
                len(rounds[:-1]) + k,
                _new(way, k, off(w), k == s.steps, s.pitch),
                picture(path[0], w, [faint]),
                [
                    (percent(off(w)), f"error on this sine after {_count(k, 'step')}"),
                    (percent(others[k]), f"median error on {OTHERS} other new sines"),
                ],
                {
                    "error on this sine, in %": {
                        "after all steps": 100 * off(path[-1]),
                        "per step": 100 * off(w),
                    }
                },
                {
                    "Sines seen in meta-training": str(last * WAVES),
                    "Points of the new sine": str(x.shape[1]),
                    "Weights": str(Many.count),
                },
                BOX,
                worked(path, k),
            )

    return run


def _count(k, what):
    return f"{k} {what}" + ("" if k == 1 else "s")


def _practice(way, k):
    if way == "average":
        return "Meta-training on one batch of sines after another. Blue: how the current initialization adapts to the known points."
    return "Meta-training: the loss is measured after a few gradient steps on each task, and the initialization is updated to reduce it."  # fmt: skip


def _new(way, k, off, over, pitch):
    if k == 0:
        return (
            "A new task and an untrained network."
            if way == "none"
            else "A new sine with only a few known points. The dashed line is the output before adaptation."
        )
    if not over:
        return "Adaptation: plain gradient descent on the known points."
    if off < 0.35:
        return "A few points and a few steps are enough. The initialization already encodes what sines look like."
    if way == "none":
        return "It fits the points, but it is unconstrained between them."
    if way == "average":
        return "It has learned the average of all sines, which is a poor initialization for any single one."
    if abs(pitch - 1) > 0.15:
        return (
            "This kind of task was not in the meta-training, and the learned prior is wrong here."
        )
    return "Better, but these points do not determine the sine."


ROUNDS = Dial("rounds", "Meta-training iterations (16 tasks each)", 1500, 50, 4000, whole=True)

QUICK = Lab(
    "Meta-learning (MAML)",
    "Every task is a sine wave with a few known points. The networks have been meta-trained on many other sines. Gray: target. Dashed: before adaptation. Blue: after a few gradient steps on the known points. Click to choose the points yourself.",
    {
        "maml": Method(
            "MAML",
            "Learns an initialization from which one gradient step gives a good fit. The gradient goes through the inner step, which requires second derivatives.",
            _frames("maml"),
        ),
        "first": Method(
            "First-order MAML (FOMAML)",
            "Ignores the second derivatives. Half the computation, and nearly as good.",
            _frames("first"),
        ),
        "reptile": Method(
            "Reptile",
            "Takes five gradient steps on a task, moves the initialization a little towards the result, and goes on to the next task.",
            _frames("reptile"),
        ),
        "average": Method(
            "Joint training",
            "Ordinary training on the points of all sines together, with the same number of tasks but without considering the adaptation.",
            _frames("average"),
        ),
        "none": Method(
            "No meta-training",
            "Random initial weights.",
            _frames("none"),
        ),
    },
    (
        Dial("high", "Amplitude of the new sine", 1.5, 0.4, 2),
        Dial("moved", "Phase shift", 1.0, 0, 3.14),
        Dial("pitch", "Frequency (always 1 in meta-training)", 1, 0.5, 2),
        ROUNDS,
        Dial("points", "Known points", 5, 1, 15, whole=True),
        Dial("steps", "Adaptation steps", 10, 1, 40, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "MAML with five points",
            "After ten steps on five points the median error over 100 new sines is 18 %. Without meta-training it would be 107 %, worse than predicting zero.",
            "maml",
        ),
        Example(
            "Joint training is not enough",
            "This network has seen the same number of sines, but was only trained for the average. Before adaptation it is as good as the others, about 80 % error. After ten steps it is still at 71 %.",
            "average",
        ),
        Example(
            "Reptile",
            "Reptile only moves towards the weights reached after five steps, without second derivatives. It gets nearly as far: 20 % error.",
            "reptile",
        ),
        Example(
            "One known point",
            "A single point shifts the whole curve. Many sines pass through one point, so 52 % error is about the best possible. Click to add points and the error falls.",
            "maml",
            {"points": 1},
        ),
        Example(
            "Out of distribution",
            "All sines in the meta-training had the same frequency. This one is higher, and the learned prior is wrong: 127 % error, no better than an untrained network.",
            "maml",
            {"pitch": 1.6},
        ),
        Example(
            "Without meta-training",
            "An untrained network on the same five points. It fits them after a while, but between them its output is arbitrary.",
            "none",
            {"steps": 40},
        ),
    ),
    clicks="Click to choose the known points",
    equal=False,
)  # fmt: skip
