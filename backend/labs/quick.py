"""Learning to learn: a network that has practised on many waves needs only a few points of a new one."""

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


@lru_cache(maxsize=16)
def prepared(way, points, rounds, seed):
    """The beginning after some rounds of practice: {round: weights}."""
    rng = np.random.default_rng([seed, 41])
    w = Many.begin(rng)
    if way == "none":
        return {0: w}
    keep = {0, *(int(k) for k in np.geomspace(1, rounds, SEEN).round())}
    kept, first, second = {0: w}, np.zeros(len(w)), np.zeros(len(w))
    for k in range(1, rounds + 1):
        slope = practice(way, w, rng, points)
        first += 0.1 * (slope - first)
        second += 0.001 * (slope * slope - second)
        w = w - RATE * first / (1 - 0.9**k) / (np.sqrt(second / (1 - 0.999**k)) + 1e-8)
        if k in keep:
            kept[k] = w
    return kept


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
        ways = prepared(way, s.points, s.rounds, s.seed)
        others = usually(way, s.points, s.rounds, s.seed, s.steps, s.pitch)
        ground = [curve(X, right, "ink", width=6, alpha=0.25)]
        points = dots(np.column_stack([x[0], y[0]]), "ink", size=1.6)

        def off(w):
            return float(np.sqrt(((Many.says(w, X[None])[0] - right) ** 2).mean()) / size)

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
                    (percent(off(path[-1])), f"off on this wave after {_count(s.steps, 'step')}"),
                    (str(k), "rounds of practice so far"),
                ],
                {"off on this wave in %": {"after all its steps": 100 * off(path[-1]), "step by step": None}},
                {"Waves it has practised on": str(k * WAVES), "Before its steps": percent(off(path[0]))},
                BOX,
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
                    (percent(off(w)), f"off on this wave after {_count(k, 'step')}"),
                    (percent(others[k]), f"off on {OTHERS} other new waves, in the middle"),
                ],
                {
                    "off on this wave in %": {
                        "after all its steps": 100 * off(path[-1]),
                        "step by step": 100 * off(w),
                    }
                },
                {
                    "Waves it has practised on": str(last * WAVES),
                    "Points of the new wave": str(x.shape[1]),
                    "Weights": str(Many.count),
                },
                BOX,
            )

    return run


def _count(k, what):
    return f"{k} {what}" + ("" if k == 1 else "s")


def _practice(way, k):
    if way == "average":
        return "It practises on one wave after the other. The blue curve is what it makes of the known points at this stage."
    return "It practises how to begin. Each round asks: after a few steps on a new wave, how good would I be?"  # fmt: skip


def _new(way, k, off, over, pitch):
    if k == 0:
        return (
            "A new wave, and a network that knows nothing."
            if way == "none"
            else "Now a wave it has never seen, and only the known points of it. This is where it begins."
        )
    if not over:
        return "One step after the other on the known points, with plain gradient descent."
    if off < 0.35:
        return "A few points and a few steps are enough. It knows what waves look like, and only had to find out which one this is."
    if way == "none":
        return "It comes closer to the points, and between them it has no idea."
    if way == "average":
        return "It has learned the mean of all waves. From there it is still a long way to each single one."
    if abs(pitch - 1) > 0.15:
        return "Such a wave was never in its practice, and what it has learned to expect is wrong here."
    return "Closer, but these points do not say enough about this wave."


ROUNDS = Dial("rounds", "Rounds of practice, each with 16 waves", 1500, 50, 4000, whole=True)

QUICK = Lab(
    "Learning to learn",
    "Every task is a wave, and there are only a few points of it. The networks have practised on many other waves before. The gray wave is right. Dashed is where the network begins, blue what it says after a few steps on the known points. Click to choose the points yourself.",
    {
        "maml": Method(
            "The best place to begin (MAML)",
            "It looks for first weights from which one step is enough. For that it has to calculate through the step, and so needs the bend of the cost.",
            _frames("maml"),
        ),
        "first": Method(
            "The same, the short way (FOMAML)",
            "The slope after the step is taken as if it were the one before it. Half the work, and nearly as good.",
            _frames("first"),
        ),
        "reptile": Method(
            "Towards where it ends (Reptile)",
            "Learn a wave for five steps and move the beginning a little to where that has led. Then the next wave.",
            _frames("reptile"),
        ),
        "average": Method(
            "Simply learn all of them",
            "The usual training, on the points of all waves together. The same number of waves, but nobody asks what comes afterwards.",
            _frames("average"),
        ),
        "none": Method(
            "Without practice",
            "Weights by lot, as with any new network.",
            _frames("none"),
        ),
    },
    (
        Dial("high", "How high the new wave is", 1.5, 0.4, 2),
        Dial("moved", "How far it is moved", 1.0, 0, 3.14),
        Dial("pitch", "How fast it goes up and down. In practice always 1", 1, 0.5, 2),
        ROUNDS,
        Dial("points", "Points of it", 5, 1, 15, whole=True),
        Dial("steps", "Steps on them", 10, 1, 40, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Five points are enough",
            "After ten steps on five points it is 18 % off on a new wave, in the middle of 100 of them. Without practice it would be 107 %, worse than saying nothing at all.",
            "maml",
        ),
        Example(
            "Practice alone is not it",
            "This network has seen just as many waves, but only learned to be right on average. Before the first step it is as good as the others: about 80 % off. After ten steps it still is 71 % off, and they are not.",
            "average",
        ),
        Example(
            "Without the bend",
            "Reptile only moves towards where five steps have led. It never looks back through a step, and comes nearly as far: 20 % off.",
            "reptile",
        ),
        Example(
            "A single point",
            "One known point, and the whole wave moves with it. Many waves go through one point, so 52 % is about what can be had. Add points with a click and see how it falls.",
            "maml",
            {"points": 1},
        ),
        Example(
            "A wave it has never met",
            "All its waves went up and down at the same speed. This one is faster, and practice has taught it something wrong: 127 % off, no better than a network that knows nothing.",
            "maml",
            {"pitch": 1.6},
        ),
        Example(
            "Knowing nothing",
            "A new network on the same five points. It meets them after a while, and between them it goes wherever it likes.",
            "none",
            {"steps": 40},
        ),
    ),
    clicks="Click to choose where the wave is measured",
    equal=False,
)  # fmt: skip
