"""A physics-informed network that also says how unsure it is, and where the next measurement would help most."""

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
from services.physics.loss import Equations, Loss, Term, alike, padded
from services.physics.network import Network, Scales
from services.physics.training import train

FAR, PLACES = 5.0, 201
X = np.linspace(0, FAR, PLACES)
ASKED = np.linspace(0, FAR, 101)  # where the law is asked
WHERE, WIDTH = 2.7, 0.15  # where something happens that the law does not know
SEEN = 12  # so many possible answers are drawn, or so many networks are trained


class World:
    """u″ + c u′ + w u = q, and what really happens. `size` turns u into the numbers of the picture."""

    def __init__(self, name, hidden, seed):
        rng = np.random.default_rng([seed, 1])
        self.name = name
        if name == "swing":
            self.c, self.w, self.size, self.push = 0.3, 16.0, 1.0, 15 * hidden
            self.law, self.heights = "u″ + 0.3 u′ + 16 u = 0", (-1.9, 1.9)
            begin = [rng.uniform(0.5, 1.2) * rng.choice([-1, 1]), rng.uniform(-4, 4)]
            self.truth = self._walk(begin)
        else:
            self.c, self.w, self.size, self.push = 0.0, -2.0, 10.0, 12 * hidden
            self.law, self.heights = "u″ = 2 u − heating", (-0.7, 1.9)
            left, right = rng.uniform(0.2, 1.3, 2)
            # Which slope at the left end leads to the right temperature at the other one.
            low, high = self._walk([left, 0.0]), self._walk([left, 1.0])
            part = (right - low[-1]) / (high[-1] - low[-1])
            self.truth = low + part * (high - low)
        self.whole = self.truth.std()

    def known(self, x):
        """What the law says pushes from outside: nothing, or two heating pipes."""
        if self.name == "swing":
            return 0 * x
        return -3 * (np.exp(-(((x - 1.3) / 0.25) ** 2)) + np.exp(-(((x - 3.6) / 0.25) ** 2)))

    def _walk(self, state):
        """Runge–Kutta, four steps between two places of the picture."""
        h, found, state = X[1] / 4, [], np.array(state, float)

        def change(s, x):
            unknown = self.push * np.exp(-(((x - WHERE) / WIDTH) ** 2))
            return np.array([s[1], self.known(x) + unknown - self.c * s[1] - self.w * s[0]])

        for x in X:
            found.append(state[0])
            for k in range(4):
                at = x + k * h
                a = change(state, at)
                b = change(state + h / 2 * a, at + h / 2)
                c = change(state + h / 2 * b, at + h / 2)
                state = state + h / 6 * (a + 2 * b + 2 * c + change(state + h * c, at + h))
        return np.array(found)


def loose(world, trust):
    """How far the two sides of the law may be apart at one asked place."""
    return trust * abs(world.w) * np.sqrt(len(ASKED) / FAR) * 0.3


NEURONS, STEEP, FREE = 200, 10.0, 12.0


class Bayes:
    """One wide network whose last layer is calculated: not one answer, but all that fit, each with its chance.

    The first layer stays as it began. Then everything is linear in the last weights, and the law and the
    measurements narrow a cloud of weights that can be written down exactly.
    """

    def __init__(self, world, trust, noise, seed):
        rng = np.random.default_rng([seed, 2])
        self.a = rng.uniform(-STEEP, STEEP, NEURONS)
        self.b = -self.a * rng.uniform(-0.5, FAR + 0.5, NEURONS)
        self.noise, self.rng = noise, rng
        reads, tight, wanted = self.says(X), np.eye(NEURONS + 1), np.zeros(NEURONS + 1)
        if trust is not None:
            off = loose(world, trust)
            law = self.breaks(ASKED, world.c, world.w) / off
            tight = tight + law.T @ law
            wanted = law.T @ (world.known(ASKED) / off)
        # With L L' = tight, the cloud has the spread L'^-1.
        spread = np.linalg.inv(np.linalg.cholesky(tight)).T
        self.middle = reads @ (spread @ (spread.T @ wanted))
        wide = reads @ spread
        self.shared = wide @ wide.T
        self.some = self.middle[:, None] + wide @ rng.normal(size=(NEURONS + 1, SEEN))

    def says(self, x):
        inner = np.tanh(np.outer(x, self.a) + self.b)
        return np.column_stack([FREE / np.sqrt(NEURONS) * inner, np.ones(len(x))])

    def breaks(self, x, c, w):
        """The left side of the law for every weight."""
        y = np.tanh(np.outer(x, self.a) + self.b)
        s = 1 - y * y
        inner = -2 * y * s * self.a**2 + c * s * self.a + w * y
        return np.column_stack([FREE / np.sqrt(NEURONS) * inner, np.full(len(x), w)])

    def learn(self, at, value):
        """One more measurement: whoever does not fit it becomes less likely."""
        line = self.shared[:, at] / (self.shared[at, at] + self.noise**2)
        self.middle = self.middle + line * (value - self.middle[at])
        wrong = value + self.noise * self.rng.normal(size=SEEN) - self.some[at]
        self.some = self.some + line[:, None] * wrong
        self.shared = self.shared - np.outer(line, self.shared[at])
        yield

    @property
    def unsure(self):
        return np.sqrt(np.diag(self.shared).clip(0))


STEPS, SMALL_NEURONS, FEW = 12, 24, 1e-4


class Many:
    """Several whole networks. Each begins with other weights and sees the measurements a little changed."""

    def __init__(self, world, trust, noise, seed):
        self.world, self.noise, self.rng = world, noise, np.random.default_rng([seed, 3])
        self.off, self.at, self.values = loose(world, trust), [], []
        text = "diff(diff(u, x), x) + c*diff(u, x) + w*u = q"
        self.equations = Equations(
            ("u",), [("x", 0, FAR)], {}, {"c": world.c, "w": world.w}, measured=("y", "q")
        )
        self.reads = [self.equations.read(Term("law", text, 1, 0)), self.equations.read(Term("seen", "u = y", 1, 0))]  # fmt: skip
        self.network = Network(1, SMALL_NEURONS, 1, 1)
        one = np.ones((1, 1, 1))
        self.scales = Scales(np.zeros(1), np.array([FAR]), 0 * one, one)
        self.theta = np.stack([self.network.start(1000 * seed + k) for k in range(SEEN)])
        # So that the first answers are as different as the unknown may be.
        last = self.network.parts[-1][0]
        self.theta[:, last] *= 1.5
        for _ in self._train(2 * STEPS):
            pass

    def _train(self, steps):
        rows = [alike({"x": ASKED, "q": self.world.known(ASKED)})]
        weights = [len(ASKED) / self.off**2, 0.0]
        if self.at:
            x = X[self.at]
            rows.append(padded([{"x": x, "y": y} for y in np.array(self.values).T]))
            weights[1] = len(x) / self.noise**2
        size = sum(weights)
        loss = Loss(
            self.equations, self.network, self.scales, self.reads[: len(rows)], rows,
            np.tile(np.array(weights[: len(rows)]) / size, (SEEN, 1)), np.full(SEEN, FEW / size),
        )  # fmt: skip
        kept = {}

        def keep(step, theta):
            if step in (1, 4, steps):
                kept[step] = theta.copy()

        train(loss, self.theta, steps, "Gauss-Newton", onstep=keep)
        for theta in kept.values():
            self.theta = theta
            self._read()
            yield

    def _read(self):
        found = self.network.forward(self.theta, X[None, :, None], frozenset([(0,)]), self.scales)
        self.some = found[0][(0,)][..., 0].T
        self.middle = self.some.mean(axis=1)
        away = self.some - self.middle[:, None]
        self.shared = away @ away.T / (SEEN - 1)

    def learn(self, at, value):
        self.at.append(at)
        self.values.append(value + self.noise * self.rng.normal(size=SEEN))
        yield from self._train(STEPS)

    @property
    def unsure(self):
        return np.sqrt(np.diag(self.shared))


def next_place(one, how, k, count, rng):
    """Where to measure. The second way asks how much every place would tell about all others."""
    if how == "even":
        return round((k + 0.5) / count * (PLACES - 1))
    if how == "chance":
        return int(rng.integers(PLACES))
    spread = np.diag(one.shared)
    if how == "unsure":
        return int(spread.argmax())
    return int(((one.shared**2).sum(axis=0) / (spread + one.noise**2)).argmax())


@lru_cache(maxsize=32)
def _asked(kind, name, hidden, trust, how, count, noise, seed, own=()):
    """All answers, from no measurement to the last one: (the measurements so far, the answer, what is next)."""
    world, rng = World(name, hidden, seed), np.random.default_rng([seed, 4])
    if kind == "many":
        one = Many(world, trust, noise, seed)
    else:
        one = Bayes(world, None if kind == "free" else trust, noise, seed)
    found, seen = [], []
    count = len(own) or count
    for k in range(count + 1):
        after = own[k] if own and k < count else next_place(one, how, k, count, rng)
        found.append((list(seen), one.middle, one.unsure, one.some, after))
        if k == count:
            break
        value = world.truth[after] + noise * rng.normal()
        ways = [
            (list(seen), one.middle, one.unsure, one.some, None) for _ in one.learn(after, value)
        ]
        seen.append((after, value))
        # While the networks still learn, the new measurement can be seen already.
        found += [(list(seen), *way[1:]) for way in ways[:-1]]
    return world, found


def _within(paths, low, high):
    """The parts of the paths that lie in the picture."""
    parts = []
    for path in paths:
        fits = (path > low) & (path < high)
        cuts = np.flatnonzero(np.diff(fits.astype(int))) + 1
        for some in np.split(np.arange(PLACES), cuts):
            if fits[some[0]]:
                parts.append(np.column_stack([X[some], path[some]]))
    return parts


def _off(world, answer):
    return float(np.sqrt(((answer - world.truth) ** 2).mean()) / world.whole)


def _frames(s, kind):
    own = tuple(round(float(np.clip(x, 0, FAR)) / FAR * (PLACES - 1)) for x, _y in s.added)
    trust = getattr(s, "trust", 0) / 100
    settings = kind, s.world, s.hidden, trust, s.how, s.count, s.noise / 100, s.seed
    world, found = _asked(*settings, own)
    size, (low, high) = world.size, world.heights
    strip = 0.25 * (high - low)
    foot = low - 1.15 * strip
    box = (0, size * (foot - 0.12 * strip), FAR, size * high)
    truth = curve(X, size * world.truth, "ink", width=5, alpha=0.3)
    ground = [truth]
    if s.hidden:
        what = (
            "a push the law does not know"
            if s.world == "swing"
            else "an open door the law does not know"
        )
        ground += [
            lines([[(WHERE, size * low), (WHERE, size * high)]], "bad", width=1.5, dash=True, alpha=0.7),
            words([(WHERE, size * (low + 0.05 * (high - low)))], [what], color="bad", size=12),
        ]  # fmt: skip
    other = {}
    if own:
        there, ends = _asked(*settings[:5], len(own), *settings[6:])
        other["With as many places of its own choice"] = (
            f"off by {percent(_off(there, ends[-1][1]))}"
        )
    for step, (seen, middle, unsure, some, after) in enumerate(found):
        off = _off(world, middle)
        inside = float((np.abs(middle - world.truth) <= 2 * unsure + 1e-9).mean())
        wide = 2 * float(np.sqrt((unsure**2).mean()))
        up = foot + strip * unsure / (unsure + 0.35)
        ends = np.clip([middle - 2 * unsure, middle + 2 * unsure], low, 1.2 * high)
        layers = [
            *ground,
            band(X, *(size * ends), 0),
            lines(_within(size * some.T, size * low, 1.2 * size * high), 0, width=1, alpha=0.35),
            curve(X, size * middle, 0, width=2.6),
            band(X, np.full(PLACES, size * foot), size * up, 1),
            curve(X, size * up, 1, width=1.8),
        ]
        if after is not None and step < len(found) - 1:
            at = X[after]
            layers += [
                lines([[(at, size * foot), (at, size * high)]], 1, width=1.4, dash=True, alpha=0.7),
                dots([(at, size * up[after])], 1, size=1.6),
            ]
        if seen:
            layers.append(dots([(X[at], size * y) for at, y in seen], "ink", size=1.5))
        yield Frame(
            step,
            _say(kind, len(seen), off, inside, bool(s.hidden), step == len(found) - 1),
            layers,
            [
                (percent(off), "off what really happens"),
                (percent(inside), "of the curve in its band. 95 % is right"),
            ],
            {
                "in % of the size of the curve": {"off": 100 * off, "unsure": 50 * wide / world.whole},
            },
            {
                "Measurements": str(len(seen)),
                "The law": world.law if kind != "free" else "not known",
                "The band is on average": f"±{number(size * wide)} wide",
            }
            | other,
            box,
        )  # fmt: skip


def _say(kind, count, off, inside, hidden, over):
    if inside < 0.6 and off > 0.15:
        if kind == "many" and count < 3:
            return "All networks nearly agree, and all are wrong. That they agree proves nothing."
        if hidden:
            return "Sure and wrong. It trusts its law, and the law does not know everything."
        return "The band is too narrow here. It is more sure than it should be."
    if not count:
        return (
            "Nothing is measured yet. Every thin line is an answer that fits what it knows so far."
        )
    if off < 0.1:
        if over:
            return "Now it knows the curve everywhere, also where nobody has measured."
        return "The band has closed. More measurements change little."
    if over:
        return "Where nobody has measured, it still can only guess, and it says so."
    return "The orange hill shows how unsure it is. The next measurement goes to the dashed line."


def bayes(s):
    yield from _frames(s, "bayes")


def many(s):
    yield from _frames(s, "many")


def free(s):
    yield from _frames(s, "free")


TRUST = Dial("trust", "The law may be off by, in %", 2, 0.5, 50, fine=True)

DOUBT = Lab(
    "Where to measure next",
    "The wide pale line is what really happens. The network knows a law of physics and a few measurements, and draws all answers that fit both: the thin lines, with a band around them. The orange hill below shows how unsure it is at every place. The dashed line is where it wants to measure next.",
    {
        "bayes": Method(
            "Bayesian PINN",
            "A network with 200 neurons that has to obey the law. Its last layer is not trained but calculated, with the chance of every possible weight. So the band is exact for this network.",
            bayes,
            (TRUST,),
        ),
        "many": Method(
            "Twelve PINNs",
            "Twelve whole networks begin with other weights and learn the law and the measurements. Where they do not agree, they are unsure. This is the usual way, and it can fool you.",
            many,
            (TRUST,),
        ),
        "free": Method(
            "Without the law",
            "The same network as the first one, but nobody has told it the law. It only sees the measurements.",
            free,
        ),
    },
    (
        Choice("world", "What is measured", {
            "swing": "A swing",
            "row": "A greenhouse",
        }),
        Choice("how", "Next measurement", {
            "whole": "Teaches most",
            "unsure": "Least sure",
            "even": "Spread evenly",
            "chance": "Anywhere",
        }),
        Dial("count", "Measurements", 6, 1, 14, whole=True),
        Dial("noise", "Error of a measurement, in %", 5, 1, 30),
        Dial("hidden", "Something the law does not know", 0, 0, 1),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Two are enough",
            "It knows how a swing moves, but not how this one began. So every thin line at the start is a swing that could be the right one. After two measurements only one is left, and the band is closed over the whole time, also where nobody has looked.", "bayes"),
        Example(
            "The same without the law",
            "Now nobody tells the network how a swing moves. Every measurement helps only near its own place. With 20 seeds it is still 99 % off after six measurements, and 14 % after fourteen. With the law it was 4 % after two. It does say honestly how little it knows.", "free"),
        Example(
            "Sensors in a greenhouse",
            "Warmth along a greenhouse of 50 m, in °C above the air outside. The place is in steps of 10 m. The law knows the two heating pipes, but not how warm the ends are. So the sensors belong to the ends: with two of them the curve is 7 % off, with two spread evenly 44 %.", "bayes", {"world": "row", "count": 4}),
        Example(
            "Sure and wrong",
            "At 2.7 somebody pushes the swing, and the law knows nothing of it. The band is as narrow as before, but what really happens lies outside of it. A band only counts what the network doubts. It has never been told to doubt its law.", "bayes", {"hidden": 1}),
        Example(
            "A little less trust",
            "The same push, but now the law may be off by 20 %. The band grows wider and holds most of what really happens, and new measurements can bend the curve. With 20 seeds the error falls from 46 % to 11 % after ten measurements.", "bayes", {"hidden": 1, "trust": 20, "count": 10}),
        Example(
            "All agree, all wrong",
            "Twelve whole networks are trained, and where they differ they are unsure. But a swing that never moves obeys the law too, and that is what all twelve find first. They agree, and all are wrong. It takes about eight measurements until this way is as good as the first one with two.", "many"),
    ),
    clicks="Click to choose where to measure",
    equal=False,
)  # fmt: skip
