"""A physics-informed network that also says how unsure it is, and where the next measurement would help most."""

from functools import lru_cache

import numpy as np

from core.told import equation, line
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
    within,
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
        self.math = []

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
        before, wide = self.middle[at], self.shared[at, at]
        line = self.shared[:, at] / (self.shared[at, at] + self.noise**2)
        self.middle = self.middle + line * (value - self.middle[at])
        wrong = value + self.noise * self.rng.normal(size=SEEN) - self.some[at]
        self.some = self.some + line[:, None] * wrong
        self.shared = self.shared - np.outer(line, self.shared[at])
        self.math = _update(at, value, self.noise, before, wide, line[at], self)
        yield

    @property
    def unsure(self):
        return np.sqrt(np.diag(self.shared).clip(0))


def _update(at, value, noise, before, wide, gain, one):
    """What a measurement does to the answer at its own place."""
    return [
        equation(
            f"Update with the measurement at x = {number(X[at])}",
            line("K = V_old/(V_old + σ^2)", gain, V_old=wide, σ=noise),
            line("m = m_old + K*(y - m_old)", one.middle[at], m_old=before, K=gain, y=value),
            line("V = (1 - K)*V_old", one.shared[at, at], K=gain, V_old=wide),
        )
    ]


def _spread(at, one):
    """The mean of all networks at one place, and how far they are apart there."""
    some, middle, wide = one.some[at], one.middle[at], one.shared[at, at]
    n = len(some)
    return [
        equation(
            f"Mean of {n} networks at x = {number(X[at])}",
            [line(f"u_{k}/n", u / n, **{f"u_{k}": u, "n": n}) for k, u in enumerate(some, 1)],
            total=("m", middle),
        ),
        equation(
            "Their variance",
            line("V = D/(n - 1)", wide, D=((some - middle) ** 2).sum(), n=n),
        ),
    ]


def _next(at, one):
    """How unsure the answer is where the next measurement goes, and what it would tell."""
    wide = one.shared[at, at]
    told = (one.shared[at] ** 2).sum()
    return equation(
        f"Next place, x = {number(X[at])}",
        line("s_x = sqrt(V_x)", one.unsure[at], V_x=wide),
        line("G = C/(V_x + σ^2)", told / (wide + one.noise**2), C=told, V_x=wide, σ=one.noise),
    )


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
        at = self.at[-1] if self.at else PLACES // 2
        self.math = _spread(at, self)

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
        told = [*one.math, _next(after, one)] if k < count else one.math
        found.append((list(seen), one.middle, one.unsure, one.some, after, told))
        if k == count:
            break
        value = world.truth[after] + noise * rng.normal()
        ways = [
            (list(seen), one.middle, one.unsure, one.some, None, one.math)
            for _ in one.learn(after, value)
        ]
        seen.append((after, value))
        # While the networks still learn, the new measurement can be seen already.
        found += [(list(seen), *way[1:]) for way in ways[:-1]]
    return world, found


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
            "a push that is missing from the equation"
            if s.world == "swing"
            else "an open door that is missing from the equation"
        )
        ground += [
            lines([[(WHERE, size * low), (WHERE, size * high)]], "bad", width=1.5, dash=True, alpha=0.7),
            words([(WHERE, size * (low + 0.05 * (high - low)))], [what], color="bad", size=12),
        ]  # fmt: skip
    other = {}
    if own:
        there, ends = _asked(*settings[:5], len(own), *settings[6:])
        other["With as many adaptively chosen points"] = (
            f"error {percent(_off(there, ends[-1][1]))}"
        )
    for step, (seen, middle, unsure, some, after, told) in enumerate(found):
        off = _off(world, middle)
        inside = float((np.abs(middle - world.truth) <= 2 * unsure + 1e-9).mean())
        wide = 2 * float(np.sqrt((unsure**2).mean()))
        up = foot + strip * unsure / (unsure + 0.35)
        ends = np.clip([middle - 2 * unsure, middle + 2 * unsure], low, 1.2 * high)
        layers = [
            *ground,
            band(X, *(size * ends), 0),
            lines(within(X, size * some.T, size * low, 1.2 * size * high), 0, width=1, alpha=0.35),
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
                (percent(off), "error against the true curve"),
                (percent(inside), "of the curve inside the band (target: 95 %)"),
            ],
            {
                "in % of the size of the curve": {"off": 100 * off, "unsure": 50 * wide / world.whole},
            },
            {
                "Measurements": str(len(seen)),
                "Equation": world.law if kind != "free" else "not used",
                "Mean width of the band": f"±{number(size * wide)}",
            }
            | other,
            box,
            [*told, equation("Error against the true curve", line("E = sqrt(S/N)/s_0", off, S=((middle - world.truth) ** 2).sum(), N=PLACES, s_0=world.whole))],
        )  # fmt: skip


def _say(kind, count, off, inside, hidden, over):
    if inside < 0.6 and off > 0.15:
        if kind == "many" and count < 3:
            return "All networks agree closely, and all are wrong. Low ensemble variance is no proof of accuracy."
        if hidden:
            return "Overconfident: the band relies on the equation, and the equation is incomplete."
        return "The band is too narrow here. The model is overconfident."
    if not count:
        return "No measurements yet. Every thin line is a sample consistent with the prior."
    if off < 0.1:
        if over:
            return "The curve is determined everywhere, also where nothing was measured."
        return "The band is narrow. More measurements change little."
    if over:
        return "Between the measurements the model has no information, and the wide band shows it."
    return "The orange area is the uncertainty. The next measurement goes to the dashed line."


def bayes(s):
    yield from _frames(s, "bayes")


def many(s):
    yield from _frames(s, "many")


def free(s):
    yield from _frames(s, "free")


TRUST = Dial("trust", "Allowed model error, in %", 2, 0.5, 50, fine=True)

DOUBT = Lab(
    "PINN uncertainty",
    "Wide pale line: the true curve. The network knows a differential equation and a few measurements. Thin lines are samples that fit both, with a 95 % band. The orange area is the uncertainty at every position, and the dashed line marks the next measurement.",
    {
        "bayes": Method(
            "Bayesian PINN",
            "A network with 200 neurons that also has to satisfy the equation. Its last layer is Bayesian linear regression. The posterior of that layer is computed in closed form, so the band is exact for this network.",
            bayes,
            (TRUST,),
        ),
        "many": Method(
            "Ensemble of twelve PINNs",
            "Twelve PINNs with different initial weights, trained on the equation and the measurements. The spread between them is the uncertainty. This is the common approach, and it can be misleading.",
            many,
            (TRUST,),
        ),
        "free": Method(
            "Without the equation",
            "The same network as the Bayesian PINN, but trained on the measurements only.",
            free,
        ),
    },
    (
        Choice("world", "System", {
            "swing": "Pendulum",
            "row": "Greenhouse",
        }),
        Choice("how", "Next measurement", {
            "whole": "Most informative",
            "unsure": "Largest uncertainty",
            "even": "Evenly spaced",
            "chance": "Random",
        }),
        Dial("count", "Measurements", 6, 1, 14, whole=True),
        Dial("noise", "Measurement noise, in %", 5, 1, 30),
        Dial("hidden", "Effect missing from the equation", 0, 0, 1),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Two measurements are enough",
            "The equation is known, the initial state is not. Before any measurement, each thin line is a possible motion. After two measurements only one is left, and the band is narrow over the whole time range, also where nothing was measured.", "bayes"),
        Example(
            "The same without the equation",
            "Now the network has only the measurements, and each one helps only locally. Over 20 seeds the error is still 99 % after six measurements and 14 % after fourteen. With the equation it was 4 % after two. The band is honest about this.", "free"),
        Example(
            "Sensor placement in a greenhouse",
            "Temperature along a 50 m greenhouse, in °C above the outside air. Position is in units of 10 m. The equation includes the two heating pipes but not the temperature at the ends. So the best sensor positions are the ends: two sensors there give an error of 7 %, two evenly spaced ones 44 %.", "bayes", {"world": "row", "count": 4}),
        Example(
            "Wrong equation, narrow band",
            "At t = 2.7 the pendulum is pushed, and the equation does not include it. The band stays narrow while the true curve leaves it. The band covers uncertainty inside the model, not errors of the model itself.", "bayes", {"hidden": 1}),
        Example(
            "Allowing for model error",
            "The same push, but the equation may now be off by 20 %. The band widens and contains most of the true curve, and new measurements can correct the prediction. Over 20 seeds the error drops from 46 % to 11 % after ten measurements.", "bayes", {"hidden": 1, "trust": 20, "count": 10}),
        Example(
            "An ensemble that agrees and is wrong",
            "Twelve networks are trained, and their spread is taken as the uncertainty. But a pendulum at rest satisfies the equation too, and all twelve converge to that first. They agree and are all wrong. It takes about eight measurements to match the Bayesian PINN with two.", "many"),
    ),
    clicks="Click to choose where to measure",
    equal=False,
)  # fmt: skip
