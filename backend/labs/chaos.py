"""How far one can see ahead when the smallest error grows: the weather of Lorenz, with its law and with two that were learned."""

from functools import lru_cache

import numpy as np

from core.told import equation, line, terms
from labs.lab import (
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

STEP, FRAMES = 0.02, 100  # the time between two places, and how many pictures there are
BEFORE = 100.0  # so long the measurements for learning go at most
CLOUD, LOST = 300, 0.4  # points in the drop, and the distance at which a forecast counts as wrong
WARM = 150  # steps that a network watches before it goes on alone


def change(state, heat):
    x, y, z = state
    return np.stack([10 * (y - x), x * (heat - z) - y, x * y - 8 / 3 * z])


def step(state, heat, h=STEP):
    """Runge–Kutta, in two halves."""
    for _ in range(2):
        a = change(state, heat)
        b = change(state + h / 4 * a, heat)
        c = change(state + h / 4 * b, heat)
        state = state + h / 12 * (a + 2 * b + 2 * c + change(state + h / 2 * c, heat))
    return state


def path(state, count, heat):
    found = [np.array(state, float)]
    for _ in range(count):
        found.append(step(found[-1], heat))
    return np.array(found)


class World:
    """One long movement. The first part is there to learn from, a later one to be foretold."""

    def __init__(self, heat, seed, long):
        self.heat = heat
        rng = np.random.default_rng([seed, 1])
        learn, ahead = round(BEFORE / STEP), round(long / STEP)
        first, second = rng.uniform(-10, 10, (2, 3)) + [0, 0, 25]
        settled = path(first, 1500, heat)[-1]
        self.speed = growth(heat)
        if self.speed > 0:
            whole = path(settled, learn + 600 + ahead, heat)
            self.past, later = whole[: learn + 1], whole[learn + 600 - WARM :]
        else:
            # Without chaos everything comes to rest. There is only something to see from the beginning.
            self.past, later = path(first, learn, heat), path(second, WARM + ahead, heat)
        self.warm, self.truth = later[: WARM + 1], later[WARM:]
        self.size = max(
            np.sqrt(((self.past - self.past.mean(axis=0)) ** 2).sum(axis=1).mean()), 1.0
        )


@lru_cache(maxsize=8)
def _world(heat, seed, long):
    return World(heat, seed, long)


PAIRS, SETTLE, WATCHED, TINY = 200, 1500, 1000, 1e-7


@lru_cache(maxsize=32)
def growth(heat):
    """How fast a tiny distance grows on average: its logarithm for every unit of time (Lyapunov)."""
    state = np.random.default_rng(0).uniform(-10, 10, (3, PAIRS)) + [[0], [0], [25]]
    other, whole = state + [[TINY], [0], [0]], 0.0
    for k in range(SETTLE + WATCHED):
        state, other = step(state, heat), step(other, heat)
        away = np.linalg.norm(other - state, axis=0)
        if k >= SETTLE:
            whole += np.log(away / TINY).mean()
        other = state + (other - state) * TINY / away
    return whole / (WATCHED * STEP)


class Echo:
    """An echo state network: neurons that hear their own echo. Only what they say is learned, in one go."""

    def __init__(self, past, neurons, seed):
        rng = np.random.default_rng([seed, 2])
        inner = rng.uniform(-1, 1, (neurons, neurons)) * (
            rng.uniform(size=(neurons, neurons)) < 6 / neurons
        )
        self.inner = 0.4 * inner / max(np.abs(np.linalg.eigvals(inner)).max(), 1e-9)
        self.hears = rng.uniform(-0.3, 0.3, (neurons, 3))
        self.middle, self.wide = past.mean(axis=0), past.std(axis=0) + 1e-9
        self.state = np.zeros(neurons)
        seen = (past - self.middle) / self.wide
        states = np.array([self._hear(one) for one in seen[:-1]])[WARM:]
        table = self._bent(states)
        self.says = np.linalg.solve(
            table.T @ table + 1e-8 * np.eye(neurons), table.T @ seen[WARM + 1 :]
        ).T

    def _hear(self, now):
        self.state = np.tanh(self.inner @ self.state + self.hears @ now)
        return self.state

    @staticmethod
    def _bent(states):
        """Every second neuron is squared. Otherwise left and right would have to be the same."""
        states = states.copy()
        states[..., ::2] **= 2
        return states

    def forecast(self, warm, count):
        self.state = np.zeros(len(self.state))
        for one in (warm - self.middle) / self.wide:
            self._hear(one)
        found, self.heard = [warm[-1]], []
        for _ in range(count):
            self.heard.append(self._bent(self.state))
            now = self.says @ self._bent(self.state)
            found.append(now * self.wide + self.middle)
            self._hear(now)
        return np.array(found)


class Powers:
    """The next step from the last two places, their squares and their products: 28 numbers for each direction."""

    PAIRS = np.triu_indices(6)

    def __init__(self, past):
        self.middle, self.wide = past.mean(axis=0), past.std(axis=0) + 1e-9
        seen = (past - self.middle) / self.wide
        table = self._products(seen[1:-1], seen[:-2])
        right = table.T @ (seen[2:] - seen[1:-1])
        self.says = np.linalg.solve(table.T @ table + 1e-7 * np.eye(28), right)

    def _products(self, now, before):
        both = np.concatenate([now, before], axis=-1)
        pairs = both[..., self.PAIRS[0]] * both[..., self.PAIRS[1]]
        return np.concatenate([np.ones((*both.shape[:-1], 1)), both, pairs], axis=-1)

    def forecast(self, warm, count):
        before, now = (warm[-2:] - self.middle) / self.wide
        found, self.heard = [warm[-1]], []
        for _ in range(count):
            self.heard.append((now, self._products(now, before)))
            now, before = now + self._products(now, before) @ self.says, now
            found.append(now * self.wide + self.middle)
        return np.array(found)


def right_until(found, truth, size):
    """The first moment at which a forecast is lost."""
    away = np.linalg.norm(found - truth, axis=-1) / size
    lost = np.flatnonzero(~(away < LOST))
    return (lost[0] if lost.size else len(truth) - 1) * STEP


@lru_cache(maxsize=32)
def _foretold(way, heat, digits, long, learn, neurons, seed):
    world = _world(heat, seed, long)
    count, rng = len(world.truth) - 1, np.random.default_rng([seed, 3])
    small = 10.0**-digits
    if way == "law":
        # A drop of points around the right start. The first of them is the forecast.
        off = rng.normal(size=(CLOUD, 3))
        off *= small / np.linalg.norm(off, axis=1, keepdims=True)
        state, found = (world.truth[0] + off).T, []
        for _ in range(count + 1):
            found.append(state.T)
            state = step(state, heat)
        cloud = np.array(found)
        return cloud[:, 0], cloud, None
    past = world.past[-round(learn / STEP) - 1 :]
    one = Echo(past, neurons, seed) if way == "echo" else Powers(past)
    with np.errstate(all="ignore"):
        found = one.forecast(world.warm, count)
    # A forecast that runs away to infinity stays at the edge of the picture.
    return np.nan_to_num(np.clip(found, -1e3, 1e3), nan=1e3), None, one


def _same_climate(found, truth):
    """Whether a forecast visits both wings about as often as what really happened, and as high."""
    some = [((x < 0).mean(), z.mean(), z.max()) for x, _y, z in (found.T, truth.T)]
    (left, middle, top), (right_left, right_middle, right_top) = some
    close = abs(left - right_left) < 0.3 and abs(middle - right_middle) < 3
    return bool(close and abs(top - right_top) < 8)


WIDE, FOOT, HALF = 27.0, -17.0, 11.0  # the picture: half its width, and the strip below it


def _apart(found, truth, away):
    names = {
        "x_f": found[0],
        "x": truth[0],
        "y_f": found[1],
        "y": truth[1],
        "z_f": found[2],
        "z": truth[2],
    }
    text = "d = sqrt((x_f - x)^2 + (y_f - y)^2 + (z_f - z)^2)"
    return equation("Distance to the true state x, y, z", line(text, away, **names))


def _told(model, found, k, heat, last):
    """What moves the forecast from here: the law itself, or the first number of the learned step."""
    x, y, z = found[k]
    if model is None:
        dx, dy, dz = change(found[k], heat)
        return [
            equation(
                "Lorenz equations at the forecast",
                line("u = 10*(y_f - x_f)", dx, y_f=y, x_f=x),
                line("v = x_f*(ρ - z_f) - y_f", dy, x_f=x, ρ=heat, z_f=z, y_f=y),
                line("w = x_f*y_f - 8/3*z_f", dz, x_f=x, y_f=y, z_f=z),
            )
        ]
    if k == last or np.abs(found[k + 1]).max() >= 1e3:
        return []
    if isinstance(model, Echo):
        said = model.says[0] @ model.heard[k]
        pairs = zip(model.says[0], model.heard[k], strict=True)
        first = terms(
            "Next x, standardized: readout of the reservoir", "w_{}*h_{}", pairs, ("s", said), 8
        )
    else:
        now, products = model.heard[k]
        said = now[0] + products @ model.says[:, 0]
        pairs = zip(model.says[:, 0], products, strict=True)
        first = terms(
            "Change of x, standardized: weights times products",
            "w_{}*φ_{}",
            pairs,
            ("Δ", said - now[0]),
            8,
        )
    scale = {"s": said, "σ_x": model.wide[0], "m_x": model.middle[0]}
    after = (
        [line("s = s_old + Δ", said, s_old=now[0], Δ=said - now[0])]
        if isinstance(model, Powers)
        else []
    )
    return [
        first,
        equation("Next x", after, line("x_next = s*σ_x + m_x", found[k + 1][0], **scale)),
    ]


def _left(x):
    return float((x < 0).mean())


def _frames(s, way):
    world = _world(s.heat, s.seed, s.long)
    digits = getattr(s, "digits", 0)
    settings = getattr(s, "learn", 0), getattr(s, "neurons", 0)
    found, cloud, model = _foretold(way, s.heat, digits, s.long, *settings, s.seed)
    truth, size = world.truth, world.size
    end = right_until(found, truth, size)
    away = np.maximum(np.linalg.norm(found - truth, axis=1), 1e-16)
    speed = world.speed
    last = len(truth) - 1
    side, tall = 2 * WIDE / s.long, HALF / 24
    across = -WIDE + side * STEP * np.arange(last + 1)

    def strip(x):
        return FOOT + np.clip(tall * x, -HALF, HALF)

    def seen(places):
        """From the side, so that both wings of the butterfly show."""
        return np.clip(places[..., [0, 2]], [-WIDE, -5], [WIDE, 60])

    ground = [
        lines(
            [seen(world.past[-3000:] if speed > 0 else world.past[:3000])],
            "soft",
            width=0.8,
            alpha=0.16,
        ),
        lines([[(-WIDE, FOOT), (WIDE, FOOT)]], "soft", width=1, alpha=0.35),
        curve(across, strip(truth[:, 0]), "ink", width=4, alpha=0.28),
        words([(0, FOOT - HALF - 2)], ["left or right wing, over time"], color="soft", size=12),
    ]
    low = high = None
    if cloud is not None:
        low, high = strip(cloud[..., 0].min(axis=1)), strip(cloud[..., 0].max(axis=1))
    alike = _same_climate(found, truth)
    drawn, before = [], 0
    for picture, k in enumerate(np.linspace(0, last, FRAMES + 1).round().astype(int)):
        now, tail = k * STEP, slice(max(0, k - 60), k + 1)
        gone = now > end
        if k:
            # Every picture adds a piece. What was drawn before is sent only once.
            piece = slice(before, k + 1)
            if cloud is None:
                drawn.append(lines([seen(found[piece])], 0, width=1, alpha=0.4))
            else:
                drawn.append(band(across[piece], low[piece], high[piece], 0))
            drawn.append(curve(across[piece], strip(found[piece, 0]), 0, width=2))
            before = k
        layers = [*ground, *drawn]
        layers.append(lines([seen(truth[tail])], "ink", width=2.2, alpha=0.75))
        if cloud is not None:
            layers.append(
                dots(seen(cloud[k]), (cloud[k, :, 0] < 0).astype(int), size=0.75, alpha=0.8)
            )
        else:
            layers.append(lines([seen(found[tail])], 0, width=2.4))
            layers.append(dots([seen(found[k])], 0, size=1.8))
        layers.append(dots([seen(truth[k])], "ink", size=1.8))
        if gone:
            at = -WIDE + side * end
            layers.append(
                lines([[(at, FOOT - HALF), (at, FOOT + HALF)]], "bad", width=1.6, dash=True)
            )
        apart = {"forecast": float(np.log10(away[k])) if away[k] > 1e-12 else None}
        if digits:
            grown = np.log10(away[0]) + speed * now / np.log(10)
            apart["predicted by the Lyapunov exponent"] = float(min(grown, np.log10(2 * size)))
        charts = {"error (log10)": apart}
        if cloud is not None:
            charts["points in the left wing, in %"] = 100 * _left(cloud[k, :, 0])
        else:
            charts["time in the left wing so far, in %"] = {
                "forecast": 100 * _left(found[: k + 1, 0]), "truth": 100 * _left(truth[: k + 1, 0]),
            }  # fmt: skip
        facts = {"Time": f"{now:.1f}", "Small errors grow": _grows(speed)}
        if digits:
            facts["Initial error in the"] = f"{_place(digits)} digit"
        else:
            facts["Equivalent to the exact equations with an initial error of"] = _worth(
                end, size, speed
            )
        seen_so_far = cloud[k] if cloud is not None else found[: k + 1]
        yield Frame(
            picture,
            _say(way, gone, k == last, speed, seen_so_far, alike),
            layers,
            [
                (f"{end:.1f}" if end < last * STEP else f"more than {last * STEP:.0f}", "time units until the forecast fails"),
                (percent(min(away[k] / size, 9.99)), "error now, relative to the size of the attractor"),
            ],
            charts,
            facts,
            (-WIDE, FOOT - HALF - 4, WIDE, 52),
            [*_told(model, found, k, s.heat, last), _apart(found[k], truth[k], away[k])],
        )  # fmt: skip


def _place(k):
    return f"{k}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(k, 'th') }"


def _grows(speed):
    if speed < 0.01:
        return "not at all"
    return f"tenfold in {number(np.log(10) / speed)}"


def _worth(end, size, speed):
    if speed < 0.01:
        return "any size"
    parts = np.exp(speed * end) / LOST
    return f"1 part in {round(parts, 1 - int(np.log10(parts))):,.0f}".replace(",", " ")


def _say(way, gone, over, speed, places, alike):
    if speed < 0.01 and gone:
        return "The system is not chaotic here, but the forecast is still wrong. The training data was almost constant, so there was little to learn."
    if speed < 0.01:
        return "Not chaotic here. The error shrinks, and the forecast improves by itself."
    if not gone:
        if way == "law":
            return "All 300 points started almost at the same position. As long as they stay together, the forecast is reliable."
        return "The equations are not given. The model runs on its own output and is still correct."
    if way == "law":
        return "The points have spread over the attractor. The equations were exact, and it is still impossible to say in which wing the next point will be."
    if np.abs(places[-1]).max() > 100:
        return "The model has diverged. It is only valid near its training data."
    if over and not alike:
        return "The attractor is wrong too: one wing is visited too often, or it is too large. The long-term statistics were not learned."
    if over:
        return (
            "The forecast itself failed long ago, but the shape of the attractor is still correct."
        )
    if alike:
        return "The forecast has switched to the other wing at a different time. From here on it is a different, but possible, trajectory."
    return "The forecast has switched to the other wing at a different time and has entered a region the real system never visits."


def law(s):
    yield from _frames(s, "law")


def echo(s):
    yield from _frames(s, "echo")


def powers(s):
    yield from _frames(s, "powers")


LEARN = Dial("learn", "Training time", 80, 2, BEFORE)

CHAOS = Lab(
    "Forecasting chaos (Lorenz)",
    "The Lorenz system, a simplified model of convection. Its state circles around two wings and switches between them irregularly. Pale: the true trajectory. Blue: the forecast. Below, the same over time. The red line marks where the forecast fails.",
    {
        "law": Method(
            "Exact equations",
            "Uses the true equations, but the initial state has a tiny error. The 300 points are 300 such initial states, blue in the right wing and orange in the left one.",
            law,
            (Dial("digits", "Correct digits of the initial state", 3, 1, 12, whole=True),),
        ),
        "echo": Method(
            "Echo state network",
            "Reservoir computing: a recurrent network with fixed random weights. Only the output layer is trained, by linear regression. It sees the past trajectory, not the equations.",
            echo,
            (Dial("neurons", "Neurons", 300, 20, 400, whole=True), LEARN),
        ),
        "powers": Method(
            "Next-generation reservoir (polynomial)",
            "The next step is a linear combination of the last two states, their squares and their products, fitted by least squares. The Lorenz equations consist of exactly such products.",
            powers,
            (LEARN,),
        ),
    },
    (
        Dial("heat", "Rayleigh number ρ", 28, 5, 60, least=0, most=200),
        Dial("long", "Forecast time", 25, 5, 40),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Sensitivity to initial conditions",
            "The equations are exact, only the initial state is wrong in the third decimal place. The 300 points stay together for a while, then spread, and in the end cover the whole attractor. Which wing comes next is unpredictable.",
            "law",
        ),
        Example(
            "Nine digits instead of three",
            "An initial state that is a million times more accurate does not extend the forecast a million times, not even three times: 24 time units instead of 9 over 20 seeds. Every additional digit adds the same 2.5 units. Weather forecasting has the same problem.",
            "law",
            {"digits": 9},
        ),
        Example(
            "Echo state network",
            "Trained on 80 time units of the past, without the equations. It forecasts the next 9 units correctly, as well as the exact equations with three correct digits. After that it is wrong, but the attractor still has the correct shape.",
            "echo",
        ),
        Example(
            "Reservoir too small",
            "With 50 neurons the forecast holds for only 3 time units, and with 10 of 20 seeds the attractor is wrong too. In this run the model leaves it and settles at a fixed point that the real system does not have.",
            "echo",
            {"neurons": 50, "seed": 3},
        ),
        Example(
            "Below the chaotic regime",
            "At a lower Rayleigh number the convection rolls settle into a steady state. The first digit of the initial state is wrong, and it does not matter: the error shrinks, and the forecast stays correct.",
            "law",
            {"heat": 20, "digits": 1},
        ),
    ),
    equal=False,
    rules=False,
)  # fmt: skip
