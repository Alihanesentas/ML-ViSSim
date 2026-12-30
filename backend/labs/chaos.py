"""How far one can see ahead when the smallest error grows: the weather of Lorenz, with its law and with two that were learned."""

from functools import lru_cache

import numpy as np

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
        found = [warm[-1]]
        for _ in range(count):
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
        found = [warm[-1]]
        for _ in range(count):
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
        return cloud[:, 0], cloud
    past = world.past[-round(learn / STEP) - 1 :]
    one = Echo(past, neurons, seed) if way == "echo" else Powers(past)
    with np.errstate(all="ignore"):
        found = one.forecast(world.warm, count)
    # A forecast that runs away to infinity stays at the edge of the picture.
    return np.nan_to_num(np.clip(found, -1e3, 1e3), nan=1e3), None


def _same_climate(found, truth):
    """Whether a forecast visits both wings about as often as what really happened, and as high."""
    some = [((x < 0).mean(), z.mean(), z.max()) for x, _y, z in (found.T, truth.T)]
    (left, middle, top), (right_left, right_middle, right_top) = some
    close = abs(left - right_left) < 0.3 and abs(middle - right_middle) < 3
    return bool(close and abs(top - right_top) < 8)


WIDE, FOOT, HALF = 27.0, -17.0, 11.0  # the picture: half its width, and the strip below it


def _left(x):
    return float((x < 0).mean())


def _frames(s, way):
    world = _world(s.heat, s.seed, s.long)
    digits = getattr(s, "digits", 0)
    settings = getattr(s, "learn", 0), getattr(s, "neurons", 0)
    found, cloud = _foretold(way, s.heat, digits, s.long, *settings, s.seed)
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
        words([(0, FOOT - HALF - 2)], ["left or right wing, over the time"], color="soft", size=12),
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
            apart["as the growth says"] = float(min(grown, np.log10(2 * size)))
        charts = {"distance, power of ten": apart}
        if cloud is not None:
            charts["points in the left wing, in %"] = 100 * _left(cloud[k, :, 0])
        else:
            charts["time in the left wing so far, in %"] = {
                "forecast": 100 * _left(found[: k + 1, 0]), "truth": 100 * _left(truth[: k + 1, 0]),
            }  # fmt: skip
        facts = {"Time": f"{now:.1f}", "A tiny distance grows": _grows(speed)}
        if digits:
            facts["Wrong at the start"] = f"{_place(digits)} digit"
        else:
            facts["As good as the law with a start that is off by"] = _worth(end, size, speed)
        seen_so_far = cloud[k] if cloud is not None else found[: k + 1]
        yield Frame(
            picture,
            _say(way, gone, k == last, speed, seen_so_far, alike),
            layers,
            [
                (f"{end:.1f}" if end < last * STEP else f"over {last * STEP:.0f}", "units of time the forecast stays right"),
                (percent(min(away[k] / size, 9.99)), "of the size of the butterfly it is off now"),
            ],
            charts,
            facts,
            (-WIDE, FOOT - HALF - 4, WIDE, 52),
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
        return "Nothing is chaotic here, and still it is wrong. Its past was nearly all rest, and it learned little from it."
    if speed < 0.01:
        return (
            "Here nothing is chaotic. The distance shrinks, and the forecast gets better by itself."
        )
    if not gone:
        if way == "law":
            return "All 300 points began at nearly the same place. As long as they stay together, the forecast is right."
        return "Nobody has shown it the law. It goes on alone from what it has learned, and is right so far."
    if way == "law":
        return "The drop is torn apart. The law was exact, and still nobody can say in which wing the next point will be."
    if np.abs(places[-1]).max() > 100:
        return "It has run away. What it learned holds only near the places it has seen."
    if over and not alike:
        return "Even the butterfly is wrong: one wing too often, or too high. It has not learned the climate either."
    if over:
        return "The single forecast was lost long ago. But the butterfly it draws still has the right shape."
    if alike:
        return "The forecast has taken another turn. From here on it is another weather, though a possible one."
    return "The forecast has taken another turn, and where it goes there is no such weather."


def law(s):
    yield from _frames(s, "law")


def echo(s):
    yield from _frames(s, "echo")


def powers(s):
    yield from _frames(s, "powers")


LEARN = Dial("learn", "Time it may watch before", 80, 2, BEFORE)

CHAOS = Lab(
    "How far ahead",
    "A small model of the weather (Lorenz). Its state runs around two wings and changes from one to the other without any pattern. The pale line is what really happens, the blue one the forecast. Below you see the same over time. The red line marks where the forecast is lost.",
    {
        "law": Method(
            "The law itself",
            "The forecast uses exactly the right equations. Only the start is a tiny bit off. The 300 points are 300 such starts, blue in the right wing and orange in the left one.",
            law,
            (Dial("digits", "Digits of the start that are right", 3, 1, 12, whole=True),),
        ),
        "echo": Method(
            "Echo state network",
            "Neurons that hear their own echo, with weights by chance. Only the last layer is learned, by one system of equations. It has seen the past, never the law.",
            echo,
            (Dial("neurons", "Neurons", 300, 20, 400, whole=True), LEARN),
        ),
        "powers": Method(
            "Learned products",
            "The next step is a sum of the last two places, their squares and their products, with weights from least squares. The law of this weather is made of just such products.",
            powers,
            (LEARN,),
        ),
    },
    (
        Dial("heat", "Heat from below", 28, 5, 60),
        Dial("long", "Time to foretell", 25, 5, 40),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "A drop of weather",
            "The law is exactly right, only the start is off in the third digit behind the point. For a while the 300 points run together. Then the drop is torn apart, and in the end the points lie all over the butterfly. Which wing comes next is a matter of chance.",
            "law",
        ),
        Example(
            "A million times more exact",
            "Now nine digits are right instead of three. The forecast does not last a million times longer, not even three times: with 20 seeds 24 units of time instead of 9. Every further digit buys the same 2.5 units. Good weather forecasts are paid for in this way.",
            "law",
            {"digits": 9},
        ),
        Example(
            "A network learns the weather",
            "It has watched the past for 80 units of time and was never told the law. Alone it foretells the next 9 units, as well as the law itself with three right digits. Then it goes wrong, but it still draws the right butterfly: it has learned the climate.",
            "echo",
        ),
        Example(
            "Too few neurons",
            "With 50 neurons the same network is right for only 3 units of time, and with 10 of 20 seeds even its butterfly is wrong. This one leaves it and comes to rest where the weather never is.",
            "echo",
            {"neurons": 50, "seed": 3},
        ),
        Example(
            "Less heat, no chaos",
            "With less heat from below the air turns round and round and slowly comes to rest. Now the first digit of the start is wrong, and it does not matter. The distance shrinks by itself, and the forecast is right for ever.",
            "law",
            {"heat": 20, "digits": 1},
        ),
    ),
    equal=False,
    rules=False,
)  # fmt: skip
