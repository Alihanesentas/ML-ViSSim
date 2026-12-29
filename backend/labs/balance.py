"""A pole on a cart that must not fall: two networks learn to hold it, and a formula does it without learning."""

from functools import lru_cache

import numpy as np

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
    number,
    percent,
    words,
)
from labs.slopes import Adam, Layers, Value, joined

GRAVITY, CART, TIP, STRONG = 9.81, 1.0, 0.1, 15.0  # m/s², kg, kg, N; the pole is 1 m long
STEP = 0.04  # the length of a step in s, in which the force stays the same
RAIL, HELD = 2.4, 0.9  # the cart may go so far, and the pole stands while its tip is so high
LONG, PUSHES = 12.0, (6.0, 9.0)  # the length of the test, and when somebody pushes the tip
SIZES = (5, 12, 1)  # what the network sees, its neurons, the force
PARTS = np.cumsum([0, 60, 12, 12, 1])  # where its weights lie in a single row
SPREAD = np.array([[0.8], [0.5], [1.0], [0.8]])  # how different the starts of a training are
SOME = np.array([[0.3], [0.1], [0.2], [0.2]])
LANES = 4


def pulled(state, force, tip):
    """How fast the state changes: place, speed, tilt and speed of the tilt."""
    _x, v, tilt, turn = state
    s, c = _sin(tilt), _cos(tilt)
    push = (force + (turn * turn * s - s * c * GRAVITY) * tip) / (s * s * tip + CART)
    return v, push, turn, s * GRAVITY - c * push


def moved(state, force, tip=TIP):
    """One step of cart and pole, with the change that is found in the middle of it."""
    half = [a + b * (STEP / 2) for a, b in zip(state, pulled(state, force, tip), strict=True)]
    return [a + b * STEP for a, b in zip(state, pulled(half, force, tip), strict=True)]


def _sin(x):
    return x.sin() if isinstance(x, Value) else np.sin(x)


def _cos(x):
    return x.cos() if isinstance(x, Value) else np.cos(x)


def force(weights, state):
    """What many networks do, each with its own weights: one row of `weights` for one row of the state."""
    x, v, tilt, turn = state
    sees = np.stack([x / 2, v / 3, np.sin(tilt), np.cos(tilt), turn / 4], axis=-1)
    a, b, c, d = (weights[:, i:j] for i, j in zip(PARTS, PARTS[1:], strict=False))
    inner = np.tanh(sees @ a.reshape(-1, 5, 12) + b[:, None])
    return STRONG * np.tanh((inner @ c.reshape(-1, 12, 1) + d[:, None])[..., 0])


def formula():
    """The linear-quadratic regulator: the best way while the tilt is small, from the Riccati equation."""
    small = 1e-6
    zero = np.zeros(4)

    def after(state, push):
        return np.array(moved(state, push))

    a = np.stack(
        [(after(e, 0.0) - after(-e, 0.0)) / (2 * small) for e in small * np.eye(4)], axis=1
    )
    b = ((after(zero, small) - after(zero, -small)) / (2 * small))[:, None]
    cost, dear = np.diag([1.0, 0.1, 10.0, 0.1]), 0.01
    value = cost
    for _ in range(2000):
        gain = np.linalg.solve(dear + b.T @ value @ b, b.T @ value @ a)
        value = cost + a.T @ value @ (a - b @ gain)
    return gain[0], value, (a, b, cost, dear)


@lru_cache(maxsize=1)
def gains():
    return formula()[0]


def _starts(rng, count, far):
    return rng.uniform(-1, 1, (4, count)) * SPREAD * np.array([[1], [1], [far], [1]])


def _hanging(rng, count):
    return rng.uniform(-1, 1, (4, count)) * SOME + np.array([[0], [0], [np.pi], [0]])


def _begin(rng, count, far, part):
    """At first the pole nearly stands. Then the starts go further and further, at last half of them hang."""
    near = min(0.35, far)
    state = _starts(rng, count, near + (far - near) * np.clip((part - 0.15) / 0.5, 0, 1))
    if far > 3 and part > 0.6:
        state[:, : count // 2] = _hanging(rng, count // 2)
    return state


def _worth(weights, starts, long):
    """How well every network does: a high tip, a calm pole, the cart near the middle. Off the rail is the end."""
    state = np.broadcast_to(starts[:, None], (4, len(weights), starts.shape[1]))
    alive, sum_, count = np.ones(state.shape[1:]), 0.0, round(long / STEP)
    for _ in range(count):
        state = moved(state, force(weights, state))
        x, _v, tilt, turn = state
        alive = alive * (np.abs(x) < RAIL)
        up = np.cos(tilt)
        good = (
            (1 + up) / 2 + 2 * (up > HELD) * np.exp(-((turn / 2) ** 2) / 2) - 0.1 * (x / RAIL) ** 2
        )
        sum_ = sum_ + alive * good
    return sum_.mean(axis=1) / count


PAIRS, TRIED, WIDE, TRY_LONG = 48, 6, 0.2, 5.0


@lru_cache(maxsize=8)
def by_trying(rounds, far, seed):
    """Evolution: 96 networks that differ a little are tried out, and the weights go towards the better ones."""
    rng = np.random.default_rng(seed)
    now = Value(rng.normal(size=PARTS[-1]) / 2)
    adam, kept = Adam([now], 0.1), [now.data]
    for k in range(rounds):
        change = rng.normal(size=(PAIRS, PARTS[-1]))
        starts = _begin(rng, TRIED, far, k / rounds)
        some = np.concatenate([now.data + WIDE * change, now.data - WIDE * change])
        place = _worth(some, starts, TRY_LONG).argsort().argsort() / (2 * PAIRS - 1)
        # Only who was better counts, not by how much.
        way = (place[:PAIRS] - place[PAIRS:]) @ change / (PAIRS * WIDE)
        adam.step((now * -way).sum())
        kept.append(now.data)
    return kept, 2 * PAIRS * TRIED * TRY_LONG


ROWS, NEAR_LONG, FAR_LONG = 32, 0.5, 2.4


@lru_cache(maxsize=8)
def by_slopes(rounds, far, seed):
    """The slope goes back through every step of the movement. The movements grow longer with the training."""
    rng = np.random.default_rng(seed)
    network = Layers(SIZES, rng, 0.5)
    adam, kept, spent = Adam(network.weights, 0.03), [], 0.0
    kept.append(np.concatenate([w.data.ravel() for w in network.weights]))
    for k in range(rounds):
        long = NEAR_LONG + (FAR_LONG - NEAR_LONG) * min(1, k / rounds / 0.7)
        state = [Value(row[:, None]) for row in _begin(rng, ROWS, far, k / rounds)]
        lost, count = 0, round(long / STEP)
        for _ in range(count):
            x, v, tilt, turn = state
            sees = joined([x * 0.5, v * (1 / 3), tilt.sin(), tilt.cos(), turn * 0.25])
            state = moved(state, network(sees).tanh() * STRONG)
            x, v, tilt, turn = state
            off = (x * x - 4).relu() * 0.5
            lost = lost + (1 - tilt.cos()) + x * x * 0.1 + turn * turn * 0.01 + off
        adam.step(lost.mean() * (1 / count), longest=1)
        spent += ROWS * long
        kept.append(np.concatenate([w.data.ravel() for w in network.weights]))
    return kept, spent / rounds


class Driver:
    """Who moves the cart: the weights of a network, or the formula. Late eyes see an older state."""

    def __init__(self, weights=None):
        self.weights = weights

    def __call__(self, state):
        if self.weights is None:
            return np.clip(-np.tensordot(gains(), state, 1), -STRONG, STRONG)
        return force(self.weights[None], state[:, None])[0]


def ride(driver, starts, long, late=0, tip=TIP, push=0.0):
    """The movements from all starts. A cart that has left the rail stays where it is."""
    state = np.array(starts, float)
    seen, found, pushed = [state] * (late + 1), [state], [np.zeros(state.shape[1])]
    fine = np.ones(state.shape[1], bool)
    for k in range(round(long / STEP)):
        now = driver(seen[-1 - late])
        for i, at in enumerate(PUSHES):
            if k == round(at / STEP):
                state = state + np.array([[0], [0], [0], [push * (-1) ** i]]) * fine
        state = np.where(fine, np.array(moved(state, now, tip)), state)
        fine = fine & (np.abs(state[0]) < RAIL)
        state[0] = np.clip(state[0], -RAIL, RAIL)
        seen.append(state)
        found.append(state)
        pushed.append(np.where(fine, now, 0))
    return np.array(found), np.array(pushed)


# The map: how many dots it has, how fast the pole may turn, and how long it is watched.
SIDE, TURNS, WAIT = 41, 9.0, 8.0


@lru_cache(maxsize=16)
def _saved(key, late, tip):
    """From which tilts and turns the pole is standing in the end."""
    driver = Driver(None if key is None else _kept(*key)[0][-1])
    tilt, turn = np.meshgrid(np.linspace(-np.pi, np.pi, SIDE), np.linspace(TURNS, -TURNS, SIDE))
    zero = np.zeros(SIDE * SIDE)
    path, _force = ride(driver, [zero, zero, tilt.ravel(), turn.ravel()], WAIT, late, tip)
    end = path[-round(1 / STEP) :]
    stands = (np.cos(end[:, 2]) > HELD).all(axis=0) & (np.abs(end[-1, 0]) < RAIL)
    return stands.reshape(SIDE, SIDE)


def _kept(way, *settings):
    return (by_trying if way == "trying" else by_slopes)(*settings)


HIGH, BESIDE, ASIDE = 2.3, 6.6, 3.3  # a lane, the middle of the map, and half its side


class Scene:
    def __init__(self, names, paths, forces, tip, saved):
        self.names, self.paths, self.forces, self.tip = names, paths, forces, tip
        self.floors = HIGH * np.arange(LANES)[::-1] - HIGH * (LANES - 1) / 2
        self.box = (-2.75, self.floors[-1] - 1.2, BESIDE + ASIDE + 0.2, self.floors[0] + 1.35)
        rails = [[(-RAIL, y), (RAIL, y)] for y in self.floors]
        ends = [[(x, y - 0.12), (x, y + 0.12)] for y in self.floors for x in (-RAIL, RAIL)]
        left, right = BESIDE - ASIDE, BESIDE + ASIDE
        self.below = [
            cells(0.6 * np.where(saved, 1, -1), (left, -ASIDE, right, ASIDE), smooth=True),
            lines([[(left, 0), (right, 0)], [(BESIDE, -ASIDE), (BESIDE, ASIDE)]], "soft", width=1, alpha=0.5),
            words(
                [(BESIDE, ASIDE + 0.3), (left + 0.55, -ASIDE - 0.3), (BESIDE, -ASIDE - 0.3), (right - 0.55, -ASIDE - 0.3)],
                ["what the lowest cart can save", "hangs", "upright", "hangs"],
                color="soft",
                size=12,
            ),
            lines(rails + ends, "soft", width=2, alpha=0.6),
        ]  # fmt: skip

    def tips(self, lane, k):
        x, _v, tilt, _turn = self.paths[k, :, lane].T
        return np.column_stack([x + np.sin(tilt), self.floors[lane] + np.cos(tilt)])

    def layers(self, k, pushed):
        layers, carts, poles, colors, tips = [*self.below], [], [], [], []
        for lane, floor in enumerate(self.floors):
            x, _v, tilt, _turn = self.paths[k, :, lane]
            off = abs(x) >= RAIL
            colors.append("soft" if off else 0 if np.cos(tilt) > HELD else 1)
            carts.append([(x - 0.28, floor), (x + 0.28, floor)])
            tips.append((x + np.sin(tilt), floor + np.cos(tilt)))
            poles.append([(x, floor), tips[-1]])
            layers.append(
                lines(
                    [self.tips(lane, slice(max(0, k - 20), k + 1))],
                    colors[-1],
                    width=1.5,
                    alpha=0.45,
                )
            )
            if pushed and not off:
                layers.append(lines([_arrow(tips[-1], pushed)], 4, width=3))
        layers += [
            lines(carts, ["soft" if one == "soft" else "ink" for one in colors], width=9),
            lines(poles, colors, width=4),
            dots(tips, colors, size=1.3 + 0.7 * np.sqrt(self.tip)),
            words([(-1.5, y - 0.35) for y in self.floors], self.names, color="soft", size=12),
        ]  # fmt: skip
        # The way of the lowest cart through the map. Where the pole goes once around, the line has a gap.
        _x, _v, tilt, turn = self.paths[: k + 1, :, -1].T
        around = (tilt + np.pi) % (2 * np.pi) - np.pi
        way = np.column_stack(
            [BESIDE + ASIDE * around / np.pi, ASIDE * np.clip(turn / TURNS, -1, 1)]
        )
        cuts = np.flatnonzero(np.abs(np.diff(around)) > np.pi) + 1
        layers += [
            lines(np.split(way, cuts), "ink", width=1.4, alpha=0.75),
            dots(way[-1:], "ink", size=1.5),
        ]
        return layers


def _arrow(tip, way):
    x, y = tip
    side = np.sign(way)
    end = x - 0.12 * side
    return [
        (end - 0.6 * side, y),
        (end, y),
        (end - 0.16 * side, y + 0.12),
        (end, y),
        (end - 0.16 * side, y - 0.12),
    ]


FAR_DOWN = {"up": 0.3, "down": np.pi - 0.05}


def _frames(s, way):
    first = FAR_DOWN[s.begin]
    starts = np.tile(np.array([[0.0], [0.0], [first], [0.0]]), (1, LANES))
    facts = {}
    if way is None:
        key = None
        tilts = np.array([60, 40, 30, 20] if s.begin == "up" else [177, 150, 130, 110])
        starts[2] = np.radians(tilts)
        rides = [ride(Driver(), starts, LONG, s.late, s.tip, s.push)]
        names = [f"starts at {tilt}°" for tilt in tilts]
        facts["Practice"] = "none"
    else:
        key = (way, s.rounds, np.radians(s.far), s.seed)
        kept, each = _kept(*key)
        after = [0, s.rounds // 4, s.rounds // 2, s.rounds]
        rides = [
            ride(Driver(kept[at]), starts[:, [0]], LONG, s.late, s.tip, s.push) for at in after
        ]
        names = [f"after {at} rounds" if at else "before learning" for at in after]
        facts["Practice"] = _time(each * s.rounds)
        facts["Weights of the network"] = str(PARTS[-1])
    paths = np.concatenate([path for path, _ in rides], axis=2)
    forces = np.concatenate([one for _, one in rides], axis=1)
    saved = _saved(key, s.late, s.tip)
    scene = Scene(names, paths, forces, s.tip, saved)
    off = np.abs(paths[:, 0]) >= RAIL
    up = (np.cos(paths[:, 2]) > HELD) & ~off
    last = len(paths) - 1
    for step, k in enumerate(range(0, last + 1, 3)):
        now = k * STEP
        gone = [now - at for at in PUSHES if s.push and 0 <= now - at < 0.7]
        side = 0 if not gone else (1 if now < PUSHES[1] else -1)
        time_up = up[: k + 1, -1].mean() * now
        tilt = np.degrees(np.abs((paths[k, 2] + np.pi) % (2 * np.pi) - np.pi))
        yield Frame(
            step,
            _say(way, s, up[: k + 1, -1], off[k, -1], side, k == last),
            scene.layers(k, side),
            [
                (f"{time_up:.1f} s", f"of {now:.1f} s the lowest pole has been standing"),
                (percent(saved.mean()), "of all starts in the map end upright"),
            ],
            {
                "tilt, in degrees": {names[0]: float(tilt[0]), "the lowest cart": float(tilt[-1])},
                "force on the lowest cart, in newton": float(forces[k, -1]),
            },
            {"Time": f"{now:.1f} s", "Poles standing now": f"{up[k].sum()} of {LANES}"} | facts,
            scene.box,
        )


def _time(seconds):
    return (
        f"{number(seconds / 3600)} hours" if seconds >= 3600 else f"{number(seconds / 60)} minutes"
    )


def _say(way, s, up, off, pushed, over):
    if off:
        return "The lowest cart has left the rail. That is the end of it."
    if pushed:
        return "Somebody pushes the tip. The cart has to run after it."
    if up[-1]:
        if over:
            return "It stands, and the cart goes on correcting. Left alone, the pole would fall at once."
        return "To hold the pole, the cart goes to where it is about to fall."
    if s.begin == "down" and not up.any():
        if way is None:
            return "The formula believes that every tilt is small. For a hanging pole it does the wrong thing."
        return "The motor is too weak to lift the pole at once. It has to swing it, a little higher each time."
    return "The pole is falling. From some tilts no force of this motor can save it any more."


def trying(s):
    yield from _frames(s, "trying")


def slopes(s):
    yield from _frames(s, "slopes")


def regulator(s):
    yield from _frames(s, None)


BALANCE = Lab(
    "Keeping it upright",
    "A cart can only drive left and right, and has to keep the pole on it from falling. Each cart is the same network at another moment of its learning. The map shows from which tilts and turns the lowest one ends upright: blue is saved, orange is lost.",
    {
        "slopes": Method(
            "Learns through the physics",
            "It knows the equations of cart and pole, and follows the slope back through every moment of a movement. So it knows at once which force would have been better.",
            slopes,
            (
                Dial("rounds", "Rounds of learning", 60, 10, 120, whole=True),
                Dial("far", "Tilt at the start of a practice, up to", 20, 5, 180, whole=True),
                Dial("seed", "Seed", 0, 0, 99, whole=True),
            ),
        ),
        "trying": Method(
            "Learns by trying",
            "Evolution: 96 networks that differ a little try their luck in every round, and the weights move towards the better ones. It never sees an equation, only how well it went.",
            trying,
            (
                Dial("rounds", "Rounds of learning", 200, 20, 300, whole=True),
                Dial("far", "Tilt at the start of a practice, up to", 180, 5, 180, whole=True),
                Dial("seed", "Seed", 0, 0, 99, whole=True),
            ),
        ),
        "formula": Method(
            "Formula (LQR)",
            "Nothing is learned. For small tilts the equations are nearly straight, and then the best force can be calculated. The four carts start with different tilts.",
            regulator,
        ),
    },
    (
        Choice("begin", "The pole begins", {"up": "Nearly upright", "down": "Hanging down"}),
        Dial("push", "Push against the tip, in m/s", 1, 0, 5),
        Dial("tip", "Weight at the tip, in kg", 0.1, 0.05, 2),
        Dial("late", "The eyes are late, in 1/25 s", 0, 0, 8, whole=True),
    ),
    (
        Example(
            "An hour of practice",
            "The same network four times: before it learned anything, on the way, and at the end. It practised for less than an hour of its own time, always with a pole that nearly stood. With 17 of 20 seeds it also gets over the two pushes.",
            "slopes",
        ),
        Example(
            "Swing it up",
            "The motor is too weak to lift a hanging pole at once, so the cart has to swing it. Nobody has told it so. It found out by trying, for 160 hours of practice, and with 12 of 20 seeds it learned it well. Look how much larger the blue part of the map is.",
            "trying",
            {"begin": "down"},
        ),
        Example(
            "Where the formula ends",
            "The formula needs no practice and is the best there is for small tilts. The lower two carts start with 30° and 20° and stand for ever. From 40° it is lost, as the map shows: the equations are straight only near the middle.",
            "formula",
        ),
        Example(
            "Late eyes",
            "The network now sees where the pole was 0.08 seconds ago. So it corrects too late and too much, first to one side and then to the other, and the pole is down within a second. With half of this delay it still holds. It never practised with late eyes.",
            "slopes",
            {"late": 2},
        ),
        Example(
            "Too much at once",
            "Now it has to practise from every tilt, also hanging, and follows the slope as before. It learns nothing at all, with none of 8 seeds. A pole that goes over the top moves so differently after the smallest change that the slope no longer says where to go.",
            "slopes",
            {"far": 180},
        ),
    ),
    rules=False,
)  # fmt: skip
