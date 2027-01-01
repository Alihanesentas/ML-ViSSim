"""A pole on a cart that must not fall: two networks learn to hold it, and a formula does it without learning."""

from functools import lru_cache

import numpy as np

from core.told import equation, largest, line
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
                ["region the lowest cart can stabilize", "hangs", "upright", "hangs"],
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
        drivers = [Driver()]
        rides = [ride(drivers[0], starts, LONG, s.late, s.tip, s.push)]
        names = [f"start at {tilt}°" for tilt in tilts]
        facts["Practice"] = "none"
    else:
        key = (way, s.rounds, np.radians(s.far), s.seed)
        kept, each = _kept(*key)
        after = [0, s.rounds // 4, s.rounds // 2, s.rounds]
        drivers = [Driver(kept[at]) for at in after]
        rides = [ride(one, starts[:, [0]], LONG, s.late, s.tip, s.push) for one in drivers]
        names = [f"after {at} iterations" if at else "untrained" for at in after]
        facts["Practice time"] = _time(each * s.rounds)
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
                (f"{time_up:.1f} s", f"the lowest pole has been upright, of {now:.1f} s"),
                (percent(saved.mean()), "of the starting states in the map are stabilized"),
            ],
            {
                "angle, in degrees": {names[0]: float(tilt[0]), "the lowest cart": float(tilt[-1])},
                "force on the lowest cart, in N": float(forces[k, -1]),
            },
            {"Time": f"{now:.1f} s", "Poles upright now": f"{up[k].sum()} of {LANES}"} | facts,
            scene.box,
            _told(drivers[-1], paths[:, :, -1], k, s),
        )


def _told(driver, path, k, s):
    """The last step of the lowest cart: its force, from what was seen, and what it did to cart and pole."""
    found = [
        equation(
            "Height of the tip above the cart", line("h = cos(θ)", np.cos(path[k, 2]), θ=path[k, 2])
        )
    ]
    if not k or np.abs(path[k - 1, 0]) >= RAIL:
        return found
    seen, state = path[max(k - 1 - s.late, 0)], path[k - 1].copy()
    push = driver(seen[:, None])[0]
    x, v, tilt, turn = seen
    if driver.weights is None:
        names = {
            "g_x*x": (gains()[0], x),
            "g_v*v": (gains()[1], v),
            "g_θ*θ_s": (gains()[2], tilt),
            "g_ω*ω_s": (gains()[3], turn),
        }
        rows = [
            line(text, a * b, **dict(zip(text.split("*"), (a, b), strict=True)))
            for text, (a, b) in names.items()
        ]
        whole = sum(row["value"] for row in rows)
        first = equation("Linear regulator: gains times state", rows, total=("u", whole))
        last = line(f"F = max(-{STRONG:g}, min({STRONG:g}, -u))", push, u=whole)
    else:
        a, b, c, d = (driver.weights[i:j] for i, j in zip(PARTS, PARTS[1:], strict=False))
        sees = np.array([x / 2, v / 3, np.sin(tilt), np.cos(tilt), turn / 4])
        inner = np.tanh(sees @ a.reshape(5, 12) + b)
        whole = inner @ c + d[0]
        rows = [
            line(f"w_{i}*h_{i}", p * q, **{f"w_{i}": p, f"h_{i}": q})
            for i, (p, q) in enumerate(zip(c, inner, strict=True), 1)
        ]
        first = equation(
            "Output neuron of the controller",
            largest(rows, 6, inner @ c),
            line("b", d[0]),
            total=("u", whole),
        )
        last = line(f"F = {STRONG:g}*tanh(u)", push, u=whole)
    for i, at in enumerate(PUSHES):
        if k - 1 == round(at / STEP):
            state[3] += s.push * (-1) ** i
    _v, speeds, _turn, turns = pulled(state, push, s.tip)
    names = {"θ_1": state[2], "ω_1": state[3]}
    moves = equation(
        "Acceleration of the cart and of the pole",
        line(
            "a = (F + m*sin(θ_1)*(ω_1^2 - 9.81*cos(θ_1)))/(1 + m*sin(θ_1)^2)",
            speeds,
            F=push,
            m=s.tip,
            **names,
        ),
        line("α = 9.81*sin(θ_1) - a*cos(θ_1)", turns, θ_1=state[2], a=speeds),
    )
    return [first, equation("Force on the cart", last), moves, *found]


def _time(seconds):
    return (
        f"{number(seconds / 3600)} hours" if seconds >= 3600 else f"{number(seconds / 60)} minutes"
    )


def _say(way, s, up, off, pushed, over):
    if off:
        return "The lowest cart has left the rail, which ends the episode."
    if pushed:
        return "The tip gets a push. The cart has to move after it."
    if up[-1]:
        if over:
            return (
                "Upright, and the controller keeps correcting. Without control the pole would fall."
            )
        return "To keep the pole up, the cart moves in the direction in which it is falling."
    if s.begin == "down" and not up.any():
        if way is None:
            return "LQR assumes small angles. For a hanging pole its output is wrong."
        return "The motor is too weak to lift the pole directly. The cart has to pump energy into the swing."
    return "The pole is falling. From some angles the maximum force is no longer enough to save it."


def trying(s):
    yield from _frames(s, "trying")


def slopes(s):
    yield from _frames(s, "slopes")


def regulator(s):
    yield from _frames(s, None)


BALANCE = Lab(
    "Cart-pole control",
    "A cart moves left and right and has to keep the pole on it upright. The four carts are the same network at different stages of training. The map shows for which angles and angular velocities the lowest cart succeeds: blue is stabilized, orange fails.",
    {
        "slopes": Method(
            "Gradients through the simulator",
            "The equations of motion are differentiable, so the loss is backpropagated through the whole trajectory. The network gets an exact gradient of the force at every time step.",
            slopes,
            (
                Dial("rounds", "Training iterations", 60, 10, 120, whole=True),
                Dial("far", "Largest starting angle in training", 20, 5, 180, whole=True),
                Dial("seed", "Seed", 0, 0, 99, whole=True),
            ),
        ),
        "trying": Method(
            "Evolution strategy",
            "96 perturbed copies of the network are simulated in every iteration, and the weights move towards the better ones. It uses only the final score, no equations and no gradients.",
            trying,
            (
                Dial("rounds", "Training iterations", 200, 20, 300, whole=True),
                Dial("far", "Largest starting angle in training", 180, 5, 180, whole=True),
                Dial("seed", "Seed", 0, 0, 99, whole=True),
            ),
        ),
        "formula": Method(
            "LQR (no training)",
            "Linear-quadratic regulator. The equations are linearized around the upright position, and the optimal gain is computed from the Riccati equation. The four carts start at different angles.",
            regulator,
        ),
    },
    (
        Choice("begin", "Starting position", {"up": "Nearly upright", "down": "Hanging down"}),
        Dial("push", "Push at the tip, in m/s", 1, 0, 5, most=20),
        Dial("tip", "Mass at the tip, in kg", 0.1, 0.05, 2, least=0.001, most=20),
        Dial("late", "Sensor delay, in 1/25 s", 0, 0, 8, whole=True, most=25, why="25 is a whole second"),
    ),
    (
        Example(
            "Balancing after training",
            "The same network at four stages: untrained, twice during training, and at the end. It trained for less than an hour of simulated time, always starting nearly upright. With 17 of 20 seeds it also recovers from both pushes.",
            "slopes",
        ),
        Example(
            "Swing-up",
            "The motor is too weak to lift a hanging pole directly, so the cart has to swing it up. This strategy was not programmed. The evolution strategy found it in 160 hours of simulated time, and with 12 of 20 seeds it works well. Note how much larger the blue region is.",
            "trying",
            {"begin": "down"},
        ),
        Example(
            "The limits of LQR",
            "LQR needs no training and is optimal for small angles. The two lower carts start at 30° and 20° and stay up. From 40° it fails, as the map shows, because the linearization only holds near the upright position.",
            "formula",
        ),
        Example(
            "Sensor delay",
            "The network now sees the state of 0.08 seconds ago. It corrects too late and too strongly, oscillates, and the pole falls within a second. With half the delay it still works. It never trained with a delay.",
            "slopes",
            {"late": 2},
        ),
        Example(
            "When the gradient fails",
            "Now it trains from every angle, including hanging, again with gradients through the simulator. It learns nothing with any of 8 seeds. When a pole goes over the top, tiny changes lead to very different trajectories, and the gradient is no longer useful.",
            "slopes",
            {"far": 180},
        ),
        Example(
            "LQR with a delay of 0.12 seconds",
            "The regulator was computed without a delay. With three steps of delay the spectral radius of the closed loop is above 1, so the upright position is unstable and the smallest tilt grows.",
            "formula",
            {"late": 3},
        ),
    ),
    rules=False,
)  # fmt: skip
