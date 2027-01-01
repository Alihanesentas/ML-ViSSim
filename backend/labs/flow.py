"""Points on their way through a network: carried by a flow without a break, or with a jump at every layer."""

from functools import lru_cache

import numpy as np

from core.told import equation, line, terms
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
    of_desk,
    percent,
    words,
)
from labs.slopes import Adam, Layers, Value, joined, value
from services.data.given import spread

FRAMES, FRESH, RATE = 60, 4000, 0.03
MOST_GIVEN = 300  # rows of a table that are learned from
WIDE = 1.7  # half the side of each of the two pictures
STEP = 1e-5  # of the small differences that say what a layer does to a small piece of the plane


def places(shape, count, rng):
    """Two kinds of points, half of them of each."""
    kind = np.arange(count) % 2
    if shape == "ring":
        far = np.where(kind == 0, rng.uniform(0, 0.5, count), rng.uniform(1, 1.5, count))
        turn = rng.uniform(0, 2 * np.pi, count)
        return np.column_stack([far * np.cos(turn), far * np.sin(turn)]), kind
    if shape == "spirals":
        far = np.sqrt(rng.uniform(0.03, 1, count))
        turn = 2.43 * np.pi * far + np.pi * kind
        x = 1.6 * np.column_stack([far * np.cos(turn), far * np.sin(turn)])
        return x + 0.04 * rng.normal(size=x.shape), kind
    turn, side = rng.uniform(0, np.pi, count), 1 - 2 * kind
    x = np.column_stack([side * (np.cos(turn) - 0.5), side * (np.sin(turn) - 0.25)])
    return x + 0.08 * rng.normal(size=x.shape), kind


def of_table(own, seed):
    """Rows to learn from with their classes, and those kept back."""
    (x, kind), held = own.classes(1.4), own.held(seed)
    learned = np.flatnonzero(~held)[spread((~held).sum(), MOST_GIVEN)]
    return x[learned], kind[learned], x[held], kind[held]


def carried(field, x, count, begin=0.0, end=1.0):
    """The places at `count` + 1 times on the way, by steps of Runge–Kutta."""
    h, found = (end - begin) / count, [x]
    for k in range(count):
        t = begin + k * h
        a = field(x, t)
        b = field(x + a * (h / 2), t + h / 2)
        c = field(x + b * (h / 2), t + h / 2)
        x = x + (a + b * 2 + c * 2 + field(x + c * h, t + h)) * (h / 6)
        found.append(x)
    return found


class Way:
    """What the points go through, and the line that parts them at its end."""

    def __init__(self, flows, size, neurons, count, rng):
        self.flows, self.size, self.count = flows, size, count
        # The flow has one small network that also reads the time. Otherwise every layer has its own.
        self.parts = (
            [Layers((size + 1, neurons, size), rng, 0.5)]
            if flows
            else [Layers((size, neurons, size), rng, 0.5) for _ in range(count)]
        )
        self.line, self.shift = Value(rng.normal(size=(size, 1)) / 2), Value(np.zeros(1))
        self.weights = [w for part in self.parts for w in part.weights] + [self.line, self.shift]

    def field(self, x, t):
        x = value(x)
        return self.parts[0](joined([x, Value(np.full((len(x.data), 1), t))]))

    def through(self, x, count=None):
        """Every place on the way, with slopes. The flow may take more steps than in its training."""
        if self.flows:
            return carried(self.field, value(x), count or self.count)
        found = [value(x)]
        for part in self.parts:
            found.append(found[-1] + part(found[-1]))
        return found

    def lifted(self, x):
        """The plane is a flat sheet in the larger space."""
        return np.column_stack([x, np.zeros((len(x), self.size - 2))])

    def run(self, x, count=FRAMES):
        return np.array([at.data for at in self.through(x, count)])

    def side(self, x):
        return (x @ self.line.data + self.shift.data)[..., 0]

    def wrong(self, x, kind, count=FRAMES):
        return float(((self.side(self.run(x, count)[-1]) > 0) != (kind == 1)).mean())

    def turned(self, x):
        """How much of the space is turned over at the end, like a glove from the left hand to the right."""
        moves = STEP * np.eye(self.size)
        ends = [self.run(x + move)[-1] - self.run(x - move)[-1] for move in moves]
        return float((np.linalg.det(np.stack(ends, axis=-1) / (2 * STEP)) < 0).mean())


@lru_cache(maxsize=4)
def learned(flows, shape, size, rows, neurons, count, steps, seed, own=None):
    rng = np.random.default_rng(seed)
    x, kind = of_table(own, seed)[:2] if own else places(shape, rows, rng)
    rows = len(x)
    way = Way(flows, size, neurons, count, rng)
    x, side = way.lifted(x), (2 * kind - 1)[:, None]
    adam = Adam(way.weights, RATE)
    for step in range(steps):
        adam.rate = RATE if step < 0.6 * steps else 0.3 * RATE
        score = (way.through(x)[-1] @ way.line + way.shift) * side
        both = joined([score * 0, score]).log_chances() * np.array([0.0, 1.0])
        adam.step(both.sum() * (-1 / rows), longest=5)
    return way, x, kind


def _frames(s, flows):
    size = 3 if s.room == "more" else 2
    way, x, kind = learned(
        flows, s.shape, size, s.rows, s.neurons, s.count, s.steps, s.seed, of_desk(s)
    )
    fresh, right = (
        of_table(of_desk(s), s.seed)[2:]
        if of_desk(s)
        else places(s.shape, FRESH, np.random.default_rng(10**6 + s.seed))
    )
    fresh = way.lifted(fresh)
    wrong, turned = way.wrong(fresh, right), way.turned(fresh[:400])
    path = way.run(x)
    sheet = Sheet(way, x, kind, path)
    long = np.linalg.norm(np.diff(path, axis=0), axis=2).mean(axis=1).cumsum()
    facts = {"Weights": str(sum(w.data.size for w in way.weights))}
    if flows:
        back = carried(lambda at, t: way.field(at, t).data, path[-1], FRAMES, 1.0, 0.0)[-1]
        off = np.linalg.norm(back - x, axis=1).max()
        facts["Error with the training step size"] = percent(way.wrong(fresh, right, s.count))
        facts["Error when integrated back to the start"] = f"{off:.0e}" if off > 1e-9 else "0"
    last = len(path) - 1
    for step in range(last + 1):
        yield Frame(
            step,
            _say(flows, step, last, wrong, turned),
            sheet.layers(step),
            [
                (percent(wrong), f"of {len(fresh)} {'held-out rows' if of_desk(s) else 'test points'} are misclassified"),
                (percent(turned), "of the space is reversed in orientation (folded)"),
            ],
            {
                "misclassified points at this time": float(((way.side(path[step]) > 0) != (kind == 1)).mean()),
                "time so far": float(long[step - 1]) if step else 0.0,
            },
            {("Time" if flows else "Layer"): f"{step / last:.2f}" if flows else f"{step} of {last}"}
            | facts,
            sheet.box,
            _went(way, path, step, last, kind),
        )  # fmt: skip


def _went(way, path, step, last, kind):
    """How the first point came here from the frame before, and its class if the line were drawn now."""
    now, found = path[step][0], []
    if step:
        x, h = path[step - 1][:1], 1 / last
        t = (step - 1) * h
        part = way.parts[0 if way.flows else step - 1]
        into = np.append(x, [[t]], axis=1) if way.flows else x
        first, shift, out, end = (w.data for w in part.weights)
        hidden = np.tanh(into @ first + shift)[0]
        name, lead = (
            ("a_1", f"Velocity of point 1 in x_1 at time {t:.3f}")
            if way.flows
            else ("f_1", f"What layer {step} adds to x_1 of point 1")
        )
        total = (name, float((hidden @ out + end)[0]))
        found.append(
            terms(
                lead,
                "h_{}*v_{}",
                zip(hidden, out[:, 0], strict=True),
                total,
                6,
                plus=line("b", end[0]),
            )
        )
        if way.flows:
            a = way.field(x, t).data
            b = way.field(x + a * (h / 2), t + h / 2).data
            c = way.field(x + b * (h / 2), t + h / 2).data
            d = way.field(x + c * h, t + h).data
            rows = [
                line(
                    f"x_{j} = u_{j} + h/6*(a_{j} + 2*b_{j} + 2*c_{j} + d_{j})", now[j - 1],
                    **{f"u_{j}": x[0, j - 1], "h": h} | {f"{n}_{j}": one[0, j - 1] for n, one in zip("abcd", (a, b, c, d), strict=True)},
                )
                for j in range(1, way.size + 1)
            ]  # fmt: skip
            found.append(
                equation("Its Runge-Kutta step, a to d are the velocities at four places", rows)
            )
        else:
            added = part(x).data[0]
            rows = [
                line(f"x_{j} = u_{j} + f_{j}", now[j - 1], **{f"u_{j}": x[0, j - 1], f"f_{j}": added[j - 1]})
                for j in range(1, way.size + 1)
            ]  # fmt: skip
            found.append(
                equation("Residual connection: the layer's output is added to its input", rows)
            )
    names = {f"x_{j + 1}": now[j] for j in range(way.size)}
    names |= {f"w_{j + 1}": way.line.data[j, 0] for j in range(way.size)} | {"c": way.shift.data[0]}
    text = " + ".join(f"w_{j + 1}*x_{j + 1}" for j in range(way.size)) + " + c"
    missed = ((way.side(path[step]) > 0) != (kind == 1)).sum()
    return [
        *found,
        equation(
            "Linear classifier for point 1, blue below 0 and orange above",
            line("z = " + text, way.side(now[None])[0], **names),
        ),
        equation(
            "Misclassified points at this time",
            line("M = m/n", missed / len(kind), m=missed, n=len(kind)),
        ),
    ]


def _say(flows, step, last, wrong, turned):
    if step == 0:
        return "The input points. At the end a straight line has to separate the two classes."
    if step < last:
        if flows:
            return "Every point follows the velocity field. Trajectories can get close, but they never cross."
        return "One more layer, one more jump. Nothing prevents trajectories from crossing."
    if not flows:
        if turned:
            return "The jumps have folded part of the plane over. A continuous flow cannot do that."
        return "Nothing was folded this time. The jumps were small enough to behave almost like a flow."
    if wrong > 0.05:
        return "The classes are not separated. Compare the error with the training step size."
    if wrong > 0:
        return "Almost separated. Neighbouring points are still neighbours, the plane is only stretched."
    return "Separated. The plane was bent and stretched, but never torn or folded."


class Sheet:
    """On the left the plane with the answers, on the right the same points on their way."""

    def __init__(self, way, x, kind, path):
        self.kind, self.path, self.way = kind, self.seen(path), way
        side = np.linspace(-1.55, 1.55, 31)
        rows = [np.column_stack([side, np.full(31, at)]) for at in side[::3]]
        self.mesh = way.lifted(np.concatenate(rows + [row[:, ::-1] for row in rows]))
        self.net = self.seen(way.run(self.mesh))
        every = np.concatenate([self.path, self.net], axis=1)
        # The picture moves away as the points spread, and never comes back.
        self.low = np.minimum.accumulate(every.min(axis=1))
        self.high = np.maximum.accumulate(every.max(axis=1))
        self.aside = 2.35 * WIDE
        self.box = (-1.06 * WIDE, -1.25 * WIDE, self.aside + 1.06 * WIDE, 1.06 * WIDE)
        grid = np.linspace(-WIDE, WIDE, 45)
        plane = np.stack(np.meshgrid(grid, -grid), axis=-1).reshape(-1, 2)
        said = -np.tanh(way.side(way.run(way.lifted(plane))[-1])).reshape(45, 45)
        half = (grid[1] - grid[0]) / 2
        edge = WIDE + half
        self.below = [
            cells(0.55 * said, (-edge, -edge, edge, edge), smooth=True),
            dots(x[:, :2], kind, size=0.7),
            words(
                [(0, -1.16 * WIDE), (self.aside, -1.16 * WIDE)],
                ["input space and predictions", "transformed space"],
                color="soft",
                size=12,
            ),
        ]

    @staticmethod
    def seen(x):
        """The larger space is seen from the side, so that the sheet lies flat at the start."""
        if x.shape[-1] == 2:
            return x
        return np.stack([x[..., 0] + 0.25 * x[..., 1], 0.45 * x[..., 1] + 0.9 * x[..., 2]], axis=-1)

    def put(self, x):
        return (x - self.middle) * self.scale + [self.aside, 0]

    def layers(self, step):
        low, high = self.low[step], self.high[step]
        self.middle, self.scale = (low + high) / 2, 2 * WIDE / (high - low).max()
        net = self.put(self.net[step]).reshape(-1, 31, 2)
        tail = self.put(self.path[max(0, step - (6 if self.way.flows else 1)) : step + 1, ::3])
        layers = [*self.below, lines(net, "soft", width=0.8, alpha=0.45)]
        if self.way.size == 2:
            layers.append(self.parting(0.9 if step == len(self.path) - 1 else 0.4))
        if step:
            layers.append(lines(tail.swapaxes(0, 1), self.kind[::3], width=1, alpha=0.5))
        layers.append(dots(self.put(self.path[step]), self.kind, size=0.8))
        return layers

    def parting(self, alpha):
        """The line at the end, as far as it lies in the picture."""
        (a, b), shift = self.way.line.data[:, 0], self.way.shift.data[0]
        size = np.hypot(a, b)
        foot = np.array([a, b]) * -shift / size**2
        # From the place of the line that is nearest to the middle, as far as the circle around the picture.
        away = np.array([-b, a]) / size
        near = foot + away * ((self.middle - foot) @ away)
        reach = np.sqrt(max((WIDE / self.scale) ** 2 - ((near - self.middle) ** 2).sum(), 0))
        ends = self.put(np.array([near - reach * away, near + reach * away]))
        return lines([ends], "ink", width=1.6, dash=True, alpha=alpha)


def flow(s):
    yield from _frames(s, True)


def jumps(s):
    yield from _frames(s, False)


FLOW = Lab(
    "Neural ODE and ResNet",
    "A network moves points until a straight line separates the two classes. Left: the input points with the prediction for every position. Right: the same points while they move, with a grid that shows the deformation. The dashed line is the final linear classifier.",
    {
        "flow": Method(
            "Neural ODE",
            "One small network defines a velocity for every position and time, and the points follow it continuously. There are no discrete layers.",
            flow,
        ),
        "jumps": Method(
            "Residual network",
            "Every layer has its own weights and adds a displacement to the position. With more layers and smaller displacements it approaches a flow.",
            jumps,
        ),
    },
    (
        Choice("shape", "Data", {
            "ring": "Disc inside a ring",
            "spirals": "Two spirals",
            "moons": "Two moons",
        }),
        Choice("room", "State space", {
            "plane": "2D",
            "more": "3D (augmented)",
        }),
        Dial("count", "Layers, or solver steps in training", 8, 1, 12, whole=True),
        Dial("rows", "Number of points", 200, 60, 300, whole=True),
        Dial("neurons", "Neurons", 16, 6, 24, whole=True),
        Dial("steps", "Training steps", 300, 50, 400, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Neural ODE on two spirals",
            "One network defines the velocity for every position and time, and the points move continuously until a straight line separates them. The grid is bent and stretched, but never torn.",
            "flow",
            {"shape": "spirals"},
        ),
        Example(
            "A limit of flows in 2D",
            "A continuous flow in the plane cannot take the disc out of the ring. The ring has to open somewhere, and points in the gap are misclassified: look for the narrow blue path on the left. Over 20 seeds the error was between 0.3 % and 3.3 %, never zero.",
            "flow",
        ),
        Example(
            "Augmented neural ODE",
            "With a third dimension the disc moves out of the plane and the ring stays closed. With 18 of 20 seeds none of 4000 test points was misclassified.",
            "flow",
            {"room": "more"},
        ),
        Example(
            "Residual network",
            "Every layer moves the points by a discrete step, so part of the plane can be folded, which a flow cannot do. This is not an advantage by itself: median error over 20 seeds 1.6 %, against 0.9 % with the neural ODE.",
            "jumps",
        ),
        Example(
            "Solver step too large",
            "This neural ODE was trained with a single large solver step, so it learned a jump instead of a flow. With that step the error is about 3 %, with an accurate solver about 27 %. The step size in training has to be small enough.",
            "flow",
            {"count": 1, "seed": 5},
        ),
    ),
    rules=False,
    own=True,
)  # fmt: skip
