"""Models that learn where points come from, and then make new ones."""

import numpy as np

from labs.lab import Choice, Dial, Example, Frame, Lab, Method, cells, dots, lines, number, shown
from labs.slopes import Adam, Layers, Value, joined

R = 2.2
BOX = (-R, -R, R, R)
SIDE = 45
LEARNED = 500


def shape(name: str, rows: int, rng) -> np.ndarray:
    turn = 2 * np.pi * rng.random(rows)
    if name == "ring":
        x = 1.3 * np.column_stack([np.cos(turn), np.sin(turn)])
    elif name == "moons":
        up = rng.random(rows) < 0.5
        half = turn / 2
        x = (
            np.column_stack(
                [
                    np.where(up, np.cos(half), 1 - np.cos(half)) - 0.5,
                    np.where(up, np.sin(half), 0.5 - np.sin(half)) - 0.25,
                ]
            )
            * 1.2
        )
    elif name == "blobs":
        corner = rng.integers(0, 4, rows)
        x = np.column_stack(
            [np.array([-1.0, 1.0, 1.0, -1.0])[corner], np.array([-1.0, -1.0, 1.0, 1.0])[corner]]
        )
    else:
        length = np.sqrt(rng.random(rows))
        x = (
            1.6
            * length[:, None]
            * np.column_stack([np.cos(3 * np.pi * length), np.sin(3 * np.pi * length)])
        )
    return x + 0.12 * rng.normal(size=(rows, 2))


def _data(s):
    rng = np.random.default_rng(s.data_seed)
    return shape(s.shape, LEARNED, rng), shape(s.shape, 400, rng)


def _grid():
    line = np.linspace(-R, R, SIDE)
    a, b = np.meshgrid(line, line[::-1])
    return np.column_stack([a.ravel(), b.ravel()])


def normal(z) -> np.ndarray:
    """The logarithm of the density of the standard normal distribution."""
    return -0.5 * (z**2).sum(axis=1) - np.log(2 * np.pi)


class Flow:
    """Steps that can all be undone: each moves one direction by what the other one says."""

    def __init__(self, layers, size, rng):
        self.parts = [Layers((1, size, 2), rng, last=0.1) for _ in range(layers)]
        self.weights = [w for part in self.parts for w in part.weights]

    def to_noise(self, x):
        """Where every point comes from, and how much the plane is stretched there."""
        halves, stretch = [Value(x[:, :1]), Value(x[:, 1:])], Value(np.zeros(len(x)))
        for k, part in enumerate(self.parts):
            told = part(halves[k % 2])
            size, move = told[:, :1].tanh() * 1.5, told[:, 1:]
            halves[1 - k % 2] = halves[1 - k % 2] * size.exp() + move
            stretch = stretch + size.sum(axis=1)
        return joined(halves), stretch

    def from_noise(self, z, layers=None):
        """The way back, over all layers or only the last `layers` of them."""
        halves = [z[:, :1].copy(), z[:, 1:].copy()]
        ways = list(enumerate(self.parts))[::-1]
        for k, part in ways[:layers]:
            told = part(halves[k % 2]).data
            halves[1 - k % 2] = (halves[1 - k % 2] - told[:, 1:]) * np.exp(
                -1.5 * np.tanh(told[:, :1])
            )
        return np.column_stack(halves)

    def likely(self, x) -> np.ndarray:
        z, stretch = self.to_noise(x)
        return normal(z.data) + stretch.data


def flow(s):
    x, new = _data(s)
    rng = np.random.default_rng(s.seed)
    net, noise, grid = Flow(s.layers, s.neurons, rng), rng.normal(size=(250, 2)), _grid()
    adam, seen, cloud = (
        Adam(net.weights, s.rate),
        shown(s.steps, 45),
        dots(x, "soft", alpha=0.5, size=0.7),
    )
    line, fine = np.linspace(-2.5, 2.5, 11), np.linspace(-2.5, 2.5, 60)
    net_lines = np.concatenate(
        [
            [np.column_stack([np.full(60, v), fine]) for v in line],
            [np.column_stack([fine, np.full(60, v)]) for v in line],
        ]
    )
    for k in range(s.steps + 1):
        if k in seen:
            density = net.likely(grid).reshape(SIDE, SIDE)
            good, learned = float(net.likely(new).mean()), float(net.likely(x).mean())
            bent = net.from_noise(net_lines.reshape(-1, 2)).reshape(net_lines.shape)
            yield Frame(
                k,
                "The lines are a straight net that the flow has bent. Where they lie close together, points are likely.",
                [
                    cells(np.exp((density - density.max()) / 2), BOX, smooth=True, alpha=0.55),
                    lines(np.clip(bent, -9, 9), "soft", alpha=0.3, width=0.8),
                    cloud,
                    dots(net.from_noise(noise), 1),
                ],
                [
                    (number(good), "log-likelihood of new points"),
                    (number(learned), "of the learned points"),
                ],
                {"log-likelihood": {"new points": good, "learned points": learned}},
                {
                    "Layers": str(s.layers),
                    "Weights": str(sum(w.data.size for w in net.weights)),
                    "Points made": "250",
                },
                BOX,
            )
        if k < s.steps:
            z, stretch = net.to_noise(x)
            adam.step((z * z).sum() * (0.5 / len(x)) - stretch.mean(), longest=5.0)


class Coder:
    """A variational autoencoder for points on the plane."""

    def __init__(self, codes, size, rng):
        self.codes = codes
        self.into, self.out = (
            Layers((2, size, size, 2 * codes), rng),
            Layers((codes, size, size, 2), rng),
        )
        self.weights = self.into.weights + self.out.weights

    def loss(self, x, noise, exact):
        """What is lost when a point is drawn again, and how far its code is from pure noise."""
        told = self.into(x)
        middle, wide = told[:, : self.codes], told[:, self.codes :].tanh() * 4
        again = self.out(middle + (wide * 0.5).exp() * noise)
        missed = again - x
        drawn = (missed * missed).sum() * (0.5 / exact**2 / len(x))
        apart = (middle * middle + wide.exp() - wide - 1).sum() * (0.5 / len(x))
        return drawn, apart, middle.data


def vae(s):
    x, _ = _data(s)
    rng = np.random.default_rng(s.seed)
    net, noise = Coder(s.codes, s.neurons, rng), rng.normal(size=(250, s.codes))
    adam, seen, cloud = (
        Adam(net.weights, s.rate),
        shown(s.steps, 60),
        dots(x, "soft", alpha=0.6, size=0.7),
    )
    still = np.zeros((len(x), s.codes))
    for k in range(s.steps + 1):
        if k in seen:
            drawn, apart, codes = net.loss(x, rng.normal(size=still.shape), s.exact)
            again = net.out(codes).data
            layers = [cloud, lines(np.stack([x, again], axis=1), "soft", alpha=0.3, width=0.8)]
            if s.codes == 1:
                way = net.out(np.linspace(-3, 3, 200)[:, None]).data
                layers.append(lines([way], 0, width=2))
            layers.append(dots(net.out(noise).data, 1))
            yield Frame(
                k,
                "Orange points are made from pure noise. A thin line leads from each real point to how the network draws it again.",
                layers,
                [
                    (number(float(drawn.data)), "lost when drawn again"),
                    (number(float(apart.data)), "told by a code (KL)"),
                ],
                {
                    "loss of a point": {
                        "drawn again": float(drawn.data),
                        "code": float(apart.data),
                        "together": float(drawn.data + apart.data),
                    }
                },
                {
                    "Numbers in a code": str(s.codes),
                    "Weights": str(sum(w.data.size for w in net.weights)),
                },
                BOX,
            )
        if k < s.steps:
            drawn, apart, _ = net.loss(x, rng.normal(size=still.shape), s.exact)
            adam.step(drawn + apart, longest=20.0)


def kernels(s):
    """Kernel density: a small cloud on every point. Its width grows from step to step."""
    x, new = _data(s)
    rng, grid = np.random.default_rng(s.seed), _grid()
    who, noise, cloud = (
        rng.integers(0, len(x), 250),
        rng.normal(size=(250, 2)),
        dots(x, "soft", alpha=0.5, size=0.7),
    )

    def likely(places, wide, own=False):
        far = ((places[:, None] - x[None]) ** 2).sum(axis=2) / (2 * wide**2)
        if own:  # a point must not explain itself
            np.fill_diagonal(far, np.inf)
        low = far.min(axis=1, keepdims=True)
        count = len(x) - own
        return (
            np.log(np.exp(low - far).sum(axis=1) / count) - low[:, 0] - np.log(2 * np.pi * wide**2)
        )

    for k, wide in enumerate(np.geomspace(s.narrowest, 1.0, 40)):
        density = likely(grid, wide).reshape(SIDE, SIDE)
        good, left_out = float(likely(new, wide).mean()), float(likely(x, wide, own=True).mean())
        yield Frame(
            k,
            f"Every point is a small cloud with a width of {number(wide)}. New points are drawn from their sum.",
            [
                cells(np.exp((density - density.max()) / 2), BOX, smooth=True, alpha=0.55),
                cloud,
                dots(x[who] + wide * noise, 1),
            ],
            [
                (number(good), "log-likelihood of new points"),
                (number(left_out), "each point from the others"),
            ],
            {"log-likelihood": {"new points": good, "each point from the others": left_out}},
            {"Width": number(wide)},
            BOX,
        )


RATE = Dial("rate", "Learning rate", 0.01, 0.0005, 0.1, fine=True)
SEED = Dial("seed", "Seed of the method", 0, 0, 99, whole=True)

MAKING = Lab(
    "Where points come from",
    "Gray points are given. A model learns what they have in common and makes new ones, in orange, out of pure noise.",
    {
        "flow": Method(
            "Normalizing flow",
            "Bends the plane, step by step, until simple noise has the shape of the points. Every step can be undone, so the chance of each place is known exactly.",
            flow,
            (
                Dial("layers", "Layers", 8, 2, 12, whole=True),
                Dial("neurons", "Neurons in a layer", 16, 4, 32, whole=True),
                RATE,
                Dial("steps", "Steps", 300, 10, 600, whole=True),
                SEED,
            ),
        ),
        "vae": Method(
            "Variational autoencoder",
            "Turns every point into a blurred code and draws it again from that. The codes are kept close to pure noise, so noise can be drawn as well.",
            vae,
            (
                Dial("codes", "Numbers in a code", 2, 1, 4, whole=True),
                Dial("exact", "Width it may be off", 0.15, 0.05, 1, fine=True),
                Dial("neurons", "Neurons in a layer", 24, 4, 48, whole=True),
                RATE,
                Dial("steps", "Steps", 800, 10, 1500, whole=True),
                SEED,
            ),
        ),
        "kernels": Method(
            "Kernel density",
            "Learns nothing: it puts a small cloud on every point. Too narrow, and it only repeats the points; too wide, and the shape is lost.",
            kernels,
            (Dial("narrowest", "Width at the beginning", 0.03, 0.01, 0.5, fine=True), SEED),
        ),
    },
    (
        Choice(
            "shape",
            "Shape",
            {"moons": "Two moons", "ring": "Ring", "blobs": "Four blobs", "spiral": "Spiral"},
        ),
        Dial("data_seed", "Seed of the points", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Bend a net into two moons",
            "The net begins straight. The flow pulls it together where the points are.",
            "flow",
        ),
        Example(
            "A flow cannot tear",
            "Four blobs from one piece of noise: thin bridges stay between them, for a flow can stretch the plane but not cut it.",
            "flow",
            {"shape": "blobs"},
        ),
        Example(
            "One number is a line",
            "With one number in a code, all that can be made lies on one bent line, the blue one.",
            "vae",
            {"codes": 1, "shape": "spiral"},
        ),
        Example(
            "Neither too narrow nor too wide",
            "The best width is where points that were not learned are most likely.",
            "kernels",
        ),
    ),
)
