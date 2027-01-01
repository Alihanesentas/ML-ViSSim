"""Models that learn where points come from, and then make new ones."""

from functools import partial

import numpy as np

from core.told import equation, inside, largest, line
from labs.lab import (
    Asked,
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    cells,
    dots,
    lines,
    nearest,
    number,
    of_desk,
    shown,
)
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
    if of_desk(s):
        x, held = of_desk(s).plane(), of_desk(s).held(s.data_seed)
        return x[~held][:LEARNED], x[held][:400]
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
        self.way = []  # what every layer did: how it went in, how much larger, how far, how it came out
        for k, part in enumerate(self.parts):
            told = part(halves[k % 2])
            size, move = told[:, :1].tanh() * 1.5, told[:, 1:]
            before = halves[1 - k % 2]
            halves[1 - k % 2] = before * size.exp() + move
            self.way.append([one.data[:, 0] for one in (before, size, move, halves[1 - k % 2])])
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

    def told(self, x, chance):
        """The first of these points on its way to the noise, and its log-likelihood."""
        z, layers, sizes = self.to_noise(x[:1])[0].data[0], [], []
        for k, (before, size, move, after) in enumerate(self.way, 1):
            names = {f"u_{k}": before[0], f"s_{k}": size[0], f"t_{k}": move[0]}
            layers.append(line(f"v_{k} = u_{k}*exp(s_{k}) + t_{k}", after[0], **names))
            sizes.append(line(f"s_{k}", size[0]))
        whole = [line(f"-z_{i}^2/2", -(v**2) / 2, **{f"z_{i}": v}) for i, v in enumerate(z, 1)]
        return [
            equation(f"Test point 1 through the {len(layers)} layers", layers),
            equation(
                "Its log-likelihood",
                whole,
                line("-log(2*pi)", -np.log(2 * np.pi)),
                sizes,
                total=("log p(x)", chance),
            ),
        ]


class Fixed:
    """The weights of some layers as they are now, for a question that comes later."""

    def __init__(self, layers):
        self.parts = [
            (w.data.copy(), b.data.copy()) for w, b in zip(*[iter(layers.weights)] * 2, strict=True)
        ]

    def through(self, x):
        """What every layer gets and gives for one row."""
        seen = [np.asarray(x, float)]
        for k, (w, b) in enumerate(self.parts):
            z = seen[-1] @ w + b
            seen.append(z if k == len(self.parts) - 1 else np.tanh(z))
        return seen

    def told(self, seen, out, name, lead, tag=""):
        """One output down to what goes in: neuron by neuron, layer by layer."""

        def neuron(k, j, name, lead):
            """Equations for neuron j behind layer k."""
            (w, b), before, last = self.parts[k], seen[k], k == len(self.parts) - 1
            rows, total = [], float(before @ w[:, j] + b[j])
            for i, v in enumerate(before):
                sign = f"h{tag}{k}_{i + 1}" if k else f"i{tag}_{i + 1}"
                weight = f"w{tag}{k + 1}_{i + 1}_{j + 1}"
                row = line(f"{weight}*{sign}", w[i, j] * v, **{weight: w[i, j], sign: v})
                rows.append((row, i, sign))
            # Every neuron before it can be opened as well, as long as this stays readable.
            strong = sorted(range(len(rows)), key=lambda i: -abs(rows[i][0]["value"]))[:OPEN]
            told = [
                inside(row, *neuron(k - 1, i, sign, f"Neuron {i + 1} of layer {k}"))
                if k and i in strong else row
                for row, i, sign in rows
            ]  # fmt: skip
            sum_ = name if last else f"z{tag}{k + 1}_{j + 1}"
            bias = line(f"b{tag}{k + 1}_{j + 1}", b[j])
            found = [equation(lead, told, bias, total=(sum_, total))]
            if not last:
                found.append(
                    equation("", line(f"{name} = tanh({sum_})", np.tanh(total), **{sum_: total}))
                )
            return found

        return neuron(len(self.parts) - 1, out, name, lead)


OPEN = 6  # so many neurons before another one can be opened


def _flowed(parts, x, u, v):
    """The density of a flow at a place: through every layer to the noise, and how each one stretches."""
    halves, stretch, rows, whole = [u, v], 0.0, [], []
    for k, part in enumerate(parts, 1):
        seen = part.through([halves[(k - 1) % 2]])
        first, move = seen[-1]
        size, before = 1.5 * np.tanh(first), halves[k % 2]
        after = before * np.exp(size) + move
        names = {f"u_{k}": before, f"s_{k}": size, f"t_{k}": move}
        rows.append(
            inside(
                line(f"v_{k} = u_{k}*exp(s_{k}) + t_{k}", after, **names),
                equation("", line(f"s_{k} = 1.5*tanh(a_{k})", size, **{f"a_{k}": first})),
                *part.told(seen, 0, f"a_{k}", f"Network of layer {k}, output 1", f"{k}n"),
                *part.told(seen, 1, f"t_{k}", f"Network of layer {k}, output 2", f"{k}n"),
            )
        )
        whole.append(line(f"s_{k}", size))
        halves[k % 2], stretch = after, stretch + size
    chance = -0.5 * (halves[0] ** 2 + halves[1] ** 2) - np.log(2 * np.pi) + stretch
    math = [
        equation(f"Through the {len(parts)} layers, one coordinate each", rows),
        equation(
            "Log-density: the standard normal at the end, and how much every layer stretches",
            *(line(f"-z_{i}^2/2", -(z**2) / 2, **{f"z_{i}": z}) for i, z in enumerate(halves, 1)),
            line("-log(2*pi)", -np.log(2 * np.pi)),
            whole,
            total=("l", chance),
        ),
        equation("Density here", line("p = exp(l)", np.exp(chance), l=chance)),
    ]
    layers = [lines([[(u, v), halves]], 0, width=1.6), dots([halves], 0, ring=True)]
    return Asked(_where(u, v), (u, v), math, [*layers, dots([(u, v)], "ink", size=1.3)])


def _where(u, v) -> str:
    return f"Place ({number(u)}, {number(v)})"


def flow(s):
    x, new = _data(s)
    rng = np.random.default_rng(s.seed)
    net, noise, grid = Flow(s.layers, s.neurons, rng), rng.normal(size=(250, 2)), _grid()
    adam, seen, cloud = (
        Adam(net.weights, s.rate),
        shown(s.steps, 45),
        dots(x, "soft", alpha=0.5, size=0.7),
    )
    over, fine = np.linspace(-2.5, 2.5, 11), np.linspace(-2.5, 2.5, 60)
    net_lines = np.concatenate(
        [
            [np.column_stack([np.full(60, v), fine]) for v in over],
            [np.column_stack([fine, np.full(60, v)]) for v in over],
        ]
    )
    for k in range(s.steps + 1):
        if k in seen:
            density = net.likely(grid).reshape(SIDE, SIDE)
            chances = net.likely(new)
            good, learned = float(chances.mean()), float(net.likely(x).mean())
            bent = net.from_noise(net_lines.reshape(-1, 2)).reshape(net_lines.shape)
            yield Frame(
                k,
                "The grid shows how the flow deforms the plane. Where the lines are dense, the density is high.",
                [
                    cells(np.exp((density - density.max()) / 2), BOX, smooth=True, alpha=0.55),
                    lines(np.clip(bent, -9, 9), "soft", alpha=0.3, width=0.8),
                    cloud,
                    dots(net.from_noise(noise), 1),
                ],
                [
                    (number(good), "log-likelihood of test points"),
                    (number(learned), "training points"),
                ],
                {"log-likelihood": {"test points": good, "training points": learned}},
                {
                    "Layers": str(s.layers),
                    "Weights": str(sum(w.data.size for w in net.weights)),
                    "Samples": "250",
                },
                BOX,
                [
                    *net.told(new, chances[0]),
                    equation(
                        "Mean over the test points",
                        line("L = S/N", good, S=chances.sum(), N=len(new)),
                    ),
                ],
                partial(_flowed, [Fixed(part) for part in net.parts], x),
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
        code = middle + (wide * 0.5).exp() * noise
        again = self.out(code)
        self.seen = [one.data[0] for one in (middle, wide, code, again)] + [noise[0], x[0]]
        missed = again - x
        drawn = (missed * missed).sum() * (0.5 / exact**2 / len(x))
        apart = (middle * middle + wide.exp() - wide - 1).sum() * (0.5 / len(x))
        return drawn, apart, middle.data


def _of_code(net, exact, drawn, apart):
    """The first point: its code, how it is drawn again, and what both cost."""
    middle, wide, code, again, noise, x = net.seen
    codes, far = [], []
    for i, (m, v, z, e) in enumerate(zip(middle, wide, code, noise, strict=True), 1):
        codes.append(
            line(
                f"z_{i} = m_{i} + exp(v_{i}/2)*ε_{i}", z, **{f"m_{i}": m, f"v_{i}": v, f"ε_{i}": e}
            )
        )
        far.append(
            line(
                f"(m_{i}^2 + exp(v_{i}) - v_{i} - 1)/2",
                (m * m + np.exp(v) - v - 1) / 2,
                **{f"m_{i}": m, f"v_{i}": v},
            )
        )
    missed = [
        line(
            f"(y_{i} - x_{i})^2/(2*σ^2)",
            (y - w) ** 2 / (2 * exact**2),
            **{f"y_{i}": y, f"x_{i}": w, "σ": exact},
        )
        for i, (y, w) in enumerate(zip(again, x, strict=True), 1)
    ]
    return [
        equation("Code of point 1", codes),
        equation("KL divergence of its code", far, total=("K_1", sum(one["value"] for one in far))),
        equation(
            "Its reconstruction error", missed, total=("R_1", sum(one["value"] for one in missed))
        ),
        equation(
            "Loss, mean over all points",
            line("R", drawn),
            line("K", apart),
            total=("L", drawn + apart),
        ),
    ]


def _decoded(into, out, x, again, u, v):
    """The training point next to a place: its code without noise, and how it is decoded."""
    i = nearest(x, u, v)
    seen = into.through(x[i])
    codes = len(seen[-1]) // 2
    back = out.through(seen[-1][:codes])
    math = []
    for c in range(codes):
        lead = f"Point {i + 1}: coordinate {c + 1} of the mean of its code"
        math += into.told(seen, c, f"m_{c + 1}", lead, "e")
    for c in range(2):
        math += out.told(back, c, f"y_{c + 1}", f"Decoded again, coordinate {c + 1}", "d")
    off = float(((back[-1] - x[i]) ** 2).sum())
    names = {"y_1": back[-1][0], "X_1": x[i, 0], "y_2": back[-1][1], "X_2": x[i, 1]}
    math.append(
        equation(
            "Squared distance to the point",
            line("d^2 = (y_1 - X_1)^2 + (y_2 - X_2)^2", off, **names),
        )
    )
    layers = [lines([[x[i], again[i]]], 0, width=2), dots([again[i]], 0, size=1.3)]
    return Asked(f"Point {i + 1}", tuple(x[i]), math, [*layers, dots([x[i]], "ink", ring=True)])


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
            math = _of_code(net, s.exact, float(drawn.data), float(apart.data))
            again = net.out(codes).data
            layers = [cloud, lines(np.stack([x, again], axis=1), "soft", alpha=0.3, width=0.8)]
            if s.codes == 1:
                way = net.out(np.linspace(-3, 3, 200)[:, None]).data
                layers.append(lines([way], 0, width=2))
            layers.append(dots(net.out(noise).data, 1))
            yield Frame(
                k,
                "Orange: samples decoded from noise. Thin lines connect each data point with its reconstruction.",
                layers,
                [
                    (number(float(drawn.data)), "reconstruction error"),
                    (number(float(apart.data)), "KL divergence of a code"),
                ],
                {
                    "loss per point (ELBO)": {
                        "reconstruction": float(drawn.data),
                        "code": float(apart.data),
                        "together": float(drawn.data + apart.data),
                    }
                },
                {
                    "Latent dimensions": str(s.codes),
                    "Weights": str(sum(w.data.size for w in net.weights)),
                },
                BOX,
                math,
                partial(_decoded, Fixed(net.into), Fixed(net.out), x, again),
            )
        if k < s.steps:
            drawn, apart, _ = net.loss(x, rng.normal(size=still.shape), s.exact)
            adam.step(drawn + apart, longest=20.0)


def _on_points(place, x, wide, chances, good):
    """The density at the first test point: what every known point adds to it."""
    rows, n, density = [], len(x), np.exp(chances[0])
    far = np.sqrt(((x - place) ** 2).sum(axis=1))
    for i, (d, part) in enumerate(
        zip(far, np.exp(-(far**2) / (2 * wide**2)) / (n * 2 * np.pi * wide**2), strict=True), 1
    ):
        rows.append(
            line(
                f"exp(-d_{i}^2/(2*h^2))/(2*pi*n*h^2)",
                part,
                **{
                    f"d_{i}": d,
                    "h": wide,
                    "n": n,
                },
            )
        )
    return [
        equation("Density at test point 1", largest(rows, 6, density), total=("p(x)", density)),
        equation(
            "Mean log-likelihood of the test points",
            line("L = S/N", good, S=chances.sum(), N=len(chances)),
        ),
    ]


def _summed(x, wide, u, v):
    """The kernel density at a place: what every point adds to it, from its distance."""
    n, far = len(x), ((x - (u, v)) ** 2).sum(axis=1)
    parts = np.exp(-far / (2 * wide**2)) / (2 * np.pi * n * wide**2)
    order, density = np.argsort(far, kind="stable"), float(parts.sum())
    rows = [
        inside(
            line(f"exp(-D_{i + 1}/(2*h^2))/(2*pi*n*h^2)", parts[i], **{f"D_{i + 1}": far[i]}, h=wide, n=n),
            equation(
                f"Squared distance to point {i + 1}",
                line(f"D_{i + 1} = (u - U_{i + 1})^2 + (v - V_{i + 1})^2", far[i], u=u, v=v,
                     **{f"U_{i + 1}": x[i, 0], f"V_{i + 1}": x[i, 1]}),
            ),
        )
        for i in sorted(order[:60])
    ]  # fmt: skip
    rest = n - len(rows)
    if rest:
        left = float(parts[order[60:]].sum())
        rows.append({"text": f"{rest} points farther away", "value": left, "words": True})
    math = [
        equation("Density here, sum over the points", rows, total=("p", density)),
        equation(
            "Its logarithm",
            line("l = log(p)", np.log(max(density, 1e-300)), p=max(density, 1e-300)),
        ),
    ]
    ways = lines([[(u, v), x[i]] for i in order[:12]], 0, width=1.2, alpha=0.8)
    return Asked(_where(u, v), (u, v), math, [ways, dots([(u, v)], "ink", size=1.3)])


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
        chances = likely(new, wide)
        good, left_out = float(chances.mean()), float(likely(x, wide, own=True).mean())
        yield Frame(
            k,
            f"A Gaussian with width {number(wide)} on every point. Samples are drawn from the sum.",
            [
                cells(np.exp((density - density.max()) / 2), BOX, smooth=True, alpha=0.55),
                cloud,
                dots(x[who] + wide * noise, 1),
            ],
            [
                (number(good), "log-likelihood of test points"),
                (number(left_out), "leave-one-out, training points"),
            ],
            {"log-likelihood": {"test points": good, "leave-one-out": left_out}},
            {"Bandwidth": number(wide)},
            BOX,
            _on_points(new[0], x, wide, chances, good),
            partial(_summed, x, float(wide)),
        )


RATE = Dial("rate", "Learning rate", 0.01, 0.0005, 0.1, fine=True)
SEED = Dial("seed", "Seed of the method", 0, 0, 99, whole=True)

MAKING = Lab(
    "Normalizing flow, VAE and KDE",
    "Gray: training points. Each model estimates their distribution and generates new samples (orange) from random noise.",
    {
        "flow": Method(
            "Normalizing flow",
            "A chain of invertible layers maps a Gaussian to the data. Because every layer is invertible, the density is known exactly.",
            flow,
            (
                Dial("layers", "Layers", 8, 2, 12, whole=True),
                Dial("neurons", "Neurons per layer", 16, 4, 32, whole=True),
                RATE,
                Dial("steps", "Steps", 300, 10, 600, whole=True),
                SEED,
            ),
            asks="any place: the density of the flow there",
        ),
        "vae": Method(
            "Variational autoencoder",
            "Encodes every point as a Gaussian in latent space and decodes it. The codes are kept close to a standard normal, so that random codes can be decoded too.",
            vae,
            (
                Dial("codes", "Latent dimensions", 2, 1, 4, whole=True),
                Dial("exact", "Reconstruction width σ", 0.15, 0.05, 1, fine=True),
                Dial("neurons", "Neurons per layer", 24, 4, 48, whole=True),
                RATE,
                Dial("steps", "Steps", 800, 10, 1500, whole=True),
                SEED,
            ),
            asks="a training point: its code and its reconstruction",
        ),
        "kernels": Method(
            "Kernel density",
            "No training: a Gaussian on every point. If the bandwidth is too small it only reproduces the points, if it is too large the shape is lost.",
            kernels,
            (Dial("narrowest", "Initial bandwidth", 0.03, 0.01, 0.5, fine=True), SEED),
            asks="any place: the density there",
        ),
    },
    (
        Choice(
            "shape",
            "Data",
            {"moons": "Two moons", "ring": "Ring", "blobs": "Four blobs", "spiral": "Spiral"},
        ),
        Dial("data_seed", "Seed of the points", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Normalizing flow on two moons",
            "The grid starts out straight. The flow contracts it where the points are.",
            "flow",
        ),
        Example(
            "A flow cannot tear",
            "Four separate blobs from one Gaussian: thin bridges remain, because a continuous invertible map can stretch the plane but not cut it.",
            "flow",
            {"shape": "blobs"},
        ),
        Example(
            "One latent dimension",
            "With a one-dimensional code, everything the decoder can generate lies on one curve, drawn in blue.",
            "vae",
            {"codes": 1, "shape": "spiral"},
        ),
        Example(
            "Choosing the bandwidth",
            "The best bandwidth is where the log-likelihood of the test points is highest.",
            "kernels",
        ),
    ),
    own=True,
)
