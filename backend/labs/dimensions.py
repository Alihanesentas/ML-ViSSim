"""Points with many numbers each, laid out on a plane."""

import numpy as np

from labs.lab import Choice, Dial, Example, Frame, Lab, Method, dots, lines, number, percent, shown

BOX = (-1.15, -1.15, 1.15, 1.15)
KEPT = 10  # neighbours for the measure
KINDS = {
    "blobs": "Five groups in ten directions",
    "roll": "A rolled-up sheet",
    "rings": "Two rings through each other",
    "steps": "Groups of groups",
}


def make(s):
    """The points and their colours: a group for each, or a place along the sheet."""
    rng = np.random.default_rng(s.data_seed)
    n = s.rows
    if s.kind == "blobs":
        group = np.arange(n) % 5
        x = rng.normal(size=(5, 10))[group] * 1.6 + rng.normal(size=(n, 10)) * 0.5
        color = {"color": group}
    elif s.kind == "steps":
        group = np.arange(n) % 6
        large, small = rng.normal(size=(2, 8)) * 3, rng.normal(size=(6, 8)) * 0.9
        x = large[group % 2] + small[group] + rng.normal(size=(n, 8)) * 0.35
        color = {"color": group}
    elif s.kind == "roll":
        turn = 1.5 * np.pi * (1 + 2 * np.sort(rng.random(n)))
        x = np.column_stack([turn * np.cos(turn), 21 * rng.random(n), turn * np.sin(turn)]) / 7
        color = {"shade": (turn - turn.min()) / np.ptp(turn)}
    else:
        group, angle = np.arange(n) % 2, 2 * np.pi * rng.random(n)
        flat, zero = np.stack([np.cos(angle), np.sin(angle)]), np.zeros(n)
        first, second = np.array([flat[0], flat[1], zero]), np.array([flat[0] + 1, zero, flat[1]])
        x = np.where(group == 0, first, second).T
        color = {"color": group}
    x = x + s.noise * rng.normal(size=x.shape)
    return x - x.mean(axis=0), color


def squares(x) -> np.ndarray:
    """The squared distance between all points."""
    size = (x**2).sum(axis=1)
    far = np.maximum(size[:, None] + size - 2 * x @ x.T, 0)
    np.fill_diagonal(far, 0)
    return far


def nearest(x) -> np.ndarray:
    """For every pair of points whether the second is one of the nearest to the first."""
    far = squares(x)
    np.fill_diagonal(far, np.inf)
    near = np.zeros(far.shape, dtype=bool)
    order = np.argsort(far, axis=1, kind="stable")[:, :KEPT]
    near[np.arange(len(x))[:, None], order] = True
    return near


class _Map:
    """Turns places on the plane into frames, all measured in the same way."""

    def __init__(self, s):
        self.x, self.color = make(s)
        self.near = nearest(self.x)

    def kept(self, places) -> float:
        return float((self.near & nearest(places)).sum() / self.near.sum())

    def frame(self, step, say, places, score, marks=None, facts=None, under=()):
        places = places - places.mean(axis=0)
        wide = np.abs(places).max() or 1.0
        kept = self.kept(places)
        return Frame(
            step,
            say,
            [*(layer(wide) for layer in under), dots(places / wide, **self.color)],
            [(percent(kept), "of the neighbours kept"), score],
            {"neighbours kept in %": 100 * kept, **(marks or {})},
            {
                "Numbers for each point": str(self.x.shape[1]),
                "Points": str(len(self.x)),
                "Width of the picture": number(2 * wide),
                **(facts or {}),
            },
            BOX,
        )


def upright(ways) -> np.ndarray:
    """The same directions, each with its largest number above zero."""
    return ways * np.sign(ways[np.abs(ways).argmax(axis=0), range(ways.shape[1])])


def main_directions(x) -> np.ndarray:
    return upright(np.linalg.svd(x, full_matrices=False)[2][:2].T)


def widest(s):
    """PCA: turns two directions until the points are spread out as widely as they can be."""
    m = _Map(s)
    x, spread = m.x, m.x.T @ m.x / len(m.x)
    ways = np.linalg.qr(np.random.default_rng(s.seed).normal(size=(x.shape[1], 2)))[0]
    whole, before = np.trace(spread), None
    for k in range(201):
        held = float(np.trace(ways.T @ spread @ ways) / whole)
        done = k == 200 or (before is not None and held - before < 1e-9)
        if done:
            # Within the plane that was found, the widest direction comes first.
            size, turn = np.linalg.eigh(ways.T @ spread @ ways)
            ways = upright(ways @ turn[:, ::-1])
        say = (
            "Done: no other two directions show more of the spread."
            if done
            else "Each step pulls both directions to where the points are widest."
            if k
            else "Two directions by chance."
        )
        yield m.frame(
            k,
            say,
            x @ ways,
            (percent(held), "of the spread shown"),
            {"spread shown in %": 100 * held},
        )
        if done:
            return
        before, ways = held, np.linalg.qr(spread @ ways)[0]


def closeness(x, perplexity) -> np.ndarray:
    """t-SNE's chances that two points are neighbours. Every point gets a width of its own."""
    far, n = squares(x), len(x)
    low, high, sharp = np.zeros(n), np.full(n, np.inf), np.ones(n) / max(far.mean(), 1e-12)
    wanted, own = np.log(min(perplexity, (n - 1) / 1.5)), np.eye(n, dtype=bool)
    near = far - np.where(own, np.inf, far).min(axis=1, keepdims=True)
    for _ in range(100):
        p = np.where(own, 0, np.exp(-np.maximum(near, 0) * sharp[:, None]))
        p /= p.sum(axis=1, keepdims=True)
        entropy = -(p * np.log(np.maximum(p, 1e-300))).sum(axis=1)
        if np.abs(entropy - wanted).max() < 1e-6:
            break
        wide = entropy > wanted
        low, high = np.where(wide, sharp, low), np.where(wide, high, sharp)
        sharp = np.where(np.isinf(high), sharp * 2, (low + high) / 2)
    return np.maximum((p + p.T) / (2 * n), 1e-12)


def begin(x) -> np.ndarray:
    """A small picture along the two main directions."""
    places = x @ main_directions(x)
    return places / places[:, 0].std() * 1e-4


def repel(x, perplexity, steps):
    """t-SNE from a small picture on: after every step the places, and how near all pairs are."""
    p, y = closeness(x, perplexity), begin(x)
    n, speed, gain, early = len(y), np.zeros_like(y), np.ones_like(y), steps // 4
    rate = max(n / 12 / 4, 50)
    for k in range(steps + 1):
        near = 1 / (1 + squares(y))
        np.fill_diagonal(near, 0)
        q = np.maximum(near / near.sum(), 1e-12)
        yield y, p, q
        force = ((12 if k < early else 1) * p - q) * near
        slope = 4 * (force.sum(axis=1)[:, None] * y - force @ y)
        gain = np.maximum(np.where(slope * speed < 0, gain + 0.2, gain * 0.8), 0.01)
        speed = (0.5 if k < early else 0.8) * speed - rate * gain * slope
        y = y + speed


def neighbours_first(s):
    """t-SNE: points that are likely neighbours pull at each other, all others push."""
    m, seen = _Map(s), shown(s.steps, 90)
    for k, (y, p, q) in enumerate(repel(m.x, s.perplexity, s.steps)):
        if k in seen:
            loss = float((p * np.log(p / q)).sum())
            say = (
                "Neighbours pull twelve times as strongly at first, so that groups can find together."
                if k < s.steps // 4
                else "Now they pull with their true strength, and the groups open."
            )
            yield m.frame(
                k, say, y, (number(loss), "disagreement (KL)"), {"disagreement (KL)": loss}
            )


def ties(x, neighbours) -> np.ndarray:
    """UMAP's net: how surely two points are tied, from 0 to 1."""
    far, n = np.sqrt(squares(x)), len(x)
    k = min(neighbours, n - 1)
    order = np.argsort(np.where(np.eye(n, dtype=bool), np.inf, far), axis=1, kind="stable")[:, :k]
    d = np.take_along_axis(far, order, axis=1)
    over = d - d[:, :1]
    low, high = np.full(n, 1e-9), np.full(n, 1e3 * max(over.max(), 1e-9))
    for _ in range(80):  # the width at which the ties of a point add up to log2(k)
        wide = np.sqrt(low * high)
        much = np.exp(-over / wide[:, None]).sum(axis=1) > np.log2(k)
        low, high = np.where(much, low, wide), np.where(much, wide, high)
    one = np.zeros((n, n))
    np.put_along_axis(one, order, np.exp(-over / wide[:, None]), axis=1)
    return one + one.T - one * one.T


def fall(least) -> tuple[float, float]:
    """a and b of 1 / (1 + a d^2b), as near as possible to: tied up to `least`, then falling."""
    d = np.linspace(0, 3, 300)
    wish = np.where(d <= least, 1, np.exp(-(d - least)))
    a, b, wide = 1.5, 1.0, 1.0
    for _ in range(12):
        many_a, many_b = np.meshgrid(
            a * np.exp(np.linspace(-wide, wide, 21)), b * np.exp(np.linspace(-wide, wide, 21) / 2)
        )
        errors = ((1 / (1 + many_a[..., None] * d ** (2 * many_b[..., None])) - wish) ** 2).sum(
            axis=-1
        )
        best = np.unravel_index(errors.argmin(), errors.shape)
        a, b, wide = float(many_a[best]), float(many_b[best]), wide / 2
    return a, b


def settle(tied, y, a, b, steps):
    """UMAP's search for places: yields them before every step and at the end, with their nearness.

    `push` is how hard each pair is pushed apart. A point is pushed by as much as it is pulled, as
    when five others are drawn for every tie.
    """
    n, first, second = len(y), np.zeros_like(y), np.zeros_like(y)
    push = 5 * tied.sum() / (n * n)
    for k in range(steps + 1):
        far = squares(y) + 1e-3
        near = 1 / (1 + a * far**b)
        yield k, y, near, push
        if k == steps:
            return
        pull = tied * b * a * far ** (b - 1) * near - push * (1 - tied) * b * near / far
        np.fill_diagonal(pull, 0)
        slope = 4 * (pull.sum(axis=1)[:, None] * y - pull @ y) / n
        # Adam, so that the width of the picture does not decide how fast it goes.
        first, second = 0.9 * first + 0.1 * slope, 0.99 * second + 0.01 * slope**2
        rate = 0.3 * (1 - k / steps)
        y = y - rate * (first / (1 - 0.9 ** (k + 1))) / (
            np.sqrt(second / (1 - 0.99 ** (k + 1))) + 1e-9
        )


def net_first(s):
    """UMAP, with the push of every pair instead of a few that are drawn by lot."""
    m = _Map(s)
    tied, (a, b) = ties(m.x, s.neighbours), fall(s.least)
    n, seen, (i, j) = len(m.x), shown(s.steps, 90), np.nonzero(np.triu(tied > 0.3))
    for k, y, near, push in settle(tied, begin(m.x) * 1e5, a, b, s.steps):
        if k not in seen:
            continue
        real = np.clip(near, 1e-9, 1 - 1e-9)
        loss = (
            -(tied * np.log(real) + push * (1 - tied) * np.log(1 - real))[
                ~np.eye(n, dtype=bool)
            ].sum()
            / n
        )
        y_now = y - y.mean(axis=0)
        yield m.frame(
            k,
            "Tied points pull at each other, all others push each other away.",
            y,
            (number(loss), "disagreement for a point"),
            {"disagreement for a point": float(loss)},
            {"Ties": str(np.count_nonzero(np.triu(tied)))},
            [
                lambda wide, y=y_now: lines(
                    np.stack([y[i], y[j]], axis=1) / wide, "soft", alpha=0.18, width=0.8
                )
            ],
        )


def net_of_neurons(s):
    """A self-organizing map: a net of neurons is laid over the points and pulled into shape."""
    m = _Map(s)
    x, side, rng = m.x, s.side, np.random.default_rng(s.seed)
    place = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), axis=-1).reshape(
        -1, 2
    )
    ways = main_directions(x)
    spread = (x @ ways).std(axis=0)
    neurons = (place / max(side - 1, 1) * 2 - 1) * spread @ ways.T
    ties = [
        (a, b) for a in range(side**2) for b in range(a) if np.abs(place[a] - place[b]).sum() == 1
    ]
    a, b = np.array(ties).T
    far, seen = squares(place.astype(float)), shown(s.steps, 80)
    apart = 0.8 * rng.random((len(x), 2)) - 0.4  # points of one neuron lie around it
    for k in range(s.steps + 1):
        gaps = ((x[:, None] - neurons[None]) ** 2).sum(axis=2)
        winner = gaps.argmin(axis=1)
        wide = max(side / 2, 0.5) * (0.4 / max(side / 2, 0.5)) ** (k / s.steps)
        if k in seen:
            error = float(np.sqrt(gaps.min(axis=1)).mean())
            flat = place[winner] + apart
            wide_map = np.abs(flat - flat.mean(axis=0)).max()
            grid = (np.stack([place[a], place[b]], axis=1) - flat.mean(axis=0)) / wide_map
            # The brighter a tie, the more alike its two neurons.
            unlike = np.sqrt(((neurons[a] - neurons[b]) ** 2).sum(axis=1))
            near = unlike <= np.median(unlike)
            yield m.frame(
                k,
                f"Every neuron moves to the points that chose it or a neuron nearby, up to {number(wide)} ties away.",
                flat,
                (number(error), "from a point to its neuron"),
                {"from a point to its neuron": error},
                {"Neurons": str(side**2), "Neurons with points": str(len(np.unique(winner)))},
                [
                    lambda _, g=grid, near=near: lines(g[near], "ink", alpha=0.45, width=1.6),
                    lambda _, g=grid, near=near: lines(g[~near], "soft", alpha=0.25, width=0.8),
                ],
            )
        if k == s.steps:
            return
        neurons = pulled(neurons, x, far[winner], wide)


def pulled(neurons, x, far, wide):
    """The net after one step: each neuron at the mean of the points, the near ones count more.

    `far` holds the squared distance in the net from the neuron of each point to every neuron.
    """
    pull = np.exp(-far / (2 * wide**2))
    total = pull.sum(axis=0)
    heard = total > 0  # a neuron that hears of no point at all stays where it is
    return np.where(heard[:, None], pull.T @ x / np.where(heard, total, 1)[:, None], neurons)


def through_two(s):
    """An autoencoder: a network that must send everything through two neurons."""
    m = _Map(s)
    x = m.x / m.x.std()
    rng, sizes = np.random.default_rng(s.seed), (x.shape[1], s.neurons, 2, s.neurons, x.shape[1])
    net = Net(sizes, rng)
    best = np.linalg.svd(x, compute_uv=False)[2:]
    flat = float((best**2).sum() / x.size)  # what the best flat plane loses
    seen = shown(s.steps, 80)
    for k in range(s.steps + 1):
        loss, codes, slopes = net.look(x)
        if k in seen:
            yield m.frame(
                k,
                "Both inner neurons are the two directions of the picture. The rest of the network must draw every point again from them.",
                codes,
                (number(loss), "lost on the way"),
                {"lost on the way": {"this network": loss, "the best flat plane": flat}},
                {"Weights": str(sum(w.size + b.size for w, b in net.layers))},
            )
        if k < s.steps:
            net.step(slopes, s.rate)


class Net:
    """Layers with tanh, straight at the middle and at the end. It learns with Adam."""

    def __init__(self, sizes, rng):
        self.layers = [
            [rng.normal(size=(a, b)) / np.sqrt(a), np.zeros(b)]
            for a, b in zip(sizes, sizes[1:], strict=False)
        ]
        self.straight = (len(self.layers) // 2 - 1, len(self.layers) - 1)
        self.kept = [[[np.zeros_like(p), np.zeros_like(p)] for p in layer] for layer in self.layers]
        self.count = 0

    def look(self, x):
        """The loss, the numbers in the middle, and the slope for every weight."""
        values = [x]
        for at, (weight, shift) in enumerate(self.layers):
            z = values[-1] @ weight + shift
            values.append(z if at in self.straight else np.tanh(z))
        error = values[-1] - x
        back, slopes = 2 * error / x.size, []
        for at in reversed(range(len(self.layers))):
            if at not in self.straight:
                back = back * (1 - values[at + 1] ** 2)
            slopes.append((values[at].T @ back, back.sum(axis=0)))
            back = back @ self.layers[at][0].T
        return float((error**2).mean()), values[self.straight[0] + 1], slopes[::-1]

    def step(self, slopes, rate):
        self.count += 1
        for layer, kept, slope in zip(self.layers, self.kept, slopes, strict=True):
            for i, g in enumerate(slope):
                first, second = kept[i]
                first += 0.1 * (g - first)
                second += 0.001 * (g * g - second)
                size = np.sqrt(second / (1 - 0.999**self.count)) + 1e-8
                layer[i] = layer[i] - rate * first / (1 - 0.9**self.count) / size


STEPS = Dial("steps", "Steps", 500, 20, 1000, whole=True)
SEED = Dial("seed", "Seed of the method", 0, 0, 99, whole=True)

DIMENSIONS = Lab(
    "Many directions to two",
    "Every point has three to ten numbers. Five methods look for a flat picture in which near points stay near.",
    {
        "tsne": Method(
            "t-SNE",
            "Asks which points are likely neighbours, and moves them on the plane until the same ones are. Distances between groups mean little.",
            neighbours_first,
            (Dial("perplexity", "Neighbours to care about", 20, 2, 60, fine=True), STEPS),
        ),
        "umap": Method(
            "UMAP",
            "Ties every point to its nearest ones, then lets ties pull and all others push. Here every pair is calculated, where the usual program draws some by lot.",
            net_first,
            (
                Dial("neighbours", "Neighbours of a point", 12, 2, 50, whole=True),
                Dial("least", "Least distance", 0.1, 0, 1),
                Dial("steps", "Steps", 300, 20, 600, whole=True),
            ),
        ),
        "pca": Method(
            "PCA",
            "Looks at the points from the side on which they are spread most widely. A straight view: nothing is bent.",
            widest,
            (SEED,),
        ),
        "som": Method(
            "Self-organizing map",
            "A net of neurons is pulled over the points. A point lies at the neuron that is most like it. Strong ties join neurons that are alike.",
            net_of_neurons,
            (
                Dial("side", "Neurons on each side", 9, 2, 14, whole=True),
                Dial("steps", "Steps", 60, 5, 200, whole=True),
                SEED,
            ),
        ),
        "auto": Method(
            "Autoencoder",
            "A network must give back what it gets, though only two neurons are left in its middle. Their values are the picture.",
            through_two,
            (
                Dial("neurons", "Neurons before and after", 24, 2, 48, whole=True),
                Dial("rate", "Learning rate", 0.01, 0.0001, 0.1, fine=True),
                Dial("steps", "Steps", 1000, 20, 2000, whole=True),
                SEED,
            ),
        ),
    },
    (
        Choice("kind", "Points", KINDS),
        Dial("rows", "How many", 200, 30, 250, whole=True),
        Dial("noise", "Noise", 0.05, 0, 0.5),
        Dial("data_seed", "Seed of the points", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Unroll a sheet",
            "The sheet is rolled up in three directions. t-SNE keeps the neighbours along it, though it may tear it.",
            "tsne",
            {"kind": "roll", "noise": 0.02},
        ),
        Example(
            "Only looked at from the side",
            "PCA cannot bend anything. It sees the roll from its end, with all its layers next to each other.",
            "pca",
            {"kind": "roll", "noise": 0.02},
        ),
        Example(
            "Two rings, unlinked",
            "In three directions the rings go through each other. On the plane they have to come apart, or be cut.",
            "umap",
            {"kind": "rings", "noise": 0.02},
        ),
        Example(
            "Far too few neighbours",
            "With two neighbours to care about, t-SNE tears the five groups into crumbs that do not exist.",
            "tsne",
            {"perplexity": 2},
        ),
        Example(
            "Through two neurons",
            "At first the network only finds a flat view. Later its loss goes below what the best flat plane can reach, for it can bend.",
            "auto",
            {"kind": "roll", "noise": 0.02},
        ),
    ),
)
