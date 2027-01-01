"""Points with many numbers each, laid out on a plane."""

import numpy as np

from core.told import equation, inside, largest, line, note, terms
from labs.lab import (
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    dots,
    lines,
    number,
    of_desk,
    percent,
    shown,
)
from services.data.given import spread

BOX = (-1.15, -1.15, 1.15, 1.15)
KEPT = 10  # neighbours for the measure
MOST_GIVEN = 500  # rows of a table
KINDS = {
    "blobs": "Five clusters in 10D",
    "roll": "Swiss roll (3D)",
    "rings": "Two linked rings (3D)",
    "steps": "Nested clusters",
}


def make(s):
    """The points and their colours: a group for each, or a place along the sheet."""
    if of_desk(s):
        some = spread(len(of_desk(s).rows), MOST_GIVEN)
        x = of_desk(s).x[some]
        x = (x - x.mean(axis=0)) / np.where(x.std(axis=0) > 0, x.std(axis=0), 1)
        if not of_desk(s).y:
            return x, {"color": np.zeros(len(x), int)}
        y = of_desk(s).answer[some]
        if len(set(y.tolist())) <= 6:
            return x, {"color": np.unique(y, return_inverse=True)[1]}
        return x, {"shade": (y - y.min()) / np.ptp(y)}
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

    def frame(self, step, say, places, score, marks=None, facts=None, under=(), math=()):
        places = places - places.mean(axis=0)
        wide = np.abs(places).max() or 1.0
        kept = self.kept(places)
        return Frame(
            step,
            say,
            [*(layer(wide) for layer in under), dots(places / wide, **self.color)],
            [(percent(kept), "of the neighbours kept"), score],
            {"neighbours kept, in %": 100 * kept, **(marks or {})},
            {
                "Dimensions": str(self.x.shape[1]),
                "Points": str(len(self.x)),
                "Width of the embedding": number(2 * wide),
                **(facts or {}),
            },
            BOX,
            [*math],
        )


def upright(ways) -> np.ndarray:
    """The same directions, each with its largest number above zero."""
    return ways * np.sign(ways[np.abs(ways).argmax(axis=0), range(ways.shape[1])])


def main_directions(x) -> np.ndarray:
    return upright(np.linalg.svd(x, full_matrices=False)[2][:2].T)


def _turned(one, ways, spread, whole, held):
    """Where the first point lies along the first direction, and how much both directions explain."""
    sizes = np.einsum("ai,ab,bi->i", ways, spread, ways)
    pairs = zip(ways[:, 0], one, strict=True)
    return [
        terms("Point 1 along the first direction", "a_{}*x_{}", pairs, ("u", one @ ways[:, 0]), 8),
        equation(
            "Variance explained by both directions",
            line("R = (λ_1 + λ_2)/V", held, λ_1=sizes[0], λ_2=sizes[1], V=whole),
        ),
    ]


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
            "Converged: no other two directions explain more variance."
            if done
            else "Each iteration turns both directions towards the largest variance."
            if k
            else "Two random directions."
        )
        yield m.frame(
            k,
            say,
            x @ ways,
            (percent(held), "of the variance explained"),
            {"variance explained, in %": 100 * held},
            math=_turned(x[0], ways, spread, whole, held),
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


def _pulls(y, p, q, loss, more):
    """The first point and the one that is most likely its neighbour, and what all pairs lose."""
    j = int(p[0].argmax())
    far = squares(y)
    whole = (1 / (1 + far)).sum() - len(y)
    each = p * np.log(p / q)
    top = np.sort(np.argpartition(-np.abs(each).ravel(), 4)[:4])
    rows = [
        line(
            f"p_{a}*log(p_{a}/q_{a})", each.flat[at], **{f"p_{a}": p.flat[at], f"q_{a}": q.flat[at]}
        )
        for a, at in enumerate(top, 1)
    ]
    rest = note(f"{each.size - len(y) - len(top)} more pairs", loss - each.flat[top].sum())
    return [
        equation(
            f"Points 1 and {j + 1}: probability in the plane, and the force between them",
            line("q = 1/(1 + d^2)/Z", q[0, j], d=np.sqrt(far[0, j]), Z=whole),
            line(
                "F = 4*(e*p - q)*d/(1 + d^2)",
                4 * (more * p[0, j] - q[0, j]) * np.sqrt(far[0, j]) / (1 + far[0, j]),
                e=more,
                p=p[0, j],
                q=q[0, j],
                d=np.sqrt(far[0, j]),
            ),
        ),
        equation("KL divergence, sum over all pairs", rows, rest, total=("C", loss)),
    ]


def neighbours_first(s):
    """t-SNE: points that are likely neighbours pull at each other, all others push."""
    m, seen = _Map(s), shown(s.steps, 90)
    for k, (y, p, q) in enumerate(repel(m.x, s.perplexity, s.steps)):
        if k in seen:
            loss = float((p * np.log(p / q)).sum())
            say = (
                "Early exaggeration: attraction is twelve times stronger, so that clusters can form."
                if k < s.steps // 4
                else "Exaggeration is off, and the clusters spread out."
            )
            yield m.frame(
                k,
                say,
                y,
                (number(loss), "KL divergence"),
                {"KL divergence": loss},
                math=_pulls(y, p, q, loss, 12 if k < s.steps // 4 else 1),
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


def _tie(y, tied, near, push, a, b, loss):
    """The first point and the one it is tied to most: how near they are, and what that costs."""
    j = int(np.where(np.arange(len(y)) == 0, 0, tied[0]).argmax())
    far, t, v, n = np.sqrt(squares(y)[0, j] + 1e-3), tied[0, j], near[0, j], len(y)
    cost = -(t * np.log(v) + push * (1 - t) * np.log(1 - v))
    lead = f"Points 1 and {j + 1}, tied with t"
    return [
        equation(
            lead,
            line("ν = 1/(1 + a*d^(2*b))", v, a=a, d=far, b=b),
            line("C = -t*log(ν) - s*(1 - t)*log(1 - ν)", cost, t=t, ν=v, s=push),
        ),
        equation("Cross-entropy per point, all pairs", line("L = S/N", loss, S=loss * n, N=n)),
    ]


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
            "Connected points attract, all other pairs repel.",
            y,
            (number(loss), "cross-entropy per point"),
            {"cross-entropy per point": float(loss)},
            {"Edges": str(np.count_nonzero(np.triu(tied)))},
            [
                lambda wide, y=y_now: lines(
                    np.stack([y[i], y[j]], axis=1) / wide, "soft", alpha=0.18, width=0.8
                )
            ],
            _tie(y, tied, real, push, a, b, loss),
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
                f"Every neuron moves towards the points assigned to it or to neurons up to {number(wide)} edges away.",
                flat,
                (number(error), "quantization error"),
                {"quantization error": error},
                {"Neurons": str(side**2), "Neurons with points": str(len(np.unique(winner)))},
                [
                    lambda _, g=grid, near=near: lines(g[near], "ink", alpha=0.45, width=1.6),
                    lambda _, g=grid, near=near: lines(g[~near], "soft", alpha=0.25, width=0.8),
                ],
                _won(x, neurons, gaps, winner, far, wide),
            )
        if k == s.steps:
            return
        neurons = pulled(neurons, x, far[winner], wide)


def _won(x, neurons, gaps, winner, far, wide):
    """The first point and its neuron: how far they are apart, and where the neuron goes next."""
    at = winner[0]
    apart = [
        line(f"(x_{i} - w_{i})^2", (a - b) ** 2, **{f"x_{i}": a, f"w_{i}": b})
        for i, (a, b) in enumerate(zip(x[0], neurons[at], strict=True), 1)
    ]
    steps = far[winner, at]
    pull = np.exp(-steps / (2 * wide**2))
    whole, new = pull.sum(), pulled(neurons, x, far[winner], wide)[at, 0]
    rows = []
    for i, (h, one, g) in enumerate(zip(pull, x[:, 0], steps, strict=True), 1):
        row = line(f"h_{i}*u_{i}/H", h * one / whole, **{f"h_{i}": h, f"u_{i}": one, "H": whole})
        how = line(f"h_{i} = exp(-g_{i}^2/(2*σ^2))", h, **{f"g_{i}": np.sqrt(g), "σ": wide})
        rows.append(inside(row, equation("", how)))
    return [
        equation(
            f"Point 1 and its closest neuron {at + 1}",
            largest(apart, 8, gaps[0, at]),
            total=("d^2", gaps[0, at]),
        ),
        equation(
            f"First weight of neuron {at + 1} after the step",
            largest(rows, 5, new),
            total=("w_new", new),
        ),
    ]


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
                "The two bottleneck neurons are the axes of the picture. The decoder reconstructs every point from them.",
                codes,
                (number(loss), "reconstruction error"),
                {"reconstruction error": {"this network": loss, "PCA with two components": flat}},
                {"Weights": str(sum(w.size + b.size for w, b in net.layers))},
                math=_squeezed(net, x, loss),
            )
        if k < s.steps:
            net.step(slopes, s.rate)


def _squeezed(net, x, loss):
    """The first point: its first number in the middle, and how it comes out again."""
    at = net.straight[0]
    (weights, shifts), inner = net.layers[at], net.values[at][0]
    code, out = net.values[at + 1][0, 0], net.values[-1]
    rows = [
        line(f"w_{i}*h_{i}", w * h, **{f"w_{i}": w, f"h_{i}": h})
        for i, (w, h) in enumerate(zip(weights[:, 0], inner, strict=True), 1)
    ]
    apart = [
        line(f"(y_{i} - x_{i})^2", (a - b) ** 2, **{f"y_{i}": a, f"x_{i}": b})
        for i, (a, b) in enumerate(zip(out[0], x[0], strict=True), 1)
    ]
    off = ((out[0] - x[0]) ** 2).sum()
    return [
        equation(
            "Point 1, first bottleneck neuron",
            largest(rows, 6, code - shifts[0]),
            line("b", shifts[0]),
            total=("c_1", code),
        ),
        equation("Its reconstruction", largest(apart, 5, off), total=("d^2", off)),
        equation(
            "Mean over all points and features",
            line("L = S/N", loss, S=((out - x) ** 2).sum(), N=x.size),
        ),
    ]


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
        self.values, error = values, values[-1] - x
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
    "Dimensionality reduction",
    "Every point has three to ten coordinates. Five methods compute a 2D embedding in which neighbours should stay neighbours.",
    {
        "tsne": Method(
            "t-SNE",
            "Turns distances into neighbour probabilities and moves the points in 2D until the probabilities match. Distances between clusters are not meaningful.",
            neighbours_first,
            (Dial("perplexity", "Perplexity", 20, 2, 60, fine=True), STEPS),
        ),
        "umap": Method(
            "UMAP",
            "Builds a neighbour graph, then lets edges attract and other pairs repel. Here all pairs are computed. The usual implementation samples the repulsion.",
            net_first,
            (
                Dial("neighbours", "Neighbours per point", 12, 2, 50, whole=True),
                Dial("least", "Minimum distance", 0.1, 0, 1),
                Dial("steps", "Steps", 300, 20, 600, whole=True),
            ),
        ),
        "pca": Method(
            "PCA",
            "The linear projection with the largest variance. Nothing is bent.",
            widest,
            (SEED,),
        ),
        "som": Method(
            "Self-organizing map",
            "A grid of neurons is fitted to the points. Each point is drawn at its closest neuron. Strong edges connect similar neurons.",
            net_of_neurons,
            (
                Dial("side", "Neurons per side", 9, 2, 14, whole=True),
                Dial("steps", "Steps", 60, 5, 200, whole=True),
                SEED,
            ),
        ),
        "auto": Method(
            "Autoencoder",
            "A network reconstructs its input through a bottleneck of two neurons. Their values are the embedding.",
            through_two,
            (
                Dial("neurons", "Neurons in encoder and decoder", 24, 2, 48, whole=True),
                Dial("rate", "Learning rate", 0.01, 0.0001, 0.1, fine=True, most=10),
                Dial("steps", "Steps", 1000, 20, 2000, whole=True),
                SEED,
            ),
        ),
    },
    (
        Choice("kind", "Data", KINDS),
        Dial("rows", "Points", 200, 30, 250, whole=True),
        Dial("noise", "Noise", 0.05, 0, 0.5, most=3),
        Dial("data_seed", "Seed of the points", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Swiss roll, t-SNE",
            "A 2D sheet rolled up in 3D. t-SNE preserves the neighbours along the sheet, though it may tear it.",
            "tsne",
            {"kind": "roll", "noise": 0.02},
        ),
        Example(
            "Swiss roll, PCA",
            "PCA is linear and cannot unroll it. It shows the spiral from the side, with all layers next to each other.",
            "pca",
            {"kind": "roll", "noise": 0.02},
        ),
        Example(
            "Linked rings",
            "In 3D the rings pass through each other. In 2D they must be separated or cut.",
            "umap",
            {"kind": "rings", "noise": 0.02},
        ),
        Example(
            "Perplexity too low",
            "With a perplexity of 2, t-SNE splits the five clusters into small groups that do not exist in the data.",
            "tsne",
            {"perplexity": 2},
        ),
        Example(
            "Autoencoder against PCA",
            "At first the network only learns a linear projection. Later its loss drops below the PCA optimum, because it can bend.",
            "auto",
            {"kind": "roll", "noise": 0.02},
        ),
    ),
    own=True,
)
