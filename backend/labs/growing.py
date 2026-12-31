"""Networks that grow: evolution chooses the weights of a network, its shape, or both, and no slope is used."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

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
    percent,
    shown,
    words,
)

OTHERS = 5  # so many other seeds show whether it is chance
FOUR = np.array([(-1, -1), (-1, 1), (1, -1), (1, 1)], dtype=float)


def _points(name, seed):
    """Places from -1.3 to 1.3 or so, and whether each one is orange."""
    rng = np.random.default_rng([seed, 9])
    if name == "four":
        return FOUR, FOUR[:, 0] * FOUR[:, 1] < 0
    if name == "squares":
        at = rng.uniform(0.15, 1.25, (80, 2)) * rng.choice([-1, 1], (80, 2))
        return at, at[:, 0] * at[:, 1] < 0
    if name == "spiral":
        along = np.linspace(0.15, 1, 60)
        turn = 3.5 * np.pi * along[:, None] + [0, np.pi]
        at = 1.25 * along[:, None, None] * np.stack([np.cos(turn), np.sin(turn)], axis=-1)
        return at.reshape(-1, 2), np.tile([True, False], 60)
    turn, inner = rng.random(80) * 2 * np.pi, np.arange(80) < 40
    if name == "ring":
        far = np.where(inner, 0.55 * np.sqrt(rng.random(80)), rng.uniform(0.9, 1.25, 80))
        return far[:, None] * np.column_stack([np.cos(turn), np.sin(turn)]), inner
    half = turn / 2
    at = np.where(
        inner[:, None],
        np.column_stack([np.cos(half) - 0.45, np.sin(half) - 0.3]),
        np.column_stack([0.45 - np.cos(half), 0.3 - np.sin(half)]),
    )
    return at + rng.normal(0, 0.08, (80, 2)), inner


class Task:
    """Every network is asked about all points at once, and that counts as one look."""

    def __init__(self, s, seed, rng):
        self.at, self.orange = _points(s.data, seed)
        self.inputs = np.column_stack([self.at, np.ones(len(self.at))])
        self.wanted, self.halts = self.orange.astype(float), True
        self.rng, self.most = rng, s.looks
        self.looks, self.best, self.found, self.right = 0, -np.inf, None, 0.0

    def score(self, out):
        """1 if every answer is exactly right, and what is right on average, squared as in NEAT."""
        self.looks += 1
        near = 1 - np.abs(out - self.wanted).sum() / len(out)
        right = np.count_nonzero((out > 0.5) == self.orange) / len(out)
        if near**2 > self.best:
            self.best, self.right = float(near**2), right
            if self.found is None and right == 1:
                self.found = self.looks
        return float(near**2)

    @property
    def over(self):
        return (self.halts and self.found is not None) or self.looks >= self.most


@dataclass
class Round:
    answer: object  # the best network as a function of places
    scores: list
    sketch: object  # a function that draws it
    facts: dict = field(default_factory=dict)
    math: Callable = lambda _task: []  # how it answers for a point of the task
    steps: list = field(default_factory=list)  # the equations of the change that led here


def _soft(x):
    return 0.5 + 0.5 * np.tanh(x / 2)


# ---- NEAT


KINDS = {
    "sigmoid": lambda x: _soft(4.9 * x),
    "sine": lambda x: np.sin(2 * x),
    "bell": lambda x: np.exp(-np.minimum(4 * x * x, 50)),
    "line": lambda x: x,
}


class Book:
    """Every new link and every new node gets a number, and the same change always the same one."""

    def __init__(self, inputs):
        self.inputs, self.out = inputs, inputs
        self.links, self.nodes = {}, {}
        # How far a node is on the way from the inputs (0) to the result (1). Links only go forward.
        self.place = {k: 0.0 for k in range(inputs)} | {inputs: 1.0}

    def link(self, a, b):
        return self.links.setdefault((a, b), len(self.links))

    def node(self, a, b):
        """The node that splits the link from a to b."""
        if (a, b) not in self.nodes:
            new = self.inputs + 1 + len(self.nodes)
            self.nodes[a, b] = new
            self.place[new] = (self.place[a] + self.place[b]) / 2
        return self.nodes[a, b]


class Genome:
    """`links`: number -> [from, to, weight, on]. `kinds`: what every node does with its sum."""

    def __init__(self, book, links, kinds):
        self.book, self.links, self.kinds, self.score = book, links, kinds, 0.0

    @classmethod
    def small(cls, book, rng, kind="sigmoid"):
        """The smallest one: every input is linked to the result, and nothing else."""
        links = {
            book.link(k, book.out): [k, book.out, float(rng.uniform(-1, 1)), True]
            for k in range(book.inputs)
        }
        return cls(book, links, {book.out: kind})

    def copy(self):
        return Genome(self.book, {k: [*v] for k, v in self.links.items()}, dict(self.kinds))

    def answer(self, inputs, told=None):
        """The result for every row of inputs. `told` gets what went into the result: (from, weight, output)."""
        place, into = self.book.place, {k: ([], []) for k in self.kinds}
        for a, b, weight, on in self.links.values():
            if on:
                into[b][0].append(a)
                into[b][1].append(weight)
        order = sorted(self.kinds, key=place.__getitem__)
        row = {k: j for j, k in enumerate([*range(self.book.inputs), *order])}
        done = np.empty((len(row), len(inputs)))
        done[: self.book.inputs] = inputs.T
        for k in order:
            from_, weights = into[k]
            total = np.array(weights) @ done[[row[a] for a in from_]] if from_ else 0 * done[0]
            if told is not None and k == self.book.out:
                told += [(a, w, done[row[a]]) for a, w in zip(from_, weights, strict=True)]
            done[row[k]] = KINDS[self.kinds[k]](total)
        return done[row[self.book.out]]

    def hidden(self):
        """How many hidden nodes have a link that is on."""
        return len(
            {k for a, b, _w, on in self.links.values() if on for k in (a, b)}
            - {self.book.out}
            - set(range(self.book.inputs))
        )

    def far(self, other, c=0.4):
        """How different two of them are: links that only one has, and how the weights differ."""
        both = self.links.keys() & other.links.keys()
        alone = len(self.links.keys() ^ other.links.keys())
        apart = sum(abs(self.links[k][2] - other.links[k][2]) for k in both) / max(len(both), 1)
        size = max(len(self.links), len(other.links))
        return alone / (size if size >= 20 else 1) + c * apart

    def changed(self, rng, s, kinds):
        """The three changes: weights, a new link, and a node in the middle of a link."""
        before = len(self.links)
        if rng.random() < s.new_link:
            place = self.book.place
            starts = [*range(self.book.inputs), *(k for k in self.kinds if k != self.book.out)]
            have = {(a, b) for a, b, _weight, _on in self.links.values()}
            free = [
                (a, b)
                for a in starts
                for b in self.kinds
                if place[a] < place[b] and (a, b) not in have
            ]
            if free:
                a, b = free[rng.integers(len(free))]
                self.links[self.book.link(a, b)] = [a, b, float(rng.uniform(-1, 1)), True]
        if rng.random() < s.new_node:
            on = [k for k, link in self.links.items() if link[3]]
            if on:
                a, b, weight, _on = self.links[on[rng.integers(len(on))]]
                new = self.book.node(a, b)
                if new not in self.kinds:
                    self.links[self.book.link(a, b)][3] = False
                    # So the network does nearly the same as before.
                    self.links[self.book.link(a, new)] = [a, new, 1.0, True]
                    self.links[self.book.link(new, b)] = [new, b, weight, True]
                    self.kinds[new] = kinds[rng.integers(len(kinds))]
        if len(self.links) == before and rng.random() < 0.8:
            for link in self.links.values():
                link[2] = (
                    link[2] + s.jump * rng.uniform(-1, 1)
                    if rng.random() < 0.9
                    else rng.uniform(-2, 2)
                )
                link[2] = min(max(link[2], -8), 8)
        return self


def crossed(rng, one, other):
    """Links with the same number come from either parent, all others from the better one."""
    if other.score > one.score:
        one, other = other, one
    child = one.copy()
    for k in one.links.keys() & other.links.keys():
        if rng.random() < 0.5:
            child.links[k][2] = other.links[k][2]
        if not (one.links[k][3] and other.links[k][3]):
            child.links[k][3] = bool(rng.random() >= 0.75)
    return child


def neat(task, s, book=None, answer=None, kinds=("sigmoid",)):
    """Stanley and Miikkulainen 2002, with their settings."""
    rng = task.rng
    book = book or Book(3)
    inputs = _from_zero(task.inputs)
    ask = answer or (lambda one: one.answer(inputs))
    group = [
        Genome.small(book, rng, "sigmoid" if answer is None else "line") for _ in range(s.members)
    ]
    for one in group:
        one.score = task.score(ask(one))
    kinds_, names = (
        [],
        0,
    )  # the species: [a member of before, best score, rounds without a better one, colour]
    while True:
        # Who is close to a species joins it. If none is close, a new one begins.
        for one in kinds_:
            one["who"] = []
        for one in group:
            home = next((k for k in kinds_ if one.far(k["like"]) < s.apart), None)
            if home is None:
                home = {"like": one, "best": -1.0, "since": 0, "name": names, "who": []}
                names += 1
                kinds_.append(home)
            home["who"].append(one)
        kinds_ = [one for one in kinds_ if one["who"]]
        for one in kinds_:
            top = max(member.score for member in one["who"])
            one["since"] = 0 if top > one["best"] + 1e-9 else one["since"] + 1
            one["best"] = max(one["best"], top)
        best = max(group, key=lambda one: one.score)
        yield best, group, [(one["name"], len(one["who"])) for one in kinds_]
        # A species without progress for fifteen rounds has no children, but for the best one.
        alive = [one for one in kinds_ if one["since"] < 15 or best in one["who"]]
        share = np.array([np.mean([m.score for m in one["who"]]) for one in alive])
        many = np.floor(share / share.sum() * s.members).astype(int)
        many[int(np.argmax(share))] += s.members - many.sum()
        born = []
        for one, count in zip(alive, many, strict=True):
            who = sorted(one["who"], key=lambda m: -m.score)
            one["like"] = who[rng.integers(len(who))]
            parents = who[: max(math.ceil(0.2 * len(who)), 2)]
            for k in range(count):
                if k == 0 and len(who) > 5:
                    child = who[0].copy()
                elif rng.random() < 0.75 and len(parents) > 1:
                    a, b = (parents[rng.integers(len(parents))] for _ in range(2))
                    child = crossed(rng, a, b).changed(rng, s, kinds)
                else:
                    child = parents[rng.integers(len(parents))].copy().changed(rng, s, kinds)
                born.append(child)
        for one in born:
            if task.over:
                break
            one.score = task.score(ask(one))
        group = born


def _from_zero(at):
    """NEAT was tried with inputs from 0 to 1."""
    return np.column_stack([(at[:, :2] + 1) / 2, np.ones(len(at))])


def _worst(task, out):
    """The point with the largest error."""
    return int(np.abs(out - task.wanted).argmax())


def _of_genome(one, _task, inputs_of, wanted, at=None):
    """The output node for one point: weights times the outputs of the nodes before it."""
    told, inputs = [], inputs_of(_task)
    out = one.answer(inputs, told)
    at = _worst(_task, out) if at is None else at
    rows = [
        line(f"w_{a + 1}*o_{a + 1}", w * o[at], **{f"w_{a + 1}": w, f"o_{a + 1}": o[at]})
        for a, w, o in told
    ]
    total, kind = sum(row["value"] for row in rows), one.kinds[one.book.out]
    text = {
        "sigmoid": "sigmoid(4.9*z)",
        "sine": "sin(2*z)",
        "bell": "exp(-min(4*z^2, 50))",
        "line": "z",
    }[kind]
    where = f"point {at + 1}" if wanted else "the connection it paints first"
    found = (
        [equation(f"Output node for {where}", largest(rows, 8, total), total=("z", total))]
        if rows
        else []
    )
    return [*found, equation("Its activation", line(f"p = {text}", out[at], z=total))]


def growing(task, s):
    for best, group, species in neat(task, s):
        yield Round(
            lambda at, best=best: best.answer(_from_zero(at)), [one.score for one in group],
            lambda best=best, species=species: [*_genome(best), *_species(species, s.members)],
            {"Hidden nodes": str(best.hidden()), "Connections": str(sum(link[3] for link in best.links.values())), "Species": str(len(species))},
            partial(_of_genome, best, inputs_of=lambda task: _from_zero(task.inputs), wanted=True),
        )  # fmt: skip


WIDE = 12  # hidden nodes of the network that HyperNEAT paints


def _sheet():
    """From where to where every link of the large network goes: three inputs, a row of nodes, a result."""
    row = np.linspace(-1, 1, WIDE)
    into = [(x, -1, u, 0, 1) for x in (-1, 1, 0) for u in row]
    out = [(u, 0, 0, 1, 1) for u in row]
    return np.array(into + out, dtype=float)


SHEET = _sheet()


def painted(one):
    """The weights of the large network, painted by a small one. Faint ones are left out."""
    weights = one.answer(SHEET)
    size = np.minimum(np.abs(weights), 1)
    weights = np.where(size < 0.2, 0, np.sign(weights) * (size - 0.2) / 0.8) * 5
    return weights.reshape(4, WIDE)


def _large(weights, inputs):
    return _soft(3 * np.tanh(inputs @ weights[:3]) @ weights[3])


def _of_painting(best, weights, task):
    """The first weight of the large network, and how that one answers for a point."""
    k = int(np.abs(weights[0]).argmax())
    painted_ = _of_genome(best, task, lambda _task: SHEET, False, at=k)
    p = painted_[-1]["rows"][0]["value"]
    text = "W = 5*sign(p)*max(min(abs(p), 1) - 0.2, 0)/0.8"
    size = line(text, weights[0, k], p=p)
    out = _large(weights, task.inputs)
    at = _worst(task, out)
    inner = np.tanh(task.inputs[at] @ weights[:3])
    rows = [
        line(f"3*V_{j}*h_{j}", 3 * v * h, **{f"V_{j}": v, f"h_{j}": h})
        for j, (v, h) in enumerate(zip(weights[3], inner, strict=True), 1)
        if v
    ]
    whole = 3 * inner @ weights[3]
    answer = equation(
        f"The large network at point {at + 1}", largest(rows, 6, whole), total=("s", whole)
    )
    last = equation("Its output", line("q = sigmoid(s)", out[at], s=whole))
    return [
        *painted_,
        equation(f"Weight from x to hidden node {k + 1}", size),
        *([answer] if rows else []),
        last,
    ]


def painting(task, s):
    """HyperNEAT (Stanley, D'Ambrosio and Gauci 2009)."""
    kinds = ("sigmoid", "sine", "bell", "line")
    course = neat(task, s, Book(5), lambda one: _large(painted(one), task.inputs), kinds)
    for best, group, species in course:
        weights = painted(best)
        yield Round(
            lambda at, w=weights: _large(w, at), [one.score for one in group],
            lambda best=best, w=weights: [*_genome(best, low=-0.5), *_painting(w)],
            {"Hidden nodes of the CPPN": str(best.hidden()), "Weights it generates": str(4 * WIDE), "Species": str(len(species))},
            partial(_of_painting, best, weights),
        )  # fmt: skip


# ---- Networks whose shape is fixed


class Shape:
    """Layers of nodes, all weights in one row."""

    def __init__(self, hidden, kind="tanh"):
        self.sizes, self.kind = [2, *hidden, 1], kind
        pairs = list(zip(self.sizes, self.sizes[1:], strict=False))
        self.cuts = np.cumsum([0, *((a + 1) * b for a, b in pairs)])
        self.shapes = [(a + 1, b) for a, b in pairs]
        self.many = int(self.cuts[-1])

    def layers(self, row):
        return [
            row[a:b].reshape(shape)
            for a, b, shape in zip(self.cuts, self.cuts[1:], self.shapes, strict=False)
        ]

    def bend(self, x):
        return {"tanh": np.tanh, "relu": lambda v: np.maximum(v, 0), "sine": np.sin}[self.kind](x)

    def start(self, rng):
        return np.concatenate([
            (rng.normal(0, 1, shape) * math.sqrt(2 / sum(shape))).ravel() for shape in self.shapes
        ])  # fmt: skip

    def answer(self, row, inputs):
        now = inputs[:, :2]
        layers = self.layers(row)
        for k, weights in enumerate(layers):
            now = now @ weights[:-1] + weights[-1]
            if k < len(layers) - 1:
                now = self.bend(now)
        return _soft(now[:, 0])

    def slope(self, row, inputs, wanted):
        """The slope of the loss (cross-entropy), backwards through the layers."""
        now, seen, layers = inputs[:, :2], [], self.layers(row)
        for k, weights in enumerate(layers):
            into = np.column_stack([now, np.ones(len(now))])
            total = into @ weights
            seen.append((into, total))
            now = self.bend(total) if k < len(layers) - 1 else total
        error = (_soft(now) - wanted[:, None]) / len(inputs)
        slopes = []
        for k in range(len(layers) - 1, -1, -1):
            into, total = seen[k]
            if k < len(layers) - 1:
                bent = {
                    "tanh": lambda v: 1 - np.tanh(v) ** 2,
                    "relu": lambda v: (v > 0) * 1.0,
                    "sine": np.cos,
                }
                error = error * bent[self.kind](total)
            slopes.append((into.T @ error).ravel())
            error = error @ layers[k][:-1].T
        return np.concatenate(slopes[::-1])


def _of_shape(shape, row, task):
    """The output of a network with fixed layers for the point with the largest error."""
    now, layers = task.inputs[:, :2], shape.layers(row)
    for weights in layers[:-1]:
        now = shape.bend(now @ weights[:-1] + weights[-1])
    out = shape.answer(row, task.inputs)
    at, last = _worst(task, out), layers[-1]
    pairs = enumerate(zip(last[:-1, 0], now[at], strict=True), 1)
    rows = [line(f"w_{j}*h_{j}", w * h, **{f"w_{j}": w, f"h_{j}": h}) for j, (w, h) in pairs]
    whole = float(now[at] @ last[:-1, 0])
    z = whole + last[-1, 0]
    return [
        equation(
            f"Output neuron for point {at + 1}",
            largest(rows, 8, whole),
            line("b", last[-1, 0]),
            total=("z", z),
        ),
        equation("Its activation", line("p = sigmoid(z)", out[at], z=z)),
    ]


def _adam(k, old, new, slow, fast, rate, up):
    """The step of the first weight, with both averages of Adam."""
    names = {"m": slow[0], "v": fast[0], "k": k}
    m, v = slow[0] / (1 - 0.9**k), fast[0] / (1 - 0.999**k)
    sign = "+" if up else "-"
    text = f"W = W_old {sign} η*m_hat/(sqrt(v_hat) + 1e-8)"
    return equation(
        f"Step {k} of the first weight (Adam)",
        line("m_hat = m/(1 - 0.9^k)", m, m=names["m"], k=k),
        line("v_hat = v/(1 - 0.999^k)", v, v=names["v"], k=k),
        line(text, new[0], W_old=old[0], η=rate, m_hat=m, v_hat=v),
    )


def _net(s):
    return Shape([s.nodes] * s.layers)


def _fixed(shape, row, scores, steps=(), **facts):
    return Round(
        lambda at, row=row: shape.answer(row, at), scores,
        lambda row=row: _layers(shape, row), {"Weights": str(shape.many), **facts}, partial(_of_shape, shape, row), steps,
    )  # fmt: skip


def weights(task, s):
    """Such and others 2017: no crossing, only noise on the weights, and the best twenty have children."""
    rng, shape = task.rng, _net(s)
    group = [shape.start(rng) for _ in range(s.members)]
    scores, steps = [task.score(shape.answer(row, task.inputs)) for row in group], []
    while True:
        order = np.argsort(-np.array(scores), kind="stable")
        yield _fixed(shape, group[order[0]], scores, steps)
        parents = order[: max(s.members // 5, 1)]
        born, new = [group[order[0]]], [scores[order[0]]]
        while len(born) < s.members and not task.over:
            parent, noise = group[parents[rng.integers(len(parents))]], rng.normal(size=shape.many)
            born.append(parent + s.noise * noise)
            new.append(task.score(shape.answer(born[-1], task.inputs)))
            if new[-1] > max(new[1:-1], default=-1):
                change = line(
                    "W = W_old + σ*z_1", born[-1][0], W_old=parent[0], σ=s.noise, z_1=noise[0]
                )
                costs = line("F_best", new[0]), line("F_new", new[-1])
                steps = [
                    equation("First weight of the best child", change),
                    equation("Fitness of the best parent and of this child", costs, best="max"),
                ]
        group, scores = born, new


def cloud(task, s):
    """The evolution strategy of Salimans and others 2017: a cloud around one network, in pairs of opposite
    throws. Their ranks say where to go."""
    rng, shape = task.rng, _net(s)
    row, slow, fast, k = shape.start(rng), 0.0, 0.0, 0
    half = max(s.members // 2, 2)
    middle, steps = task.score(shape.answer(row, task.inputs)), []
    while True:
        throws = rng.normal(size=(half, shape.many))
        throws = np.concatenate([throws, -throws])
        scores = [task.score(shape.answer(row + s.width * t, task.inputs)) for t in throws]
        yield _fixed(shape, row, [middle, *scores], steps)
        rank = np.empty(len(scores))
        rank[np.argsort(scores, kind="stable")] = np.arange(len(scores))
        way = (rank / (len(scores) - 1) - 0.5) @ throws / (len(scores) * s.width)
        k += 1
        slow, fast = 0.9 * slow + 0.1 * way, 0.999 * fast + 0.001 * way**2
        old = row
        row = row + s.rate * (slow / (1 - 0.9**k)) / (np.sqrt(fast / (1 - 0.999**k)) + 1e-8)
        many, ups = len(scores), rank / (len(scores) - 1) - 0.5
        parts_ = [
            line(
                f"u_{i}*z_{i}/(n*σ)",
                u * t / (many * s.width),
                **{f"u_{i}": u, f"z_{i}": t, "n": many, "σ": s.width},
            )
            for i, (u, t) in enumerate(zip(ups, throws[:, 0], strict=True), 1)
        ]
        steps = [
            equation(
                "Gradient of the first weight, from ranks u and noise z",
                largest(parts_, 6, way[0]),
                total=("g", way[0]),
            ),
            _adam(k, old, row, slow, fast, s.rate, True),
        ]
        middle = task.score(shape.answer(row, task.inputs))


def slope(task, s):
    """For comparison: the same network, trained the usual way with Adam."""
    shape = _net(s)
    row, slow, fast, k, steps = shape.start(task.rng), 0.0, 0.0, 0, []
    while True:
        scores = []
        for _ in range(5):
            scores.append(task.score(shape.answer(row, task.inputs)))
            if task.over:
                break
            way = shape.slope(row, task.inputs, task.orange.astype(float))
            k += 1
            slow, fast = 0.9 * slow + 0.1 * way, 0.999 * fast + 0.001 * way**2
            old = row
            row = row - s.rate * (slow / (1 - 0.9**k)) / (np.sqrt(fast / (1 - 0.999**k)) + 1e-8)
            steps = [_adam(k, old, row, slow, fast, s.rate, False)]
        yield _fixed(shape, row, scores, steps)


def _trained(task, plan, looks=40):
    """A short training. Every step looks at all points once."""
    shape = Shape(*plan)
    row, slow, fast = shape.start(task.rng), 0.0, 0.0
    for k in range(1, looks):
        way = shape.slope(row, task.inputs, task.orange.astype(float))
        slow, fast = 0.9 * slow + 0.1 * way, 0.999 * fast + 0.001 * way**2
        row = row - 0.1 * (slow / (1 - 0.9**k)) / (np.sqrt(fast / (1 - 0.999**k)) + 1e-8)
    task.looks += looks - 1
    return shape, row, task.score(shape.answer(row, task.inputs))


def aging(task, s):
    """Regularized evolution (Real and others 2019): the shapes breed, and the oldest one dies, not the worst."""
    rng = task.rng
    # It goes on when all points are right, because there may be a better shape.
    task.halts = False

    def any_():
        return [int(k) for k in rng.integers(1, 9, rng.integers(1, 3))], ("tanh", "relu", "sine")[
            rng.integers(3)
        ]

    group = [(*_trained(task, ([1], "tanh")), 0) for _ in range(1)]
    group += [(*_trained(task, any_()), k + 1) for k in range(s.alive - 1)]
    age, best = s.alive, max(group, key=lambda one: one[2])
    while True:
        yield Round(
            lambda at, b=best: b[0].answer(b[1], at), [one[2] for one in group],
            lambda b=best, g=tuple(group): [*_layers(b[0], b[1], low=-0.7), *_ages(g)],
            {"Best architecture": " – ".join(map(str, best[0].sizes)) + f", {best[0].kind}", "Architectures tried": str(age)},
            partial(_of_shape, best[0], best[1]),
        )  # fmt: skip
        some = rng.choice(len(group), min(s.drawn, len(group)), replace=False)
        parent = group[max(some, key=lambda k: group[k][2])][0]
        hidden, kind = parent.sizes[1:-1], parent.kind
        way = rng.integers(4)
        if way == 0:
            kind = ("tanh", "relu", "sine")[rng.integers(3)]
        elif way == 1 and len(hidden) < 3:
            hidden.insert(rng.integers(len(hidden) + 1), int(rng.integers(1, 9)))
        elif way == 2 and len(hidden) > 1:
            hidden.pop(rng.integers(len(hidden)))
        else:
            k = rng.integers(len(hidden))
            hidden[k] = min(max(hidden[k] + int(rng.choice([-2, -1, 1, 2])), 1), 8)
        child = (*_trained(task, (hidden, kind)), age)
        age += 1
        group = [*group[1:], child]
        if child[2] > best[2]:
            best = child


def chance(task, s):
    shape, best = _net(s), None
    while True:
        scores = []
        for _ in range(s.members):
            row = task.rng.normal(0, 2, shape.many)
            scores.append(task.score(shape.answer(row, task.inputs)))
            if best is None or scores[-1] > best[1]:
                best = row, scores[-1]
            if task.over:
                break
        yield _fixed(shape, best[0], scores)


WAYS = {
    "growing": growing,
    "painting": painting,
    "weights": weights,
    "cloud": cloud,
    "aging": aging,
    "slope": slope,
    "chance": chance,
}


# ---- What is shown


PLANE, BOX = 1.6, (-1.7, -1.8, 5.2, 1.75)
LEFT, RIGHT = 2.2, 4.9
COLORS = {"sigmoid": 0, "sine": 3, "bell": 4, "line": "soft"}


def _links(paths, weights, most=5):
    """Blue for positive weights, orange for negative ones, and wide for large ones."""
    size = np.minimum(np.abs(weights) / most, 1)
    return lines(
        paths, [0 if w > 0 else 1 for w in weights],
        width=(0.5 + 4 * size).round(2).tolist(), alpha=(0.25 + 0.6 * size).round(2).tolist(),
    )  # fmt: skip


def _genome(one, top=1.45, low=-1.25):
    book, names = (
        one.book,
        ["x", "y", "1"] if one.book.inputs == 3 else ["x₁", "y₁", "x₂", "y₂", "1"],
    )
    middle, tall = (top + low) / 2, (top - low) / 2
    at = {}
    for k in range(book.inputs):
        at[k] = (LEFT, middle + tall * (1 - 2 * k / (book.inputs - 1)) * 0.8)
    for k in one.kinds:
        # Spread out, and always at the same place for the same node.
        up = 0 if k == book.out else math.sin(2.4 * (k - book.inputs)) * 0.95
        at[k] = (LEFT + (RIGHT - LEFT) * book.place[k], middle + tall * up)
    on = [link for link in one.links.values() if link[3]]
    off = [link for link in one.links.values() if not link[3]]
    kinds = list(one.kinds)
    return [
        *([lines([[at[a], at[b]] for a, b, *_ in off], "soft", width=0.8, alpha=0.25, dash=True)] if off else []),
        *([_links([[at[a], at[b]] for a, b, *_ in on], [link[2] for link in on])] if on else []),
        dots([at[k] for k in kinds], [COLORS[one.kinds[k]] for k in kinds], size=2),
        dots([at[k] for k in range(book.inputs)], "ink", size=1.4),
        words([(LEFT - 0.2, at[k][1]) for k in range(book.inputs)], names, color="soft", size=12),
    ]  # fmt: skip


def _species(species, count):
    """How many networks belong to each species, as a bar."""
    ends_ = np.concatenate([[0], np.cumsum([many for _name, many in species])]) / count
    at = LEFT + (RIGHT - LEFT) * ends_
    return [
        lines([[(a, -1.6), (max(b - 0.02, a), -1.6)] for a, b in zip(at, at[1:], strict=False)], [name % 6 for name, _many in species], width=9, alpha=0.85)
    ]  # fmt: skip


def _painting(weights):
    return [
        cells(weights / 5, (LEFT, -1.45, RIGHT, -0.75)),
        words([(LEFT - 0.2, -0.84 - 0.175 * k) for k in range(4)], ["x", "y", "1", "out"], color="soft", size=10),
    ]  # fmt: skip


def _layers(shape, row, top=1.45, low=-1.45):
    sizes, at = shape.sizes, []
    for k, many in enumerate(sizes):
        x = LEFT + (RIGHT - LEFT) * k / (len(sizes) - 1)
        room = min((top - low) / 2, 0.22 * (many - 1))
        ys = (top + low) / 2 + (np.linspace(room, -room, many) if many > 1 else np.zeros(1))
        at.append([(x, float(y)) for y in ys])
    paths, all_ = [], []
    for one, two, weights in zip(at, at[1:], shape.layers(row), strict=False):
        for a, p in enumerate(one):
            for b, q in enumerate(two):
                paths.append([p, q])
                all_.append(float(weights[a, b]))
    spots = [p for layer in at for p in layer]
    kinds = ["ink"] * 2 + [0] * (len(spots) - 2)
    return [
        _links(paths, all_, most=3),
        dots(spots, kinds, size=1.8),
        words([(LEFT - 0.2, y) for _x, y in at[0]], ["x", "y"], color="soft", size=12),
    ]


def _ages(group):
    """All living shapes, the oldest one on the left. It is the next one to go."""
    x = np.linspace(LEFT, RIGHT, len(group))
    score = np.array([one[2] for one in group])
    y = -1.65 + 0.75 * score
    return [
        lines([[(a, -1.65), (a, b)] for a, b in zip(x, y, strict=True)], "soft", width=1.2, alpha=0.5),
        dots(np.column_stack([x, y]), ["bad"] + [2] * (len(group) - 1), size=1.6),
    ]  # fmt: skip


SAYS = {
    "growing": "All networks start without hidden nodes. Connections and nodes are added at random, and species (the bar) protect new structures.",
    "painting": "A small network (CPPN) generates the weights of a large one, shown in the table. The colours are the activation functions of its nodes.",
    "weights": "The architecture is fixed. Children are copies of good networks with noise on all weights.",
    "cloud": "All samples together define the update. The network in the picture is the mean of the distribution.",
    "aging": "Every dot is an architecture after a short training. The oldest one (red) is removed, however good it is.",
    "slope": "No evolution: every step follows the gradient of the loss.",
    "chance": "Networks with random weights. The best one is remembered.",
}


def _made(way, s, seed):
    task = Task(s, s.seed, np.random.default_rng([seed, list(WAYS).index(way)]))
    return task, WAYS[way](task, s)


def ends(way, s):
    """How many of the other seeds get all points right, after how many looks, and how many points
    are right, both in the middle."""
    found, right = [], []
    for k in range(OTHERS):
        task, course = _made(way, s, 1000 + s.seed + k)
        next(one for one in course if task.over)
        found.append(task.found)
        right.append(task.right)
    there = [one for one in found if one]
    return len(there), float(np.median(there)) if there else None, float(np.median(right))


def _frames(way, s):
    task, course = _made(way, s, s.seed)
    history = []
    for one in course:
        history.append((one, task.looks))
        if task.over:
            break
    if len(history) == 1:
        history *= 2
    there, middle, part = ends(way, s)
    last, wanted = len(history) - 1, shown(len(history) - 1, 60)
    side = 36
    line = PLANE * ((np.arange(side) + 0.5) / side * 2 - 1)
    x, y = np.meshgrid(line, line[::-1])
    ground = np.column_stack([x.ravel(), y.ravel(), np.ones(side * side)])
    for k, (one, looks) in enumerate(history):
        if k not in wanted:
            continue
        answer = one.answer(ground).reshape(side, side)
        here = float(((one.answer(task.inputs) > 0.5) == task.orange).mean())
        yield Frame(
            k,
            _say(task) if k == last else SAYS[way],
            [
                cells((1 - 2 * answer).round(2) * 0.6, (-PLANE, -PLANE, PLANE, PLANE), smooth=True),
                dots(task.at, np.where(task.orange, 1, 0), size=2 if len(task.at) == 4 else 1.1),
                *one.sketch(),
            ],
            [(percent(here), "accuracy on the points"), (str(looks), f"evaluations, iteration {k + 1}")],
            {"fitness (1 = perfect)": {"best": max(one.scores), "average": float(np.mean(one.scores))}},
            {
                f"With {OTHERS} other seeds": f"{there} reach 100 %",
                "Evaluations needed, median": "–" if middle is None else f"{middle:.0f}",
                "Final accuracy, median": percent(part),
                **one.facts,
            },
            BOX,
            [*one.math(task), _fitness(task, one.answer(task.inputs)), *one.steps],
        )  # fmt: skip


def _fitness(task, out):
    off = np.abs(out - task.wanted).sum()
    return equation(
        "Fitness, from the errors of all points",
        line("F = (1 - S/N)^2", (1 - off / len(out)) ** 2, S=off, N=len(out)),
    )


def _say(task):
    if task.found:
        return f"100 % accuracy after {task.found} evaluations."
    return "The evaluations are used up, and some points are still misclassified."


def _method(way):
    return lambda s: _frames(way, s)


def _members(value):
    return Dial("members", "Population size", value, 10, 200, whole=True)


NEAT = (
    _members(100),
    Dial("jump", "Largest weight change", 2.5, 0.05, 5),
    Dial("new_node", "Probability of a new node", 0.03, 0, 0.3),
    Dial("new_link", "Probability of a new connection", 0.05, 0, 0.5),
    Dial("apart", "Compatibility threshold for species", 3, 0.5, 8),
)
SHAPE = (
    Dial("nodes", "Nodes per layer", 6, 1, 12, whole=True),
    Dial("layers", "Hidden layers", 1, 1, 3, whole=True),
)
GROWING = Lab(
    "Neuroevolution",
    "Networks trained by selection and mutation, without gradients. Left: the output of the best network over the plane. Right: the network itself, with positive weights in blue and negative ones in orange.",
    {
        "growing": Method("NEAT", "Starts without hidden nodes (Stanley and Miikkulainen 2002). Connections and nodes are added by mutation, and new structures first compete only within their own species.", _method("growing"), NEAT),
        "painting": Method("HyperNEAT", "NEAT evolves a small network that outputs the weight of every connection of a large one, given the positions of both ends (Stanley and others 2009). It was designed for networks with thousands of connections. Here the large one has 48.", _method("painting"), NEAT),
        "weights": Method("Genetic algorithm on the weights", "Fixed architecture. The best fifth is copied with noise on every weight, without crossover (Such and others 2017).", _method("weights"), (_members(100), *SHAPE, Dial("noise", "Mutation strength", 0.3, 0.01, 2))),
        "cloud": Method("Evolution strategy", "Random perturbations around one network. Their fitness ranks give the direction of the update (Salimans and others 2017). Easy to parallelize over thousands of machines.", _method("cloud"), (_members(40), *SHAPE, Dial("width", "Perturbation size σ", 0.3, 0.01, 2), Dial("rate", "Learning rate", 0.1, 0.005, 0.5))),
        "aging": Method("Architecture search (aging evolution)", "Only the number of nodes, the number of layers and the activation are inherited. Every child is trained by gradient descent for 40 steps (Real and others 2019).", _method("aging"), (Dial("alive", "Population size", 12, 3, 40, whole=True), Dial("drawn", "Tournament size", 4, 1, 12, whole=True))),
        "slope": Method("Gradient descent (Adam)", "Baseline: the same network trained with Adam. If a gradient is available, no other method here is faster.", _method("slope"), (*SHAPE, Dial("rate", "Learning rate", 0.1, 0.005, 0.5))),
        "chance": Method("Random search", "Random weights.", _method("chance"), (_members(100), *SHAPE)),
    },
    (
        Choice("data", "Points", {"ring": "ring", "four": "XOR", "squares": "four squares", "moons": "two moons", "spiral": "two spirals"}),
        Dial("looks", "Evaluation budget", 6000, 200, 10000, whole=True),
        Dial("seed", "Seed", 1, 0, 99, whole=True),
    ),
    (
        Example("XOR with NEAT", "Opposite corners have the same class, so no straight line separates them. NEAT starts without a hidden node and has to add one. The bar below shows the species, which protect new structures for a while.", "growing", {"data": "four", "members": 150, "looks": 8000}),
        Example("A ring with NEAT", "The decision boundary has to close around the orange points. The network grows connection by connection. This is slower than a genetic algorithm with a good fixed architecture.", "growing", {"data": "ring"}),
        Example("Fixed architecture", "Six nodes in one layer, trained by selection and mutation only. All 5 other seeds reach 100 % after about 4400 evaluations. Gradient descent needs 39.", "weights", {"data": "ring"}),
        Example("Evolution strategy", "All perturbations are combined into one update. This method has trained large networks for games without backpropagation.", "cloud", {"data": "moons"}),
        Example("Architecture search", "Two spirals are too hard for six nodes in one layer, even with gradients. Here nodes, layers and activation evolve, and every candidate is trained only briefly. 2 of 5 seeds find an architecture that classifies all points correctly, the others miss one or two.", "aging", {"data": "spiral"}),
        Example("HyperNEAT", "The small network on top evolves. It outputs the weight of each connection of the large one, shown in the table, so neighbouring connections get similar weights. On a task this small that is a disadvantage.", "painting", {"data": "moons"}),
        Example("When a gradient is available", "The same six nodes trained with Adam: 39 evaluations, where evolution needs thousands. Neuroevolution is for problems without a usable gradient.", "slope", {"data": "ring"}),
    ),
    equal=True,
    rules=False,
)  # fmt: skip
