"""Networks that grow: evolution chooses the weights of a network, its shape, or both, and no slope is used."""

import math
from dataclasses import dataclass, field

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

    def answer(self, inputs):
        """The result for every row of inputs."""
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


def growing(task, s):
    for best, group, species in neat(task, s):
        yield Round(
            lambda at, best=best: best.answer(_from_zero(at)), [one.score for one in group],
            lambda best=best, species=species: [*_genome(best), *_species(species, s.members)],
            {"Hidden nodes": str(best.hidden()), "Links": str(sum(link[3] for link in best.links.values())), "Species": str(len(species))},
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


def painting(task, s):
    """HyperNEAT (Stanley, D'Ambrosio and Gauci 2009)."""
    kinds = ("sigmoid", "sine", "bell", "line")
    course = neat(task, s, Book(5), lambda one: _large(painted(one), task.inputs), kinds)
    for best, group, species in course:
        weights = painted(best)
        yield Round(
            lambda at, w=weights: _large(w, at), [one.score for one in group],
            lambda best=best, w=weights: [*_genome(best, low=-0.5), *_painting(w)],
            {"Hidden nodes of the painter": str(best.hidden()), "Weights that it paints": str(4 * WIDE), "Species": str(len(species))},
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


def _net(s):
    return Shape([s.nodes] * s.layers)


def _fixed(shape, row, scores, **facts):
    return Round(
        lambda at, row=row: shape.answer(row, at), scores,
        lambda row=row: _layers(shape, row), {"Weights": str(shape.many), **facts},
    )  # fmt: skip


def weights(task, s):
    """Such and others 2017: no crossing, only noise on the weights, and the best twenty have children."""
    rng, shape = task.rng, _net(s)
    group = [shape.start(rng) for _ in range(s.members)]
    scores = [task.score(shape.answer(row, task.inputs)) for row in group]
    while True:
        order = np.argsort(-np.array(scores), kind="stable")
        yield _fixed(shape, group[order[0]], scores)
        parents = order[: max(s.members // 5, 1)]
        born, new = [group[order[0]]], [scores[order[0]]]
        while len(born) < s.members and not task.over:
            born.append(
                group[parents[rng.integers(len(parents))]] + s.noise * rng.normal(size=shape.many)
            )
            new.append(task.score(shape.answer(born[-1], task.inputs)))
        group, scores = born, new


def cloud(task, s):
    """The evolution strategy of Salimans and others 2017: a cloud around one network, in pairs of opposite
    throws. Their ranks say where to go."""
    rng, shape = task.rng, _net(s)
    row, slow, fast, k = shape.start(rng), 0.0, 0.0, 0
    half = max(s.members // 2, 2)
    middle = task.score(shape.answer(row, task.inputs))
    while True:
        throws = rng.normal(size=(half, shape.many))
        throws = np.concatenate([throws, -throws])
        scores = [task.score(shape.answer(row + s.width * t, task.inputs)) for t in throws]
        yield _fixed(shape, row, [middle, *scores])
        rank = np.empty(len(scores))
        rank[np.argsort(scores, kind="stable")] = np.arange(len(scores))
        way = (rank / (len(scores) - 1) - 0.5) @ throws / (len(scores) * s.width)
        k += 1
        slow, fast = 0.9 * slow + 0.1 * way, 0.999 * fast + 0.001 * way**2
        row = row + s.rate * (slow / (1 - 0.9**k)) / (np.sqrt(fast / (1 - 0.999**k)) + 1e-8)
        middle = task.score(shape.answer(row, task.inputs))


def slope(task, s):
    """For comparison: the same network, trained the usual way with Adam."""
    shape = _net(s)
    row, slow, fast, k = shape.start(task.rng), 0.0, 0.0, 0
    while True:
        scores = []
        for _ in range(5):
            scores.append(task.score(shape.answer(row, task.inputs)))
            if task.over:
                break
            way = shape.slope(row, task.inputs, task.orange.astype(float))
            k += 1
            slow, fast = 0.9 * slow + 0.1 * way, 0.999 * fast + 0.001 * way**2
            row = row - s.rate * (slow / (1 - 0.9**k)) / (np.sqrt(fast / (1 - 0.999**k)) + 1e-8)
        yield _fixed(shape, row, scores)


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
            {"Best shape": " – ".join(map(str, best[0].sizes)) + f", {best[0].kind}", "Shapes tried": str(age)},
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
    "growing": "All begin without hidden nodes. Now and then a link or a node is added, and species (the bar) give new ones time.",
    "painting": "A small network paints the weights of a large one (the table). Colors are what its nodes calculate.",
    "weights": "The shape stays. Children are copies of good networks with noise on all weights.",
    "cloud": "All throws together say where to go. The network in the picture is the middle of the cloud.",
    "aging": "Every dot is a shape that has been trained for a moment. The oldest one (red) dies, however good it is.",
    "slope": "No evolution: every step follows the slope of the loss.",
    "chance": "Networks with weights by chance. The best one is remembered.",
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
            [(percent(here), "of the points are right"), (str(looks), f"looks at all points, round {k + 1}")],
            {"score, 1 is perfect": {"best": max(one.scores), "average": float(np.mean(one.scores))}},
            {
                f"Of {OTHERS} other seeds": f"{there} get all points right",
                "Looks that takes, in the middle": "–" if middle is None else f"{middle:.0f}",
                "Points right in the end, in the middle": percent(part),
                **one.facts,
            },
            BOX,
        )  # fmt: skip


def _say(task):
    if task.found:
        return f"All points are on the right side, after {task.found} looks."
    return "The looks are used up, and some points are still on the wrong side."


def _method(way):
    return lambda s: _frames(way, s)


def _members(value):
    return Dial("members", "Networks in the group", value, 10, 200, whole=True)


NEAT = (
    _members(100),
    Dial("jump", "Largest change of a weight", 2.5, 0.05, 5),
    Dial("new_node", "Chance for a new node", 0.03, 0, 0.3),
    Dial("new_link", "Chance for a new link", 0.05, 0, 0.5),
    Dial("apart", "How different a new species is", 3, 0.5, 8),
)
SHAPE = (
    Dial("nodes", "Nodes in a layer", 6, 1, 12, whole=True),
    Dial("layers", "Hidden layers", 1, 1, 3, whole=True),
)
GROWING = Lab(
    "Networks that grow",
    "No slope is needed to train a network: try some, keep the good ones, change them a little. On the left is what the best network answers everywhere, on the right the network itself. Blue links are positive, orange ones negative.",
    {
        "growing": Method("NEAT, a network that grows", "It begins with nothing between the inputs and the result (Stanley and Miikkulainen 2002). Links and nodes are added by chance, and new shapes compete only within their own species at first.", _method("growing"), NEAT),
        "painting": Method("HyperNEAT, a network that paints one", "NEAT evolves a small network, and this one says how strong every link of a large network is, from where to where it goes (Stanley and others 2009). It was made for networks with thousands of links. Here the large one has 48.", _method("painting"), NEAT),
        "weights": Method("Genetic algorithm on the weights", "The shape is given. The best fifth has children, with noise on every weight and no crossing (Such and others 2017).", _method("weights"), (_members(100), *SHAPE, Dial("noise", "Noise on the weights", 0.3, 0.01, 2))),
        "cloud": Method("Evolution strategy", "One network and a cloud of small changes around it. The ranks of all of them say where to go (Salimans and others 2017). Thousands of computers can share this work.", _method("cloud"), (_members(40), *SHAPE, Dial("width", "Width of the cloud", 0.3, 0.01, 2), Dial("rate", "Learning rate", 0.1, 0.005, 0.5))),
        "aging": Method("Evolution of shapes, the oldest dies", "Only the number of nodes and what they calculate is inherited. Every child is trained by its slope for 40 steps (Real and others 2019).", _method("aging"), (Dial("alive", "Living shapes", 12, 3, 40, whole=True), Dial("drawn", "Drawn to be the parent", 4, 1, 12, whole=True))),
        "slope": Method("The usual way: the slope", "For comparison: the same network, trained with Adam. When there is a slope, nothing here is faster.", _method("slope"), (*SHAPE, Dial("rate", "Learning rate", 0.1, 0.005, 0.5))),
        "chance": Method("Pure chance", "Weights by chance.", _method("chance"), (_members(100), *SHAPE)),
    },
    (
        Choice("data", "Points", {"ring": "a ring", "four": "four corners (XOR)", "squares": "four squares", "moons": "two moons", "spiral": "two spirals"}),
        Dial("looks", "Looks at all points", 6000, 200, 10000, whole=True),
        Dial("seed", "Seed", 1, 0, 99, whole=True),
    ),
    (
        Example("Four corners", "The classic test: opposite corners have the same color, and one straight line cannot part them. NEAT begins with no hidden node at all and has to grow one. The bar below shows the species, in which new shapes are left in peace for a while.", "growing", {"data": "four", "members": 150, "looks": 8000}),
        Example("Growing a ring", "The border has to close around the orange points. The network grows link by link. It is slower than a genetic algorithm that was given a good shape from the start.", "growing", {"data": "ring"}),
        Example("Only the weights", "Six nodes in one layer, and nothing but noise and selection. All 5 other seeds get the ring right, after about 4400 looks at the points. The slope needs 39.", "weights", {"data": "ring"}),
        Example("A cloud that walks", "An evolution strategy pulls all throws together into one step. This is how large networks were trained to play games without a slope.", "cloud", {"data": "moons"}),
        Example("Shapes that breed", "Two spirals are too hard for six nodes in one layer, even with the slope. Here the shapes breed: how many nodes, how many layers, and which bend. Each one is trained for a moment only, and the oldest dies. 2 of 5 seeds find a shape that gets all points right, the others miss one or two.", "aging", {"data": "spiral"}),
        Example("A network that paints a network", "The small network on top evolves. It is asked about every link of a large one and answers with its weight, here in the table. So neighbouring links have similar weights. For a task as small as this that is more hindrance than help.", "painting", {"data": "moons"}),
        Example("When there is a slope", "The same six nodes, trained the usual way. It takes 39 looks, where evolution needs thousands. Evolution is for what has no slope.", "slope", {"data": "ring"}),
    ),
    equal=True,
    rules=False,
)  # fmt: skip
