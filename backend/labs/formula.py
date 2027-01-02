"""Formulas that breed: evolution that looks for a formula through some points, written in five ways."""

import math
from dataclasses import dataclass

import numpy as np

from core.told import equation, line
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
    shown,
    within,
    words,
)

OTHERS = 8  # so many other seeds show whether it is chance
MOST_GIVEN = 60  # rows of a table
CLOSE = 0.01  # every point has to be so near for a formula to count as found
TWO, ONE, ENDS = "+-*/", ("sin",), ("x", "1", "2")
# The first three are tests that others use too (Nguyen 1, 2 and 6). The second one is that of Koza.
DATA = {
    "three": ("x³ + x² + x", lambda x: x**3 + x**2 + x),
    "four": ("x⁴ + x³ + x² + x", lambda x: x**4 + x**3 + x**2 + x),
    "waves": ("sin x + sin(x + x²)", lambda x: np.sin(x) + np.sin(x + x**2)),
    "corner": ("corner, |x|", np.abs),
    "own": ("only your own points", None),
}


def apply_(name, a, b=None):
    if name == "+":
        return a + b
    if name == "-":
        return a - b
    if name == "*":
        return a * b
    if name == "/":
        # Koza 1992: whatever is divided by nothing is one.
        small = np.abs(b) < 1e-3
        return np.where(small, 1.0, a / np.where(small, 1.0, b)) if small.any() else a / b
    return np.sin(a)


def ends_(x):
    return {"x": x, "1": np.ones_like(x), "2": np.full_like(x, 2.0)}


# ---- A formula as a tree: ("+", left, right), ("sin", inner) or ("x",)


def value(tree, given):
    """`given` is what `ends_` makes of the places x."""
    name = tree[0]
    if len(tree) == 1:
        return given[name]
    if len(tree) == 2:
        return np.sin(value(tree[1], given))
    return apply_(name, value(tree[1], given), value(tree[2], given))


def size(tree):
    return 1 + sum(map(size, tree[1:]))


def depth(tree):
    return 1 + max(map(depth, tree[1:]), default=0)


def write(tree, outer=False):
    name = tree[0]
    if len(tree) == 1:
        return name
    if name == "sin":
        return f"sin({write(tree[1], True)})"
    text = f"{write(tree[1])} {name.replace('*', '×').replace('-', '−')} {write(tree[2])}"
    return text if outer else f"({text})"


def places(tree, path=(), inner=None, outer=None):
    """The ways to the parts of a tree that have parts themselves, and to the ends."""
    inner, outer = ([], []) if inner is None else (inner, outer)
    (inner if len(tree) > 1 else outer).append(path)
    for k in range(1, len(tree)):
        places(tree[k], (*path, k), inner, outer)
    return inner, outer


def some_place(rng, tree):
    """As Koza did: an end only once in ten times."""
    inner, outer = places(tree)
    from_ = inner if inner and (rng.random() < 0.9 or not outer) else outer
    return from_[int(rng.random() * len(from_))]


def part_at(tree, path):
    for k in path:
        tree = tree[k]
    return tree


def swapped(tree, path, new):
    """The tree with another part at one place."""
    if not path:
        return new
    k = path[0]
    return (*tree[:k], swapped(tree[k], path[1:], new), *tree[k + 1 :])


def grown(rng, deep, full=False):
    """A tree by chance. `full`: every branch goes all the way down."""
    if deep <= 1 or (not full and rng.random() < 0.3):
        return (ENDS[_end(rng)],)
    if rng.random() < 0.15:
        return ("sin", grown(rng, deep - 1, full))
    return (TWO[rng.integers(4)], grown(rng, deep - 1, full), grown(rng, deep - 1, full))


def _end(rng):
    """x twice as often as the two numbers together."""
    return 0 if rng.random() < 0.67 else int(rng.integers(1, 3))


class Search:
    """Asks how far formulas are from the points, and counts."""

    def __init__(self, x, y, rng, most):
        self.given, self.y, self.rng, self.most = ends_(x), y, rng, most
        self.tries, self.best, self.found = 0, np.inf, None

    def far(self, values):
        """The average distance to the points."""
        self.tries += 1
        if values is None:
            return 1e6
        with np.errstate(all="ignore"):
            away = np.abs(values - self.y)
            far = float(away.sum()) / len(away)
        # Formulas that are equal in mathematics differ in the last digits of a sine, and not on every
        # computer in the same way. Rounded they are equal, so that a seed leads to the same search.
        far = float(f"{far:.10g}") if math.isfinite(far) and far < 1e6 else 1e6
        if far < self.best:
            self.best = far
            if away.max() < CLOSE and self.found is None:
                self.found = self.tries
        return far

    @property
    def over(self):
        return self.found is not None or self.tries >= self.most


@dataclass
class Round:
    best: object  # the best of the round, as it is written down
    far: list  # how far each one is
    sizes: list  # how many parts each formula has
    curves: list  # some of the others, to be drawn
    facts: dict
    fresh: tuple = ()  # the way to the part that came from the other parent


def _winner(rng, far, many=5):
    return min((int(k) for k in rng.integers(len(far), size=many)), key=far.__getitem__)


# ---- The methods


def trees(search, s):
    """Genetic programming (Koza 1992)."""
    rng, count = search.rng, s.members
    group = [grown(rng, 2 + k % 4, k % 8 < 4) for k in range(count)]
    far = [search.far(value(tree, search.given)) for tree in group]
    fresh = [()] * count
    while True:
        top = int(np.argmin(far))
        yield Round(
            group[top], far, [size(t) for t in group], group[:: max(count // 16, 1)], {}, fresh[top]
        )
        born, new, marks = [group[top]], [far[top]], [()]
        while len(born) < count and not search.over:
            one = group[_winner(rng, far)]
            path = some_place(rng, one)
            if rng.random() < s.crossed:
                other = group[_winner(rng, far)]
                piece = part_at(other, some_place(rng, other))
            else:
                piece = grown(rng, 3)
            child = swapped(one, path, piece)
            if depth(child) > s.deepest:
                child, path = one, ()
            born.append(child)
            marks.append(path)
            new.append(search.far(value(child, search.given)))
        group, far, fresh = born, new, marks


class Net:
    """Cartesian genetic programming (Miller and Thomson 2000): nodes in a row, each one with an
    operation and two earlier nodes. Many are not used at all."""

    FIRST = len(ENDS)

    def __init__(self, kinds, inputs, out):
        self.kinds, self.inputs, self.out = kinds, inputs, out

    @classmethod
    def any_(cls, rng, count):
        inputs = np.array([cls._input(rng, k) for k in range(count)])
        return cls(rng.integers(5, size=count), inputs, cls.FIRST + count - 1 - rng.integers(3))

    @classmethod
    def _input(cls, rng, k):
        return [
            _end(rng) if k == 0 or rng.random() < 0.4 else cls.FIRST + rng.integers(k)
            for _ in range(2)
        ]

    def used(self):
        """The nodes on the way to the result, the last one first."""
        todo, seen = [self.out], set()
        while todo:
            k = todo.pop()
            if k in seen or k < self.FIRST:
                continue
            seen.add(k)
            kind = self.kinds[k - self.FIRST]
            todo += self.inputs[k - self.FIRST][: 1 if kind == 4 else 2].tolist()
        return sorted(seen)

    def value(self, given):
        all_ = dict(enumerate(given.values()))
        with np.errstate(all="ignore"):
            for k in self.used():
                kind, (a, b) = self.kinds[k - self.FIRST], self.inputs[k - self.FIRST]
                all_[k] = (
                    apply_("sin", all_[a]) if kind == 4 else apply_(TWO[kind], all_[a], all_[b])
                )
        return all_[self.out]

    def write(self, k=None, most=70):
        k = self.out if k is None else k
        if k < self.FIRST:
            return ENDS[k]
        kind, (a, b) = self.kinds[k - self.FIRST], self.inputs[k - self.FIRST]
        if kind == 4:
            return f"sin({self.write(a, most)})"
        left = self.write(a, most)
        if len(left) > most:
            return left
        return f"({left} {TWO[kind].replace('*', '×').replace('-', '−')} {self.write(b, most)})"

    def changed(self, rng, rate):
        kinds, inputs, out = self.kinds.copy(), self.inputs.copy(), self.out
        for k in np.flatnonzero(rng.random(len(kinds)) < rate):
            kinds[k] = rng.integers(5)
        for k, j in np.argwhere(rng.random(inputs.shape) < rate):
            inputs[k, j] = self._input(rng, k)[0]
        if rng.random() < rate:
            out = self.FIRST + int(rng.integers(len(kinds)))
        return Net(kinds, inputs, out)


def wires(search, s):
    """One parent and four children. A child that is just as good takes over: so what is not used
    may change without anybody noticing, until it is used."""
    rng = search.rng
    parent = Net.any_(rng, s.nodes)
    far, silent = search.far(parent.value(search.given)), 0
    while True:
        seen, tall, sizes = [], [], []
        for _ in range(s.together // 4):
            brood = [parent.changed(rng, s.change / 100) for _ in range(4)]
            new = [search.far(one.value(search.given)) for one in brood]
            k = int(np.argmin(new))
            seen.append(brood[-1])
            tall += new
            sizes.append(len(parent.used()))
            if new[k] <= far:
                silent += new[k] == far
                parent, far = brood[k], new[k]
            if search.over:
                break
        yield Round(
            parent, [far, *tall], sizes, seen[:: max(len(seen) // 12, 1)],
            {"Active nodes": f"{len(parent.used())} of {s.nodes}", "Neutral mutations": str(silent)},
        )  # fmt: skip


class Program:
    """Linear genetic programming: a list of steps that write into four places."""

    def __init__(self, steps):
        self.steps = steps  # rows of: operation, from, from, to

    @staticmethod
    def any_(rng, count):
        return Program(
            np.column_stack(
                [
                    rng.integers(5, size=count),
                    rng.integers(7, size=(count, 2)),
                    rng.integers(4, size=count),
                ]
            )
        )

    def value(self, given):
        held = [given["x"]] * 4
        given = list(given.values())
        with np.errstate(all="ignore"):
            for kind, a, b, to in self.used():
                left, right = ((held if j < 4 else given)[j % 4] for j in (a, b))
                held[to] = apply_("sin", left) if kind == 4 else apply_(TWO[kind], left, right)
        return held[0]

    def used(self):
        """Without the steps whose result nobody reads."""
        wanted, kept = {0}, []
        for step in self.steps[::-1].tolist():
            kind, a, b, to = step
            if to in wanted:
                wanted.discard(to)
                wanted |= {j for j in ((a,) if kind == 4 else (a, b)) if j < 4}
                kept.append(step)
        return kept[::-1]

    def write(self, most=70):
        held, given = ["x"] * 4, list(ENDS)
        for kind, a, b, to in self.used():
            left, right = ((held if j < 4 else given)[j % 4] for j in (a, b))
            text = (
                f"sin({left})"
                if kind == 4
                else f"({left} {TWO[kind].replace('*', '×').replace('-', '−')} {right})"
            )
            held[to] = text if len(text) < 4 * most else text[: 4 * most]
        return held[0]


def lists(search, s):
    """Linear genetic programming (Brameier and Banzhaf 2001)."""
    rng, count = search.rng, s.members
    group = [Program.any_(rng, int(rng.integers(3, 12))) for _ in range(count)]
    far = [search.far(one.value(search.given)) for one in group]
    while True:
        top = int(np.argmin(far))
        yield Round(
            group[top], far, [len(one.used()) for one in group], group[:: max(count // 16, 1)],
            {"Effective instructions": f"{len(group[top].used())} of {len(group[top].steps)}"},
        )  # fmt: skip
        born, new = [group[top]], [far[top]]
        while len(born) < count and not search.over:
            one, other = (group[_winner(rng, far)].steps for _ in range(2))
            if rng.random() < s.crossed:
                a, b = np.sort(rng.integers(len(one) + 1, size=2))
                c, d = np.sort(rng.integers(len(other) + 1, size=2))
                steps = np.concatenate([one[:a], other[c:d], one[b:]])
                if not 1 <= len(steps) <= 24:
                    steps = one.copy()
            else:
                steps = one.copy()
            if rng.random() < 0.5:
                k, j = rng.integers(len(steps)), rng.integers(4)
                steps[k, j] = Program.any_(rng, 1).steps[0, j]
            born.append(Program(steps))
            new.append(search.far(born[-1].value(search.given)))
        group, far = born, new


HEAD = 10
SIGNS = (*TWO, "s", *ENDS)  # s stands for the sine


def unfolded(row):
    """Gene expression programming (Ferreira 2001): the row is read level by level into a tree.
    Returns the tree and how many of the signs are used."""
    kinds, children, at, level = [], [], 0, [0]
    kinds.append(row[0])
    at = 1
    children.append([])
    while level:
        below = []
        for k in level:
            many = 2 if row[k] < 4 else 1 if row[k] == 4 else 0
            children[k] = list(range(at, at + many))
            for j in children[k]:
                children.append([])
                below.append(j)
            at += many
        level = below

    def build(k):
        name = SIGNS[row[k]]
        return ("sin" if name == "s" else name, *(build(j) for j in children[k]))

    return build(0), at


def rows(search, s):
    rng, count, long = search.rng, s.members, 2 * HEAD + 1

    def sign(place):
        """In the head anything, in the tail only x and numbers. So every row is a formula."""
        if place < HEAD and rng.random() < 0.65:
            return 4 if rng.random() < 0.15 else int(rng.integers(4))
        return 5 + _end(rng)

    def look(row):
        tree, used = unfolded(row)
        with np.errstate(all="ignore"):
            return tree, used, search.far(value(tree, search.given))

    group = [np.array([sign(j) for j in range(long)]) for _ in range(count)]
    seen = [look(row) for row in group]
    while True:
        far = [one[2] for one in seen]
        top = int(np.argmin(far))
        yield Round(
            (seen[top][0], group[top], seen[top][1]), far, [one[1] for one in seen],
            [one[0] for one in seen[:: max(count // 16, 1)]],
            {"Symbols in use": f"{seen[top][1]} of {long}"},
        )  # fmt: skip
        born, new = [group[top]], [seen[top]]
        while len(born) < count and not search.over:
            row = group[_winner(rng, far)].copy()
            if rng.random() < s.crossed:
                other = group[_winner(rng, far)]
                a, b = np.sort(rng.integers(long + 1, size=2))
                row[a:b] = other[a:b]
            for j in np.flatnonzero(rng.random(long) < s.flips / long):
                row[j] = sign(j)
            if rng.random() < 0.1:
                # A piece jumps into the head, or an operation to the front.
                a = rng.integers(long - 3)
                piece = row[a : a + rng.integers(1, 4)].copy()
                to = rng.integers(1, HEAD)
                row[:HEAD] = np.concatenate([row[:to], piece, row[to:HEAD]])[:HEAD]
            if rng.random() < 0.1:
                first = np.flatnonzero(row[:HEAD] < 5)
                if len(first):
                    a = first[rng.integers(len(first))]
                    row[:HEAD] = np.concatenate([row[a : a + 3], row[:HEAD]])[:HEAD]
            born.append(row)
            new.append(look(row))
        group, seen = born, new


def spoken(numbers, most=60):
    """Grammatical evolution (Ryan, Collins and O'Neill 1998): each number chooses one of the ways
    the grammar offers. None if the numbers run out. Returns also how many numbers were used."""
    used = 0

    def next_():
        nonlocal used
        if used >= 2 * len(numbers) or used > most:
            raise StopIteration
        used += 1
        return int(numbers[(used - 1) % len(numbers)])

    def formula():
        # formula ::= (formula operation formula) | sin(formula) | end | end
        way = next_() % 5
        if way < 2:
            left = formula()
            name = TWO[next_() % 4]
            return (name, left, formula())
        if way == 2:
            return ("sin", formula())
        # end ::= x | x | 1 | 2
        return (("x", "x", "1", "2")[next_() % 4],)

    try:
        return formula(), used
    except StopIteration:
        return None, used


def grammar(search, s):
    rng, count, long = search.rng, s.members, 40

    def look(row):
        tree, used = spoken(row)
        with np.errstate(all="ignore"):
            return tree, used, search.far(None if tree is None else value(tree, search.given))

    group = [rng.integers(256, size=long) for _ in range(count)]
    seen = [look(row) for row in group]
    while True:
        far = [one[2] for one in seen]
        top = int(np.argmin(far))
        yield Round(
            (seen[top][0] or ("x",), group[top], min(seen[top][1], long)), far,
            [size(one[0]) for one in seen if one[0]] or [1],
            [one[0] for one in seen[:: max(count // 16, 1)] if one[0]],
            {"Codons in use": f"{min(seen[top][1], long)} of {long}", "Invalid children": str(sum(one[0] is None for one in seen))},
        )  # fmt: skip
        born, new = [group[top]], [seen[top]]
        while len(born) < count and not search.over:
            row = group[_winner(rng, far)].copy()
            if rng.random() < s.crossed:
                cut = rng.integers(1, max(min(seen[top][1], long), 2))
                row[cut:] = group[_winner(rng, far)][cut:]
            for j in np.flatnonzero(rng.random(long) < s.flips / long):
                row[j] = rng.integers(256)
            born.append(row)
            new.append(look(row))
        group, seen = born, new


def chance(search, s):
    best = None
    while True:
        group = []
        far = []
        while len(group) < s.members and not search.over:
            tree = grown(search.rng, int(search.rng.integers(2, 7)))
            group.append(tree)
            with np.errstate(all="ignore"):
                far.append(search.far(value(tree, search.given)))
        k = int(np.argmin(far))
        if best is None or far[k] < best[1]:
            best = group[k], far[k]
        yield Round(best[0], far, [size(t) for t in group], group[:: max(len(group) // 16, 1)], {})


WAYS = {
    "trees": trees,
    "wires": wires,
    "lists": lists,
    "rows": rows,
    "grammar": grammar,
    "chance": chance,
}


# ---- What is shown


PICTURE = {"three": (-1.2, 3.2), "four": (-0.6, 4.2), "waves": (-1.4, 2.0), "corner": (-0.6, 1.4)}
SKETCH = np.array([(-1.7, -1.2), (-1, 0.4), (-0.3, 1.1), (0.4, 0.9), (1.1, -0.1), (1.7, -1.4)])
BOX, RIGHT = (-2.1, -2.6, 6.5, 2.2), (2.6, 6.3)


class Points:
    """The points, and how they are scaled for the picture."""

    def __init__(self, name, added, own=None):
        # x and y are the numbers of the formula: those of a table as they are, without a scale.
        self.shift = 0.0
        if own:
            x, y = own.x[:, 0], own.answer
            some = np.linspace(0, len(x) - 1, min(len(x), MOST_GIVEN)).round().astype(int)
            some = np.argsort(x)[some]
            at = np.column_stack([own.curve(2.0)[0], np.zeros(len(x))])[some]
            self.shift, self.wide = (x.min() + x.max()) / 2, np.ptp(x) / 2
            self.middle, self.tall = (y.min() + y.max()) / 2, max(np.ptp(y) / 3.4, 1e-9)
            self.x, self.y = x[some], y[some]
            at[:, 1] = self.up(self.y)
            self.at = at
            return
        low, high = PICTURE.get(name, (-2, 2))
        self.wide = 1.0 if name in PICTURE else 2.0
        self.middle, self.tall = (low + high) / 2, (high - low) / 4
        added = np.reshape(added, (-1, 2)).astype(float)
        if name == "own":
            at = added if len(added) else SKETCH
        else:
            x = np.linspace(-1, 1, 21)
            at = np.column_stack([x * 2, self.up(DATA[name][1](x))])
            at = np.concatenate([at, added])
        self.at = at
        self.x, self.y = self.across(at[:, 0]), at[:, 1] * self.tall + self.middle

    def across(self, x):
        return x * self.wide / 2 + self.shift

    def up(self, y):
        return (y - self.middle) / self.tall


def _made(way, s, seed):
    points = Points(s.data, s.added, of_desk(s))
    search = Search(
        points.x, points.y, np.random.default_rng([seed, list(WAYS).index(way)]), s.tries
    )
    return points, search, WAYS[way](search, s)


def ends(way, s):
    found, parts = [], []
    for k in range(OTHERS):
        _points, search, course = _made(way, s, 1000 + s.seed + k)
        next(one for one in course if search.over)
        found.append(search.found)
        parts.append(search.best)
    there = [one for one in found if one]
    return len(there), float(np.median(parts))


def _tree(tree, fresh=(), top=1.9, low=-1.9):
    """Drawn from the top. The part that came from the other parent is orange."""
    spots, links, names, kinds = [], [], [], []
    deep, free = max(depth(tree), 2), [0]

    def put(part, level, new, path):
        new = new or (bool(fresh) and path == fresh)
        if len(part) == 1:
            x = free[0]
            free[0] += 1
            below = []
        else:
            below = [put(one, level + 1, new, (*path, k)) for k, one in enumerate(part[1:], 1)]
            x = np.mean([spots[k][0] for k in below])
        spots.append((x, level))
        names.append(part[0].replace("*", "×").replace("-", "−"))
        kinds.append(1 if new else 0)
        links.extend((len(spots) - 1, k) for k in below)
        return len(spots) - 1

    put(tree, 0, False, ())
    at = np.array(spots, dtype=float)
    wide = max(free[0] - 1, 1)
    left, right = RIGHT
    middle = (left + right) / 2
    room = min(right - left, 0.55 * wide)
    at = np.column_stack([
        middle + (at[:, 0] / wide - 0.5) * room if free[0] > 1 else np.full(len(at), middle),
        top - at[:, 1] * min((top - low) / (deep - 1), 0.6),
    ])  # fmt: skip
    return _graph(at, links, names, kinds)


def _graph(at, links, names, kinds):
    layers = [lines([at[[a, b]] for a, b in links], "soft", width=1.3, alpha=0.7)] if links else []
    if len(at) > 45:
        return [*layers, dots(at, kinds, size=0.9)]
    return [*layers, dots(at, "panel", size=2.3), words(at, names, color=kinds, size=13)]


def _net(net):
    """All nodes, five in a column. Only those that are used are bright."""
    used, count, first = set(net.used()), len(net.kinds), Net.FIRST
    columns = max(math.ceil(count / 5), 1)
    left, right = RIGHT
    at = {k: (left - 0.1, 0.9 - 0.9 * k) for k in range(first)}
    for k in range(count):
        column, row = divmod(k, 5)
        at[first + k] = (
            left + 0.4 + (right - left - 0.4) * column / max(columns - 1, 1),
            1.7 - 0.85 * row - 0.2 * (column % 2),
        )
    pale, bright = [], []
    for k in range(count):
        for j in net.inputs[k][: 1 if net.kinds[k] == 4 else 2].tolist():
            (bright if first + k in used else pale).append([at[j], at[first + k]])
    named = [first + k for k in range(count)]
    signs = [
        ("sin" if net.kinds[k] == 4 else TWO[net.kinds[k]]).replace("*", "×").replace("-", "−")
        for k in range(count)
    ]
    return [
        lines(pale, "soft", width=0.8, alpha=0.13),
        lines(bright, 0, width=1.6, alpha=0.8),
        dots([at[k] for k in named], "panel", size=2.2),
        dots([at[net.out]], 2, size=2.6, ring=True),
        words([at[k] for k in named if k in used], [signs[k - first] for k in named if k in used], color=0, size=13),
        words([at[k] for k in named if k not in used], [signs[k - first] for k in named if k not in used], color="soft", size=11, alpha=0.6),
        words([at[k] for k in range(first)], list(ENDS), color="ink", size=13),
    ]  # fmt: skip


def _list(program):
    """Step under step. Those whose result nobody reads are grey."""
    names = [*"abcd", *ENDS]
    kept, steps = program.used(), program.steps.tolist()
    marks, left = [], list(kept)
    for step in steps[::-1]:
        marks.append(bool(left) and step == left[-1])
        if marks[-1]:
            left.pop()
    marks = marks[::-1]
    texts = [
        f"{names[to]} = sin {names[a]}"
        if kind == 4
        else f"{names[to]} = {names[a]} {TWO[kind].replace('*', '×').replace('-', '−')} {names[b]}"
        for kind, a, b, to in steps
    ]
    half = 12
    at = [(3.5 + 1.9 * (k // half), 1.8 - 0.32 * (k % half)) for k in range(len(texts))]
    layers = []
    for wanted, more in (
        (True, {"color": 0, "size": 13}),
        (False, {"color": "soft", "size": 12, "alpha": 0.6}),
    ):
        some = [k for k, mark in enumerate(marks) if mark == wanted]
        if some:
            layers.append(words([at[k] for k in some], [texts[k] for k in some], **more))
    return layers


def _row(signs, used, rows_):
    """What is inherited, in a few lines above the tree. The part that is not read is grey."""
    count, left, right = len(signs), *RIGHT
    each = math.ceil(count / rows_)
    at = [
        (left + (right - left) * (k % each) / (each - 1), 2.0 - 0.22 * (k // each))
        for k in range(count)
    ]
    layers = [words(at[:used], signs[:used], color=1, size=10)]
    return layers + (
        [words(at[used:], signs[used:], color="soft", size=10, alpha=0.6)] if used < count else []
    )


def _drawn(way, one):
    """The best formula of a round: how it is drawn, its values and its text."""
    best = one.best
    if way in ("trees", "chance"):
        return (
            _tree(best, one.fresh),
            lambda given: value(best, given),
            write(best, True),
            size(best),
        )
    if way in ("wires", "lists"):
        layers = _net(best) if way == "wires" else _list(best)
        return layers, best.value, best.write(), len(best.used())
    tree, row, used = best
    signs = [SIGNS[k] for k in row] if way == "rows" else [str(k) for k in row]
    signs = [one.replace("*", "×").replace("-", "−") for one in signs]
    return (
        [
            *_row(signs, used, 2 if way == "rows" else 4),
            *_tree(tree, top=1.35 if way == "rows" else 0.95),
        ],
        lambda given: value(tree, given),
        write(tree, True),
        size(tree),
    )


SAYS = {
    "trees": "Subtree crossover: the orange branch of the child comes from the other parent.",
    "wires": "Only the blue nodes are active. The grey ones mutate without any effect, and may become active later.",
    "lists": "Four registers, a to d, all start as x. The output is register a at the end. Grey instructions have no effect.",
    "rows": "The genome is the string of symbols (orange). Read level by level, it always gives a valid formula.",
    "grammar": "The genome is the list of integers (orange). Each one selects a production rule of the grammar.",
    "chance": "New random formulas. Only the best one is remembered.",
}


def _frames(way, s):
    points, search, course = _made(way, s, s.seed)
    history = []
    for one in course:
        history.append((one, search.tries, search.best))
        if search.over:
            break
    if len(history) == 1:
        history *= 2
    there, middle = ends(way, s)
    last, wanted = len(history) - 1, shown(len(history) - 1, 60)
    fine = np.linspace(-2, 2, 81)
    given = ends_(points.across(fine))
    for k, (one, tries, _best) in enumerate(history):
        if k not in wanted:
            continue
        drawing, best_value, text, parts = _drawn(way, one)
        with np.errstate(all="ignore"):
            others = [points.up(_value(form, given)) for form in one.curves]
            curve = points.up(np.asarray(best_value(given), dtype=float))
            far = min(one.far)
        yield Frame(
            k,
            _say(search, parts) if k == last else SAYS[way],
            [
                lines(within(fine, _whole(others), -2.15, 2.15), "soft", width=1, alpha=0.22),
                lines(within(fine, _whole([curve]), -2.15, 2.15), 0, width=3),
                dots(points.at, 1, size=1),
                *drawing,
                words([(2.2, -2.45)], [text if len(text) <= 58 else text[:56] + " …"], color=0, size=13),
            ],
            [(number(far), "mean absolute error"), (str(tries), f"formulas evaluated, iteration {k + 1}")],
            {
                "error (log)": {"best": _log(far), "population median": _log(float(np.median(one.far)))},
                "nodes in the formula": {"best": float(parts), "population mean": float(np.mean(one.sizes))},
            },
            {
                f"With {OTHERS} other seeds": f"{there} fit exactly",
                "Their final error, median": number(middle),
                **one.facts,
            },
            BOX,
            _worked(one.best, search),
        )  # fmt: skip


class _Steps:
    """A formula with a number put in, in lines that are short enough to read."""

    def __init__(self):
        self.rows = []

    def put(self, name, sign, left, right=None):
        """`left` and `right` are (text, value, the numbers in it). Gives back the result as one of them."""
        a, x, names = left
        if sign == "sin":
            self.rows.append(line(f"{name} = sin({_bare(a)})", np.sin(x), **names))
            return name, float(np.sin(x)), {name: float(np.sin(x))}
        b, y, more = right
        found = float(apply_(sign, np.float64(x), np.float64(y)))
        if sign == "/" and abs(y) < 1e-3:
            self.rows.append(line(f"{name}", found))  # divided by nearly nothing: that is one
        else:
            self.rows.append(
                line(
                    f"{name} = {a} {sign} {b}",
                    found,
                    **names,
                    **{k: v for k, v in more.items() if k not in names},
                )
            )
        return name, found, {name: found}


def _bare(text):
    return (
        text[1:-1] if text.startswith("(") and text.endswith(")") and text.count("(") == 1 else text
    )


def _steps(best, x):
    """The rows from x to the answer of a formula, and the answer."""
    steps, ends = _Steps(), {"x": ("x", x, {"x": x}), "1": ("1", 1.0, {}), "2": ("2", 2.0, {})}
    if isinstance(best, Net):
        done = {k: ends[name] for k, name in enumerate(ENDS)}
        for k in best.used():
            kind, (a, b) = best.kinds[k - best.FIRST], best.inputs[k - best.FIRST]
            sign = "sin" if kind == 4 else TWO[kind]
            done[k] = steps.put(f"n_{k}", sign, done[a], None if kind == 4 else done[b])
        return steps.rows, done[best.out]
    if isinstance(best, Program):
        held = [ends["x"]] * 4
        for k, (kind, a, b, to) in enumerate(best.used(), 1):
            left, right = ((held if j < 4 else [*ends.values()])[j % 4] for j in (a, b))
            sign = "sin" if kind == 4 else TWO[kind]
            held[to] = steps.put(f"{'abcd'[to]}_{k}", sign, left, None if kind == 4 else right)
        return steps.rows, held[0]
    tree, count = best if isinstance(best[0], str) else best[0], [0]

    def go(part):
        if len(part) == 1:
            return ends[part[0]]
        below = [go(one) for one in part[1:]]
        count[0] += 1
        return steps.put(f"a_{count[0]}", part[0], *below)

    return steps.rows, go(tree)


def _worked(best, search):
    """The best formula at the point that it misses most, step by step, and its mean error."""
    with np.errstate(all="ignore"):
        tree = best[0] if isinstance(best, tuple) and not isinstance(best[0], str) else best
        found = np.broadcast_to(np.asarray(_value(tree, search.given), float), search.y.shape)
        off = np.abs(found - search.y)
        at = int(np.where(np.isfinite(off), off, -1).argmax())
        rows, (_name, last, _names) = _steps(best, float(search.given["x"][at]))
    x, y = search.given["x"][at], search.y[at]
    lead = f"The best formula at x = {number(x)}"
    if len(rows) > 10:
        lead += f", the last 10 of {len(rows)} operations"
    error = line("e = abs(f - y)", off[at], f=last, y=y)
    mean = line("E = S/N", off.mean(), S=off.sum(), N=len(off))
    # Without any operation the formula is only x or a number.
    first = [equation(lead, rows[-10:])] if rows else []
    return [
        *first,
        equation("Error at this point", error),
        equation("Mean absolute error over all points", mean),
    ]


def _value(form, given):
    return value(form, given) if isinstance(form, tuple) else form.value(given)


def _whole(paths):
    return [
        np.nan_to_num(np.asarray(path, dtype=float), nan=99, posinf=99, neginf=-99)
        for path in paths
    ]


def _log(far):
    return float(np.log10(min(max(far, 1e-4), 1e2)))


def _say(search, parts):
    if search.found:
        return f"Exact fit after {search.found} evaluations, with {parts} nodes."
    return "The evaluations are used up. The fit is close but not exact."


def _method(way):
    return lambda s: _frames(way, s)


def _members(value):
    return Dial("members", "Population size", value, 20, 500, whole=True)


CROSSED = Dial("crossed", "Crossover rate", 0.9, 0, 1)
FORMULA = Lab(
    "Symbolic regression",
    "An evolutionary search for a formula that fits the orange points. Left: the fitted curves. Right: how the best formula is encoded. The methods differ in the encoding: a tree, a graph, a list of instructions, a string of symbols, or a list of integers.",
    {
        "trees": Method("Genetic programming", "The original method (Koza 1992). Every formula is a tree, and crossover swaps subtrees.", _method("trees"), (_members(200), CROSSED, Dial("deepest", "Maximum tree depth", 7, 3, 9, whole=True))),
        "wires": Method("Cartesian genetic programming", "A graph of nodes (Miller and Thomson 2000). One parent, four children, no crossover. Most mutations hit inactive nodes and have no effect.", _method("wires"), (Dial("nodes", "Nodes", 40, 5, 60, whole=True), Dial("change", "Mutation rate, in percent", 5, 0.5, 30), Dial("together", "Evaluations per frame", 200, 20, 500, whole=True))),
        "lists": Method("Linear genetic programming", "The formula is a short program of register instructions (Brameier and Banzhaf 2001).", _method("lists"), (_members(200), CROSSED)),
        "rows": Method("Gene expression programming", "A string of symbols that is decoded into a tree (Ferreira 2001). Its tail contains only x and constants, so every string is a valid formula.", _method("rows"), (_members(200), CROSSED, Dial("flips", "Symbols mutated per child", 2, 0, 10))),
        "grammar": Method("Grammatical evolution", "A list of integers that select the rules of a grammar (Ryan and others 1998). A change near the start alters the meaning of everything after it.", _method("grammar"), (_members(200), CROSSED, Dial("flips", "Codons mutated per child", 2, 0, 10))),
        "chance": Method("Random search", "Random trees, without parents.", _method("chance"), (_members(200),)),
    },
    (
        Choice("data", "Target", {name: one[0] for name, one in DATA.items()}),
        Dial("tries", "Evaluation budget", 5000, 200, 10000, whole=True),
        Dial("seed", "Seed", 1, 0, 99, whole=True),
    ),
    (
        Example(
            "Genetic programming",
            "21 points on sin x + sin(x + x²), a standard benchmark. Every child gets a subtree from the other parent, shown in orange. With 5000 evaluations 1 of 8 seeds fits exactly, and the others end close.",
            "trees",
            {"data": "waves"},
        ),
        Example(
            "Neutral drift",
            "Of forty nodes only a few are connected to the output. The others keep mutating, because a child with equal fitness may replace the parent. Sometimes an inactive node becomes useful later.",
            "wires",
            {"data": "four"},
        ),
        Example(
            "Register programs",
            "The formula as a list of instructions with four registers. Grey instructions are introns: their results are never used. They protect the active ones during crossover.",
            "lists",
            {"data": "three"},
        ),
        Example(
            "Decoding level by level",
            "The string above is decoded into the tree below: the first symbol is the root, the next ones form the level below it. The grey rest is not used at the moment. 7 of 8 seeds find x⁴ + x³ + x² + x.",
            "rows",
            {"data": "four"},
        ),
        Example(
            "Low locality",
            "Each integer selects a grammar rule. If one near the start changes, all following ones mean something else. So children have little in common with their parents, and the method is hardly better than random search here.",
            "grammar",
            {"data": "four"},
        ),
        Example(
            "A function outside the set",
            "The function set has no absolute value, so the corner has to be approximated. The formulas get close and grow longer, but hardly any seed fits exactly.",
            "trees",
            {"data": "corner"},
        ),
        Example(
            "Your own points",
            "Click to add a few points, and the search fits a formula to them. The more nodes a formula has, the more it oscillates between the points.",
            "rows",
            {"data": "own"},
        ),
    ),
    clicks="Click to add a point",
    equal=False,
    rules=False,
    own=True,
)  # fmt: skip
