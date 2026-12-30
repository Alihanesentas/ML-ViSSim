"""Bits that breed: evolution on rows of zeros and ones, by crossing or by learning a model of the good ones."""

import math
from dataclasses import dataclass, field

import numpy as np

from labs.lab import Choice, Dial, Example, Frame, Lab, Method, cells, dots, lines, shown

OTHERS = 10  # so many other seeds show whether it is chance
FACE = """
..####..
.#....#.
#.#..#.#
#......#
#.#..#.#
#..##..#
.#....#.
..####..
"""


class Task:
    """What a row of bits is worth. The most is known for every one of them."""

    def __init__(self, name, blocks, scattered, seed):
        self.name, self.bits = name, 64 if name == "picture" else 4 * blocks
        rng = np.random.default_rng([seed, 5])
        self.goal = np.ones(self.bits, dtype=bool)
        if name == "picture":
            self.goal = np.array([one == "#" for one in "".join(FACE.split())])
        # Where the bits of a block stand: side by side, or anywhere.
        self.order = rng.permutation(self.bits) if scattered else np.arange(self.bits)
        self.most = float(self.bits)
        if name == "bag":
            self.weights = rng.integers(5, 40, self.bits)
            self.worth = np.maximum(self.weights + rng.integers(-5, 12, self.bits), 1)
            self.room = int(self.weights.sum() // 2)
            self.most, self.goal = _fullest(self.weights, self.worth, self.room)

    def values(self, rows):
        rows = np.asarray(rows, dtype=bool)
        if self.name == "picture":
            return (rows == self.goal).sum(axis=1).astype(float)
        if self.name == "ridge":
            return np.cumprod(rows[:, self.order], axis=1).sum(axis=1).astype(float)
        if self.name == "trap":
            right = rows[:, self.order].reshape(len(rows), -1, 4).sum(axis=2)
            # Three right ones are the worst, none is almost the best.
            return np.where(right == 4, 4, 3 - right).sum(axis=1).astype(float)
        over = np.maximum(rows @ self.weights - self.room, 0)
        # What is too heavy is worth less the heavier it is.
        return (rows @ self.worth - 3 * over).astype(float)

    def nearly(self, rows):
        """Which bits are as in the best row."""
        return rows == self.goal


def _fullest(weights, worth, room):
    """The best that fits into the bag, over all sets (dynamic programming)."""
    best = np.zeros((len(weights) + 1, room + 1), dtype=int)
    for k, (heavy, dear) in enumerate(zip(weights, worth, strict=True)):
        best[k + 1] = best[k]
        best[k + 1, heavy:] = np.maximum(best[k, heavy:], best[k, : room + 1 - heavy] + dear)
    goal, left = np.zeros(len(weights), dtype=bool), room
    for k in range(len(weights) - 1, -1, -1):
        if best[k + 1, left] != best[k, left]:
            goal[k], left = True, left - weights[k]
    return float(best[-1, room]), goal


class Search:
    def __init__(self, task, rng, most):
        self.task, self.rng, self.most = task, rng, most
        self.tries, self.best, self.at, self.found = 0, -np.inf, None, None

    def ask(self, rows):
        values = self.task.values(rows)
        k = int(np.argmax(values))
        if values[k] > self.best:
            self.best, self.at = float(values[k]), np.array(rows[k])
            if self.best >= self.task.most - 1e-9:
                self.found = self.tries + k + 1
        self.tries += len(rows)
        return values

    def any_(self, count):
        return self.rng.random((count, self.task.bits)) < 0.5

    @property
    def over(self):
        return self.found is not None or self.tries >= self.most


@dataclass
class Round:
    """The rows after a round. `source` says for every bit of the children from whom it comes."""

    rows: np.ndarray
    values: np.ndarray
    born: np.ndarray | None = None
    source: np.ndarray | None = None
    chances: np.ndarray | None = None  # of a one, for every bit
    groups: list = field(default_factory=list)  # which bits go together
    facts: dict = field(default_factory=dict)


# ---- The methods


def _children(rng, rows, values, count, cut):
    """Parents out of pairs, crossed. Returns the children and from whom each bit is."""
    pairs = rng.integers(len(rows), size=(2, count, 2))
    first, second = (
        np.where(values[pair[:, 0]] >= values[pair[:, 1]], pair[:, 0], pair[:, 1]) for pair in pairs
    )
    bits = rows.shape[1]
    if cut == "one":
        other = np.arange(bits) >= rng.integers(1, bits, (count, 1))
    elif cut == "even":
        other = rng.random((count, bits)) < 0.5
    else:
        other = np.zeros((count, bits), dtype=bool)
    return np.where(other, rows[second], rows[first]), other


def genetic(search, s, polish=False):
    rng, count, bits = search.rng, s.members, search.task.bits
    rows = search.any_(count)
    values = search.ask(rows)
    while True:
        born, other = _children(rng, rows, values, count, s.cut)
        flips = rng.random(born.shape) < s.change / bits
        born = born ^ flips
        new = search.ask(born)
        climbed = 0
        if polish:
            # Every child tries all of its bits once, and keeps what is better.
            for k in range(count):
                if search.over:
                    break
                order = rng.permutation(bits)[: s.looks]
                for j in order:
                    born[k, j] ^= True
                    value = search.ask(born[k : k + 1])[0]
                    if value > new[k]:
                        new[k], climbed = value, climbed + 1
                    else:
                        born[k, j] ^= True
        # The best of the old ones takes the place of the worst child.
        top, worst = np.argmax(values), np.argmin(new)
        after, tall = born.copy(), new.copy()
        if values[top] > tall[worst]:
            after[worst], tall[worst] = rows[top], values[top]
        yield Round(
            after, tall, born, other,
            facts={"Bits improved by practice": str(climbed)} if polish else {},
        )  # fmt: skip
        rows, values = after, tall


def single(search, s):
    """(1+1): every bit of the only child flips with the chance of one in all."""
    rng, bits = search.rng, search.task.bits
    row = search.any_(1)
    value = search.ask(row)
    while True:
        rows, tall = [], []
        for _ in range(s.together):
            born = row ^ (rng.random((1, bits)) < s.change / bits)
            new = search.ask(born)
            if new[0] >= value[0]:
                row, value = born, new
            rows.append(row[0])
            tall.append(value[0])
            if search.over:
                break
        yield Round(np.array(rows), np.array(tall))


def cooling(search, s):
    """One bit after the other, also uphill while it is warm (Kirkpatrick and others 1983)."""
    rng, bits = search.rng, search.task.bits
    row = search.any_(1)
    value = search.ask(row)
    while True:
        rows, tall = [], []
        for _ in range(s.together):
            warm = s.warm * search.task.most / bits * 0.01 ** (search.tries / search.most)
            born = row.copy()
            born[0, rng.integers(bits)] ^= True
            new = search.ask(born)
            if new[0] >= value[0] or rng.random() < math.exp((new[0] - value[0]) / warm):
                row, value = born, new
            rows.append(row[0])
            tall.append(value[0])
            if search.over:
                break
        yield Round(np.array(rows), np.array(tall), facts={"Temperature": f"{warm:.2f}"})


def tabu(search, s):
    """Glover 1989: always to the best neighbour, but a bit that was just changed has to rest."""
    rng, bits = search.rng, search.task.bits
    row, free, k = search.any_(1)[0], np.zeros(bits), 0
    search.ask(row[None])
    while True:
        rows, tall = [], []
        for _ in range(max(s.together // bits, 1)):
            near = row ^ np.eye(bits, dtype=bool)
            before = search.best
            values = search.ask(near)
            # A bit that rests may still be changed if that beats everything so far.
            allowed = np.where(
                (free <= k) | (values > before), values + 1e-6 * rng.random(bits), -np.inf
            )
            j = int(np.argmax(allowed)) if np.isfinite(allowed).any() else int(rng.integers(bits))
            row = near[j]
            free[j], k = k + 1 + s.rest, k + 1
            rows.append(row)
            tall.append(values[j])
            if search.over:
                break
        yield Round(
            np.array(rows), np.array(tall), facts={"Bits that rest": str(int((free > k).sum()))}
        )


def vector(search, s):
    """PBIL (Baluja 1994)."""
    chances = np.full(search.task.bits, 0.5)
    while True:
        rows = search.rng.random((s.members, len(chances))) < chances
        values = search.ask(rows)
        yield Round(rows, values, chances=chances)
        chances = (1 - s.rate) * chances + s.rate * rows[np.argmax(values)]


def margins(search, s):
    """UMDA (Mühlenbein and Paaß 1996)."""
    bits = search.task.bits
    chances = np.full(bits, 0.5)
    while True:
        rows = search.rng.random((s.members, bits)) < chances
        values = search.ask(rows)
        yield Round(rows, values, chances=chances)
        good = rows[np.argsort(-values, kind="stable")[: s.members // 2]]
        chances = np.clip(good.mean(axis=0), 1 / bits, 1 - 1 / bits)


def compact(search, s):
    """The compact genetic algorithm (Harik, Lobo and Goldberg 1999)."""
    chances = np.full(search.task.bits, 0.5)
    while True:
        rows, tall, before = [], [], chances
        for _ in range(s.together // 2):
            two = search.rng.random((2, len(chances))) < chances
            values = search.ask(two)
            won, lost = two if values[0] >= values[1] else two[::-1]
            chances = chances + (won.astype(float) - lost) / s.members
            chances = np.minimum(np.maximum(chances, 0), 1)
            rows += [*two]
            tall += [*values]
            if search.over:
                break
        yield Round(np.array(rows), np.array(tall), chances=before)


def _bits_of(count, total):
    """How many bits it takes to write down `count` out of `total`, all in all."""
    count = np.maximum(count, 1e-300)
    return -(count * np.log2(count / total)).sum(axis=-1)


def together(good):
    """The groups of bits of ECGA (Harik 1999): merged while the description gets shorter."""
    total, bits = good.shape
    groups, codes = [[k] for k in range(bits)], [good[:, k].astype(int) for k in range(bits)]
    cost = [
        _bits_of(np.bincount(code, minlength=2), total) + math.log2(total + 1) for code in codes
    ]

    def gains(k, others):
        """What is saved when group k takes in each of the others."""
        size = len(groups[k])
        saved = []
        for j in others:
            if size + len(groups[j]) > 6:
                saved.append(-np.inf)
                continue
            wide = 2 ** (size + len(groups[j]))
            count = np.bincount(codes[k] * 2 ** len(groups[j]) + codes[j], minlength=wide)
            saved.append(
                cost[k] + cost[j] - _bits_of(count, total) - (wide - 1) * math.log2(total + 1)
            )
        return saved

    # All pairs of single bits at once.
    ones = good.astype(float)
    both = ones.T @ ones
    one = ones.sum(axis=0)
    four = np.stack(
        [both, one[:, None] - both, one[None] - both, total - one[:, None] - one[None] + both],
        axis=-1,
    )
    first = np.array(cost)
    save = first[:, None] + first[None] - _bits_of(four, total) - 3 * math.log2(total + 1)
    np.fill_diagonal(save, -np.inf)
    while True:
        k, j = np.unravel_index(np.argmax(save), save.shape)
        if save[k, j] <= 0:
            return [group for group in groups if group]
        codes[k] = codes[k] * 2 ** len(groups[j]) + codes[j]
        groups[k], groups[j] = groups[k] + groups[j], []
        cost[k] = cost[k] + cost[j] - save[k, j]
        save[j, :] = save[:, j] = -np.inf
        others = [i for i, group in enumerate(groups) if group and i != k]
        save[k, others] = save[others, k] = gains(k, others)


def linkage(search, s):
    """ECGA: whole groups are drawn as they occur among the good ones."""
    rng, count = search.rng, s.members
    rows = search.any_(count)
    values = search.ask(rows)
    while True:
        order = np.argsort(-values, kind="stable")
        # The winners among four, drawn as often as there are rows.
        drawn = rng.integers(count, size=(count, 4))
        good = rows[drawn[np.arange(count), values[drawn].argmax(axis=1)]]
        groups = together(good)
        born = np.empty((count - count // 2, rows.shape[1]), dtype=bool)
        for group in groups:
            born[:, group] = good[rng.integers(len(good), size=len(born))][:, group]
        new = search.ask(born)
        after = np.concatenate([rows[order[: count // 2]], born])
        tall = np.concatenate([values[order[: count // 2]], new])
        yield Round(
            after, tall, chances=good.mean(axis=0), groups=[g for g in groups if len(g) > 1],
            facts={"Groups of bits it sees": str(sum(len(g) > 1 for g in groups))},
        )  # fmt: skip
        rows, values = after, tall


def network(good, most=3):
    """The arrows of BOA: which bits a bit is asked about first. An arrow is added while the description
    of the good ones gets shorter (BIC)."""
    total, bits = good.shape
    ones, code = good.astype(float), np.zeros((bits, total), dtype=int)
    parents = [[] for _ in range(bits)]
    blocked = np.eye(bits, dtype=bool)  # who comes after whom, so that no circle closes

    def gains(i):
        """What one more parent of bit i saves, for every other bit."""
        wide = 2 ** len(parents[i])
        cell = np.zeros((2 * wide, total))
        cell[2 * code[i] + good[:, i], np.arange(total)] = 1
        with_ = cell @ ones
        count = np.stack([with_, cell.sum(axis=1, keepdims=True) - with_]).reshape(2, wide, 2, bits)
        whole = count.sum(axis=2, keepdims=True)
        apart = -(count * np.log2(np.maximum(count, 1e-300) / np.maximum(whole, 1e-300))).sum(
            axis=(0, 1, 2)
        )
        joint = count.sum(axis=0)
        now = -(
            joint
            * np.log2(
                np.maximum(joint, 1e-300) / np.maximum(joint.sum(axis=1, keepdims=True), 1e-300)
            )
        ).sum(axis=(0, 1))
        return now - apart - wide * math.log2(total) / 2

    save = np.array([gains(i) for i in range(bits)])
    while True:
        free = np.where(blocked, -np.inf, save)
        i, j = np.unravel_index(np.argmax(free), free.shape)
        if free[i, j] <= 0:
            return parents
        parents[i].append(int(j))
        code[i] = 2 * code[i] + good[:, j]
        # Whatever comes after i now also comes after j, and after all that is before j.
        blocked[blocked[:, j]] |= blocked[i]
        save[i] = gains(i) if len(parents[i]) < most else -np.inf
        save[i, parents[i]] = -np.inf


def arrows(search, s):
    """BOA (Pelikan, Goldberg and Cantú-Paz 1999)."""
    rng, count = search.rng, s.members
    rows = search.any_(count)
    values = search.ask(rows)
    while True:
        order = np.argsort(-values, kind="stable")
        good = rows[order[: count // 2]]
        parents = network(good)
        born = np.zeros((count - count // 2, rows.shape[1]), dtype=bool)
        done, left = set(), list(range(rows.shape[1]))
        while left:
            i = next(one for one in left if done.issuperset(parents[one]))
            seen, asked = np.zeros(len(good), dtype=int), np.zeros(len(born), dtype=int)
            for j in parents[i]:
                seen, asked = 2 * seen + good[:, j], 2 * asked + born[:, j]
            wide = 2 ** len(parents[i])
            all_ = np.bincount(seen, minlength=wide)
            ones = np.bincount(seen, weights=good[:, i], minlength=wide)
            born[:, i] = rng.random(len(born)) < ((ones + 1) / (all_ + 2))[asked]
            done.add(i)
            left.remove(i)
        new = search.ask(born)
        after = np.concatenate([good, born])
        tall = np.concatenate([values[order[: count // 2]], new])
        yield Round(
            after, tall, chances=good.mean(axis=0),
            groups=[[i, j] for i, some in enumerate(parents) for j in some],
            facts={"Arrows between bits": str(sum(map(len, parents)))},
        )  # fmt: skip
        rows, values = after, tall


def chance(search, s):
    while True:
        rows = search.any_(s.members)
        yield Round(rows, search.ask(rows))


WAYS = {
    "genetic": genetic,
    "memetic": lambda search, s: genetic(search, s, polish=True),
    "single": single,
    "cooling": cooling,
    "tabu": tabu,
    "vector": vector,
    "margins": margins,
    "compact": compact,
    "linkage": linkage,
    "arrows": arrows,
    "chance": chance,
}


# ---- What is shown


SLOW = 5  # so many rounds are shown in two pictures: the children, and who is left
ROWS = 60
SAYS = {
    "genetic": ("A child is made of two parents: blue bits come from one, orange ones from the other. A few flip by chance.", "The children take over, the best on top."),
    "memetic": ("A child is made of two parents, blue and orange, and then tries out some of its bits itself.", "The children take over, the best on top."),
    "single": ("", "One row, try after try from top to bottom. A child takes over if it is at least as good."),
    "cooling": ("", "One row, try after try from top to bottom. Worse ones are taken too, as long as it is warm."),
    "tabu": ("", "One row, change after change from top to bottom. It always takes the best single change, even a bad one, and what was changed has to rest."),
    "vector": ("", "All rows are drawn from the chances above them. These move a little towards the best row."),
    "margins": ("", "All rows are drawn from the chances above them. The better half says what they are next."),
    "compact": ("", "Two rows compete, again and again. Where they differ, the chance moves a little towards the winner."),
    "linkage": ("", "Bits of one colour below go together. A group is taken over as a whole."),
    "arrows": ("", "A line below says that one bit is asked about before the other. So good patterns stay whole."),
    "chance": ("", "New rows, anywhere. Nothing is learned."),
}  # fmt: skip


def _made(way, s, seed):
    task = Task(s.task, s.blocks, s.order == "scattered", s.seed)
    rng = np.random.default_rng([seed, list(WAYS).index(way)])
    search = Search(task, rng, s.tries)
    return search, WAYS[way](search, s)


def ends(way, s):
    """How many of the other seeds find the best row, after how many tries in the middle, and how good
    the best ones are, as a part of the most."""
    found, parts = [], []
    for k in range(OTHERS):
        search, course = _made(way, s, 1000 + s.seed + k)
        next(one for one in course if search.over)
        found.append(search.found)
        parts.append(search.best / search.task.most)
    there = [one for one in found if one]
    return len(there), float(np.median(there)) if there else None, float(np.median(parts))


def _matrix(rows, values, source=None):
    """At most sixty rows, evenly out of all. The better a row, the brighter it is."""
    some = np.unique(np.linspace(0, len(rows) - 1, min(ROWS, len(rows))).round().astype(int))
    good = values[some] - values.min()
    bright = (0.35 + 0.6 * good / good.max() if good.max() > 0 else 0.95 + 0 * good)[:, None]
    tall = np.where(rows[some], bright, 0.07)
    if source is not None:
        tall = np.where(source[some], -tall, tall)
    return cells(tall, (0, 1 - len(some) / ROWS if len(some) < ROWS else 0, 1.6, 1))


def _strip(row, low, high, **more):
    return cells(np.asarray(row, dtype=float)[None] * 0.95, (0, low, 1.6, high), **more)


def _below(way, groups, bits):
    """Which bits go together: one colour for each group, or a bow from bit to bit."""
    x = 1.6 * (np.arange(bits) + 0.5) / bits
    if way == "linkage":
        order = sorted(groups, key=min)
        return [
            layer
            for k, group in enumerate(order)
            for y in [-0.045 - 0.029 * (k % 8)]
            for layer in (
                lines([[(x[min(group)], y), (x[max(group)], y)]], k % 8, width=1.2, alpha=0.6),
                dots([(x[i], y) for i in group], k % 8, size=0.9),
            )
        ]
    turn = np.linspace(0, np.pi, 13)
    bows = [
        np.column_stack([
            (x[i] + x[j]) / 2 + (x[i] - x[j]) / 2 * np.cos(turn),
            -0.03 - 0.45 * abs(x[i] - x[j]) ** 0.7 * np.sin(turn) * 0.5,
        ])
        for i, j in groups
    ]  # fmt: skip
    return [lines(bows, 4, width=1.2, alpha=0.6)] if bows else []


def _frames(way, s):
    search, course = _made(way, s, s.seed)
    task, rounds, history = search.task, [], []
    for one in course:
        rounds.append(one)
        history.append((search.tries, search.best, search.at))
        if search.over:
            break
    there, tries_, part = ends(way, s)
    last, k = len(rounds) - 1, 0
    wanted, slow = shown(last, 80), way in ("genetic", "memetic")
    goal = [_strip(task.goal, 1.17, 1.21, tint="ink")]
    if task.name == "picture":
        goal = [cells(task.goal.reshape(8, 8) * 0.9, (1.7, 0.55, 2.15, 1), tint="ink")]
    wide = 2.2 if task.name == "picture" else 1.62
    # One row after another: the last sixty of them are shown.
    alone, trail = way in ("single", "cooling", "tabu"), None
    for i, one in enumerate(rounds):
        if alone:
            trail = (
                (one.rows, one.values)
                if trail is None
                else tuple(
                    np.concatenate(two)[-ROWS:]
                    for two in zip(trail, (one.rows, one.values), strict=True)
                )
            )
        if i not in wanted:
            continue
        rows, values = trail if alone else (one.rows, one.values)
        tries, best, at = history[i]
        order = np.arange(len(rows)) if alone else np.argsort(-values, kind="stable")
        above = [*goal]
        if one.chances is not None:
            above.append(_strip(one.chances, 1.03, 1.09, tint="ink"))
        if task.name == "picture":
            above.append(cells(at.reshape(8, 8) * 0.9, (1.7, 0, 2.15, 0.45)))
        else:
            above.append(_strip(at, 1.11, 1.15))
        if way not in ("linkage", "arrows"):
            # Below every bit: whether the best row has it right.
            spots = [(1.6 * (j + 0.5) / task.bits, -0.05) for j in range(task.bits)]
            above.append(dots(spots, [2 if same else 1 for same in at == task.goal], size=0.8))
        open_ = np.minimum(one.rows.mean(axis=0), 1 - one.rows.mean(axis=0)) > 0.05
        more = {
            "marks": {
                "percent of the best possible": {
                    "best so far": 100 * best / task.most,
                    "middle of all": 100 * float(np.median(one.values)) / task.most,
                },
                "bits on which they still differ": float(open_.sum()),
            },
            "facts": {
                f"Of {OTHERS} other seeds": f"{there} find the best",
                "Tries that takes, in the middle": "–" if tries_ is None else f"{tries_:.0f}",
                "How good they end, in the middle": f"{100 * part:.1f} %",
                **one.facts,
            },
            "box": (-0.02, -0.28 if way in ("linkage", "arrows") else -0.09, wide, 1.23),
        }
        scores = [
            (f"{100 * best / task.most:.1f} %", "of the best possible"),
            (str(tries), f"rows tried, round {i + 1}"),
        ]
        making, staying = SAYS[way]
        if slow and i < SLOW:
            yield Frame(
                k,
                making,
                [*above, _matrix(one.born, task.values(one.born), one.source)],
                scores,
                **more,
            )
            k += 1
        yield Frame(
            k, _say(search, way) if i == last else staying,
            [*above, _matrix(rows[order], values[order]), *_below(way, one.groups, task.bits)], scores, **more,
        )  # fmt: skip
        k += 1
    if last == 0 and not slow:
        yield Frame(
            k,
            _say(search, way),
            [*above, _matrix(rows[order], values[order])],
            scores,
            **more,
        )


def _say(search, way):
    if search.found:
        return f"The best row is found, after {search.found} tries."
    if search.task.name == "trap" and way != "chance":
        return "It sits in the trap: many blocks are all zeros, and one step away from there everything gets worse."
    return "The tries are used up, and the best row is not found."


def _method(way):
    return lambda s: _frames(way, s)


def _members(value, low=10, high=2000):
    return Dial("members", "Rows", value, low, high, whole=True, fine=True)


CUT = Choice("cut", "Crossing", {"one": "one cut", "even": "every bit by itself", "none": "none"})
CHANGE = Dial("change", "Bits that flip in a child, on average", 1, 0, 10)
TOGETHER = Dial("together", "Tries in one picture", 60, 10, 200, whole=True)
GENES = Lab(
    "Bits that breed",
    "Evolution as it was thought of first: rows of zeros (empty) and ones (blue). Every line of the picture is one row, the best on top and strongest. The row above without a colour is the one that is looked for, and green dots below say which bits the best row has right. Some methods cross rows, others learn how often each bit is a one, and the last ones learn which bits belong together.",
    {
        "genetic": Method("Genetic algorithm", "The classic one (Holland 1975). The better of two has children, the rows of two parents are cut and put together, and a few bits flip.", _method("genetic"), (_members(60), CUT, CHANGE)),
        "memetic": Method("Memetic algorithm", "The same, but every child practises before it counts: it flips some bits one after the other and keeps what is better (Moscato 1989). Practice costs tries too.", _method("memetic"), (_members(20), CUT, CHANGE, Dial("looks", "Bits a child tries out", 16, 0, 64, whole=True))),
        "single": Method("One and its child, (1+1)", "No group and no crossing. Is a group needed at all?", _method("single"), (CHANGE, TOGETHER)),
        "cooling": Method("Simulated annealing", "One row, one bit at a time. While it is warm it also goes to worse ones.", _method("cooling"), (Dial("warm", "Warmth in the beginning", 1.5, 0.1, 10), TOGETHER)),
        "tabu": Method("Tabu search", "Looks at all rows that differ in one bit and takes the best, even if it is worse. It may not go back at once.", _method("tabu"), (Dial("rest", "Rounds a changed bit has to rest", 7, 0, 20, whole=True), TOGETHER)),
        "vector": Method("Chances that learn (PBIL)", "No parents. There is only a chance for every bit (the row above), and rows are drawn from it.", _method("vector"), (_members(60), Dial("rate", "Learning rate", 0.1, 0.01, 1))),
        "margins": Method("Counting the good ones (UMDA)", "A near copy of PBIL: the chances are counted anew among the better half.", _method("margins"), (_members(100),)),
        "compact": Method("Compact genetic algorithm (cGA)", "A near copy of PBIL that keeps no group at all. Two rows are drawn, and the chances take one small step.", _method("compact"), (Dial("members", "Size of the group it stands for", 60, 10, 500, whole=True), TOGETHER)),
        "linkage": Method("Groups that stay whole (ECGA)", "It looks for groups of bits that occur together among the good rows, and draws whole groups.", _method("linkage"), (_members(1000, 50),)),
        "arrows": Method("A network of bits (BOA)", "A near copy of ECGA: a Bayesian network in place of groups. Every bit may depend on up to three others.", _method("arrows"), (_members(1000, 50),)),
        "chance": Method("Pure chance", "Rows without any parents.", _method("chance"), (_members(60),)),
    },
    (
        Choice("task", "What is looked for", {"trap": "blocks with a trap", "picture": "a picture", "ridge": "one right bit after the other", "bag": "the best things for a bag"}),
        Choice("order", "The bits of a block stand", {"near": "side by side", "scattered": "anywhere"}),
        Dial("blocks", "Blocks of four bits (not for the picture)", 8, 3, 15, whole=True),
        Dial("tries", "Rows it may try", 10000, 200, 20000, whole=True),
        Dial("seed", "Seed", 1, 0, 99, whole=True),
    ),
    (
        Example(
            "A picture grows",
            "Every right dot counts, and nothing else. The first rounds are shown slowly: blue bits of a child come from one parent, orange ones from the other. All methods find the picture, and one row with its child is fastest of all.",
            "genetic",
            {"task": "picture"},
        ),
        Example(
            "Caught in a trap",
            "Four bits that are all ones are worth most. But with three, two or one of them it is better to have fewer. So every small step leads to zeros. A genetic algorithm with one cut gets most blocks right, but only one of 10 seeds finds the best row.",
            "genetic",
            {"task": "trap"},
        ),
        Example(
            "Scattered blocks",
            "The same trap, but the bits of a block no longer stand side by side. One cut now tears almost every block apart. No seed finds the best row, and they end at 89 percent of it, not at 94.",
            "genetic",
            {"task": "trap", "order": "scattered"},
        ),
        Example(
            "Learning what belongs together",
            "The same scattered blocks. The coloured groups below are what the method has learned from the good rows: which bits occur together. With whole groups it finds the best row with 10 of 10 seeds.",
            "linkage",
            {"task": "trap", "order": "scattered"},
        ),
        Example(
            "Every bit for itself",
            "Without parents: there is only a chance for each bit, the grey line above the rows. It moves towards what was good. In the trap that is zeros, and no seed gets out.",
            "vector",
            {"task": "trap"},
        ),
        Example(
            "Looking around and not going back",
            "Tabu search has no group at all. It takes the best single change, even if everything gets worse, and may not undo it for seven rounds. So it walks out of the traps: 9 of 10 seeds find the best row.",
            "tabu",
            {"task": "trap", "order": "scattered"},
        ),
        Example(
            "What goes into the bag",
            "Every bit is a thing with a weight and a worth. The bag holds half of the weight. The best choice is known, because it can be calculated. It is hard for all. Chance ends 5 percent below, most others within one, and only a few seeds find the very best.",
            "margins",
            {"task": "bag"},
        ),
    ),
    equal=False,
    rules=False,
)  # fmt: skip
