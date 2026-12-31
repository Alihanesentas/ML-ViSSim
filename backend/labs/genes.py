"""Bits that breed: evolution on rows of zeros and ones, by crossing or by learning a model of the good ones."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from core.told import equation, largest, line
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
    math: Callable[[], list] = list  # the equations of the method in this round


# ---- The methods


def _asked(old, new):
    """The last try: what the row was worth before, and what the new one is worth."""
    return equation(
        "Last evaluation of the round", line("f_old", old), line("f_new", new), best="max"
    )


def _flips(s, bits):
    return equation("Chance that a bit flips", line("p = c/n", s.change / bits, c=s.change, n=bits))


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
            after, tall, born, other, math=lambda: [_flips(s, bits)],
            facts={"Bits improved by local search": str(climbed)} if polish else {},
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
            last = value[0], new[0]
            if new[0] >= value[0]:
                row, value = born, new
            rows.append(row[0])
            tall.append(value[0])
            if search.over:
                break
        yield Round(
            np.array(rows), np.array(tall), math=lambda last=last: [_flips(s, bits), _asked(*last)]
        )


def _cooled(s, task, warm, share, old, new):
    heat = line("T = w*m/n*0.01^t", warm, w=s.warm, m=task.most, n=task.bits, t=share)
    chance = min(math.exp(min((new - old) / warm, 0)), 1)
    accepts = line("A = min(1, exp((f_new - f_old)/T))", chance, f_new=new, f_old=old, T=warm)
    return [
        equation("Temperature at the share t of the run", heat),
        _asked(old, new),
        equation("Chance that it is accepted", accepts),
    ]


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
            share, new = search.tries / search.most, search.ask(born)
            last = warm, share, value[0], new[0]
            if new[0] >= value[0] or rng.random() < math.exp((new[0] - value[0]) / warm):
                row, value = born, new
            rows.append(row[0])
            tall.append(value[0])
            if search.over:
                break
        yield Round(
            np.array(rows),
            np.array(tall),
            facts={"Temperature": f"{warm:.2f}"},
            math=lambda last=last: _cooled(s, search.task, *last),
        )


def _rested(s, j, k, value, most):
    until = line("k_free = k + r", k + s.rest, k=k, r=s.rest)
    values = equation(
        "Best of all neighbors, and best allowed one",
        line("f_max", most),
        line("f_new", value),
        best=1,
    )
    return [values, equation(f"Bit {j + 1} was flipped in move k and is tabu until", until)]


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
            last = j, k, values[j], values.max()
            rows.append(row)
            tall.append(values[j])
            if search.over:
                break
        yield Round(
            np.array(rows),
            np.array(tall),
            facts={"Tabu bits": str(int((free > k).sum()))},
            math=lambda last=last: _rested(s, *last),
        )


def vector(search, s):
    """PBIL (Baluja 1994)."""
    chances = np.full(search.task.bits, 0.5)
    while True:
        rows = search.rng.random((s.members, len(chances))) < chances
        values = search.ask(rows)

        def math(p=chances, rows=rows, values=values):
            best = rows[np.argmax(values)]
            new = (1 - s.rate) * p + s.rate * best
            j = int(np.abs(new - p).argmax())
            step = line("p_new = (1 - η)*p + η*b", new[j], η=s.rate, p=p[j], b=best[j])
            return [
                equation(f"Probability of a one at bit {j + 1}, b is the bit of the best row", step)
            ]

        yield Round(rows, values, chances=chances, math=math)
        chances = (1 - s.rate) * chances + s.rate * rows[np.argmax(values)]


def margins(search, s):
    """UMDA (Mühlenbein and Paaß 1996)."""
    bits = search.task.bits
    chances = np.full(bits, 0.5)
    while True:
        rows = search.rng.random((s.members, bits)) < chances
        values = search.ask(rows)
        good = rows[np.argsort(-values, kind="stable")[: s.members // 2]]

        def math(p=chances, good=good):
            new = np.clip(good.mean(axis=0), 1 / bits, 1 - 1 / bits)
            j = int(np.abs(new - p).argmax())
            share = line("q = S/N", good[:, j].mean(), S=good[:, j].sum(), N=len(good))
            step = line("p_new = max(1/n, min(1 - 1/n, q))", new[j], n=bits, q=good[:, j].mean())
            return [
                equation(f"Probability of a one at bit {j + 1}, from the better half", share, step)
            ]

        yield Round(rows, values, chances=chances, math=math)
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
            old = chances
            chances = chances + (won.astype(float) - lost) / s.members
            chances = np.minimum(np.maximum(chances, 0), 1)
            last = old, won, lost, chances, values
            rows += [*two]
            tall += [*values]
            if search.over:
                break

        def math(last=last):
            old, won, lost, new, values = last
            j = int((won != lost).argmax())
            text = "p_new = max(0, min(1, p + (w - l)/N))"
            step = line(text, new[j], p=old[j], w=won[j], l=lost[j], N=s.members)
            worth = equation(
                "Two sampled rows compete",
                line("f_1", values[0]),
                line("f_2", values[1]),
                best="max",
            )
            return [
                worth,
                equation(f"Probability of a one at bit {j + 1}, winner w and loser l", step),
            ]

        yield Round(np.array(rows), np.array(tall), chances=before, math=math)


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


def _described(good, groups):
    """How many bits it takes to write down the largest group: its patterns, and their chances."""
    group = max(groups, key=len)
    code = good[:, group] @ (2 ** np.arange(len(group))[::-1])
    count, total = np.bincount(code, minlength=2 ** len(group)), len(good)
    rows = [
        line(f"-c_{k}*log(c_{k}/N)/log(2)", -c * math.log2(c / total), **{f"c_{k}": c, "N": total})
        for k, c in enumerate(count, 1)
        if c
    ]
    model = (len(count) - 1) * math.log2(total + 1)
    parts = largest(rows, 8, _bits_of(count, total))
    size = line("(2^k - 1)*log(N + 1)/log(2)", model, k=len(group), N=total)
    names = ", ".join(str(j + 1) for j in sorted(group))
    lead = (
        f"Description length of the group of bits {names}"
        if len(group) > 1
        else f"Description length of bit {names}"
    )
    return equation(lead, parts, size, total=("C", _bits_of(count, total) + model))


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
            facts={"Linkage groups found": str(sum(len(g) > 1 for g in groups))},
            math=lambda good=good, groups=groups: [_described(good, groups)],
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


def _conditional(i, parents, ones, whole):
    """The chance of a one, if all the bits it is asked about are ones."""
    if parents:
        names = ", ".join(str(j + 1) for j in parents)
        lead = f"Bit {i + 1} given that bit{'s' * (len(parents) > 1)} {names} {'are' if len(parents) > 1 else 'is'} one"
    else:
        lead = f"Bit {i + 1}, which depends on no other one"
    return equation(lead, line("p = (S + 1)/(N + 2)", (ones + 1) / (whole + 2), S=ones, N=whole))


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
        done, left, told = set(), list(range(rows.shape[1])), None
        while left:
            i = next(one for one in left if done.issuperset(parents[one]))
            seen, asked = np.zeros(len(good), dtype=int), np.zeros(len(born), dtype=int)
            for j in parents[i]:
                seen, asked = 2 * seen + good[:, j], 2 * asked + born[:, j]
            wide = 2 ** len(parents[i])
            all_ = np.bincount(seen, minlength=wide)
            ones = np.bincount(seen, weights=good[:, i], minlength=wide)
            born[:, i] = rng.random(len(born)) < ((ones + 1) / (all_ + 2))[asked]
            if told is None or len(parents[i]) > len(parents[told[0]]):
                told = i, parents[i], ones[-1], all_[-1]
            done.add(i)
            left.remove(i)
        new = search.ask(born)
        after = np.concatenate([good, born])
        tall = np.concatenate([values[order[: count // 2]], new])
        yield Round(
            after, tall, chances=good.mean(axis=0),
            groups=[[i, j] for i, some in enumerate(parents) for j in some],
            facts={"Edges in the network": str(sum(map(len, parents)))},
            math=lambda told=told: [_conditional(*told)],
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
    "genetic": ("Crossover and mutation: blue bits come from one parent, orange ones from the other. A few bits flip at random.", "Replacement: the children take over, sorted by fitness."),
    "memetic": ("Crossover (blue and orange), then local search: every child tries to flip some of its bits.", "Replacement: the children take over, sorted by fitness."),
    "single": ("", "One solution at a time, evaluations from top to bottom. A child replaces the parent if it is at least as good."),
    "cooling": ("", "One solution at a time, evaluations from top to bottom. While the temperature is high, worse solutions are accepted too."),
    "tabu": ("", "One solution at a time, moves from top to bottom. The best single flip is always taken, even if it is worse, and that bit then becomes tabu."),
    "vector": ("", "All rows are sampled from the probabilities above them, which move a little towards the best row."),
    "margins": ("", "All rows are sampled from the probabilities above them, which are then re-estimated from the better half."),
    "compact": ("", "Two sampled rows compete. Where they differ, the probability moves a little towards the winner."),
    "linkage": ("", "Bits with the same colour below form a linkage group and are copied together."),
    "arrows": ("", "Lines below show which bit depends on which other one. This keeps useful patterns together."),
    "chance": ("", "New random rows. Nothing is learned."),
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


def _worth(task, row, best):
    """What the best row so far is worth, as the task counts it."""
    row, found = np.asarray(row, dtype=bool), []
    if task.name == "trap":
        right = row[task.order].reshape(-1, 4).sum(axis=1)
        rows = [
            line(f"n_{u}*v_{u}", n * v, **{f"n_{u}": n, f"v_{u}": v})
            for u, v in ((4, 4), (0, 3), (1, 2), (2, 1), (3, 0))
            for n in [int((right == u).sum())]
        ]
        lead = "Fitness of the best row: blocks with u ones times their value"
        found = [equation(lead, rows, total=("f", best))]
    elif task.name == "bag":
        heavy, worth = task.weights[row].sum(), task.worth[row].sum()
        text = "f = V - 3*max(W - C, 0)"
        found = [
            equation("Fitness of the best row", line(text, best, V=worth, W=heavy, C=task.room))
        ]
    elif task.name == "picture":
        off = (row != task.goal).sum()
        found = [equation("Fitness of the best row", line("f = n - d", best, n=task.bits, d=off))]
    share = line("P = 100*f/M", 100 * best / task.most, f=best, M=task.most)
    return [*found, equation("In percent of the optimum M", share)]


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
                "percent of the optimum": {
                    "best so far": 100 * best / task.most,
                    "population median": 100 * float(np.median(one.values)) / task.most,
                },
                "bits that still differ": float(open_.sum()),
            },
            "facts": {
                f"With {OTHERS} other seeds": f"{there} find the optimum",
                "Evaluations needed, median": "–" if tries_ is None else f"{tries_:.0f}",
                "Their final fitness, median": f"{100 * part:.1f} %",
                **one.facts,
            },
            "math": [*one.math(), *_worth(task, at, best)],
            "box": (-0.02, -0.28 if way in ("linkage", "arrows") else -0.09, wide, 1.23),
        }
        scores = [
            (f"{100 * best / task.most:.1f} %", "of the optimum"),
            (str(tries), f"evaluations, iteration {i + 1}"),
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
        return f"Optimum found after {search.found} evaluations."
    if search.task.name == "trap" and way != "chance":
        return "Stuck in the deceptive optimum: many blocks are all zeros, and every single flip from there makes them worse."
    return "The evaluations are used up without finding the optimum."


def _method(way):
    return lambda s: _frames(way, s)


def _members(value, low=10, high=2000):
    return Dial("members", "Population size", value, low, high, whole=True, fine=True)


CUT = Choice("cut", "Crossover", {"one": "one-point", "even": "uniform", "none": "none"})
CHANGE = Dial("change", "Expected bit flips per child", 1, 0, 10)
TOGETHER = Dial("together", "Evaluations per frame", 60, 10, 200, whole=True)
GENES = Lab(
    "Genetic algorithms on bit strings",
    "Solutions are strings of zeros (empty) and ones (blue). Each row of the picture is one solution, the best on top. The gray row above is the optimum, and green dots mark the bits the best row has right. Some methods recombine rows, others estimate the probability of a one at each position, and the last ones also learn which bits depend on each other.",
    {
        "genetic": Method("Genetic algorithm", "The classic version (Holland 1975): tournament selection, crossover of two parents, and a few random bit flips.", _method("genetic"), (_members(60), CUT, CHANGE)),
        "memetic": Method("Memetic algorithm", "A genetic algorithm with local search: every child flips some bits one at a time and keeps improvements (Moscato 1989). These trials count as evaluations.", _method("memetic"), (_members(20), CUT, CHANGE, Dial("looks", "Bits tried in the local search", 16, 0, 64, whole=True))),
        "single": Method("(1+1) evolutionary algorithm", "One parent and one child, no population and no crossover. A baseline for whether a population helps at all.", _method("single"), (CHANGE, TOGETHER)),
        "cooling": Method("Simulated annealing", "One solution, one bit flip at a time. At high temperature worse solutions are accepted too.", _method("cooling"), (Dial("warm", "Initial temperature", 1.5, 0.1, 10), TOGETHER)),
        "tabu": Method("Tabu search", "Evaluates all solutions that differ in one bit and moves to the best one, even if it is worse. Recently flipped bits are tabu.", _method("tabu"), (Dial("rest", "Tabu tenure", 7, 0, 20, whole=True), TOGETHER)),
        "vector": Method("PBIL", "Population-based incremental learning. No parents: one probability per bit (row above), from which new rows are sampled.", _method("vector"), (_members(60), Dial("rate", "Learning rate", 0.1, 0.01, 1))),
        "margins": Method("UMDA", "Univariate marginal distribution algorithm. Like PBIL, but the probabilities are re-estimated from the better half in every generation.", _method("margins"), (_members(100),)),
        "compact": Method("Compact genetic algorithm (cGA)", "Like PBIL, but without a population. Two rows are sampled, and the probabilities take one small step towards the better one.", _method("compact"), (Dial("members", "Simulated population size", 60, 10, 500, whole=True), TOGETHER)),
        "linkage": Method("ECGA", "Extended compact GA. Finds groups of bits that occur together in good rows and samples whole groups.", _method("linkage"), (_members(1000, 50),)),
        "arrows": Method("Bayesian optimization algorithm (BOA)", "Like ECGA, but with a Bayesian network. Every bit may depend on up to three others.", _method("arrows"), (_members(1000, 50),)),
        "chance": Method("Random search", "Independent random rows.", _method("chance"), (_members(60),)),
    },
    (
        Choice("task", "Problem", {"trap": "deceptive blocks", "picture": "match a picture", "ridge": "leading ones", "bag": "knapsack"}),
        Choice("order", "Bits of a block", {"near": "adjacent", "scattered": "anywhere"}),
        Dial("blocks", "Number of blocks (not for the picture)", 8, 3, 15, whole=True),
        Dial("tries", "Evaluation budget", 10000, 200, 20000, whole=True),
        Dial("seed", "Seed", 1, 0, 99, whole=True),
    ),
    (
        Example(
            "A simple problem",
            "Fitness is the number of correct pixels. The first iterations are played slowly: blue bits of a child come from one parent, orange ones from the other. All methods solve it, and the (1+1) algorithm is the fastest.",
            "genetic",
            {"task": "picture"},
        ),
        Example(
            "Deceptive blocks",
            "A block of four ones is worth most. But with three, two or one of them, fewer ones score higher, so single flips lead towards zeros. The genetic algorithm with one-point crossover solves most blocks, but only one of 10 seeds finds the optimum.",
            "genetic",
            {"task": "trap"},
        ),
        Example(
            "Loose linkage",
            "The same problem with the bits of each block scattered over the row. One-point crossover now breaks almost every block. No seed finds the optimum, and the runs end at 89 percent of it instead of 94.",
            "genetic",
            {"task": "trap", "order": "scattered"},
        ),
        Example(
            "Linkage learning with ECGA",
            "The same scattered blocks. The coloured groups below are the dependencies learned from the good rows. By copying whole groups, it finds the optimum with 10 of 10 seeds.",
            "linkage",
            {"task": "trap", "order": "scattered"},
        ),
        Example(
            "Independent probabilities",
            "PBIL has one probability per bit, shown as the grey line above the rows, and moves it towards good rows. On deceptive blocks these lead to zeros, and no seed escapes.",
            "vector",
            {"task": "trap"},
        ),
        Example(
            "Tabu search",
            "Always takes the best single flip, even if it is worse, and may not undo it for seven moves. This gets it out of the local optima: 9 of 10 seeds find the best row. No population is needed.",
            "tabu",
            {"task": "trap", "order": "scattered"},
        ),
        Example(
            "Knapsack problem",
            "Every bit is an item with a weight and a value, and the capacity is half of the total weight. The optimum is computed exactly. It is hard for all methods: random search ends 5 percent below it, most others within one percent, and only a few seeds reach it.",
            "margins",
            {"task": "bag"},
        ),
    ),
    equal=False,
    rules=False,
)  # fmt: skip
