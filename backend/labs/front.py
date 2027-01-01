"""Many best answers: evolution with two goals that pull against each other, so there is not one best."""

from dataclasses import dataclass, field

import numpy as np

from core.told import equation, largest, line, note
from labs.lab import (
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    curve,
    dots,
    lines,
    percent,
    shown,
    words,
)

OTHERS = 8  # so many other seeds show whether it is chance
CORNER = 1.1  # areas are measured up to this value of both goals


def _zdt1(first, rest):
    return 1 - np.sqrt(first / rest)


def _zdt2(first, rest):
    return 1 - (first / rest) ** 2


def _zdt3(first, rest):
    return 1 - np.sqrt(first / rest) - first / rest * np.sin(10 * np.pi * first)


KINDS = {
    "in": ("convex front (ZDT1)", _zdt1),
    "out": ("concave front (ZDT2)", _zdt2),
    "broken": ("disconnected front (ZDT3)", _zdt3),
}


class Task:
    """The tests of Zitzler, Deb and Thiele (2000). All numbers go from 0 to 1, and both goals should be
    small. The first number alone is the first goal, all others should be zero."""

    def __init__(self, s, rng):
        self.shape, self.size, self.rng, self.most = KINDS[s.kind][1], s.numbers, rng, s.tries
        self.tries = 0
        line = np.linspace(0, 1, 401)
        border = np.column_stack([line, self.shape(line, 1.0)])
        self.border = border[_free(border)] if s.kind == "broken" else border
        self.full = area(self.border)

    def ask(self, places):
        self.tries += len(places)
        rest = 1 + 9 * places[:, 1:].mean(axis=1)
        return np.column_stack([places[:, 0], rest * self.shape(places[:, 0], rest)])

    def anywhere(self, count):
        return self.rng.random((count, self.size))

    @property
    def over(self):
        return self.tries >= self.most


# ---- What "better" means with two goals


def beats(goals):
    """Whether row i is nowhere worse than row j and somewhere better."""
    never_worse, better = True, False
    # One goal after the other: that is several times faster than `all` and `any` over so few of them.
    for one in goals.T:
        a, b = one[:, None], one[None]
        never_worse, better = never_worse & (a <= b), better | (a < b)
    return never_worse & better


def _free(goals):
    """Those that nobody beats."""
    return ~beats(goals).any(axis=0)


def ranks(goals):
    """0 for those that nobody beats, 1 for those that only these beat, and so on (Deb and others 2002)."""
    over = beats(goals)
    left, rank, k = over.sum(axis=0), np.full(len(goals), -1), 0
    while (rank < 0).any():
        now = (left == 0) & (rank < 0)
        rank[now] = k
        left = left - over[now].sum(axis=0)
        k += 1
    return rank


def room(goals):
    """How far the neighbours on both sides are, for each goal, as a part of all. The ends have all of it."""
    wide = np.zeros(len(goals))
    for one in goals.T:
        order = np.argsort(one, kind="stable")
        span = max(float(one[order[-1]] - one[order[0]]), 1e-12)
        wide[order[[0, -1]]] = np.inf
        wide[order[1:-1]] += (one[order[2:]] - one[order[:-2]]) / span
    return wide


def area(goals, corner=CORNER):
    """The area up to the corner in which everything is beaten by somebody."""
    inside = goals[(goals < corner).all(axis=1)]
    total, height = 0.0, corner
    for x, y in inside[np.lexsort((inside[:, 1], inside[:, 0]))]:
        if y < height:
            total += (corner - x) * (height - y)
            height = y
    return float(total)


# ---- Children


def throws(rng, count, size):
    """All that is left to chance for so many children: how each number of a child is mixed from its
    two parents, and how far it is pushed. As in the paper on NSGA-II, with its settings."""
    shape = (count, size)
    dice = rng.random(shape)
    spread = np.where(dice < 0.5, 2 * dice, 1 / (2 * (1 - dice))) ** (1 / 16)
    crossed = (rng.random(shape) < 0.5) & (rng.random((count, 1)) < 0.9)
    sign = np.where(rng.random((count, 1)) < 0.5, 1, -1)
    share = 0.5 * (1 + sign * np.where(crossed, spread, 1))
    dice = rng.random(shape)
    push = np.where(dice < 0.5, (2 * dice) ** (1 / 21) - 1, 1 - (2 * (1 - dice)) ** (1 / 21))
    return share, push * (rng.random(shape) < 1 / size)


def child(one, other, share, push):
    born = np.minimum(np.maximum(share * one + (1 - share) * other, 0), 1)
    return np.minimum(np.maximum(born + push, 0), 1)


def children(rng, one, other):
    return child(one, other, *throws(rng, *one.shape))


@dataclass
class Round:
    goals: np.ndarray  # of the group
    born: np.ndarray | None = None  # the goals of the last children
    more: list = field(default_factory=list)  # layers of its own
    facts: dict = field(default_factory=dict)
    math: list = field(default_factory=list)  # the equation of the method for one of them


def _duel(rng, worth, count):
    """The better one of two, `count` times. `worth` is a tuple of keys, the smaller the better."""
    a, b = rng.integers(len(worth[0]), size=(2, count))
    wins = np.zeros(count, dtype=bool)
    same = np.ones(count, dtype=bool)
    for key in worth:
        wins |= same & (key[a] < key[b])
        same &= key[a] == key[b]
    return np.where(wins | same, a, b)


def _crowded(goals, rank, wide):
    """The crowding distance in the first rank, for the one with the most room between two others."""
    who = np.flatnonzero(rank == 0)
    inner = who[np.isfinite(wide[who])]
    if not len(inner):
        lead = "Solutions of rank 1: the ends always have infinite crowding distance"
        return [equation(lead, note("solutions of rank 1", len(who)))]
    k, names = inner[wide[inner].argmax()], {}
    for letter, one in zip("ab", goals[who].T, strict=True):
        order = np.argsort(one, kind="stable")
        at = int(np.flatnonzero(who[order] == k)[0])
        low, high = one[order[at - 1]], one[order[at + 1]]
        span = max(one.max() - one.min(), 1e-12)
        names |= {f"{letter}_next": high, f"{letter}_prev": low, f"{letter}_span": span}
    text = "D = (a_next - a_prev)/a_span + (b_next - b_prev)/b_span"
    return [
        equation(
            f"Crowding distance of solution {k + 1}, objectives a and b",
            line(text, wide[k], **names),
        )
    ]


def sorting(task, s):
    """NSGA-II (Deb and others 2002)."""
    rng, count = task.rng, s.members
    group = task.anywhere(count)
    goals = task.ask(group)
    while True:
        rank = ranks(goals)
        wide = np.empty(count)
        for k in range(rank.max() + 1):
            wide[rank == k] = room(goals[rank == k])
        worth = (rank, -wide)
        born = children(rng, group[_duel(rng, worth, count)], group[_duel(rng, worth, count)])
        new = task.ask(born)
        yield Round(
            goals,
            new,
            facts={"Non-dominated": f"{(rank == 0).sum()} of {count}"},
            math=_crowded(goals, rank, wide),
        )
        all_, tall = np.concatenate([group, born]), np.concatenate([goals, new])
        rank, keep = ranks(tall), []
        for k in range(rank.max() + 1):
            who = np.flatnonzero(rank == k)
            if len(keep) + len(who) > count:
                # Of the last group that fits only those with much room around them.
                who = who[np.argsort(-room(tall[who]), kind="stable")][: count - len(keep)]
            keep.extend(who.tolist())
            if len(keep) == count:
                break
        group, goals = all_[keep], tall[keep]


def strength(task, s):
    """SPEA2 (Zitzler, Laumanns and Thiele 2001)."""
    rng, count = task.rng, s.members
    group = task.anywhere(count)
    goals = task.ask(group)
    store, best = group[:0], goals[:0]
    while True:
        all_, tall = np.concatenate([store, group]), np.concatenate([best, goals])
        over = beats(tall)
        strong = over.sum(axis=1)
        raw = (over * strong[:, None]).sum(axis=0)
        gap = np.linalg.norm(tall[:, None] - tall[None], axis=2)
        near = np.sort(gap, axis=1)[:, min(int(np.sqrt(len(tall))), len(tall) - 1)]
        worth = raw + 1 / (near + 2)
        k = int(worth.argmin())
        dense = line("F = R + 1/(d_k + 2)", worth[k], R=raw[k], d_k=near[k])
        keep = np.flatnonzero(worth < 1)
        if len(keep) < count:
            keep = np.argsort(worth, kind="stable")[:count]
        else:
            keep = _thinned(gap, keep, count)
        store, best, worth = all_[keep], tall[keep], worth[keep]
        born = children(rng, *(store[_duel(rng, (worth,), count)] for _ in range(2)))
        new = task.ask(born)
        yield Round(
            best,
            new,
            facts={"Non-dominated": f"{(worth < 1).sum()} of {count}"},
            math=[equation("Fitness of the best solution: raw fitness and density", dense)],
        )
        group, goals = born, new


def _thinned(gap, keep, count):
    """One after the other the one with the nearest neighbour goes."""
    keep = list(keep)
    while len(keep) > count:
        part = gap[np.ix_(keep, keep)] + np.where(np.eye(len(keep), dtype=bool), np.inf, 0)
        order = np.sort(part, axis=1)
        # The nearest one decides, then the second nearest, and so on.
        keep.pop(np.lexsort(order.T[::-1])[0])
    return np.array(keep)


def parts(task, s):
    """MOEA/D (Zhang and Li 2007) with the goal of Chebyshev: every one has its own mixture of the goals."""
    rng, count = task.rng, s.members
    mix = np.column_stack([np.linspace(0, 1, count), np.linspace(1, 0, count)])
    near = np.argsort(np.abs(mix[:, :1] - mix[None, :, 0]), axis=1, kind="stable")[
        :, : max(count // 6, 3)
    ]
    group = task.anywhere(count)
    goals = task.ask(group)
    ideal = goals.min(axis=0)
    weights = np.maximum(mix, 1e-4)
    while True:
        before, new = goals.copy(), []
        share, push = throws(rng, count, task.size)
        pairs = rng.integers(near.shape[1], size=(count, 2))
        for k in rng.permutation(count):
            a, b = near[k][pairs[k]]
            born = child(group[a], group[b], share[k], push[k])[None]
            goal = task.ask(born)[0]
            new.append(goal)
            ideal = np.minimum(ideal, goal)
            who = near[k]
            old = (weights[who] * (goals[who] - ideal)).max(axis=1)
            won = who[(weights[who] * (goal - ideal)).max(axis=1) <= old]
            group[won], goals[won] = born[0], goal
        yield Round(
            before, np.array(new),
            [lines([[ideal, ideal + 1.6 * _toward(one)] for one in weights[:: max(count // 12, 1)]], 3, width=0.9, alpha=0.35, dash=True)],
            {"Neighbourhood size": str(near.shape[1])},
            [_mixture(weights[count // 2], goals[count // 2], ideal, count // 2)],
        )  # fmt: skip


def _mixture(weight, goals, ideal, k):
    (w, v), (a, b), (p, q) = weight, goals, ideal
    names = {"w_1": w, "f_1": a, "z_1": p, "w_2": v, "f_2": b, "z_2": q}
    text = "g = max(w_1*(f_1 - z_1), w_2*(f_2 - z_2))"
    return equation(
        f"Chebyshev value of subproblem {k + 1}", line(text, max(w * (a - p), v * (b - q)), **names)
    )


def _toward(weight):
    way = 1 / weight
    return way / np.linalg.norm(way)


def loss(goals):
    """How much area is lost without each of these, none of which beats another."""
    order = np.lexsort((goals[:, 1], goals[:, 0]))
    x, y = goals[order].T
    right, up = np.append(x[1:], 1e6), np.append(1e6, y[:-1])
    lost = np.empty(len(goals))
    lost[order] = (right - x) * (up - y)
    return lost


def _adds(goals):
    """The one that adds the least area, but for the two ends."""
    front = goals[_free(goals)]
    front = front[np.lexsort((front[:, 1], front[:, 0]))]
    if len(front) < 3:
        return []
    k = int(loss(front)[1:-1].argmin()) + 1
    names = {
        "a_next": front[k + 1, 0],
        "a": front[k, 0],
        "b_prev": front[k - 1, 1],
        "b": front[k, 1],
    }
    row = line("Δ = (a_next - a)*(b_prev - b)", loss(front)[k], **names)
    return [equation("Smallest contribution to the hypervolume, objectives a and b", row)]


def _last(goals, equals=False):
    """The last layer. If only the newest one can be beaten or beat others (`equals`), it is quick."""
    if equals:
        a, b = goals[:-1].T
        x, y = goals[-1]
        if ((a <= x) & (b <= y) & ((a < x) | (b < y))).any():
            return np.array([len(goals) - 1])
        beaten = (x <= a) & (y <= b) & ((x < a) | (y < b))
        return np.flatnonzero(beaten) if beaten.any() else np.arange(len(goals))
    rank = ranks(goals)
    return np.flatnonzero(rank == rank.max())


def surface(task, s):
    """SMS-EMOA (Beume, Naujoks and Emmerich 2007): one child at a time, and whoever adds least area goes."""
    rng, count = task.rng, s.members
    group = task.anywhere(count)
    goals, equals = task.ask(group), False
    while True:
        before, new = goals.copy(), []
        share, push = throws(rng, count, task.size)
        for k, (a, b) in enumerate(rng.integers(count, size=(count, 2))):
            born = child(group[a], group[b], share[k], push[k])[None]
            goal = task.ask(born)
            new.append(goal[0])
            group, goals = np.concatenate([group, born]), np.concatenate([goals, goal])
            last = _last(goals, equals)
            gone = last[np.argmin(loss(goals[last]))] if len(last) > 1 else last[0]
            if gone < count:
                # The child takes its place.
                group[gone], goals[gone] = born[0], goal[0]
            group, goals = group[:count], goals[:count]
            # Nobody beaten: that stays so until a child beats more than the one that goes.
            equals = equals and not 1 < len(last) <= count
            equals = equals or (k % 5 == 0 and _free(goals).all())
        yield Round(
            before,
            np.array(new),
            facts={"Non-dominated": f"{_free(before).sum()} of {count}"},
            math=_adds(before),
        )


def flock(task, s):
    """MOPSO (Coello, Pulido and Lechuga 2004): particles follow one of the best answers, rather a lonely one."""
    rng, count = task.rng, s.members
    here = task.anywhere(count)
    goals, speed = task.ask(here), np.zeros_like(here)
    own, best = here.copy(), goals.copy()
    keep, math = _free(goals), []
    store, front = here[keep], goals[keep]
    while True:
        yield Round(front, goals, facts={"Archive size": str(len(front))}, math=math)
        wide = room(front)
        leader = store[_duel(rng, (-wide,), count)]
        a, b = rng.random((2, *here.shape))
        names = {
            "v_old": speed[0, 0],
            "r": a[0, 0],
            "p": own[0, 0],
            "x_old": here[0, 0],
            "q": b[0, 0],
            "l": leader[0, 0],
        }
        speed = 0.4 * speed + a * (own - here) + b * (leader - here)
        here = here + speed
        math = [
            equation(
                "Particle 1, first variable",
                line("v = 0.4*v_old + r*(p - x_old) + q*(l - x_old)", speed[0, 0], **names),
                line(
                    "x = max(0, min(1, x_old + v))",
                    np.clip(here[0, 0], 0, 1),
                    x_old=names["x_old"],
                    v=speed[0, 0],
                ),
            )
        ]
        out = (here < 0) | (here > 1)
        speed = np.where(out, -speed, speed)
        here = np.clip(here, 0, 1)
        # A few are thrown elsewhere, fewer and fewer.
        some = rng.random(here.shape) < 0.15 * max(1 - task.tries / task.most, 0) ** 2
        here = np.where(some, rng.random(here.shape), here)
        goals = task.ask(here)
        worse = (best <= goals).all(axis=1)
        better = (goals <= best).all(axis=1) | (~worse & (rng.random(count) < 0.5))
        own[better], best[better] = here[better], goals[better]
        all_, tall = np.concatenate([store, here]), np.concatenate([front, goals])
        keep = np.flatnonzero(_free(tall))
        if len(keep) > count:
            keep = keep[np.argsort(-room(tall[keep]), kind="stable")[:count]]
        store, front = all_[keep], tall[keep]


MIXES = 6


def sums(task, s):
    """Both goals are added with fixed weights, and each sum is a search of its own (evolution, one goal)."""
    rng, count, found, last = task.rng, 20, [], None
    share = np.linspace(0.05, 0.95, MIXES)
    each = task.most / MIXES
    for k, a in enumerate(share):
        weight = np.array([a, 1 - a])
        group = task.anywhere(count)
        goals = task.ask(group)
        while True:
            value = goals @ weight
            top = goals[np.argmin(value)]
            last = np.array([*found, top])
            yield Round(
                last, goals,
                [_equal(weight, float(value.min()))],
                {"Current weights": f"{a:.2f} · f₁ + {1 - a:.2f} · f₂", "Weightings so far": f"{k + 1} of {MIXES}"},
                [equation("Weighted sum of the best solution", line("s = w*f_1 + (1 - w)*f_2", value.min(), w=a, f_1=top[0], f_2=top[1]))],
            )  # fmt: skip
            if task.tries >= each * (k + 1) or task.over:
                break
            worth = (value,)
            born = children(rng, group[_duel(rng, worth, count)], group[_duel(rng, worth, count)])
            born[0] = group[np.argmin(value)]
            group, goals = born, task.ask(born)
        found.append(top)
    while True:
        task.tries = task.most
        yield Round(last)


def _equal(weight, value):
    """All places with the same sum: a straight line."""
    a, b = weight
    ends_ = (
        [(value / a, -1), (value / a, 6)]
        if b < 1e-9
        else [(-0.1, (value + 0.1 * a) / b), (1.2, (value - 1.2 * a) / b)]
    )
    return lines([ends_], 4, width=1.6, alpha=0.8)


def chance(task, s):
    store = np.zeros((0, 2))
    while True:
        new = task.ask(task.anywhere(s.members))
        store = np.concatenate([store, new])
        store = store[_free(store)]
        yield Round(store, new, facts={"Non-dominated": str(len(store))})


WAYS = {
    "sorting": sorting,
    "strength": strength,
    "parts": parts,
    "surface": surface,
    "flock": flock,
    "sums": sums,
    "chance": chance,
}


# ---- What is shown


SAYS = {
    "sorting": "Sorted by Pareto rank (green: rank 1), and within a rank by crowding distance.",
    "strength": "Non-dominated solutions go into the archive. When it is full, the one with the closest neighbour is removed.",
    "parts": "Every dashed line is one weighting of the objectives. Neighbouring subproblems share parents.",
    "surface": "One child per step. The solution with the smallest hypervolume contribution is removed.",
    "flock": "Green solutions are kept in an archive. Particles follow leaders from its least crowded regions.",
    "sums": "The objectives are added with fixed weights. All points on the yellow line have the same weighted sum.",
    "chance": "Random solutions. The non-dominated ones are kept.",
}


def _made(way, s, seed):
    task = Task(s, np.random.default_rng([seed, list(WAYS).index(way)]))
    return task, WAYS[way](task, s)


def ends(way, s):
    """The area of the other seeds, as a part of the best possible one, in the middle and at worst."""
    parts_ = []
    for k in range(OTHERS):
        task, course = _made(way, s, 1000 + s.seed + k)
        last = next(one for one in course if task.over)
        parts_.append(area(last.goals) / task.full)
    return float(np.median(parts_)), float(min(parts_))


def _frames(way, s):
    task, course = _made(way, s, s.seed)
    history = []
    for one in course:
        history.append((one, task.tries))
        if task.over:
            break
    if len(history) == 1:
        history *= 2
    middle, worst = ends(way, s)
    last, wanted = len(history) - 1, shown(len(history) - 1, 80)
    low = -0.95 if s.kind == "broken" else -0.15
    box = (-0.12, low, 1.25, 3.2 + low)
    pieces = np.split(task.border, np.flatnonzero(np.diff(task.border[:, 0]) > 0.01) + 1)
    border = lines(pieces, "ink", width=2.2, alpha=0.75)
    names = words(
        [(1.13, low + 0.09), (0.09, box[3] - 0.1)],
        ["objective f₁", "objective f₂"],
        color="soft",
        size=12,
    )
    for k, (one, tries) in enumerate(history):
        if k not in wanted:
            continue
        rank = np.minimum(ranks(one.goals), 5)
        part = area(one.goals) / task.full
        far = _far(one.goals, task.border)
        free = one.goals[rank == 0]
        steps = free[np.argsort(free[:, 0])]
        inside = (one.goals[:, 1] < box[3]) & (one.goals[:, 0] < box[2])
        new = one.born if one.born is not None else np.zeros((0, 2))
        new = new[new[:, 1] < box[3]] if len(new) else new
        yield Frame(
            k,
            _say(way, part, far, s.kind) if k == last else SAYS[way],
            [
                names,
                border,
                *one.more,
                *([dots(new, "soft", size=0.7, alpha=0.55)] if len(new) else []),
                *([curve(*_stairs(steps, box).T, 2, width=1, alpha=0.5)] if len(steps) else []),
                *([dots(one.goals[inside], [(2, 0, 3, 4, 1, 1)[r] for r in rank[inside]], size=1.15)] if inside.any() else []),
            ],
            [(percent(part), "of the maximum hypervolume"), (str(tries), f"evaluations, iteration {k + 1}")],
            {
                "hypervolume, in % of the maximum": 100 * part,
                "distance to the Pareto front": far,
            },
            {
                f"Hypervolume, median of {OTHERS} other seeds": percent(middle),
                "Worst seed": percent(worst),
                **one.facts,
            },
            box,
            [*one.math, *_covered(one.goals, task.full)],
        )  # fmt: skip


def _covered(goals, full):
    """The hypervolume, one strip for each solution on the edge."""
    inside, rows, height = goals[(goals < CORNER).all(axis=1)], [], CORNER
    for k, (x, y) in enumerate(inside[np.lexsort((inside[:, 1], inside[:, 0]))], 1):
        if y < height:
            names = {f"x_{k}": x, f"h_{k}": height, f"y_{k}": y}
            rows.append(
                line(f"({CORNER} - x_{k})*(h_{k} - y_{k})", (CORNER - x) * (height - y), **names)
            )
            height = y
    whole = area(goals)
    share = equation(
        "In percent of the largest possible one",
        line("P = 100*A/A_0", 100 * whole / full, A=whole, A_0=full),
    )
    if not rows:
        return [share]
    return [
        equation("Hypervolume, strip by strip", largest(rows, 6, whole), total=("A", whole)),
        share,
    ]


def _stairs(steps, box):
    """The edge of what is beaten by these."""
    path = [(steps[0, 0], box[3])]
    for (x, y), (right, _y) in zip(steps, [*steps[1:], (box[2], 0)], strict=True):
        path += [(x, y), (right, y)]
    return np.array(path)


def _far(goals, border):
    """How far they are from the border, on average."""
    gap = np.linalg.norm(goals[:, None] - border[None], axis=2)
    return float(gap.min(axis=1).mean())


def _say(way, part, far, kind):
    if way == "sums" and kind == "out" and far < 0.1:
        return "Only the two ends of the front are found. A weighted sum cannot reach the points between them."
    if part > 0.97:
        return (
            "The whole front is covered. Choosing one of these trade-offs is a separate decision."
        )
    if part > 0.8:
        return "Most of the front is covered, with a few gaps."
    return "Still far from the front, or only a part of it is covered."


def _method(way):
    return lambda s: _frames(way, s)


MEMBERS = (Dial("members", "Population size", 40, 8, 100, whole=True),)
FRONT = Lab(
    "Multi-objective optimization",
    "With two conflicting objectives, for example cost and speed, there is no single optimum but a Pareto front: a set of solutions where improving one objective worsens the other. Every dot is a solution, both axes are minimized, and the thin line is the true front.",
    {
        "sorting": Method("NSGA-II", "The standard method (Deb and others 2002). Solutions are sorted into non-dominated fronts. Within a front, those in less crowded regions are preferred.", _method("sorting"), MEMBERS),
        "strength": Method("SPEA2", "A solution is worth less if the solutions that dominate it are strong themselves. A fixed-size archive is thinned out where it is dense (Zitzler and others 2001).", _method("strength"), MEMBERS),
        "parts": Method("MOEA/D", "Decomposition into scalar subproblems: every solution has its own weighting of the objectives, and neighbours cooperate (Zhang and Li 2007).", _method("parts"), MEMBERS),
        "surface": Method("SMS-EMOA", "Maximizes the hypervolume, the area dominated by the population. The solution that contributes least is removed (Beume and others 2007).", _method("surface"), MEMBERS),
        "flock": Method("Multi-objective particle swarm (MOPSO)", "Each particle needs a leader. It is chosen from the archive, preferably from an uncrowded region (Coello and others 2004).", _method("flock"), MEMBERS),
        "sums": Method("Weighted sum", "The simple approach: add the objectives with weights, optimize the sum, change the weights and repeat.", _method("sums"), ()),
        "chance": Method("Random search", "Uniformly random solutions.", _method("chance"), MEMBERS),
    },
    (
        Choice("kind", "Problem", {name: one[0] for name, one in KINDS.items()}),
        Dial("numbers", "Decision variables", 6, 2, 30, whole=True),
        Dial("tries", "Evaluation budget", 6000, 200, 10000, whole=True),
        Dial("seed", "Seed", 1, 0, 99, whole=True),
    ),
    (
        Example("NSGA-II", "Both objectives are minimized. Green solutions are non-dominated. NSGA-II moves the whole population towards the front and keeps it spread out.", "sorting", {"kind": "in"}),
        Example("Decomposition with MOEA/D", "Every solution belongs to one weighting of the objectives (dashed lines). Subproblems with similar weights share parents.", "parts", {"kind": "out"}),
        Example("A disconnected front", "The front has gaps, and solutions between the pieces are dominated. Not every seed finds all five pieces: the worst of 8 reaches 93 percent of the hypervolume.", "sorting", {"kind": "broken"}),
        Example("The limits of a weighted sum", "One weighted sum after the other. On a concave front the minimum of a weighted sum is always at one of the two ends. The solutions in between are never found, regardless of the budget.", "sums", {"kind": "out"}),
        Example("Hypervolume selection", "The solution that adds the least hypervolume is removed. The result is an evenly spaced front.", "surface", {"kind": "in"}),
        Example("MOPSO", "A particle swarm follows its best member. With two objectives there is no single best, so each particle follows a leader from an uncrowded region of the archive.", "flock", {"kind": "in"}),
    ),
    equal=False,
)  # fmt: skip
