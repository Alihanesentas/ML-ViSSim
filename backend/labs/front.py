"""Many best answers: evolution with two goals that pull against each other, so there is not one best."""

from dataclasses import dataclass, field

import numpy as np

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
    "in": ("a border that bends inwards", _zdt1),
    "out": ("a border that bulges outwards", _zdt2),
    "broken": ("a border in five pieces", _zdt3),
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


def _duel(rng, worth, count):
    """The better one of two, `count` times. `worth` is a tuple of keys, the smaller the better."""
    a, b = rng.integers(len(worth[0]), size=(2, count))
    wins = np.zeros(count, dtype=bool)
    same = np.ones(count, dtype=bool)
    for key in worth:
        wins |= same & (key[a] < key[b])
        same &= key[a] == key[b]
    return np.where(wins | same, a, b)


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
        yield Round(goals, new, facts={"Beaten by nobody": f"{(rank == 0).sum()} of {count}"})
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
        keep = np.flatnonzero(worth < 1)
        if len(keep) < count:
            keep = np.argsort(worth, kind="stable")[:count]
        else:
            keep = _thinned(gap, keep, count)
        store, best, worth = all_[keep], tall[keep], worth[keep]
        born = children(rng, *(store[_duel(rng, (worth,), count)] for _ in range(2)))
        new = task.ask(born)
        yield Round(best, new, facts={"Beaten by nobody": f"{(worth < 1).sum()} of {count}"})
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
            {"Neighbours that share": str(near.shape[1])},
        )  # fmt: skip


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
            before, np.array(new), facts={"Beaten by nobody": f"{_free(before).sum()} of {count}"}
        )


def flock(task, s):
    """MOPSO (Coello, Pulido and Lechuga 2004): particles follow one of the best answers, rather a lonely one."""
    rng, count = task.rng, s.members
    here = task.anywhere(count)
    goals, speed = task.ask(here), np.zeros_like(here)
    own, best = here.copy(), goals.copy()
    keep = _free(goals)
    store, front = here[keep], goals[keep]
    while True:
        yield Round(front, goals, facts={"Answers in the store": str(len(front))})
        wide = room(front)
        leader = store[_duel(rng, (-wide,), count)]
        a, b = rng.random((2, *here.shape))
        speed = 0.4 * speed + a * (own - here) + b * (leader - here)
        here = here + speed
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
                {"This sum": f"{a:.2f} · first + {1 - a:.2f} · second", "Sums so far": f"{k + 1} of {MIXES}"},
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
        yield Round(store, new, facts={"Beaten by nobody": str(len(store))})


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
    "sorting": "Who is beaten by nobody counts first (green), and among equals the one with more room.",
    "strength": "The store keeps those that nobody beats. When it is full, the one with the nearest neighbour goes.",
    "parts": "Every dashed line is one mixture of the goals. Neighbours share their children.",
    "surface": "One child at a time. Whoever adds the least area to the border has to go.",
    "flock": "The green ones are kept in a store. Particles fly towards those of them that stand alone.",
    "sums": "Both goals are added up with fixed weights. All places on the yellow line have the same sum.",
    "chance": "New places, anywhere. Those that nobody beats are kept.",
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
        ["first goal", "second goal"],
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
            [(percent(part), "of the best possible area"), (str(tries), f"places tried, round {k + 1}")],
            {
                "area, in % of the best possible": 100 * part,
                "distance to the border": far,
            },
            {
                f"Area of {OTHERS} other seeds, middle": percent(middle),
                "The worst of them": percent(worst),
                **one.facts,
            },
            box,
        )  # fmt: skip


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
        return "Only the two ends are found. No straight line touches the border anywhere between them."
    if part > 0.97:
        return "The whole border is covered. Which of these answers is right for you is up to you."
    if part > 0.8:
        return "Most of the border is covered, with a few gaps."
    return "The border is still far away, or only a part of it is covered."


def _method(way):
    return lambda s: _frames(way, s)


MEMBERS = (Dial("members", "Answers in the group", 40, 8, 100, whole=True),)
FRONT = Lab(
    "Many best answers",
    "Cheap or fast? With two goals there is not one best answer but a whole border of them: nobody on it can get better in one goal without getting worse in the other. Every dot is an answer, to the left and down is better, and the white line is the border that is looked for.",
    {
        "sorting": Method("NSGA-II", "The best known one (Deb and others 2002). It sorts all answers into layers: beaten by nobody, beaten only by these, and so on. In a layer those with much room around them count more.", _method("sorting"), MEMBERS),
        "strength": Method("SPEA2", "An answer counts little if those that beat it are strong themselves. A store of fixed size is thinned out where it is crowded (Zitzler and others 2001).", _method("strength"), MEMBERS),
        "parts": Method("MOEA/D", "It takes the task apart: every answer has its own mixture of the two goals, and neighbours help each other (Zhang and Li 2007).", _method("parts"), MEMBERS),
        "surface": Method("SMS-EMOA", "It looks at the area that all answers beat together, and drops the one that adds least to it (Beume and others 2007).", _method("surface"), MEMBERS),
        "flock": Method("Particle swarm with two goals (MOPSO)", "Particles need a leader. Here it is one of the best answers so far, rather one that stands alone (Coello and others 2004).", _method("flock"), MEMBERS),
        "sums": Method("One sum after the other", "The simple way: add both goals with weights, look for one best answer, change the weights and begin again.", _method("sums"), ()),
        "chance": Method("Pure chance", "Places anywhere.", _method("chance"), MEMBERS),
    },
    (
        Choice("kind", "The task has", {name: one[0] for name, one in KINDS.items()}),
        Dial("numbers", "Numbers to choose", 6, 2, 30, whole=True),
        Dial("tries", "Places it may try", 6000, 200, 10000, whole=True),
        Dial("seed", "Seed", 1, 0, 99, whole=True),
    ),
    (
        Example("A border instead of a point", "Two goals, both should be small. The green answers are beaten by nobody. NSGA-II pushes the whole group towards the white border and at the same time keeps it spread out.", "sorting", {"kind": "in"}),
        Example("Every one its own mixture", "In MOEA/D every answer has its own idea of how much each goal counts, the dashed lines. Neighbours with similar ideas share their children.", "parts", {"kind": "out"}),
        Example("Five pieces", "The border has gaps. Answers in between are beaten by others and have to go. Not every seed finds all five pieces: the worst of 8 has 93 percent of the area.", "sorting", {"kind": "broken"}),
        Example("Why not just add them up?", "One sum of both goals, then the next with other weights. If the border bulges outwards, a straight line only ever touches it at its two ends. The answers in between are never found, however long it searches.", "sums", {"kind": "out"}),
        Example("Room for everybody", "The area that all answers beat together is what counts, and the one that adds least of it goes. So they stand evenly along the border in the end.", "surface", {"kind": "in"}),
        Example("Particles without a best one", "A swarm follows its best member. With two goals there are many, and so each particle takes one that stands alone as its leader.", "flock", {"kind": "in"}),
    ),
    equal=False,
)  # fmt: skip
