"""An arms race: sorting networks and the tests that try to break them, and hunters and their prey."""

from dataclasses import dataclass
from random import Random

import numpy as np

from labs.lab import (
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    cells,
    curve,
    dots,
    lines,
    percent,
    shown,
    words,
)

OTHERS = 5  # so many other seeds show whether it is chance
RACES = 3  # and so many for the hunters and prey, which take longer

# ---- sorting networks

SIDE = 12  # so many places in a row, and so many rows
WIDTHS = {"six": 6, "eight": 8, "ten": 10}
FEWEST = {6: 12, 8: 19, 10: 29}  # the fewest comparators, proved for these numbers of wires


def wires(n):
    """All tests at once. A test is a row of zeros and ones, and bit t of wire k is its place k.
    If a network sorts all of these, then it sorts everything (the rule of zeros and ones)."""
    return [sum(((t >> k) & 1) << t for t in range(2**n)) for k in range(n)]


def through(net, start):
    """What is on the wires after every comparator: the smaller one above, the larger one below."""
    now = list(start)
    for a, b in net:
        x, y = now[a], now[b]
        now[a], now[b] = x & y, x | y
    return now


def wrong(net, start):
    """One bit for every test: is it out of order in the end?"""
    now, out = through(net, start), 0
    for a, b in zip(now, now[1:], strict=False):
        out |= a & ~b
    return out


def used(net, start):
    """The comparators that ever exchange something. The others can be left out."""
    now, keep = list(start), []
    for a, b in net:
        x, y = now[a], now[b]
        keep.append((x & ~y) != 0)
        now[a], now[b] = x & y, x | y
    return keep


def masks(tests, n):
    """Rows of tests as numbers with a one at the bit of each test."""
    has = np.zeros((len(tests), 2**n), dtype=bool)
    np.put_along_axis(has, np.asarray(tests), True, axis=1)
    return [
        int.from_bytes(row.tobytes(), "little")
        for row in np.packbits(has, axis=1, bitorder="little")
    ]


def bits(numbers, n):
    """And back: a table with one row for each number."""
    rows = b"".join(x.to_bytes(2**n // 8, "little") for x in numbers)
    return np.unpackbits(np.frombuffer(rows, np.uint8).reshape(len(numbers), -1), axis=1, bitorder="little").astype(bool)  # fmt: skip


@dataclass
class Round:
    asked: int
    left: list  # how many of all tests each network still gets wrong
    best: list
    foes: list | None  # how many of its tests each opponent breaks its network with


class Sorting:
    """Networks live on a square with joined edges and only meet their neighbours, as with Hillis."""

    def __init__(self, way, s, seed):
        self.way, self.s = way, s
        # Python's own dice are faster one by one, and those of NumPy for many at once.
        self.rng, self.dice = np.random.default_rng([seed, 31]), Random(seed)
        self.n, self.asked = WIDTHS[s.wires], 0
        self.start, self.all = wires(self.n), (1 << 2**self.n) - 1
        self.nets = [self.net() for _ in range(SIDE**2)]
        self.bad = [wrong(net, self.start) for net in self.nets]
        self.near = [
            [(y + dy) % SIDE * SIDE + (x + dx) % SIDE for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
            for y in range(SIDE)
            for x in range(SIDE)
        ]
        # Two of the methods don't have tests of their own.
        self.size = getattr(s, "tests", 0)
        self.tests, self.store = self.any_tests(), []

    def pair(self):
        a, b = sorted(self.dice.sample(range(self.n), 2))
        return a, b

    def net(self):
        return [self.pair() for _ in range(self.s.long)]

    def any_tests(self):
        # The first and the last one are only zeros or only ones, and always sorted.
        return self.rng.integers(1, 2**self.n - 1, (SIDE**2, self.size))

    def changed(self, net):
        net, dice = list(net), self.dice
        for _ in range(dice.randint(1, 2)):
            k, what = dice.randrange(len(net)), dice.random()
            if what < 0.5:
                net[k] = self.pair()
            else:
                one = net.pop(k)
                net.insert(dice.randrange(len(net) + 1), one if what < 0.8 else self.pair())
        return net

    def child(self, k, points):
        """From the better of two neighbours, and half of the time with the end of another one."""
        four = self.dice.sample(self.near[k], 4)
        one, other = max(four[:2], key=points.__getitem__), max(four[2:], key=points.__getitem__)
        cut = self.dice.randrange(self.s.long) if self.dice.random() < 0.5 else self.s.long
        return self.changed(self.nets[one][:cut] + self.nets[other][cut:])

    def step(self):
        if self.way == "chance":
            self.nets = [self.net() for _ in self.nets]
            self.bad = [wrong(net, self.start) for net in self.nets]
            self.asked += SIDE**2 * 2**self.n
            return self.round(None)
        tests, foes = self.asks()
        points = [-(bad & m).bit_count() for bad, m in zip(self.bad, tests, strict=True)]
        born = [self.child(k, points) for k in range(SIDE**2)]
        bads = [wrong(net, self.start) for net in born]
        if self.way in ("foes", "store"):
            self.breed_tests([-p for p in points])
        for k, (net, bad) in enumerate(zip(born, bads, strict=True)):
            if -(bad & tests[k]).bit_count() >= points[k]:
                self.nets[k], self.bad[k] = net, bad
        return self.round([-p for p in points] if foes else None)

    def asks(self):
        """The tests for every place, as bits, and what they cost."""
        count, places = self.size, SIDE**2
        if self.way == "all":
            self.asked += places * 2**self.n
            return [self.all] * places, False
        if self.way == "sample":
            self.asked += 2 * places * count
            return masks(self.any_tests(), self.n), False
        self.asked += 3 * places * count
        tests = self.tests
        if self.way == "store" and self.store:
            half = count // 2
            old = self.rng.choice(self.store, (places, count - half))
            tests = np.column_stack([tests[:, :half], old])
        return masks(tests, self.n), True

    def breed_tests(self, breaks):
        """The tests breed too, and what counts for them is how many of them break the network."""
        rng, shape = self.rng, self.tests.shape
        if self.way == "store":
            hit = self.tests[np.take_along_axis(bits(self.bad, self.n), self.tests, axis=1)]
            if len(hit):
                self.store += rng.choice(hit, 8).tolist()
        won = [max(self.dice.sample(near, 3), key=breaks.__getitem__) for near in self.near]
        born = self.tests[won]
        flipped = born ^ (1 << rng.integers(self.n, size=shape))
        other = np.where(rng.random(shape) < 0.5, flipped, self.any_tests())
        born = np.where(rng.random(shape) < 0.3, other, born)
        new = zip(self.bad, masks(born, self.n), breaks, strict=True)
        better = [(bad & m).bit_count() >= least for bad, m, least in new]
        self.tests = np.where(np.array(better)[:, None], born, self.tests)

    def round(self, foes):
        left = [bad.bit_count() for bad in self.bad]
        return Round(self.asked, left, self.nets[int(np.argmin(left))], foes)

    @property
    def done(self):
        return any(bad == 0 for bad in self.bad) or self.asked >= 1e6 * self.s.budget


def _others(s, count=OTHERS):
    return [1000 + s.seed + k for k in range(count)]


def ends(way, s):
    """How many of the other seeds sort everything, after how many tests, with how many comparators."""
    if way in ("chase", "past"):
        return _held(way, s)
    after, sizes = [], []
    for seed in _others(s):
        one = Sorting(way, s, seed)
        last = one.step()
        while not one.done:
            last = one.step()
        if min(last.left) == 0:
            after.append(last.asked)
            sizes.append(sum(used(last.best, one.start)))
    middle = sorted([*after, *[np.inf] * (OTHERS - len(after))])[OTHERS // 2]
    return len(after), None if np.isinf(middle) else middle / 1e6, min(sizes, default=None)


# ---- hunters and prey

HIDDEN = 4
INPUTS = 7
SIZE = HIDDEN * INPUTS + HIDDEN + 1
MOVES = 90
FAST = (0.030, 0.024)  # a step of the hunter and one of the prey
TURN = (0.15, 0.6)  # and how sharply they turn: the prey is slower, but more nimble
CAUGHT = 0.05


def chase(hunters, prey, tracks=False):
    """Every hunter against the prey next to it, in a round field with a wall. How many steps the
    prey lives, as a part of all."""
    count = len(hunters)
    both = np.stack([hunters, prey]).astype(np.float32)
    first = both[..., : HIDDEN * INPUTS].reshape(2, count, HIDDEN, INPUTS)
    second = both[..., HIDDEN * INPUTS :]
    # Everything has a row for the hunters and one for the prey.
    at = np.tile(np.float32([[-0.55, 0], [0.25, 0]])[:, None], (1, count, 1))
    head = np.repeat(np.float32([[0], [np.pi / 2]]), count, axis=1)
    fast, turn = np.float32(FAST)[:, None], np.float32(TURN)[:, None]
    alive, lived = np.ones(count, dtype=np.float32), np.full(count, MOVES)
    seen = np.ones((2, count, INPUTS), np.float32)
    way = [at.astype(float)]
    for move in range(MOVES):
        # Where the other one is and where the middle is: how far ahead, how far to the left.
        east, north = np.cos(head), np.sin(head)
        for j, (x, y) in enumerate(((at[::-1] - at).transpose(2, 0, 1), -at.transpose(2, 0, 1))):
            far = np.sqrt(x * x + y * y) + np.float32(1e-9)
            seen[..., 3 * j] = (x * east + y * north) / far
            seen[..., 3 * j + 1] = (y * east - x * north) / far
            seen[..., 3 * j + 2] = far
        inside = np.tanh((first @ seen[..., None])[..., 0])
        out = (second[..., :HIDDEN] * inside).sum(axis=-1) + second[..., HIDDEN]
        head = head + turn * np.tanh(out) * alive
        step = fast * alive
        x, y = at[..., 0] + step * np.cos(head), at[..., 1] + step * np.sin(head)
        # The wall holds them back.
        back = np.sqrt(np.maximum(x * x + y * y, 1))
        at = np.stack([x / back, y / back], axis=-1)
        gap = ((at[0] - at[1]) ** 2).sum(axis=1)
        hit = (alive > 0) & (gap < CAUGHT**2)
        lived[hit] = move + 1
        alive[hit] = 0
        if tracks:
            way.append(at.astype(float))
    return (lived / MOVES, np.array(way)) if tracks else lived / MOVES


class Groups:
    """Two groups that only ever meet each other: hunters (0) and prey (1)."""

    def __init__(self, way, s, seed):
        self.way, self.s, self.rng = way, s, np.random.default_rng([seed, 41])
        self.groups = [self.rng.normal(0, 1, (s.members, SIZE)) for _ in range(2)]
        self.past, self.best = [[], []], [self.groups[0][0], self.groups[1][0]]

    def rivals(self, me):
        """The best opponent of the last round, and a few others: some of today, or with a memory
        some of the best ones of all rounds before."""
        other, many = 1 - me, self.s.rivals - 1
        if self.way == "past" and self.past[other]:
            old = self.past[other]
            more = [old[j] for j in self.rng.integers(len(old), size=many)]
        else:
            more = self.groups[other][self.rng.integers(self.s.members, size=many)]
        return np.array([self.best[other], *more])

    def pairs(self):
        """Everyone against these: first all hunters, then all prey."""
        both = []
        for me in (0, 1):
            mine = np.repeat(self.groups[me], self.s.rivals, axis=0)
            theirs = np.tile(self.rivals(me), (self.s.members, 1))
            both.append((mine, theirs) if me == 0 else (theirs, mine))
        return [np.concatenate(side) for side in zip(*both, strict=True)]

    def told(self, lived):
        lived = lived.reshape(2, self.s.members, -1).mean(axis=2)
        points, rng = (1 - lived[0], lived[1]), self.rng
        for me in (0, 1):
            group = self.groups[me]
            self.best[me] = group[int(np.argmax(points[me]))].copy()
            self.past[me].append(self.best[me])
            pairs = rng.integers(len(group), size=(len(group), 2))
            won = np.where(points[me][pairs[:, 0]] >= points[me][pairs[:, 1]], *pairs.T)
            born = group[won]
            born = born + rng.normal(0, 0.4, born.shape) * (rng.random(born.shape) < 0.25)
            born[0] = self.best[me]
            self.groups[me] = born


def races(way, s, seeds):
    """The best hunter and the best prey of every round, for several seeds side by side."""
    all_ = [Groups(way, s, seed) for seed in seeds]
    for _ in range(s.rounds):
        hunters, prey = zip(*(one.pairs() for one in all_), strict=True)
        lived = np.split(chase(np.concatenate(hunters), np.concatenate(prey)), len(all_))
        for one, what in zip(all_, lived, strict=True):
            one.told(what)
    return [[np.array(past) for past in one.past] for one in all_]


def tournament(hunters, prey):
    """The best hunter of every round against the best prey of every round: how long the prey lives."""
    count = len(hunters)
    lived = chase(np.repeat(hunters, count, axis=0), np.tile(prey, (count, 1)))
    return lived.reshape(count, count)


def against_the_past(table):
    """The last hunter against all prey so far, and the last prey against all hunters so far."""
    return float(np.mean(table[-1] < 1)), float(np.mean(table[:, -1] == 1))


def _held(way, s):
    """The middle of the other seeds: how much of the past the last ones win against."""
    return _middle(races(way, s, _others(s, RACES)))


def _middle(runs):
    both = [against_the_past(tournament(*run)) for run in runs]
    return tuple(float(x) for x in np.median(both, axis=0))


# ---- pictures


BOX = (0, 0, 1.6, 1)


def _drawn(net, keep, test, n):
    """The network from left to right, with one test running through it."""
    high = lambda k: 0.93 - 0.8 * k / (n - 1)  # noqa: E731
    free, places = [0] * n, []
    for a, b in net:
        column = max(free[a : b + 1]) + 1
        free[a : b + 1] = [column] * (b + 1 - a)
        places.append(column)
    wide = 0.96 / (max(free) + 1)
    now, since = [test >> k & 1 for k in range(n)], [0.0] * n
    paths = ([], [])
    order = sorted(range(len(net)), key=lambda j: places[j])
    for j in order:
        (a, b), x = net[j], places[j] * wide
        if now[a] > now[b]:
            for k in (a, b):
                paths[now[k]].append([(since[k] + 0.08, high(k)), (x + 0.08, high(k))])
                since[k] = x
            now[a], now[b] = 0, 1
    for k in range(n):
        paths[now[k]].append([(since[k] + 0.08, high(k)), (1.04, high(k))])
    at = lambda one: [(places[j] * wide + 0.08, high(k)) for j in one for k in net[j]]  # noqa: E731
    real = [j for j in range(len(net)) if keep[j]]
    idle = [j for j in range(len(net)) if not keep[j]]
    bars = lambda one: [[(places[j] * wide + 0.08, high(k)) for k in net[j]] for j in one]  # noqa: E731
    right = [now[k] == (k >= n - sum(now)) for k in range(n)]
    return [
        *([lines(paths[0], "soft", width=1.6, alpha=0.6)] if paths[0] else []),
        *([lines(paths[1], 1, width=3)] if paths[1] else []),
        *([lines(bars(idle), "soft", width=1, alpha=0.5, dash=True), dots(at(idle), "soft", size=0.7, alpha=0.6)] if idle else []),
        *([lines(bars(real), 0, width=2.2), dots(at(real), 0, size=1)] if real else []),
        dots([(1.055, high(k)) for k in range(n)], [2 if ok else 3 for ok in right], size=1.3),
        words([(0.045, high(k)) for k in range(n)], [str(test >> k & 1) for k in range(n)], color="soft", size=12),
    ]  # fmt: skip


def _sorting(way, s):
    one = Sorting(way, s, s.seed)
    history = [one.step()]
    while not one.done or len(history) < 2:
        history.append(one.step())
    there, tests, size = ends(way, s)
    n, last = one.n, len(history) - 1
    fewest = FEWEST[n]
    for k in sorted(shown(last, 80)):
        now = history[k]
        keep, bad = used(now.best, one.start), wrong(now.best, one.start)
        left, count = min(now.left), sum(keep)
        test = (bad & -bad).bit_length() - 1 if bad else 1 + (k * 37) % (2**n - 2)
        part = np.array(now.left).reshape(SIDE, SIDE) / 2**n
        side = [
            words([(1.38, 0.97)], ["networks"], color="soft", size=11),
            cells(np.clip(1 - 3 * part, 0.05, 1).round(2), (1.17, 0.53, 1.58, 0.94), alpha=0.8),
        ]
        if now.foes:
            hits = np.array(now.foes).reshape(SIDE, SIDE) / s.tests
            side += [
                words([(1.38, 0.45)], ["tests"], color="soft", size=11),
                cells(-np.clip(2.5 * hits, 0.05, 1).round(2), (1.17, 0.01, 1.58, 0.42), alpha=0.8),
            ]
        yield Frame(
            k,
            _sort_say(left, count, fewest, n, s.long) if k == last else SAYS[way],
            [*_drawn(now.best, keep, test, n), *side],
            [
                (f"{2**n - left} of {2**n}", "tests sorted by the best network"),
                (f"{now.asked / 1e6:.2f} million", f"tests asked, round {k + 1}"),
            ],
            {
                "tests that the best one gets wrong": left,
                "tests that the middle one gets wrong": float(np.median(now.left)),
            },
            {
                "Comparators that do something": f"{count} of {s.long}",
                "Fewest possible": str(fewest),
                f"Of {OTHERS} other seeds": f"{there} sort everything",
                "Tests asked, in the middle": f"{tests:.2f} million" if tests else f"more than {s.budget:g} million",
                "Their smallest network": str(size) if size else "none",
            },
            BOX,
        )  # fmt: skip


def _sort_say(left, count, fewest, n, long):
    if long < fewest:
        return f"With only {long} comparators no network can sort {n} numbers. It takes {fewest}."
    if left:
        return f"Even the best one still leaves {left} of {2**n} tests out of order."
    more = "as few as possible" if count == fewest else f"{count - fewest} more than needed"
    return f"This network sorts any {n} numbers, not only these tests. It has {count} comparators, {more}."


SAYS = {
    "all": "Every network is asked about all tests. The orange line follows a test that the best one still gets wrong.",
    "sample": "Every network is asked about a few tests only, and next round about others.",
    "foes": "The tests breed too. A test that breaks the network next to it has children.",
    "store": "Half of the tests breed, and the other half are old ones that broke a network before.",
    "chance": "Every network is thrown together by chance.",
}


FIELD = (-1.12, -1.12, 2.42, 1.12)


def _hunting(way, s):
    (hunters, prey), *others = races(way, s, [s.seed, *_others(s, RACES)])
    held, escaped = _middle(others)
    table = tournament(hunters, prey)
    count = len(hunters)
    lived, tracks = chase(hunters, prey, tracks=True)
    ring = np.linspace(0, 2 * np.pi, 80)
    wall = curve(np.cos(ring), np.sin(ring), "ink", width=2.5)
    shade = np.where(table == 1, 0.85, -0.95 + 0.55 * table)
    names = words(
        [(1.8, 0.68), (1.78, -0.68)],
        ["hunter of every round, from top", "prey of every round, from left (orange: caught)"],
        color="soft",
        size=12,
    )
    won = [against_the_past(table[: k + 1, : k + 1]) for k in range(count)]
    # First one chase for every round, and in the end the last one move by move.
    film = [(k, MOVES) for k in range(count) if k < 20 or (count - 1 - k) % 2 == 0]
    rounds = len(film)
    film += [(count - 1, move) for move in range(0, round(lived[-1] * MOVES) + 3, 3)]
    for step, (k, move) in enumerate(film):
        known = np.zeros((count, count))
        known[: k + 1, : k + 1] = shade[: k + 1, : k + 1]
        end = min(move, round(lived[k] * MOVES))
        way_ = tracks[: end + 1, :, k]
        got = end < MOVES or lived[k] < 1
        close = step >= rounds
        yield Frame(
            step,
            _hunt_say(way, close, end == round(lived[k] * MOVES), lived[k], step == len(film) - 1, won[-1]),
            [
                wall,
                cells(known.round(1), (1.27, -0.6, 2.33, 0.6), alpha=0.85),
                names,
                curve(*way_[:, 0].T, 1, width=2.2),
                curve(*way_[:, 1].T, 0, width=2.2),
                dots(way_[:1].reshape(-1, 2), "soft", size=0.9),
                dots(way_[-1], [1, 0], size=2.2),
            ],
            [
                (percent(won[k][0]), "of all prey so far caught by the newest hunter"),
                (percent(won[k][1]), "of all hunters so far escaped by the newest prey"),
            ],
            {
                "prey so far caught by the newest hunter, in %": 100 * won[k][0],
                "hunters so far escaped by the newest prey, in %": 100 * won[k][1],
            },
            {
                "Round": f"{k + 1} of {count}",
                "This prey": f"caught after {round(lived[k] * MOVES)} moves" if got and lived[k] < 1 else "gets away",
                f"{RACES} other seeds, caught": percent(held),
                "And escaped": percent(escaped),
            },
            FIELD,
        )  # fmt: skip


def _hunt_say(way, close, over, lived, last, won):
    if last:
        return f"The last hunter catches {percent(won[0])} of all prey before it, and the last prey escapes {percent(won[1])} of all hunters. Better than today's opponent is not better than all."
    if close:
        return "The last two of them once more, move by move. Orange hunts and blue runs."
    who = "today's best ones" if way == "chase" else "the best ones of all rounds before"
    return f"Both sides breed, and what counts is how they do against {who}. The {'prey was caught.' if lived < 1 else 'prey got away.'}"


def _method(way):
    return lambda s: (_hunting if way in ("chase", "past") else _sorting)(way, s)


WIRES = (
    Choice("wires", "Numbers to sort", {"eight": "eight", "six": "six", "ten": "ten"}),
    Dial("long", "Comparators in a network", 24, 12, 45, whole=True),
    Dial("budget", "Tests in all, in millions", 4, 0.2, 40),
)
BLIND = (*WIRES[:2], Dial("budget", "Tests in all, in millions", 2, 0.2, 40))
TESTS = Dial("tests", "Tests for each network", 30, 5, 100, whole=True)
CHASE = (
    Dial("rounds", "Rounds", 60, 10, 60, whole=True),
    Dial("members", "Animals on each side", 30, 10, 40, whole=True),
    Dial("rivals", "Opponents for each one", 10, 2, 12, whole=True),
)
ARMS = Lab(
    "An arms race",
    "What if the task fights back? Here two sides breed at the same time, and what is good for one is bad for the other. Networks that sort numbers are up against tests that try to break them, and hunters are up against prey.",
    {
        "foes": Method("Networks against tests", "A sorting network compares two wires after the other, always the same ones. The tests are parasites: they live from breaking it, and so they gather where the networks are weak (Hillis 1990).", _method("foes"), (*WIRES, TESTS)),
        "store": Method("Networks against tests, with a memory", "Tests that broke a network once are kept, and half of the questions come from there, a hall of fame (Rosin and Belew 1997).", _method("store"), (*WIRES, TESTS)),
        "sample": Method("Networks and tests by chance", "The tests don't breed. Every network gets new ones by chance in every round.", _method("sample"), (*WIRES, TESTS)),
        "all": Method("Networks and all tests", "Every network is asked about everything. That is sure, and dear.", _method("all"), WIRES),
        "chance": Method("Networks by pure chance", "Comparators anywhere.", _method("chance"), BLIND),
        "chase": Method("Hunters and prey", "Two small networks steer the two. The hunter is faster, but the prey turns more sharply. Each side only knows today's opponents.", _method("chase"), CHASE),
        "past": Method("Hunters and prey, with a memory", "The same, but everyone has to run against the best ones of all rounds before (Rosin and Belew 1997).", _method("past"), CHASE),
    },
    (Dial("seed", "Seed", 1, 0, 99, whole=True),),
    (
        Example("Hunters and prey", "Orange hunts, blue runs. Every round both get a little better against the other. The table on the right is the real test: every hunter against every prey of all rounds.", "chase", {}),
        Example("A long memory helps the hunter", "Here everyone has to run against the best ones of the past too. Over 24 seeds the last hunter then catches about 77 percent of all prey before it instead of 54. For the prey it changes little.", "past", {}),
        Example("Parasites", "The upper square is a town of networks, the lower one the tests that live next to them. Both only meet their neighbours, and those with more colour do better. The pink ends show where the best network still fails.", "foes", {}),
        Example("Ten numbers", "1024 tests are many. Asking every network about all of them takes about two times as many questions as asking about a few. But tests by chance are here as good as those that breed.", "sample", {"wires": "ten", "long": 36, "tests": 60, "budget": 20}),
        Example("Ask about everything", "With six numbers there are only 64 tests. Then the simple way is quick enough.", "all", {"wires": "six", "long": 14}),
        Example("Tests with a memory", "What broke a network once is kept, so that nobody forgets what they could do before.", "store", {"wires": "ten", "long": 36, "tests": 60, "budget": 20}),
    ),
    equal=False,
)  # fmt: skip
