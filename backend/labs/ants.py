"""The shortest way through all cities: ants that leave a scent, evolution, cooling, and simply untying."""

from functools import lru_cache

import numpy as np

from labs.lab import Choice, Dial, Example, Frame, Lab, Method, dots, lines, number, percent, shown

BERLIN = np.array("""565 575 25 185 345 750 945 685 845 655 880 660 25 230 525 1000 580 1175 650 1130 1605 620
1220 580 1465 200 1530 5 845 680 725 370 145 665 415 635 510 875 560 365 300 465 520 585 480 415 835 625 975 580
1215 245 1320 315 1250 400 660 180 410 250 420 555 575 665 1150 1160 700 580 685 595 685 610 770 610 795 645
720 635 760 650 475 960 95 260 875 920 700 500 555 815 830 485 1170 65 830 610 605 625 595 360 1340 725
1740 245""".split(), dtype=float).reshape(-1, 2)  # fmt: skip
UNIT = 480  # so many metres of the Berlin map are one unit of the picture


def places(kind, count, seed, added):
    rng = np.random.default_rng([seed, count])
    if kind == "berlin":
        found = (BERLIN - [880, 590]) / UNIT
    elif kind == "ring":
        angle = np.sort(rng.uniform(0, 2 * np.pi, count))
        found = 1.7 * np.column_stack([np.cos(angle), np.sin(angle)])
    elif kind == "towns":
        towns = rng.uniform(-1.5, 1.5, (4, 2))
        found = np.clip(towns[np.arange(count) % 4] + 0.25 * rng.normal(size=(count, 2)), -1.9, 1.9)
    else:
        found = rng.uniform(-1.8, 1.8, (count, 2))
    return np.concatenate([found, np.reshape(added, (-1, 2))])


def distances(cities):
    return np.linalg.norm(cities[:, None] - cities[None], axis=2)


def length(table, tours):
    """The length of one closed tour, or of several."""
    return table[tours, np.roll(tours, -1, axis=-1)].sum(axis=-1)


def untie(table, tour, most=10**6):
    """2-opt: turn round the piece of the tour that saves most, until none saves anything.

    Yields the two edges that go, and the tour after it.
    """
    n = len(tour)
    first, second = np.triu_indices(n, 2)
    fine = ~((first == 0) & (second == n - 1))
    first, second = first[fine], second[fine]
    for _ in range(most):
        after = np.roll(tour, -1)
        steps = table[tour, after]
        saved = (
            steps[first] + steps[second]
            - table[tour[first], tour[second]] - table[after[first], after[second]]
        )  # fmt: skip
        if not len(saved) or saved.max() < 1e-12:
            return
        k = int(np.argmax(saved))
        i, j = first[k], second[k]
        gone = [(tour[i], after[i]), (tour[j], after[j])]
        tour = tour.copy()
        tour[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
        yield gone, tour


def untied(table, tour):
    *_, last = ((None, tour), *untie(table, tour))
    return last[1]


def nearest(table, start=0):
    """Always to the nearest city that was not visited yet."""
    tour, left = [start], np.ones(len(table), dtype=bool)
    left[start] = False
    while left.any():
        tour.append(int(np.argmin(np.where(left, table[tour[-1]], np.inf))))
        left[tour[-1]] = False
    return np.array(tour)


@lru_cache(maxsize=64)
def shortest(cities):
    """The shortest tour that a long search finds: untie, cut into four pieces, untie again."""
    table = distances(np.array(cities))
    n, found = len(table), []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        here = untied(table, nearest(table, seed % n))
        now = length(table, here)
        for _ in range(10 * n if n > 7 else 10 * (n > 3)):
            a, b, c = np.sort(rng.choice(np.arange(1, n), 3, replace=False))
            tried = untied(table, np.concatenate([here[:a], here[b:c], here[a:b], here[c:]]))
            new = length(table, tried)
            if new < now + 1e-12:
                here, now = tried, new
        found.append((float(now), here))
    return min(found, key=lambda one: one[0])


# ---- Ants


class Colony:
    """The scent on every way, and ants that follow it."""

    def __init__(self, table, rng, s, kind):
        self.table, self.rng, self.s, self.kind, self.n = table, rng, s, kind, len(table)
        near = table + np.where(np.eye(self.n, dtype=bool), np.inf, 1e-9)
        self.closeness = (1 / near) ** s.near
        rough = length(table, nearest(table))
        self.best, self.tall = nearest(table)[:0], np.inf
        if kind == "system":
            self.first = s.ants / rough
        elif kind == "colony":
            self.first = 1 / (self.n * rough)
        else:
            self.first = 1 / (s.fade * rough)
        self.scent = np.full(table.shape, self.first)

    def walk(self):
        """All ants go from city to city at the same time. The answer has a row for each."""
        n, count, rng = self.n, self.s.ants, self.rng
        here = rng.permutation(np.resize(rng.permutation(n), count))
        left = np.ones((count, n), dtype=bool)
        rows, tours = np.arange(count), np.empty((count, n), dtype=int)
        tours[:, 0], left[rows, here] = here, False
        for k in range(1, n):
            wish = np.where(left, self.scent[here] * self.closeness[here], 0)
            grown = wish.cumsum(axis=1)
            there = (grown < rng.random((count, 1)) * grown[:, -1:]).sum(axis=1)
            # Rounding may lead one too far.
            there = np.where(
                left[rows, np.minimum(there, n - 1)], np.minimum(there, n - 1), wish.argmax(axis=1)
            )
            if self.kind == "colony":
                there = np.where(rng.random(count) < self.s.sure, wish.argmax(axis=1), there)
                # Who passes takes some of the scent away, so that the others try something else.
                self._mix(here, there, self.s.fade, self.first)
            here = there
            tours[:, k], left[rows, here] = here, False
        if self.kind == "colony":
            self._mix(here, tours[:, 0], self.s.fade, self.first)
        return tours

    def _mix(self, a, b, share, new):
        self.scent[a, b] = (1 - share) * self.scent[a, b] + share * new
        self.scent[b, a] = self.scent[a, b]

    def _add(self, tours, amounts):
        after = np.roll(tours, -1, axis=-1)
        amounts = np.broadcast_to(np.reshape(amounts, (-1, 1)), np.atleast_2d(tours).shape)
        for a, b in ((tours, after), (after, tours)):
            np.add.at(self.scent, (np.atleast_2d(a), np.atleast_2d(b)), amounts)

    def learn(self, tours):
        """The published ways to change the scent after all have come home."""
        talls, s = length(self.table, tours), self.s
        k = int(np.argmin(talls))
        if talls[k] < self.tall - 1e-12:
            self.best, self.tall = tours[k].copy(), float(talls[k])
        if self.kind == "system":
            self.scent *= 1 - s.fade
            self._add(tours, 1 / talls)
            if s.elite:
                self._add(self.best, s.elite / self.tall)
        elif self.kind == "colony":
            self._mix(self.best, np.roll(self.best, -1), s.fade, 1 / self.tall)
        else:
            self.scent *= 1 - s.fade
            self._add(tours[k], 1 / talls[k])
            most = 1 / (s.fade * self.tall)
            chance = 0.05 ** (1 / self.n)
            least = min(most * (1 - chance) / ((self.n / 2 - 1) * chance), most)
            self.scent = np.clip(self.scent, least, most)
        return talls

    def open(self):
        """How many ways out of a city still have a scent that counts, on average (λ-branching)."""
        scent = np.where(np.eye(self.n, dtype=bool), np.nan, self.scent)
        low, high = np.nanmin(scent, axis=1), np.nanmax(scent, axis=1)
        return float((scent >= (low + 0.05 * (high - low))[:, None]).sum(axis=1).mean())


# ---- What is shown


class Map:
    def __init__(self, s):
        self.cities = places(s.map, s.rows, s.seed, s.added)
        self.table, self.n = distances(self.cities), len(self.cities)
        self.short, self.right = shortest(tuple(map(tuple, self.cities)))
        self.dots = dots(self.cities, "ink", size=1.15 if self.n < 40 else 0.9)
        reach = max(1.9, np.abs(self.cities).max() + 0.1)
        self.box = (-reach, -reach, reach, reach)
        self.unit = UNIT if s.map == "berlin" else 1
        self.rng = np.random.default_rng([7, s.seed, self.n])

    def tour(self, tour, color, **more):
        return lines([self.cities[np.append(tour, tour[0])]], color, **more)

    def longer(self, tall):
        # A search may beat the one that is meant to know.
        return (
            max(tall / min(self.short, tall) - 1, 0) if tall < self.short else tall / self.short - 1
        )

    def frame(self, step, say, layers, tall, other, marks, facts):
        off = self.longer(tall) if np.isfinite(tall) else None
        return Frame(
            step, say, [*layers, self.dots],
            [("–" if off is None else percent(off), "longer than the shortest way known"), other],
            marks,
            {"Shortest way known": number(self.short * self.unit) if self.unit == 1 else f"{self.short * self.unit:.0f}", **facts},
            self.box,
        )  # fmt: skip


def _scent(plan, colony):
    """Ways that smell more than most. In the beginning all are alike, and there is nothing to draw."""
    a, b = np.triu_indices(colony.n, 1)
    scent = colony.scent[a, b]
    usual = np.median(scent)
    strong = (scent - usual) / max(float(np.ptp(scent)), 1e-3 * usual)
    seen = np.flatnonzero(strong > 0.03)
    seen = seen[np.argsort(strong[seen])][-400:]
    paths = [plan.cities[[a[k], b[k]]] for k in seen]
    return lines(
        paths,
        4,
        width=(0.4 + 6 * strong[seen] ** 0.8).round(2),
        alpha=(0.1 + 0.55 * strong[seen]).round(3),
    )


def _ants(kind):
    def run(s):
        plan = Map(s)
        colony = Colony(plan.table, plan.rng, s, kind)
        rounds_ = max(round(s.tours / s.ants), 2)
        wanted, told = (
            shown(rounds_, 74),
            "All ants set out at once. Nobody has left a scent yet, so they only look for what is near.",
        )
        for k in range(rounds_):
            before = _scent(plan, colony)
            tours = colony.walk()
            if k < 2:
                # The first two walks are watched on the way.
                for j in np.unique(np.linspace(1, plan.n, 9).round().astype(int))[:-1]:
                    paths = [plan.cities[tour[: j + 1]] for tour in tours[:12]]
                    yield plan.frame(
                        k * plan.n + int(j), told,
                        [before, lines(paths, 0, width=1.2, alpha=0.4), dots(plan.cities[tours[:12, min(j, plan.n - 1)]], 1, size=1.6)],
                        colony.tall, (str(k * s.ants), "tours finished"),
                        {"longer than the shortest, in %": {"best ant so far": None, "all ants": None}, "ways open at a city": None}, {},
                    )  # fmt: skip
                told = "The second walk. The yellow scent of the first one draws them to ways that short tours used."
            talls = colony.learn(tours)
            if k + 1 not in wanted and k + 1 < rounds_:
                continue
            open_ = colony.open()
            yield plan.frame(
                (k + 1) * plan.n, _told(kind, plan.longer(colony.tall), open_, k + 1 == rounds_, k),
                [_scent(plan, colony), plan.tour(tours[int(np.argmin(talls))], 0, width=1, alpha=0.35), plan.tour(colony.best, 2, width=2.2, alpha=0.95)],
                colony.tall, (str((k + 1) * s.ants), "tours finished"),
                {
                    "longer than the shortest, in %": {"best ant so far": 100 * plan.longer(colony.tall), "all ants": 100 * plan.longer(float(talls.mean()))},
                    "ways open at a city": open_,
                },
                {"All ants, on average": f"{percent(plan.longer(float(talls.mean())))} longer", "Ways open at a city": f"{open_:.1f}"},
            )  # fmt: skip

    return run


def _told(kind, off, open_, over, k):
    if off < 1e-9:
        return "This is the shortest way known. No ant has ever seen the whole map: the scent remembers it."
    if over:
        if open_ < 2.3:
            return "All ants walk the same way now, and it is not the shortest. The scent has settled too early."
        return "The tours are used up. The ants still try other ways."
    if k < 3:
        return "Home again. Short tours leave more scent (yellow), and all of it fades a little."
    if kind == "colony":
        return "Only the best tour (green) gets new scent. Who passes takes some away, so the others try something else."
    if kind == "limits":
        return "Only the best tour of the round gets new scent. No way ever loses all of its scent."
    return "Ways that are part of many short tours get stronger, the others fade."


# ---- Evolution


def ordered(rng, one, other):
    """The order crossover: a piece of one parent, and the rest in the order of the other one."""
    n = len(one)
    a, b = np.sort(rng.choice(n + 1, 2, replace=False))
    piece = one[a:b]
    rest = other[~np.isin(other, piece)]
    return np.concatenate([rest[:a], piece, rest[a:]]), a, b


def _evolution(better):
    def run(s):
        plan, table = Map(s), None
        rng, table, count = plan.rng, plan.table, s.members

        def born(tour):
            return untied(table, tour) if better else tour

        group = np.array([born(rng.permutation(plan.n)) for _ in range(count)])
        talls, tried = length(table, group), count
        rounds_ = max(round(s.tours / count), 2)
        wanted, k = shown(rounds_, 60), 0
        while True:
            best = int(np.argmin(talls))
            if k in wanted or k == rounds_:
                off = plan.longer(float(talls[best]))
                yield plan.frame(
                    3 * k, _bred(off, talls, k, k == rounds_, better),
                    [lines([plan.cities[np.append(t, t[0])] for t in group[1:13]], "soft", width=1, alpha=0.13), plan.tour(group[best], 2, width=2.2)],
                    float(talls[best]), (str(tried), f"tours tried, generation {k}"),
                    _marks(plan, talls), {"All, on average": f"{percent(plan.longer(float(talls.mean())))} longer"},
                )  # fmt: skip
            if k == rounds_:
                return
            pairs = rng.integers(count, size=(2, count - 1, 2))
            lead = np.where(
                talls[pairs[..., 0]] <= talls[pairs[..., 1]], pairs[..., 0], pairs[..., 1]
            )
            children, crossed = [], []
            for i, j in lead.T:
                child, a, b = ordered(rng, group[i], group[j])
                crossed.append((child, a, b, i, j))
                if rng.random() < s.change:
                    a, b = np.sort(rng.choice(plan.n + 1, 2, replace=False))
                    child = np.concatenate([child[:a], child[a:b][::-1], child[b:]])
                children.append(born(child))
            if k < 5:
                yield from _family(plan, k, tried, group, talls, crossed, children, better)
            group = np.array([group[best], *children])
            talls, k, tried = length(table, group), k + 1, tried + count - 1

    return run


def _marks(plan, talls=None):
    none = {"best so far": None, "all of the group": None}
    if talls is None:
        return {"longer than the shortest, in %": none}
    return {
        "longer than the shortest, in %": {
            "best so far": 100 * plan.longer(float(talls.min())),
            "all of the group": 100 * plan.longer(float(talls.mean())),
        }
    }


def _family(plan, k, tried, group, talls, crossed, children, better):
    """One child of the generation: what it has from whom, and what it becomes."""
    first = int(np.argmin(length(plan.table, np.array(children))))
    child, a, b, i, j = crossed[first]
    piece = lines([plan.cities[child[a:b]]] if b - a > 1 else [], 0, width=3.4)
    mother, father = (
        plan.tour(group[one], color, width=1.3, alpha=0.4) for one, color in ((i, 0), (j, 1))
    )
    now, most = float(talls.min()), (str(tried), f"tours tried, generation {k}")
    yield plan.frame(
        3 * k + 1, "Two parents, blue and orange. The child takes a piece of the blue one as it is (thick).",
        [father, mother, piece], now, most, _marks(plan), {},
    )  # fmt: skip
    ends = (
        "then every knot that a turn can untie is untied."
        if better
        else "and with some luck a piece is turned round."
    )
    yield plan.frame(
        3 * k + 2, f"The other cities follow in the order of the orange one, {ends}",
        [plan.tour(child, 1, width=1.3, alpha=0.5), piece, plan.tour(children[first], 2, width=2)], now, most, _marks(plan), {},
    )  # fmt: skip


def _bred(off, talls, k, over, better):
    if off < 1e-9:
        return "This is the shortest way known."
    if np.ptp(talls) < 1e-9:
        return "All tours are the same now. Crossing them brings nothing new."
    if over:
        return "The tours are used up, and it is not the shortest way."
    if k == 0:
        return (
            "Every one is a tour through all cities, each untied."
            if better
            else "Every one is a tour through all cities, in a random order."
        )
    return "The best one stays, and all others are children of the generation before."


# ---- One tour alone


def cooling(s):
    """Simulated annealing with 2-opt changes (Kirkpatrick, Gelatt and Vecchi 1983)."""
    plan = Map(s)
    table, n, rng = plan.table.tolist(), plan.n, plan.rng
    tour = rng.permutation(n).tolist()
    now = float(length(plan.table, np.array(tour)))
    best, tall = list(tour), now
    steps = s.changes * 1000
    wanted = {round(k * steps / 80) for k in range(81)}
    hot, cold = s.heat * float(plan.table.mean()), 0.002 * float(plan.table.mean())
    pairs, luck = (
        np.sort(rng.integers(n, size=(steps, 2)), axis=1).tolist(),
        rng.random(steps).tolist(),
    )
    worse = 0
    for k in range(steps + 1):
        warm = hot * (cold / hot) ** (k / steps) if hot > cold else cold
        if k in wanted:
            off = plan.longer(tall)
            say = (
                "This is the shortest way known." if off < 1e-9 and k == steps
                else "Cold. It has settled, and not in the shortest way." if k == steps
                else "Hot: nearly every change is taken, also those that make it longer." if warm > 0.15 * plan.table.mean()
                else "Cooler: large detours are gone, small ones still come and go." if warm > 0.02 * plan.table.mean()
                else "Nearly cold: only changes that make it shorter are taken."
            )  # fmt: skip
            yield plan.frame(
                k, say, [plan.tour(np.array(best), 2, width=1.4, alpha=0.4), plan.tour(np.array(tour), 1, width=2.2)],
                now if k < steps else tall, (f"{k}", "changes tried"),
                {"longer than the shortest, in %": {"now": 100 * plan.longer(now), "best so far": 100 * off}, "heat": warm},
                {"Heat": number(warm), "Changes taken that made it longer": str(worse)},
            )  # fmt: skip
        if k == steps:
            return
        i, j = pairs[k]
        if j - i < 1 or (i == 0 and j == n - 1):
            continue
        a, b, c, d = tour[i - 1], tour[i], tour[j], tour[(j + 1) % n]
        more = table[a][c] + table[b][d] - table[a][b] - table[c][d]
        if more <= 0 or luck[k] < np.exp(-more / warm):
            worse += more > 1e-12
            tour[i : j + 1] = tour[i : j + 1][::-1]
            now += more
            if now < tall - 1e-9:
                best, tall = list(tour), now


def untying(s):
    """2-opt from the tour that always goes to the nearest city."""
    plan = Map(s)
    tour = nearest(plan.table) if s.begin == "nearest" else plan.rng.permutation(plan.n)
    now = float(length(plan.table, tour))
    say = (
        "Always to the nearest city that is left. In the end long ways home remain."
        if s.begin == "nearest"
        else "A random order."
    )
    course = [([], tour), *untie(plan.table, tour)]
    if len(course) == 1:
        course.append(([], tour))
    wanted = shown(len(course) - 1, 120)
    for k, (gone, tour) in enumerate(course):
        now = float(length(plan.table, tour))
        if k not in wanted:
            continue
        cut = lines([plan.cities[list(pair)] for pair in gone], "bad", width=2, dash=True)
        off, over = plan.longer(now), k == len(course) - 1
        if k:
            say = "Two ways are taken out (red), and the piece between them is turned round. Of all such changes this one saves most."
        if over:
            say = (
                "No single turn makes it shorter."
                if off > 1e-9
                else "This is the shortest way known, found without any learning."
            )
        yield plan.frame(
            k, say, [cut, plan.tour(tour, 2, width=2.2)], now, (str(k), "changes made"),
            {"longer than the shortest, in %": 100 * off}, {},
        )  # fmt: skip


def chance(s):
    plan = Map(s)
    tours = np.array([plan.rng.permutation(plan.n) for _ in range(s.tours)])
    talls = length(plan.table, tours)
    low = np.minimum.accumulate(talls)
    for k in sorted(shown(s.tours - 1, 60)):
        best = tours[int(np.argmin(talls[: k + 1]))]
        yield plan.frame(
            k + 1, "A random order every time. Even the best of thousands is a tangle.",
            [plan.tour(tours[k], 0, width=1, alpha=0.4), plan.tour(best, 2, width=2)], float(low[k]), (str(k + 1), "tours tried"),
            {"longer than the shortest, in %": {"best so far": 100 * plan.longer(float(low[k])), "this one": 100 * plan.longer(float(talls[k]))}}, {},
        )  # fmt: skip


ANTS_ = Dial("ants", "Ants", 20, 2, 60, whole=True)
TOURS = Dial("tours", "Tours in all", 3000, 200, 6000, whole=True)
NEAR = Dial("near", "Pull of what is near", 2, 0, 8)
MEMBERS = Dial("members", "Tours in the group", 60, 10, 100, whole=True)
CHANGE = Dial("change", "Chance that a piece is turned round", 0.3, 0, 1)

ANTS = Lab(
    "Ants find the way",
    "Which is the shortest way through all cities and home again? No ant knows. Each one goes from city to city, rather to near ones and rather where it smells of others. Short tours leave more scent. After a while the scent (yellow) knows the way.",
    {
        "system": Method(
            "Ant system",
            "The first one (Dorigo 1992). All ants leave scent, the more the shorter their tour. Elite ants walk the best tour once more.",
            _ants("system"),
            (ANTS_, Dial("near", "Pull of what is near", 5, 0, 8), Dial("fade", "Share of the scent that fades", 0.5, 0.01, 0.99), Dial("elite", "Elite ants", 8, 0, 30, whole=True), TOURS),
        ),
        "colony": Method(
            "Ant colony system",
            "Most of the time an ant takes the best way out without a second thought. Only the best tour is given new scent, and every ant takes some away where it goes.",
            _ants("colony"),
            (Dial("ants", "Ants", 10, 2, 60, whole=True), NEAR, Dial("fade", "Share of the scent that is exchanged", 0.1, 0.01, 0.99), Dial("sure", "Chance to take the best way at once", 0.9, 0, 1), TOURS),
        ),
        "limits": Method(
            "Max-min ant system",
            "Only the best ant of a round leaves scent, and the scent of every way stays between two limits. So no way is ever forgotten.",
            _ants("limits"),
            (ANTS_, NEAR, Dial("fade", "Share of the scent that fades", 0.1, 0.01, 0.99), TOURS),
        ),
        "genetic": Method(
            "Genetic algorithm",
            "Tours have children. A child takes a piece from one parent, and the order of the rest from the other.",
            _evolution(False),
            (MEMBERS, CHANGE, Dial("tours", "Tours in all", 12000, 200, 30000, whole=True)),
        ),
        "memetic": Method(
            "Memetic algorithm",
            "The same, but every child first unties its own tour, as far as single turns can. What it has learned in its life it passes on.",
            _evolution(True),
            (Dial("members", "Tours in the group", 12, 6, 30, whole=True), CHANGE, Dial("tours", "Tours in all", 300, 50, 600, whole=True)),
        ),
        "cooling": Method(
            "Simulated annealing",
            "One tour, and thousands of tiny changes. While it is hot it also takes some that make it longer. It has no group and no memory.",
            cooling,
            (Dial("changes", "Changes, in thousands", 60, 5, 150, whole=True), Dial("heat", "Heat at the start", 0.5, 0.003, 2)),
        ),
        "untying": Method(
            "Just untying (2-opt)",
            "Take two ways out, turn the piece between them round, and do it again as long as it helps. No learning at all: what the others have to beat.",
            untying,
            (Choice("begin", "Begins with", {"nearest": "always the nearest city", "random": "a random order"}),),
        ),
        "chance": Method("Random tours", "Shuffles the cities again and again.", chance, (TOURS,)),
    },
    (
        Choice("map", "Map", {"random": "Anywhere", "towns": "Four towns", "ring": "On a ring", "berlin": "52 places in Berlin"}),
        Dial("rows", "Cities", 30, 5, 60, whole=True),
        Dial("seed", "Seed", 3, 0, 99, whole=True),
    ),
    (
        Example(
            "The scent learns the way",
            "Watch the first walk: every ant only looks for what is near. Then short tours leave more scent, and the next ants follow it. In the middle of 20 maps the ants end 0.4 % above the shortest way known.",
            "system",
        ),
        Example(
            "Settled too early",
            "Thirty elite ants walk the best tour again, and the scent fades quickly. After a few rounds everybody follows the same way, and nobody looks for a shorter one: 4 % too long in the middle of 12 maps.",
            "system",
            {"near": 2, "elite": 30, "fade": 0.9},
        ),
        Example(
            "Scent alone",
            "These ants do not see which city is near. Scent is all they have, and it is not enough: 67 % too long. An ant colony learns by scent, but it begins with a good guess.",
            "system",
            {"near": 0},
        ),
        Example(
            "52 places in Berlin",
            "A well-known test. The shortest way is 7544 m, and this page finds it by a long search. Ants end about 2 % above it, and a memetic algorithm finds it with 11 of 12 seeds.",
            "colony",
            {"map": "berlin"},
        ),
        Example(
            "A piece from each parent",
            "The child takes a thick piece from the blue tour, and the other cities in the order of the orange one. That is a poor start for a map: after 12 000 tours it is still 14 % too long.",
            "genetic",
        ),
        Example(
            "First learn, then have children",
            "The same evolution, but every child unties its own tour before it is judged. That is all it takes: the shortest way known on 18 of 20 maps, with 300 tours instead of 12 000.",
            "memetic",
            {"map": "berlin"},
        ),
        Example(
            "What they have to beat",
            "No ants, no evolution. Start at the nearest city, then turn a piece round wherever that helps. It takes a moment and ends 2 % above the shortest way known, so ants have to be compared with this and not with random tours.",
            "untying",
        ),
    ),
    clicks="Click into the picture to add a city.",
    rules=False,
)  # fmt: skip
