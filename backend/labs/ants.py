"""The shortest way through all cities: ants that leave a scent, evolution, cooling, and simply untying."""

from functools import lru_cache, partial

import numpy as np

from core.told import equation, inside, largest, line
from labs.lab import (
    Asked,
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    dots,
    lines,
    number,
    percent,
    shown,
)
from labs.lab import nearest as pointed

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
        self.wishes = []  # of the first ant: where it stands, and what draws it to every city
        for k in range(1, n):
            wish = np.where(left, self.scent[here] * self.closeness[here], 0)
            self.wishes.append((here[0], wish[0], self.scent[here[0]].copy()))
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
        a, b = self.best[:2] if self.n > 1 else (0, 0)
        before = self.scent[a, b]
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
            self.ends = least, most
        self.changed = a, b, before, self.scent[a, b], tours, talls
        return talls

    def chose(self, k):
        """Where the first ant may go as its move number k: the chances of the likeliest cities."""
        here, wish, scent = self.wishes[min(max(k, 1), self.n - 1) - 1]
        whole, rows = wish.sum(), []
        for j in np.flatnonzero(wish):
            d = 1 / self.closeness[here, j] ** (1 / self.s.near) if self.s.near else 1
            names = {f"τ_{j + 1}": scent[j], f"d_{j + 1}": d, "β": self.s.near, "W": whole}
            rows.append(line(f"τ_{j + 1}*(1/d_{j + 1})^β/W", wish[j] / whole, **names))
        lead = f"Ant 1 in city {here + 1}: chance of every next city, from pheromone and distance"
        return equation(lead, largest(rows, 6, 1), total=("p", 1))

    def told(self):
        """How the scent of the first edge of the best tour has changed."""
        a, b, before, after, tours, talls = self.changed
        lead = f"Pheromone on the edge from city {a + 1} to {b + 1}, part of the best tour"
        names = {"ρ": self.s.fade, "τ_old": before}
        if self.kind == "colony":
            text = "τ = (1 - ρ)*τ_old + ρ/L_1"
            return [equation(lead, line(text, after, L_1=self.tall, **names))]
        next_ = np.roll(tours, -1, axis=1)
        passed = (((tours == a) & (next_ == b)) | ((tours == b) & (next_ == a))).any(axis=1)
        if self.kind == "limits":
            k = int(talls.argmin())
            new = (1 - self.s.fade) * before + passed[k] / talls[k]
            least, most = self.ends
            text = "τ_free = (1 - ρ)*τ_old + m/L_1"
            edge = line(
                "τ = max(τ_min, min(τ_max, τ_free))", after, τ_min=least, τ_max=most, τ_free=new
            )
            return [
                equation(lead, line(text, new, m=float(passed[k]), L_1=talls[k], **names), edge)
            ]
        who = np.flatnonzero(passed)
        rows = [line(f"1/L_{k + 1}", 1 / talls[k], **{f"L_{k + 1}": talls[k]}) for k in who]
        elite = (
            [line("e/L_best", self.s.elite / self.tall, e=self.s.elite, L_best=self.tall)]
            if self.s.elite
            else []
        )
        fresh = (1 / talls[who]).sum()
        whole = fresh + sum(row["value"] for row in elite)
        return [
            equation(
                f"Left on it by {len(who)} ants", largest(rows, 6, fresh), elite, total=("Δ", whole)
            ),
            equation(lead, line("τ = (1 - ρ)*τ_old + Δ", after, Δ=whole, **names)),
        ]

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

    def long(self, tour):
        """The length of a tour as the sum of its edges, and how much longer than the best known it is."""
        rows = []
        for k, (a, b) in enumerate(zip(tour, np.roll(tour, -1), strict=True), 1):
            u, v = self.cities[b] - self.cities[a]
            text = f"sqrt(u_{k}^2 + v_{k}^2)"
            rows.append(line(text, self.table[a, b], **{f"u_{k}": u, f"v_{k}": v}))
        whole = float(length(self.table, np.asarray(tour)))
        off = line("D = 100*(L/L_0 - 1)", 100 * (whole / self.short - 1), L=whole, L_0=self.short)
        return [
            equation(
                "Length of the tour, edge by edge", largest(rows, 6, whole), total=("L", whole)
            ),
            equation("In percent above the best known tour L_0", off),
        ]

    def frame(self, step, say, layers, tall, other, marks, facts, math=(), ask=None):
        off = self.longer(tall) if np.isfinite(tall) else None
        return Frame(
            step, say, [*layers, self.dots],
            [("–" if off is None else percent(off), "above the best known tour"), other],
            marks,
            {"Best known tour length": number(self.short * self.unit) if self.unit == 1 else f"{self.short * self.unit:.0f}", **facts},
            self.box,
            [*math],
            ask,
        )  # fmt: skip


def _ways_out(plan, scent, near, u, v):
    """Where an ant goes that begins in a city: pheromone and distance of every other one."""
    i = pointed(plan.cities, u, v)
    far, others = plan.table[i], [j for j in range(plan.n) if j != i]
    wish = np.array([scent[i, j] * (1 / (far[j] + 1e-9)) ** near for j in others])
    whole, (a, b) = wish.sum(), plan.cities[i]
    rows = []
    for j, w in zip(others, wish, strict=True):
        k, (c, d) = j + 1, plan.cities[j]
        names = {f"τ_{k}": scent[i, j], f"d_{k}": far[j] + 1e-9, "β": near, "W": whole}
        gap = {"x": a, "y": b, f"x_{k}": c, f"y_{k}": d}
        rows.append(
            inside(
                line(f"τ_{k}*(1/d_{k})^β/W", w / whole, **names),
                equation(
                    f"Distance to city {k}",
                    line(
                        f"d_{k} = sqrt((x - x_{k})^2 + (y - y_{k})^2) + 1e-9", far[j] + 1e-9, **gap
                    ),
                ),
            )
        )
    lead = f"Ant in city {i + 1}, all others unvisited: chance of every next city"
    top = np.argsort(-wish, kind="stable")[:6]
    paths = [[plan.cities[i], plan.cities[others[k]]] for k in top]
    wide = (1 + 7 * wish[top] / whole).round(2)
    layers = [lines(paths, 0, width=wide, alpha=0.9), dots([(a, b)], "ink", ring=True, size=1.4)]
    math = [
        equation(
            "Sum of pheromone times closeness over all other cities",
            [
                line(f"τ_{j + 1}*(1/d_{j + 1})^β", w, **{f"τ_{j + 1}": scent[i, j], f"d_{j + 1}": far[j] + 1e-9, "β": near})
                for j, w in zip(others, wish, strict=True)
            ],
            total=("W", whole),
        ),
        equation(lead, rows, total=("p", 1)),
    ]  # fmt: skip
    return Asked(f"City {i + 1}", (a, b), math, layers)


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
            "Start of the first iteration. There is no pheromone yet, so the ants only use distances.",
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
                        colony.tall, (str(k * s.ants), "tours constructed"),
                        {"above the best known, in %": {"best ant so far": None, "mean of all ants": None}, "branching factor": None}, {},
                        [colony.chose(int(j))],
                        partial(_ways_out, plan, colony.scent.copy(), s.near),
                    )  # fmt: skip
                told = "Second iteration. The pheromone (yellow) of the first one attracts the ants to edges of short tours."
            talls = colony.learn(tours)
            if k + 1 not in wanted and k + 1 < rounds_:
                continue
            open_ = colony.open()
            yield plan.frame(
                (k + 1) * plan.n, _told(kind, plan.longer(colony.tall), open_, k + 1 == rounds_, k),
                [_scent(plan, colony), plan.tour(tours[int(np.argmin(talls))], 0, width=1, alpha=0.35), plan.tour(colony.best, 2, width=2.2, alpha=0.95)],
                colony.tall, (str((k + 1) * s.ants), "tours constructed"),
                {
                    "above the best known, in %": {"best ant so far": 100 * plan.longer(colony.tall), "mean of all ants": 100 * plan.longer(float(talls.mean()))},
                    "branching factor": open_,
                },
                {"Mean of all ants": f"{percent(plan.longer(float(talls.mean())))} longer", "Branching factor": f"{open_:.1f}"},
                [*colony.told(), *plan.long(colony.best)],
                partial(_ways_out, plan, colony.scent.copy(), s.near),
            )  # fmt: skip

    return run


def _told(kind, off, open_, over, k):
    if off < 1e-9:
        return "Best known tour found. No single ant stores it: it is encoded in the pheromone."
    if over:
        if open_ < 2.3:
            return "Stagnation: all ants build the same tour, and it is not the shortest. The pheromone converged too early."
        return "The budget is used up. The ants still explore other edges."
    if k < 3:
        return "Tours complete. Shorter tours deposit more pheromone (yellow), and all of it evaporates a little."
    if kind == "colony":
        return "Only the best tour (green) receives new pheromone. Every ant removes some along its way, so the others explore other edges."
    if kind == "limits":
        return "Only the best tour of the iteration receives pheromone. Limits keep every edge possible."
    return "Edges that belong to many short tours gain pheromone, the others lose it."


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
                    float(talls[best]), (str(tried), f"tours evaluated, generation {k}"),
                    _marks(plan, talls), {"Population mean": f"{percent(plan.longer(float(talls.mean())))} longer"},
                    plan.long(group[best]),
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
    none = {"best so far": None, "population mean": None}
    if talls is None:
        return {"above the best known, in %": none}
    return {
        "above the best known, in %": {
            "best so far": 100 * plan.longer(float(talls.min())),
            "population mean": 100 * plan.longer(float(talls.mean())),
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
    now, most = float(talls.min()), (str(tried), f"tours evaluated, generation {k}")
    yield plan.frame(
        3 * k + 1, "Order crossover: the child copies a segment of the blue parent (thick).",
        [father, mother, piece], now, most, _marks(plan), {}, _parents(talls[i], talls[j]),
    )  # fmt: skip
    ends = (
        "then 2-opt is applied until no move helps."
        if better
        else "and sometimes a segment is reversed."
    )
    yield plan.frame(
        3 * k + 2, f"The remaining cities follow in the order of the orange parent, {ends}",
        [plan.tour(child, 1, width=1.3, alpha=0.5), piece, plan.tour(children[first], 2, width=2)], now, most, _marks(plan), {}, plan.long(children[first]),
    )  # fmt: skip


def _parents(one, other):
    """The two winners of their tournaments."""
    rows = (
        line("L_a", one),
        line("L_b", other),
        line("m = (L_a + L_b)/2", (one + other) / 2, L_a=one, L_b=other),
    )
    return [equation("Tour lengths of the blue and the orange parent, and their mean", rows)]


def _bred(off, talls, k, over, better):
    if off < 1e-9:
        return "Best known tour found."
    if np.ptp(talls) < 1e-9:
        return "All tours are identical. Crossover cannot produce anything new."
    if over:
        return "The budget is used up without finding the best known tour."
    if k == 0:
        return (
            "Initial population: random tours, each improved with 2-opt."
            if better
            else "Initial population: random tours."
        )
    return "The best tour is kept, all others are children of the previous generation."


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
    worse, last = 0, None
    for k in range(steps + 1):
        warm = hot * (cold / hot) ** (k / steps) if hot > cold else cold
        if k in wanted:
            off = plan.longer(tall)
            say = (
                "Best known tour found." if off < 1e-9 and k == steps
                else "Low temperature: converged, but not to the best known tour." if k == steps
                else "High temperature: nearly every move is accepted, including those that make the tour longer." if warm > 0.15 * plan.table.mean()
                else "Medium temperature: large detours are gone, small ones still appear and disappear." if warm > 0.02 * plan.table.mean()
                else "Low temperature: only improving moves are accepted."
            )  # fmt: skip
            yield plan.frame(
                k, say, [plan.tour(np.array(best), 2, width=1.4, alpha=0.4), plan.tour(np.array(tour), 1, width=2.2)],
                now if k < steps else tall, (f"{k}", "moves tried"),
                {"above the best known, in %": {"now": 100 * plan.longer(now), "best so far": 100 * off}, "heat": warm},
                {"Temperature": number(warm), "Accepted moves that made it longer": str(worse)},
                [_heat(hot, cold, k / steps, warm), *_swapped(last), *plan.long(np.array(tour))],
            )  # fmt: skip
        if k == steps:
            return
        i, j = pairs[k]
        if j - i < 1 or (i == 0 and j == n - 1):
            continue
        a, b, c, d = tour[i - 1], tour[i], tour[j], tour[(j + 1) % n]
        more = table[a][c] + table[b][d] - table[a][b] - table[c][d]
        last = table[a][c], table[b][d], table[a][b], table[c][d], more, warm
        if more <= 0 or luck[k] < np.exp(-more / warm):
            worse += more > 1e-12
            tour[i : j + 1] = tour[i : j + 1][::-1]
            now += more
            if now < tall - 1e-9:
                best, tall = list(tour), now


def _heat(hot, cold, share, warm):
    text = "T = T_0*(T_1/T_0)^t" if hot > cold else "T = T_1"
    names = {"T_0": hot, "T_1": cold, "t": share} if hot > cold else {"T_1": cold}
    return equation("Temperature at the share t of the run", line(text, warm, **names))


def _swapped(last):
    """The last 2-opt move that was tried: edges ab and cd against ac and bd."""
    if last is None:
        return []
    *four, more, warm = last
    names = dict(zip(("d_ac", "d_bd", "d_ab", "d_cd"), four, strict=True))
    return [
        equation(
            "Last move tried: edges ab and cd become ac and bd",
            line("Δ = d_ac + d_bd - d_ab - d_cd", more, **names),
            line("P = min(1, exp(-Δ/T_k))", np.exp(min(-more / warm, 0)), Δ=more, T_k=warm),
        )
    ]


def untying(s):
    """2-opt from the tour that always goes to the nearest city."""
    plan = Map(s)
    tour = nearest(plan.table) if s.begin == "nearest" else plan.rng.permutation(plan.n)
    now = float(length(plan.table, tour))
    say = (
        "Nearest-neighbour tour: always go to the closest unvisited city. The last edges are long."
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
            say = "2-opt move: two edges are removed (red) and the segment between them is reversed. This is the move with the largest improvement."
        if over:
            say = (
                "Local optimum: no 2-opt move makes it shorter."
                if off > 1e-9
                else "Best known tour found, with local search only."
            )
        yield plan.frame(
            k, say, [cut, plan.tour(tour, 2, width=2.2)], now, (str(k), "moves made"),
            {"above the best known, in %": 100 * off}, {},
            [*_saves(plan.table, gone), *plan.long(tour)],
        )  # fmt: skip


def _saves(table, gone):
    if not gone:
        return []
    (a, b), (c, d) = gone
    names = {"d_ab": table[a, b], "d_cd": table[c, d], "d_ac": table[a, c], "d_bd": table[b, d]}
    saved = table[a, b] + table[c, d] - table[a, c] - table[b, d]
    lead = f"Saved by the move, cities a = {a + 1}, b = {b + 1}, c = {c + 1}, d = {d + 1}"
    return [equation(lead, line("s = d_ab + d_cd - d_ac - d_bd", saved, **names))]


def chance(s):
    plan = Map(s)
    tours = np.array([plan.rng.permutation(plan.n) for _ in range(s.tours)])
    talls = length(plan.table, tours)
    low = np.minimum.accumulate(talls)
    for k in sorted(shown(s.tours - 1, 60)):
        best = tours[int(np.argmin(talls[: k + 1]))]
        yield plan.frame(
            k + 1, "A new random order each time. Even the best of thousands is poor.",
            [plan.tour(tours[k], 0, width=1, alpha=0.4), plan.tour(best, 2, width=2)], float(low[k]), (str(k + 1), "tours evaluated"),
            {"above the best known, in %": {"best so far": 100 * plan.longer(float(low[k])), "current tour": 100 * plan.longer(float(talls[k]))}}, {},
            plan.long(best),
        )  # fmt: skip


ANTS_ = Dial("ants", "Ants", 20, 2, 60, whole=True)
TOURS = Dial("tours", "Tour budget", 3000, 200, 6000, whole=True)
NEAR = Dial("near", "Weight of the distance β", 2, 0, 8)
MEMBERS = Dial("members", "Population size", 60, 10, 100, whole=True)
CHANGE = Dial("change", "Mutation rate (segment reversal)", 0.3, 0, 1)

ANTS = Lab(
    "Ant colony optimization (TSP)",
    "The travelling salesman problem: the shortest tour through all cities and back. Each ant builds a tour and prefers short edges and edges with much pheromone (yellow). Short tours deposit more pheromone, so good edges are reinforced over the iterations.",
    {
        "system": Method(
            "Ant system",
            "The original version (Dorigo 1992). All ants deposit pheromone, in proportion to the quality of their tour. Elite ants reinforce the best tour once more.",
            _ants("system"),
            (ANTS_, Dial("near", "Weight of the distance β", 5, 0, 8), Dial("fade", "Evaporation rate", 0.5, 0.01, 0.99), Dial("elite", "Elite ants", 8, 0, 30, whole=True), TOURS), asks="a city: the chance of every next one"),
        "colony": Method(
            "Ant colony system",
            "Ants usually take the best edge directly (exploitation). Only the best tour receives pheromone, and every ant removes some from the edges it uses.",
            _ants("colony"),
            (Dial("ants", "Ants", 10, 2, 60, whole=True), NEAR, Dial("fade", "Evaporation rate", 0.1, 0.01, 0.99), Dial("sure", "Exploitation probability q₀", 0.9, 0, 1), TOURS), asks="a city: the chance of every next one"),
        "limits": Method(
            "Max-min ant system",
            "Only the best ant deposits pheromone, and the pheromone of every edge stays between two limits. This prevents early stagnation.",
            _ants("limits"),
            (ANTS_, NEAR, Dial("fade", "Evaporation rate", 0.1, 0.01, 0.99), TOURS), asks="a city: the chance of every next one"),
        "genetic": Method(
            "Genetic algorithm",
            "Order crossover: a child takes a segment from one parent and the remaining cities in the order of the other.",
            _evolution(False),
            (MEMBERS, CHANGE, Dial("tours", "Tour budget", 12000, 200, 30000, whole=True)),
        ),
        "memetic": Method(
            "Memetic algorithm",
            "Genetic algorithm with local search: every child is improved with 2-opt before selection, and the improved tour is inherited.",
            _evolution(True),
            (Dial("members", "Population size", 12, 6, 30, whole=True), CHANGE, Dial("tours", "Tour budget", 300, 50, 600, whole=True)),
        ),
        "cooling": Method(
            "Simulated annealing",
            "One tour and thousands of small moves. At high temperature it also accepts moves that make the tour longer.",
            cooling,
            (Dial("changes", "Moves, in thousands", 60, 5, 150, whole=True), Dial("heat", "Initial temperature", 0.5, 0.003, 2)),
        ),
        "untying": Method(
            "2-opt local search",
            "Remove two edges, reverse the segment between them, and repeat while the tour gets shorter. The baseline for all other methods.",
            untying,
            (Choice("begin", "Initial tour", {"nearest": "nearest neighbour", "random": "random order"}),),
        ),
        "chance": Method("Random tours", "Shuffles the cities again and again.", chance, (TOURS,)),
    },
    (
        Choice("map", "Map", {"random": "uniform", "towns": "four clusters", "ring": "ring", "berlin": "Berlin52 (TSPLIB)"}),
        Dial("rows", "Cities", 30, 5, 60, whole=True),
        Dial("seed", "Seed", 3, 0, 99, whole=True),
    ),
    (
        Example(
            "Ant system",
            "In the first iteration the ants only use distances. Then short tours deposit more pheromone, and later ants follow it. Median over 20 maps: 0.4 % above the best known tour.",
            "system",
        ),
        Example(
            "Early stagnation",
            "Thirty elite ants reinforce the best tour, and the pheromone evaporates quickly. After a few iterations all ants follow the same tour: 4 % above the best known, median of 12 maps.",
            "system",
            {"near": 2, "elite": 30, "fade": 0.9},
        ),
        Example(
            "Pheromone without distances",
            "These ants do not use the distances, only pheromone. The result is 67 % above the best known tour. Ant colonies depend on a good heuristic.",
            "system",
            {"near": 0},
        ),
        Example(
            "Berlin52",
            "A standard benchmark with an optimal tour of 7544 m, which this page finds with a long search. The ant colony ends about 2 % above it, the memetic algorithm finds it with 11 of 12 seeds.",
            "colony",
            {"map": "berlin"},
        ),
        Example(
            "Order crossover",
            "The child copies the thick segment from the blue parent and takes the other cities in the order of the orange one. This works poorly on its own: after 12 000 tours it is still 14 % above the best known.",
            "genetic",
        ),
        Example(
            "Crossover with 2-opt",
            "The same algorithm, but every child is improved with 2-opt first. This is enough to find the best known tour on 18 of 20 maps, with 300 tours instead of 12 000.",
            "memetic",
            {"map": "berlin"},
        ),
        Example(
            "The 2-opt baseline",
            "Nearest neighbour, then 2-opt, without ants or evolution. It takes a moment and ends 2 % above the best known tour. Ant colonies should be compared with this, not with random tours.",
            "untying",
        ),
    ),
    clicks="Click to add a city",
    rules=False,
)  # fmt: skip
