"""No one in charge: ants on two bridges, slime mould, birds and particles. Simple rules for each one, and
an order that nobody has planned. The swarm methods have their ideas from here."""

import numpy as np

from core.told import equation, largest, line, note
from labs.lab import SQUARE, Dial, Example, Frame, Lab, Method, cells, dots, lines, percent

START = 200  # in so many seconds all ants have set out
OTHERS = 20  # so many other seeds show whether it is chance
SEED = Dial("seed", "Seed", 1, 0, 99, whole=True)


# ---- Ants on two bridges


def smells(short, long, base=20.0, power=2.0):
    """The chance that an ant takes the short way, as Deneubourg and others measured it."""
    return (base + short) ** power / ((base + short) ** power + (base + long) ** power)


class Bridges:
    """Goss and others 1989. Every ant leaves scent at both ends of the way it has taken."""

    def __init__(self, s, seed):
        self.rng, self.s = np.random.default_rng(seed), s
        self.time, self.took = 0, np.zeros((0, 2), dtype=int)
        self.scent = np.zeros((2, 2))  # at the nest and at the food, on the short and the long way
        self.place = -self.rng.random(s.ants) * START  # below zero: still in the nest
        self.way, self.back = np.zeros(s.ants, dtype=int), np.zeros(s.ants, dtype=bool)
        self.out = np.zeros(s.ants, dtype=bool)

    def choose(self, k, end):
        """Ant k stands at one end and takes one of the two ways."""
        open_ = self.time >= self.s.late
        chance = smells(*self.scent[end], self.s.base, self.s.power) if open_ else 0.0
        self.way[k] = int(self.rng.random() >= chance)
        self.scent[end, self.way[k]] += 1
        self.took = np.vstack([self.took, [self.time, self.way[k]]])

    def step(self):
        long = np.where(self.way == 0, 1.0, self.s.ratio)
        # Twenty seconds for the short way.
        self.place = self.place + np.where(self.out, 1 / (20 * long), 1)
        for k in np.flatnonzero(~self.out & (self.place >= 0)):
            self.out[k], self.place[k] = True, 0
            self.choose(k, 0)
        for k in np.flatnonzero(self.out & (self.place >= 1)):
            end = 0 if self.back[k] else 1
            self.scent[end, self.way[k]] += 1
            self.back[k] = not self.back[k]
            self.place[k] = 0
            self.choose(k, end)
        self.scent *= 1 - self.s.fades
        self.time += 1

    def share(self, last=200):
        """How many of the last choices were the short way."""
        late = self.took[self.took[:, 0] >= self.time - last]
        return float((late[:, 1] == 0).mean()) if len(late) else 0.5


def _arc(ratio):
    """Two ways with the wanted lengths: a flat arc above, a long one below."""
    turn = np.linspace(np.pi, 0, 201)

    def bow(tall):
        path = np.column_stack([1.3 * np.cos(turn), tall * np.sin(turn)])
        return path, np.linalg.norm(np.diff(path, axis=0), axis=1).sum()

    short, length = bow(0.45)
    low, high = 0.0, 9.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if bow(middle)[1] < ratio * length else (low, middle)
    long, _ = bow(low)
    return [short, long * [1, -1]]


def _along(path, place):
    far = np.concatenate([[0], np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()])
    at = place * far[-1]
    return np.column_stack([np.interp(at, far, path[:, 0]), np.interp(at, far, path[:, 1])])


def bridges(s):
    paths = _arc(s.ratio)
    low = min(paths[1][:, 1].min(), -0.45)
    box = (-2, low - 0.25, 2, 0.8)
    run = Bridges(s, s.seed)
    # With the same length there is no short one.
    short, long = ("short", "long") if s.ratio > 1 else ("upper", "lower")
    others = []
    for k in range(OTHERS):
        one = Bridges(s, 1000 + s.seed + k)
        while one.time < s.time:
            one.step()
        others.append(one.share())
    others = np.array(others)
    every = max(s.time // 110, 1)
    ends = [dots([(-1.3, 0)], "ink", size=2.6), dots([(1.3, 0)], 4, size=2.6)]
    while True:
        both = run.scent.sum(axis=0)
        part = both / max(both.sum(), 1)
        out = run.out
        spots = [
            _along(paths[w], np.where(run.back, 1 - run.place, run.place)[out & (run.way == w)])
            for w in (0, 1)
        ]
        shut = run.time < s.late
        yield Frame(
            run.time,
            _bridge_say(run, s, shut),
            [
                lines([paths[1]], 4, width=2 + 16 * part[1], alpha=0.35),
                lines([paths[0]], "bad" if shut else 4, width=2 if shut else 2 + 16 * part[0], alpha=0.35, dash=shut),
                *ends,
                dots(np.concatenate(spots), "ink", size=0.8),
            ],
            [(percent(run.share()), f"take the {short} branch"), (f"{run.time} s", f"{len(run.took)} choices")],
            {
                f"take the {short} branch, in %": 100 * run.share(),
                "scent": {f"{short} branch": float(both[0]), f"{long} branch": float(both[1])},
            },
            {
                f"With {OTHERS} other seeds": f"{(others > 0.8).sum()} end on the {short} branch",
                f"On the {long} branch": str((others < 0.2).sum()),
                "Undecided": str(((others >= 0.2) & (others <= 0.8)).sum()),
            },
            box,
            _chosen(run, s, short, shut),
        )  # fmt: skip
        if run.time >= s.time:
            return
        for _ in range(min(every, s.time - run.time)):
            run.step()


def _chosen(run, s, short, shut):
    """The chance of both ways at both ends, and how many took the short one lately."""
    found = []
    for end, place in enumerate(["nest", "food source"]):
        if shut:
            break
        a, b = run.scent[end]
        i = end + 1
        text = f"P_{i} = (k + s_{i})^n/((k + s_{i})^n + (k + l_{i})^n)"
        lead = f"At the {place}: probability of the {short} branch, pheromone s against l"
        names = {f"s_{i}": a, f"l_{i}": b, "k": s.base, "n": s.power}
        found.append(equation(lead, line(text, smells(a, b, s.base, s.power), **names)))
    late = run.took[run.took[:, 0] >= run.time - 200]
    if len(late):
        count = (late[:, 1] == 0).sum()
        share = line("q = c/N", run.share(), c=count, N=len(late))
        found.append(
            equation(f"Share of the {short} branch in the choices of the last 200 s", share)
        )
    return found


def _bridge_say(run, s, shut):
    if shut:
        return "The short branch is still closed, so all ants use the long one and leave pheromone there."
    if run.time < s.time:
        return "Ants choose by pheromone at the junction. Those on the short branch return earlier, so its pheromone builds up faster."
    if s.ratio == 1 and not 0.2 <= run.share() <= 0.8:
        return "Nearly all ants use the same branch, although both are equally long."
    if run.share() > 0.8:
        return "Nearly all ants use the short branch, although no ant has compared the two."
    if run.share() < 0.2:
        return "The colony stays on the long branch. Its pheromone is too strong for the short one to take over."
    return "The colony has not settled on one branch."


# ---- Slime mould


class Tubes:
    """Tero, Kobayashi and Nakagaki 2007: a net of tubes, and what flows through them."""

    def __init__(self, s, seed):
        self.rng, self.s = np.random.default_rng(seed), s
        side = s.side
        x, y = np.meshgrid(np.linspace(-1.8, 1.8, side), np.linspace(-1.8, 1.8, side))
        inner = 1.1 / (side - 1)
        self.at = np.column_stack([x.ravel(), y.ravel()]) + self.rng.uniform(
            -inner, inner, (side**2, 2)
        )
        links = []
        for k in range(side**2):
            row, column = divmod(k, side)
            if column < side - 1:
                links.append((k, k + 1))
            if row < side - 1:
                links.append((k, k + side))
                # One of the two diagonals of every field.
                if column < side - 1:
                    links.append(
                        (k, k + side + 1) if self.rng.random() < 0.5 else (k + 1, k + side)
                    )
        self.links = np.array(links)
        a, b = self.links.T
        self.long = np.linalg.norm(self.at[a] - self.at[b], axis=1)
        self.wide = self.rng.uniform(0.5, 1, len(links))
        corners = [0, side**2 - 1, side - 1, side**2 - side]
        rest = self.rng.permutation([k for k in range(side**2) if k not in corners])
        self.food = np.array([*corners, *rest])[: s.food]
        self.flow = np.zeros(len(links))
        self.before = self.wide, self.flow  # the conductivity and the pressure before the last step

    def step(self):
        """One source and one end, drawn anew each time if there are more than two places with food."""
        start, end = (
            self.food[:2] if len(self.food) == 2 else self.rng.choice(self.food, 2, replace=False)
        )
        a, b = self.links.T
        ease, count = self.wide / self.long, len(self.at)
        net = np.zeros((count, count))
        np.add.at(net, (a, b), -ease)
        np.add.at(net, (b, a), -ease)
        net[np.arange(count), np.arange(count)] = -net.sum(axis=1)
        push = np.zeros(count)
        push[start] = self.s.stream
        # The pressure at the end is zero.
        keep = np.arange(count) != end
        press = np.zeros(count)
        press[keep] = np.linalg.solve(
            net[np.ix_(keep, keep)] + 1e-12 * np.eye(count - 1), push[keep]
        )
        self.before = self.wide, press
        self.flow = ease * (press[a] - press[b])
        much = np.abs(self.flow)
        # With two places all of the published paper: a tube grows as fast as its flow. With more of them
        # the growth has a limit, as in the later paper on railways.
        grows = much**self.s.power
        if len(self.food) > 2:
            grows = grows / (1 + grows)
        self.wide = np.maximum(self.wide + 0.5 * (grows - self.wide), 1e-9)


def shortest(at, links, long, start, end):
    """Dijkstra, or the length of the shortest way between two places."""
    far = np.full(len(at), np.inf)
    far[start] = 0
    a, b = links.T
    for _ in range(len(at)):
        new = far.copy()
        np.minimum.at(new, b, far[a] + long)
        np.minimum.at(new, a, far[b] + long)
        if (new == far).all():
            break
        far = new
    return float(far[end])


def slime(s):
    run = Tubes(s, s.seed)
    two = len(run.food) == 2
    best = shortest(run.at, run.links, run.long, *run.food[:2]) if two else None
    a, b = run.links.T
    paths = np.stack([run.at[a], run.at[b]], axis=1)
    tree = _tree(run)
    steps = s.time
    for k in range(steps + 1):
        # Its length is that of all ways that what flows takes, on average.
        way = float((np.abs(run.flow) * run.long).sum() / s.stream) if k else float("nan")
        alive = run.wide > 0.02 * run.wide.max()
        whole = float(run.long[alive].sum())
        if k in _some(steps):
            show = run.wide > 0.004 * run.wide.max()
            size = np.sqrt(run.wide[show] / max(run.wide.max(), 1e-12))
            scores = (
                [
                    (
                        "–" if k == 0 else percent(max(way / best - 1, 0)),
                        "above the shortest path",
                    ),
                    (str(int(alive.sum())), f"of {len(alive)} tubes are left"),
                ]
                if two
                else [
                    (f"{whole / tree:.2f} ×", "relative to the shortest network"),
                    (str(int(alive.sum())), f"of {len(alive)} tubes are left"),
                ]
            )
            yield Frame(
                k,
                _slime_say(k, steps, two, way, best),
                [
                    lines(paths, "soft", width=0.7, alpha=0.18),
                    lines(paths[show], 4, width=(0.6 + 7 * size).round(2).tolist(), alpha=0.75),
                    dots(run.at[run.food], 1, size=2.6),
                ],
                scores,
                {"tubes left": float(alive.sum()), "total length": whole},
                {"Length of the shortest path": f"{best:.2f}", "Length of the current path": "–" if k == 0 else f"{way:.2f}"}
                if two
                else {"Total tube length": f"{whole:.2f}", "Shortest network (Steiner tree)": f"{tree:.2f}"},
                math=_pumped(run, s, way) if k else [],
            )  # fmt: skip
        if k < steps:
            run.step()


def _pumped(run, s, way):
    """The tube with the highest flow in the last step, and the length of the way that the flow takes."""
    much, (wide, press) = np.abs(run.flow), run.before
    k = int(much.argmax())
    a, b = run.links[k]
    q, names = much[k], {"D_old": wide[k], "L": run.long[k], "p_a": press[a], "p_b": press[b]}
    flow = line("Q = D_old/L*(p_a - p_b)", run.flow[k], **names)
    grown, many = q**s.power, len(run.food) > 2
    grows = [line("f = abs(Q)^μ", grown, Q=run.flow[k], μ=s.power)]
    if many:
        grown = grown / (1 + grown)
        grows = [line("f = abs(Q)^μ/(1 + abs(Q)^μ)", grown, Q=run.flow[k], μ=s.power)]
    new = line("D = D_old + 0.5*(f - D_old)", run.wide[k], D_old=wide[k], f=grown)
    rows = [
        line(f"abs(Q_{i})*L_{i}/I", much[i] * run.long[i] / s.stream, **{f"Q_{i}": run.flow[i], f"L_{i}": run.long[i], "I": s.stream})
        for i in np.argsort(-much * run.long)[:40]
    ]  # fmt: skip
    return [
        equation("The tube with the highest flow Q and its conductivity D", flow, *grows, new),
        equation("Mean path length of the flow", largest(rows, 5, way), total=("S", way)),
    ]


def _tree(run):
    """The length of the shortest net that joins all places with food along the links, one place after
    the other. It may be a little longer than the very shortest one."""
    food, joined, total = list(run.food), [run.food[0]], 0.0
    table = {
        (i, j): shortest(run.at, run.links, run.long, i, j) for i in food for j in food if i < j
    }
    while len(joined) < len(food):
        far, new = min(
            (table[min(i, j), max(i, j)], j) for i in joined for j in food if j not in joined
        )
        total += far
        joined.append(new)
    return total


def _some(steps):
    return {round(one) for one in np.linspace(0, steps, min(steps, 90) + 1)}


def _slime_say(k, steps, two, way, best):
    if k == 0:
        return "A network of tubes with similar conductivity. Fluid flows from one food source (orange) to the other."
    if k < steps:
        return "Tubes with a high flow get wider, the others shrink and disappear."
    if not two:
        return "The remaining network connects all sources, with some redundant tubes."
    return (
        "Only the shortest path is left."
        if way < best * 1.005
        else "One path is left, and it is not the shortest."
        if way < best * 1.2
        else "Several paths are still open."
    )


class Trail:
    """Jones 2010: particles that smell in three directions, turn to the strongest and leave a trace."""

    def __init__(self, s, seed, side=64):
        self.rng, self.s, self.side = np.random.default_rng(seed), s, side
        count = round(s.crowd * side**2)
        self.at, self.turn = self.rng.random((count, 2)) * side, self.rng.random(count) * 2 * np.pi
        self.trace, self.last = np.zeros((side, side)), None

    def smell(self, turn):
        ahead = self.at + self.s.sees * np.column_stack([np.cos(turn), np.sin(turn)])
        x, y = (np.floor(ahead).astype(int) % self.side).T
        return self.trace[y, x]

    def step(self):
        angle = np.radians(self.s.angle)
        left, front, right = (self.smell(self.turn + one) for one in (angle, 0, -angle))
        coin = np.where(self.rng.random(len(self.turn)) < 0.5, 1, -1)
        goes = np.where(
            (front >= left) & (front >= right),
            0,
            np.where((front < left) & (front < right), coin, np.sign(left - right)),
        )
        before = self.turn[0], left[0], front[0], right[0], goes[0]
        self.turn = self.turn + goes * angle
        self.at = (self.at + np.column_stack([np.cos(self.turn), np.sin(self.turn)])) % self.side
        x, y = np.floor(self.at).astype(int).T
        np.add.at(self.trace, (y % self.side, x % self.side), 5)
        # The trace spreads to the neighbours and fades.
        spread = (
            sum(np.roll(self.trace, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9
        )
        self.trace, self.last = 0.9 * spread, (*before, x[0] % self.side, y[0] % self.side, spread)


def trails(s):
    run = Trail(s, s.seed)
    wanted = sorted({round(one) for one in np.geomspace(1, s.time + 1, 55) - 1})
    for k in range(s.time + 1):
        if k in wanted:
            tall = run.trace / max(np.quantile(run.trace, 0.99), 1e-9)
            here = run.trace > run.trace.mean()
            yield Frame(
                k,
                "Particles at random positions, no trail yet." if k == 0
                else "Every particle turns towards the strongest trail ahead of it and deposits trail itself." if k < s.time
                else "Thin trails have merged into thicker ones. No particle senses more than a few steps ahead.",
                [
                    cells(np.clip(tall, 0, 1)[::-1].round(2) * 0.95, SQUARE, smooth=True, alpha=0.85),
                    dots(run.at[:300] * 4 / run.side - 2, 4, size=0.55, alpha=0.8),
                ],
                [(percent(float(here.mean())), "of the area is covered by trails"), (str(len(run.at)), "particles")],
                {"area covered by trails, in %": 100 * float(here.mean())},
                math=_smelled(run, here) if k else [],
            )  # fmt: skip
        run.step()


def _smelled(run, here):
    """What the first particle sensed and did, and the trace in its cell afterwards."""
    old, left, front, right, goes, x, y, spread = run.last
    best = 1 if goes == 0 else 0 if goes > 0 else 2
    senses = note("left", left), note("ahead", front), note("right", right)
    angle = np.radians(run.s.angle)
    turned = line("φ = φ_old + g*α", run.turn[0], φ_old=old, g=goes, α=angle)
    kept = line("T = 0.9*S/9", run.trace[y, x], S=9 * spread[y, x])
    area = line("A = 100*c/N", 100 * here.mean(), c=here.sum(), N=here.size)
    return [
        equation("Particle 1: trail at its three sensors", senses, best=best),
        equation("Its direction, with a turn g of -1, 0 or 1", turned),
        equation("Trail in its cell: S is the sum of 9 cells after the deposit", kept),
        equation("Area covered by trails, in percent", area),
    ]


# ---- Birds


def _gaps(at, wide):
    """From everybody to everybody, the short way around the edge."""
    gap = at[None] - at[:, None]
    return gap - wide * np.round(gap / wide)


def flock_step(at, speed, s, wide=4.0):
    """Reynolds 1987: keep apart, fly as the others do, stay with them."""
    apart, alike, middle = pulls(at, speed, s, wide)
    speed = speed + 0.05 * s.apart * apart * 0.3 + 0.15 * s.alike * alike + 0.15 * s.middle * middle
    size = np.linalg.norm(speed, axis=1, keepdims=True)
    speed = speed / np.maximum(size, 1e-12) * np.clip(size, 0.025, 0.05)
    return (at + speed + wide / 2) % wide - wide / 2, speed


def pulls(at, speed, s, wide=4.0):
    """Separation, alignment and cohesion for every bird."""
    gap = _gaps(at, wide)
    far = np.linalg.norm(gap, axis=2) + 1e-12
    near = (far < s.sight) & (far > 1e-9)
    many = np.maximum(near.sum(axis=1, keepdims=True), 1)
    close = near & (far < s.sight / 3)
    apart = -(gap / far[..., None] ** 2 * close[..., None]).sum(axis=1) * s.sight / 3
    alike = (speed[None] * near[..., None]).sum(axis=1) / many - speed * near.any(axis=1)[:, None]
    middle = (gap * near[..., None]).sum(axis=1) / many / s.sight * 0.05
    return apart, alike, middle


_BIRD = "Bird 1: separation S, alignment A and cohesion C change its velocity, in x"


def _flown(at, old, new, s):
    """The three rules for the first bird, and how much all of them fly the same way."""
    apart, alike, middle = (one[0] for one in pulls(at, old, s))
    v = old[0] + 0.05 * s.apart * apart * 0.3 + 0.15 * s.alike * alike + 0.15 * s.middle * middle
    sums = []
    for j, axis in enumerate("xy"):
        rules = [
            ("S", 0.015, s.apart, apart),
            ("A", 0.15, s.alike, alike),
            ("C", 0.15, s.middle, middle),
        ]
        rows = [line(f"v_{axis}", old[0, j])]
        for letter, share, weight, pull in rules:
            w, a = f"w_{letter.lower()}", f"{letter}_{axis}"
            value = share * weight * pull[j]
            rows.append(line(f"{share}*{w}*{a}", value, **{w: weight, a: pull[j]}))
        sums.append(equation(_BIRD if not j else "The same in y", rows, total=(f"u_{axis}", v[j])))
    size = np.linalg.norm(v)
    speed = line("u = sqrt(u_x^2 + u_y^2)", size, u_x=v[0], u_y=v[1])
    held = [
        line(f"u_{axis}/u*min(max(u, 0.025), 0.05)", new[0, j], **{f"u_{axis}": v[j], "u": size})
        for j, axis in enumerate("xy")
    ]
    return [
        *sums,
        equation(
            "Its new velocity in x and y, with the speed held between 0.025 and 0.05", speed, *held
        ),
        _ordered(new),
    ]


def _ordered(speed):
    ways = speed / np.linalg.norm(speed, axis=1, keepdims=True)
    x, y = ways.sum(axis=0)
    text = "O = sqrt(X^2 + Y^2)/n"
    return equation(
        "Order parameter: X and Y are the sums of all unit vectors",
        line(text, order(speed), X=x, Y=y, n=len(ways)),
    )


def order(speed):
    """1 if all fly the same way, near 0 if everybody flies its own."""
    return float(
        np.linalg.norm((speed / np.linalg.norm(speed, axis=1, keepdims=True)).mean(axis=0))
    )


def groups(at, reach, wide=4.0):
    """How many flocks there are: who is within reach of somebody belongs to it."""
    near = np.linalg.norm(_gaps(at, wide), axis=2) < reach
    name = np.arange(len(at))
    while True:
        new = np.where(near, name[None], len(at)).min(axis=1)
        if (new == name).all():
            return name
        name = new


def boids(s):
    rng = np.random.default_rng(s.seed)
    at, turn = rng.uniform(-2, 2, (s.birds, 2)), rng.random(s.birds) * 2 * np.pi
    speed = 0.035 * np.column_stack([np.cos(turn), np.sin(turn)])
    before = None
    for k in range(s.time + 1):
        if k in _some(s.time):
            name = groups(at, s.sight / 2)
            many = len(np.unique(name))
            yield Frame(
                k,
                "Every bird has a random direction." if k == 0 else "Every bird applies three rules: separation, alignment and cohesion." if k < s.time else _flock_say(order(speed)),
                _birds(at, speed),
                [(f"{order(speed):.2f}", "order parameter (1 = all aligned)"), (str(many), "flock" if many == 1 else "flocks, including single birds")],
                {"order": order(speed), "flocks": float(many)},
                math=_flown(*before, speed, s) if k else [],
            )  # fmt: skip
        before = at, speed
        at, speed = flock_step(at, speed, s)


def _birds(at, speed):
    ahead = speed / np.linalg.norm(speed, axis=1, keepdims=True)
    turn = np.arctan2(ahead[:, 1], ahead[:, 0]) / (2 * np.pi) % 1
    kinds = np.floor(turn * 6).astype(int) % 6
    return [
        lines([[p - 0.09 * d, p] for p, d in zip(at, ahead, strict=True)], kinds, width=2.2, alpha=0.9),
        dots(at, kinds, size=0.7),
    ]  # fmt: skip


def _flock_say(value):
    if value > 0.9:
        return "All birds fly in the same direction, without a leader."
    if value > 0.5:
        return "Most birds are aligned, but not all."
    return "No common direction has formed."


def noisy_step(rng, at, turn, s, wide=4.0, go=0.03, tell=None):
    """Vicsek and others 1995: fly as those around you do on average, and a little wrong."""
    near = np.linalg.norm(_gaps(at, wide), axis=2) < s.sight
    up, along = near @ np.sin(turn), near @ np.cos(turn)
    mean = turn = np.arctan2(near @ np.sin(turn), near @ np.cos(turn))
    turn = turn + s.noise * 2 * np.pi * (rng.random(len(at)) - 0.5)
    if tell is not None:
        tell[:] = [near[0].sum(), up[0], along[0], mean[0], turn[0]]
    at = at + go * np.column_stack([np.cos(turn), np.sin(turn)])
    return (at + wide / 2) % wide - wide / 2, turn


def noisy(s):
    rng = np.random.default_rng(s.seed)
    at, turn = rng.uniform(-2, 2, (s.birds, 2)), rng.random(s.birds) * 2 * np.pi
    late, last = [], []
    for k in range(s.time + 1):
        heading = np.column_stack([np.cos(turn), np.sin(turn)])
        late.append(order(heading))
        if k in _some(s.time):
            half = float(np.mean(late[len(late) // 2 :]))
            yield Frame(
                k,
                "Every bird has a random direction." if k == 0 else "Every bird takes the mean direction of its neighbours plus noise." if k < s.time else _flock_say(half),
                _birds(at, heading),
                [(f"{late[-1]:.2f}", "order parameter (1 = all aligned)"), (f"{half:.2f}", "mean over the second half")],
                {"order": late[-1]},
                math=_averaged(last, heading) if k else [],
            )  # fmt: skip
        at, turn = noisy_step(rng, at, turn, s, tell=last)


def _averaged(last, heading):
    many, up, along, mean, turn = last
    lead = f"Bird 1: mean direction of {many:.0f} birds within the radius, itself included"
    return [
        equation(lead, line("φ = atan2(S, C)", mean, S=up, C=along)),
        equation(
            "Its new direction, with the noise ξ", line("θ = φ + ξ", turn, φ=mean, ξ=turn - mean)
        ),
        _ordered(heading),
    ]


SIGHT = Dial("sight", "Interaction radius", 0.6, 0.1, 2)
TOGETHER = Lab(
    "Swarm intelligence",
    "Collective behaviour from local rules, the basis of the swarm optimization methods. There is no objective function and no central control. Ants and slime mould still find short paths, and birds align into a flock.",
    {
        "bridges": Method(
            "Ants, double bridge experiment",
            "Model of an experiment with real ants (Goss and others 1989). At each junction an ant chooses a branch by its pheromone, with the measured probabilities. Line width shows the pheromone.",
            bridges,
            (Dial("ratio", "Length ratio of the branches", 2, 1, 3), Dial("ants", "Ants", 60, 5, 150, whole=True), Dial("late", "Delay before the short branch opens, in s", 0, 0, 1000, whole=True), Dial("fades", "Evaporation per second", 0, 0, 0.05), Dial("base", "Threshold for sensing pheromone (k)", 20, 1, 100), Dial("power", "Nonlinearity of the choice (n)", 2, 0, 4), Dial("time", "Seconds", 1000, 100, 2000, whole=True)),
        ),
        "slime": Method(
            "Slime mould, flow model",
            "A network of tubes in which flow changes the conductivity: tubes with a high flow grow, the others decay (Tero and others 2007). It finds the shortest path.",
            slime,
            (Dial("food", "Food sources", 2, 2, 8, whole=True), Dial("side", "Network size", 9, 4, 13, whole=True), Dial("power", "Reinforcement exponent", 1, 0.5, 2.5), Dial("stream", "Flow rate", 1, 0.2, 5), Dial("time", "Steps", 200, 20, 400, whole=True)),
        ),
        "trails": Method(
            "Slime mould, particle model",
            "Each particle has three sensors, turns towards the strongest trail and deposits trail itself (Jones 2010). Up to 300 of them are drawn.",
            trails,
            (Dial("crowd", "Particles per cell", 0.15, 0.02, 0.5), Dial("angle", "Sensor angle", 45, 5, 120), Dial("sees", "Sensor distance", 5, 1, 12), Dial("time", "Steps", 150, 50, 600, whole=True)),
        ),
        "boids": Method(
            "Boids",
            "Three rules per bird (Reynolds 1987): separation, alignment, cohesion. Particle swarm optimization was derived from a model like this. The colour shows the direction.",
            boids,
            (Dial("birds", "Birds", 120, 10, 200, whole=True), SIGHT, Dial("apart", "Separation", 1, 0, 3), Dial("alike", "Alignment", 1, 0, 3), Dial("middle", "Cohesion", 1, 0, 3), Dial("time", "Steps", 400, 50, 800, whole=True)),
        ),
        "noisy": Method(
            "Vicsek model",
            "Only alignment, plus noise (Vicsek and others 1995). Below a critical noise level a common direction emerges, a phase transition.",
            noisy,
            (Dial("birds", "Birds", 200, 10, 300, whole=True), SIGHT, Dial("noise", "Noise (1 = random direction)", 0.15, 0, 1), Dial("time", "Steps", 300, 50, 600, whole=True)),
        ),
    },
    (SEED,),
    (
        Example("Double bridge", "Both branches are open, and the first choices are random. Ants on the short branch return earlier, so its pheromone builds up faster and attracts more ants. In the end nearly all use it. This does not always work: of 20 other seeds 13 end on the short branch and 6 on the long one.", "bridges", {}),
        Example("The short branch opens late", "Only the long branch is open for the first 500 seconds. By then its pheromone is so strong that hardly any ant tries the short one. Real ants behaved the same way in the experiment.", "bridges", {"late": 500}),
        Example("Two equal branches", "There is no difference between the branches, but the ants do not split evenly. A small random lead is amplified, and nearly every colony ends on one side: 9 of 20 other seeds on one, 9 on the other.", "bridges", {"ratio": 1}),
        Example("Slime mould in a maze", "All tubes start with similar conductivity. Shorter paths carry more flow, their tubes grow, and in the end only the shortest path is left.", "slime", {}),
        Example("A network for seven sources", "Seven food sources, with flow between two of them at a time. The result is a network instead of a single path. In a well-known experiment slime mould networks were compared with the Tokyo rail system.", "slime", {"food": 7, "stream": 3, "power": 1.4, "side": 11}),
        Example("Particle trails", "The particles sense only a few steps ahead. They start in random directions, a network of trails forms, and the trails merge into a few thick ones.", "trails", {}),
        Example("Boids", "The colours are directions. At the start all directions are present, at the end the birds are nearly aligned.", "boids", {}),
        Example("Vicsek model with strong noise", "The same alignment rule, but every bird is off by up to a third of a turn to either side. No stable order forms.", "noisy", {"noise": 0.7}),
    ),
    rules=False,
)  # fmt: skip
