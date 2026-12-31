"""Generation by generation: who are the parents, what was crossed, what changed, and who is dropped."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from types import SimpleNamespace

import numpy as np

from algorithms.populations import CMAES
from core.told import equation, largest, line, note, terms
from labs.grounds import (
    EDGE,
    GROUND,
    NEAR,
    OTHERS,
    PAIRS,
    SEED,
    Ground,
    Search,
    crosses,
    held,
    low,
    outcomes,
    power,
    rounds,
    ways,
    within_edge,
)
from labs.lab import Choice, Dial, Example, Frame, Lab, Method, dots, lines, shown

ALONE = ("single", "matrix", "natural", "entropy")  # one place moves, so its way can be drawn
SLOW = 6  # the first generations are shown in several pictures each


@dataclass
class Brood:
    """What happened in one generation. All places are lists of numbers."""

    group: np.ndarray  # before
    parents: np.ndarray  # for every child its parents: (children, how many, numbers)
    born: np.ndarray
    after: np.ndarray  # who lives on
    gone: np.ndarray  # who does not
    crossed: np.ndarray | None = None  # the children before the change
    # What draws the layers that explain the first picture, and those that show what was learned.
    hints: Callable[[], list] = list
    cloud: Callable[[], list] = list
    colors: object = "ink"  # of those who live on
    facts: dict = field(default_factory=dict)
    # The equations of one child, asked for only if the generation is shown.
    math: Callable[[], list] = list


# ---- The parts that many methods share


def duels(rng, heights, count):
    """The better of two, drawn at random, as often as asked."""
    pairs = rng.integers(len(heights), size=(count, 2))
    first = heights[pairs[:, 0]] <= heights[pairs[:, 1]]
    return np.where(first, pairs[:, 0], pairs[:, 1])


def cross(rng, one, other, how, seen=None):
    """`seen` gets what was drawn, for whoever wants to tell about it."""
    seen = {} if seen is None else seen
    if how == "swap":
        seen["s"] = rng.random(one.shape) < 0.5
        return np.where(seen["s"], one, other)
    if how == "blend":
        # BLX-0.5: anywhere between both, or up to half their distance beyond.
        seen["u"] = rng.uniform(-0.5, 1.5, one.shape)
        return one + (other - one) * seen["u"]
    # Simulated binary crossover: most children are close to one of the parents.
    u = rng.random(one.shape)
    wide = np.where(u <= 0.5, 2 * u, 1 / (2 * (1 - u))) ** (1 / 3)
    side = np.where(rng.random((len(one), 1)) < 0.5, 1, -1)
    seen["β"], seen["s"] = wide, side * np.ones_like(one)
    return ((1 + side * wide) * one + (1 - side * wide) * other) / 2


CROSSED = {
    "swap": ("s*a + (1 - s)*b", ("s",)),
    "blend": ("a + (b - a)*u", ("u",)),
    "sbx": ("((1 + s*β)*a + (1 - s*β)*b)/2", ("s", "β")),
}


def _mixed(name, how, seen, at, one, other, did=True):
    """A coordinate of a child from those of its parents a and b."""
    if not did:
        return [line(f"{name} = a", one[at], a=one[at])]
    text, names = CROSSED[how]
    given = {n: float(seen[n][at]) for n in names} | {"a": one[at], "b": other[at]}
    value = {
        "swap": lambda s, a, b: s * a + (1 - s) * b,
        "blend": lambda u, a, b: a + (b - a) * u,
        "sbx": lambda s, β, a, b: ((1 + s * β) * a + (1 - s * β) * b) / 2,
    }[how](**given)
    return within_edge(name, text, value, **given)


def _best(new, *rows, lead="Coordinate {} of the best new individual", j=0, more=()):
    """The equations of the child that turned out best, and its cost."""
    return [
        equation(lead.format(j + 1), *rows),
        *more,
        equation(
            "Its cost, the lowest of the generation", note(f"lowest of {len(new)}", new.min())
        ),
    ]


def _split(born, heights, keep):
    """Who is kept, and who not, out of all."""
    order = np.argsort(heights, kind="stable")
    return born[order[:keep]], heights[order[:keep]], born[order[keep:]]


# ---- The methods. Each one is a loop that tells about every generation.


def genetic(search, s):
    rng, count = search.rng, s.members
    group = search.anywhere(count)
    heights = search.ask(group)
    while True:
        chosen = np.stack([duels(rng, heights, count - 1) for _ in range(2)], axis=1)
        one, other = group[chosen[:, 0]], group[chosen[:, 1]]
        both = rng.random((count - 1, 1)) < s.mixing
        seen = {}
        crossed = held(np.where(both, cross(rng, one, other, s.how, seen), one))
        changes = rng.random(crossed.shape) < max(0.3, 1 / group.shape[1])
        noise = rng.normal(size=crossed.shape)
        born = held(crossed + changes * s.change * noise)
        new = search.ask(born)
        best = int(np.argmin(heights))
        after = np.concatenate([group[best : best + 1], born])
        gone = np.delete(group, best, axis=0)
        chosen[:, 1] = np.where(both[:, 0], chosen[:, 1], chosen[:, 0])
        yield Brood(
            group, group[chosen], born, after, gone, crossed,
            math=partial(_mutated, new, s.how, seen, one, other, both[:, 0], crossed, changes, s.change, noise),
        )  # fmt: skip
        group, heights = after, np.concatenate([heights[best : best + 1], new])


def _mutated(new, how, seen, one, other, both, crossed, changes, width, noise):
    """Crossover and mutation of the best child, for a coordinate that was changed if there is one."""
    k = int(new.argmin())
    j = int(np.broadcast_to(changes, noise.shape)[k].argmax())
    m = float(np.broadcast_to(changes, noise.shape)[k, j])
    c, z = crossed[k, j], noise[k, j]
    return _best(
        new,
        _mixed("c", how, seen, (k, j), one, other, both[k]),
        within_edge("x", "c + m*σ*z", c + m * width * z, c=c, m=m, σ=width, z=z),
        j=j,
    )


def sharing(search, s):
    rng, count = search.rng, s.members
    group = search.anywhere(count)
    heights = search.ask(group)
    while True:
        away = np.linalg.norm(group[:, None] - group[None], axis=2)
        crowd = np.maximum(1 - away / s.radius, 0).sum(axis=1)
        # Low places are worth much, and those who stand close together share it.
        worth = 1 / (1 + heights / 5) / crowd
        marks = (rng.random() + np.arange(2 * count)) / (2 * count)
        chosen = np.searchsorted(np.cumsum(worth / worth.sum()), marks).clip(0, count - 1)
        chosen = rng.permutation(chosen).reshape(count, 2)
        one, other = group[chosen[:, 0]], group[chosen[:, 1]]
        # Only neighbours have children with each other. Between two valleys there is a hill.
        close = np.linalg.norm(one - other, axis=1, keepdims=True) < s.radius
        seen = {}
        crossed = held(np.where(close, cross(rng, one, other, "blend", seen), one))
        chosen[:, 1] = np.where(close[:, 0], chosen[:, 1], chosen[:, 0])
        noise = rng.normal(size=crossed.shape)
        born = held(crossed + s.change * noise)
        new = search.ask(born)

        def math(
            g=group,
            h=heights,
            crowd=crowd,
            worth=worth,
            made=(new, "blend", seen, one, other, close[:, 0], crossed, 1, s.change, noise),
        ):
            return [_shared(h, crowd, worth), *_mutated(*made)]

        yield Brood(
            group, group[chosen], born, born, group, crossed,
            cloud=lambda g=group, h=heights: [rounds(g[[np.argmin(h)]], [s.radius], 4, dash=True, alpha=0.5)],
            math=math,
        )  # fmt: skip
        group, heights = born, new


def _shared(heights, crowd, worth):
    """How likely the lowest one is drawn as a parent, after sharing with its neighbours."""
    k = int(heights.argmin())
    return equation(
        "Selection probability of the best individual",
        line("w = 1/(1 + f/5)/n", worth[k], f=heights[k], n=crowd[k]),
        line("p = w/W", worth[k] / worth.sum(), w=worth[k], W=worth.sum()),
    )


def single(search, s):
    """The (1+1) strategy with the rule of one fifth."""
    rng, width, won = search.rng, s.width, []
    here = search.anywhere(1)
    height = search.ask(here)
    while True:
        noise = rng.normal(size=here.shape)
        born = held(here + width * noise)
        new = search.ask(born)
        won.append(new[0] <= height[0])
        math = partial(_one_child, here[0, 0], width, noise[0, 0], height[0], new[0])
        after, gone = (born, here) if won[-1] else (here, born)
        yield Brood(
            here, here[None], born, after, gone,
            cloud=lambda here=here, width=width: [rounds(here, [width])],
            facts={"Mutation step size": low(width)},
            math=math,
        )  # fmt: skip
        if won[-1]:
            here, height = born, new
        # After every n tries, the last 10 n are counted (Schwefel).
        n = here.size
        if len(won) >= 10 * n and len(won) % n == 0:
            lucky = sum(won[-10 * n :])
            width *= 1 / 0.85 if lucky > 2 * n else 0.85 if lucky < 2 * n else 1


def _one_child(x, width, z, old, new):
    return [
        equation(
            "Mutation, first coordinate",
            within_edge("x_new", "x + σ*z", x + width * z, x=x, σ=width, z=z),
        ),
        equation("Cost of parent and child", line("f_old", old), line("f_new", new), best="min"),
    ]


def adapting(search, s):
    """The (μ/2, λ) strategy: every one carries the size of its own steps, and passes it on."""
    rng, few, many = search.rng, s.parents, s.parents * s.each
    group = search.anywhere(few)
    widths, tau = np.full(few, s.width), 1 / np.sqrt(2 * search.ground.size)
    search.ask(group)
    while True:
        chosen = rng.integers(few, size=(many, 2))
        seen = {}
        crossed = cross(rng, group[chosen[:, 0]], group[chosen[:, 1]], "swap", seen)
        own = rng.normal(size=many)
        size = widths[chosen].mean(axis=1) * np.exp(tau * own)
        noise = rng.normal(size=crossed.shape)
        born = held(crossed + size[:, None] * noise)
        new = search.ask(born)

        def math(
            new=new,
            g=group,
            w=widths,
            c=chosen,
            seen=seen,
            own=own,
            size=size,
            noise=noise,
            crossed=crossed,
        ):
            k = int(new.argmin())
            a, b = w[c[k]]
            step = line("σ = (σ_a + σ_b)/2*exp(τ*u)", size[k], σ_a=a, σ_b=b, τ=tau, u=own[k])
            mixed = _mixed("c", "swap", seen, (k, 0), g[c[:, 0]], g[c[:, 1]])
            x = crossed[k, 0] + size[k] * noise[k, 0]
            moved = within_edge("x", "c + σ*z", x, c=crossed[k, 0], σ=size[k], z=noise[k, 0])
            return [equation("Step size of the best child", step), *_best(new, mixed, moved)]

        order = np.argsort(new, kind="stable")
        after, widths = born[order[:few]], size[order[:few]]
        yield Brood(
            group, group[chosen], born, after, np.concatenate([group, born[order[few:]]]), crossed,
            cloud=lambda a=after, w=widths: [rounds(a, w)],
            facts={"Mutation step size, median": low(np.median(widths))},
            math=math,
        )  # fmt: skip
        group = after


def programming(search, s):
    rng, count, n = search.rng, s.members, search.ground.size
    group = search.anywhere(count)
    widths, heights = np.full((count, n), 0.5), search.ask(group)
    while True:
        noise = rng.normal(size=group.shape)
        born = held(group + widths * noise)
        alike = rng.normal(size=(count, 1)) / np.sqrt(2 * n)
        own = rng.normal(size=(count, n)) / np.sqrt(2 * np.sqrt(n))
        sizes = np.maximum(widths * np.exp(alike + own), 1e-6)
        new = search.ask(born)
        all_, tall = np.concatenate([group, born]), np.concatenate([heights, new])
        rivals = rng.integers(2 * count, size=(2 * count, 10))
        wins = (tall[:, None] <= tall[rivals]).sum(axis=1)
        order = np.lexsort([rng.random(2 * count), -wins])
        keep, gone = order[:count], order[count:]

        def math(
            new=new, g=group, w=widths, noise=noise, sizes=sizes, alike=alike, own=own, wins=wins
        ):
            k = int(new.argmin())
            x, width, z = g[k, 0], w[k, 0], noise[k, 0]
            moved = within_edge("x_new", "x + σ*z", x + width * z, x=x, σ=width, z=z)
            step = line(
                "σ_new = max(σ*exp(u + v), 1e-6)", sizes[k, 0], σ=width, u=alike[k, 0], v=own[k, 0]
            )
            beaten = note("of 10 random rivals beaten", wins[len(g) + k])
            return _best(new, moved, step, more=[equation("Its tournament", beaten)])

        yield Brood(group, group[:, None], born, all_[keep], all_[gone], math=math)
        group, heights = all_[keep], tall[keep]
        widths = np.concatenate([widths, sizes])[keep]


def _three(rng, count):
    """Three others for every one, none of them twice."""
    order = rng.random((count, count))
    np.fill_diagonal(order, 2)
    return np.argsort(order, axis=1)[:, :3].T


def differential(search, s):
    rng, count, n = search.rng, s.members, search.ground.size
    group = search.anywhere(count)
    heights = search.ask(group)
    while True:
        a, b, c = _three(rng, count)
        made = held(group[a] + s.force * (group[b] - group[c]))
        taken = rng.random((count, n)) < s.mix
        taken[np.arange(count), rng.integers(n, size=count)] = True
        born = np.where(taken, made, group)
        new = search.ask(born)
        better = new <= heights
        after = np.where(better[:, None], born, group)
        gone = np.where(better[:, None], group, born)

        def hints(from_=group[c], to=group[b], base=group[a], made=made):
            return [
                ways(from_, to, 4, width=1.2, alpha=0.55, dash=True),
                ways(base, made, 1, width=1.2, alpha=0.8),
            ]

        def math(new=new, g=group, abc=(a, b, c), taken=taken, old=heights):
            k = int(new.argmin())
            j = int(taken[k].argmax())
            x, y, z = (g[one[k], j] for one in abc)
            v = x + s.force * (y - z)
            moved = within_edge("v", "a + F*(b - c)", v, a=x, F=s.force, b=y, c=z)
            costs = equation(
                "Cost of the old individual and of the trial",
                line("f_old", old[k]),
                line("f_new", new[k]),
                best="min",
            )
            return _best(new, moved, j=j, more=[costs])

        yield Brood(group, group[:, None], born, after, gone, made, hints=hints, math=math)
        group, heights = after, np.where(better, new, heights)


def learning_differential(search, s):
    """JADE (Zhang and Sanderson 2009)."""
    rng, count, n = search.rng, s.members, search.ground.size
    group = search.anywhere(count)
    heights, old, force, mix = search.ask(group), np.empty((0, n)), 0.5, 0.5
    while True:
        mixes = np.clip(rng.normal(mix, 0.1, count), 0, 1)
        forces = np.zeros(count)
        while (low_ones := forces <= 0).any():
            drawn = force + 0.1 * rng.standard_cauchy(count)
            forces = np.where(low_ones, np.minimum(drawn, 1), forces)
        seen = {}
        lead, made, born = _to_the_best(rng, group, heights, old, forces, mixes, 0.1, seen)
        new = search.ask(born)
        better = new < heights
        after = np.where((new <= heights)[:, None], born, group)
        gone = np.where((new <= heights)[:, None], group, born)
        yield Brood(
            group, group[:, None], born, after, gone, made,
            hints=lambda g=group, lead=lead: [ways(g, lead, 4, width=1.2, alpha=0.5, dash=True)],
            facts={"Learned scale factor F": f"{force:.2f}", "Learned crossover rate CR": f"{mix:.2f}"},
            math=partial(_led, new, seen, heights, better, forces, force),
        )  # fmt: skip
        if better.any():
            old = np.concatenate([old, group[better]])
            old = old[rng.permutation(len(old))[:count]]
            mix = 0.9 * mix + 0.1 * mixes[better].mean()
            force = 0.9 * force + 0.1 * (forces[better] ** 2).sum() / forces[better].sum()
        group, heights = after, np.minimum(heights, new)


def _led(new, seen, old, better, forces, force=None):
    """The best trial: a step towards one of the best, and the difference of two others."""
    k, group = int(new.argmin()), seen["group"]
    j = int(seen["taken"][k].argmax())
    x, p, a, b = (float(one[k, j]) for one in (group, seen["lead"], seen["a"], seen["b"]))
    v = x + forces[k] * (p - x) + forces[k] * (a - b)
    rows = [line("v = x + F*(p - x) + F*(a - b)", v, x=x, F=forces[k], p=p, a=a, b=b)]
    if abs(v) > EDGE:
        side = f"{EDGE:g}" if v > 0 else f"-{EDGE:g}"
        rows = [line("v_free = x + F*(p - x) + F*(a - b)", v, x=x, F=forces[k], p=p, a=a, b=b)]
        rows.append(line(f"v = ({side} + x)/2", (np.sign(v) * EDGE + x) / 2, x=x))
    costs = equation(
        "Cost of the old individual and of the trial",
        line("f_old", old[k]),
        line("f_new", new[k]),
        best="min",
    )
    found = _best(new, rows, j=j, more=[costs])
    if better.any():
        s_1, s_2 = forces[better].sum(), (forces[better] ** 2).sum()
        text, given = (
            ("0.9*μ + 0.1*S_2/S_1", {"μ": force}) if force is not None else ("S_2/S_1", {})
        )
        value = s_2 / s_1 if force is None else 0.9 * force + 0.1 * s_2 / s_1
        lead = f"Scale factor learned from {better.sum()} successful trials"
        found.append(equation(lead, line(f"μ_new = {text}", value, S_2=s_2, S_1=s_1, **given)))
    return found


def _to_the_best(rng, group, heights, old, forces, mixes, share, seen):
    """Everyone goes towards one of the best `share` and adds a difference (current-to-pbest/1/bin)."""
    count, n = group.shape
    best = np.maximum(2, np.round(np.broadcast_to(share, count) * count))
    lead = group[np.argsort(heights)[(rng.random(count) * best).astype(int)]]
    own, a = np.arange(count), _three(rng, count)[0]
    # The second one may also be somebody who was beaten before. All but those two are equally likely.
    pool = np.concatenate([group, old])
    far = rng.integers(len(pool) - 2, size=count)
    far += far >= np.minimum(own, a)
    far += far >= np.maximum(own, a)
    made = group + forces[:, None] * (lead - group) + forces[:, None] * (group[a] - pool[far])
    seen |= {"group": group, "lead": lead, "a": group[a], "b": pool[far]}
    # Beyond the edge it stops half way between the edge and where it came from.
    made = np.where(
        made > EDGE, (EDGE + group) / 2, np.where(made < -EDGE, (group - EDGE) / 2, made)
    )
    taken = rng.random((count, n)) < mixes[:, None]
    taken[np.arange(count), rng.integers(n, size=count)] = True
    seen["taken"] = taken
    return lead, made, np.where(taken, made, group)


def _weighted(new, seen, old, better, forces):
    """As above, but every success counts as much as it has gained."""
    found = _led(new, seen, old, better & False, forces)
    if not better.any():
        return found
    gain = old[better] - new[better]
    gain = gain / gain.sum()
    s_1, s_2 = (gain * forces[better]).sum(), (gain * forces[better] ** 2).sum()
    lead = f"Scale factor to remember, from {better.sum()} successful trials"
    return [*found, equation(lead, line("M = S_2/S_1", s_2 / s_1, S_2=s_2, S_1=s_1))]


def remembering(search, s, shrinks):
    """SHADE and, if it shrinks, L-SHADE (Tanabe and Fukunaga 2013 and 2014)."""
    rng, count = search.rng, s.members
    group = search.anywhere(count)
    heights, old = search.ask(group), group[:0]
    # What worked in the last generations. Every place of the memory is a pair: force and share.
    memory, place = np.full((s.memory, 2), 0.5), 0
    while True:
        count = len(group)
        force, mix = memory[rng.integers(s.memory, size=count)].T
        # Below zero: once only a share of nothing worked, and that is never forgotten.
        mixes = np.where(mix < 0, 0, np.clip(rng.normal(mix, 0.1), 0, 1))
        forces = np.zeros(count)
        while (low_ones := forces <= 0).any():
            drawn = force + 0.1 * rng.standard_cauchy(count)
            forces = np.where(low_ones, np.minimum(drawn, 1), forces)
        share = 0.11 if shrinks else rng.uniform(2 / count, max(0.2, 2 / count), count)
        seen = {}
        lead, made, born = _to_the_best(rng, group, heights, old, forces, mixes, share, seen)
        new = search.ask(born)
        better, keeps = new < heights, (new <= heights)[:, None]
        after, gone = np.where(keeps, born, group), np.where(keeps, group, born)
        tall, stay = np.minimum(heights, new), np.arange(count)
        if shrinks:
            left = round(s.members + (4 - s.members) * min(search.tries / search.most, 1))
            stay = np.sort(np.argsort(tall, kind="stable")[: max(min(left, count), 4)])
        yield Brood(
            group, group[:, None], born, after[stay], np.concatenate([gone, np.delete(after, stay, axis=0)]), made,
            hints=lambda g=group, lead=lead: [ways(g, lead, 4, width=1.2, alpha=0.5, dash=True)],
            facts={
                "Remembered scale factors": " ".join(f"{one:.2f}" for one in memory[:6, 0]),
                **({"Population size": str(len(stay))} if shrinks else {}),
            },
            math=partial(_weighted, new, seen, heights, better, forces),
        )  # fmt: skip
        if better.any():
            old = np.concatenate([old, group[better]])
            gain = heights[better] - new[better]
            gain = gain / gain.sum()
            good, mixed = forces[better], mixes[better]
            if not shrinks:
                share = (gain * mixed).sum()
            elif memory[place, 1] < 0 or mixed.max() == 0:
                share = -1
            else:
                share = (gain * mixed**2).sum() / (gain * mixed).sum()
            memory[place] = (gain * good**2).sum() / (gain * good).sum(), share
            place = (place + 1) % s.memory
        most = round(2.6 * len(stay)) if shrinks else count
        old = old[rng.permutation(len(old))[:most]]
        group, heights = after[stay], tall[stay]


def matrix(search, s):
    """CMA-ES, the same one that walks on the cost surface."""
    asks = SimpleNamespace(costs_at=lambda _data, places: search.ask(places))
    way = CMAES({"throws": s.throws, "reach": s.width, "seed": int(search.rng.integers(2**31))})
    here, memory, k = search.anywhere(1)[0], {}, 0
    way.telling = search.telling
    n = here.size
    while True:
        shape = np.array([memory[f"shape{i}"] for i in range(n)]) if memory else np.eye(n)
        width = float(memory["width"][0]) if memory else s.width
        before = here
        here = way.step(asks, None, here, k, memory)
        born = np.array([memory[f"throw{i}"] for i in range(s.throws)])
        kept, _tall, gone = _split(born, search.ground.heights(born), s.throws // 2)
        yield _cloud(
            before, here, born, kept, gone, width**2 * shape, lambda told=way.told: list(told)
        )
        k += 1


def _cloud(before, here, born, kept, gone, spread, math):
    """A cloud with the covariance `spread`. Its ring is two widths away from the middle."""
    group = before[None]

    def drawn():
        # The first pair of many numbers: what the whole cloud looks like from there.
        size, turn = np.linalg.eigh(spread[:2, :2])
        ring = 2 * turn * np.sqrt(np.maximum(size, 0))
        return [rounds(group, [ring]), ways(group, here[None], 2, width=2.6)]

    return Brood(
        group, np.repeat(group[None], len(born), axis=0), born, kept, gone, cloud=drawn,
        facts={"Standard deviation of the distribution": low(float(np.sqrt(np.trace(spread) / len(spread))))},
        math=math,
    )  # fmt: skip


def natural(search, s):
    """Exponential natural evolution strategy, with the constants of Wierstra and others (2014)."""
    rng, n = search.rng, search.ground.size
    count = s.throws
    worth = np.maximum(0, np.log(count / 2 + 1) - np.log(np.arange(1, count + 1)))
    worth = worth / worth.sum() - 1 / count
    rate = (9 + 3 * np.log(n)) / (5 * n * np.sqrt(n))
    here, width, shape = search.anywhere(1)[0], s.width, np.eye(n)
    while True:
        drawn = rng.normal(size=(count, n))
        born = here + width * drawn @ shape.T
        order = np.argsort(search.ask(born), kind="stable")
        drawn, before, whole = drawn[order], here, width * shape
        here = here + whole @ (worth @ drawn)
        pull = (drawn.T * worth) @ drawn
        even = np.trace(pull) / n
        kept, gone = born[order[: count // 2]], born[order[count // 2 :]]

        def math(new=here, old=before, y=drawn @ whole.T, width=width, even=even):
            pairs = zip(worth, y[:, 0], strict=True)
            return [
                terms(
                    "New mean, first coordinate: weights times steps",
                    "w_{}*y_{}",
                    pairs,
                    ("Δ", worth @ y[:, 0]),
                    8,
                ),
                equation(
                    "Update",
                    line("m = m_old + Δ", new[0], m_old=old[0], Δ=worth @ y[:, 0]),
                    line(
                        "σ_new = σ*exp(η/2*g)",
                        width * np.exp(rate / 2 * even),
                        σ=width,
                        η=rate,
                        g=even,
                    ),
                ),
            ]

        yield _cloud(before, here, born, kept, gone, whole @ whole.T, math)
        width *= np.exp(rate / 2 * even)
        size, turn = np.linalg.eigh(rate / 2 * (pull - even * np.eye(n)))
        shape = shape @ (turn * np.exp(size)) @ turn.T


def entropy(search, s):
    """The cross-entropy method: the best fifth says where the next ones are thrown."""
    rng, n, count = search.rng, search.ground.size, s.members
    few = max(round(count / 5), 2)
    here, wide = np.zeros(n), np.full(n, float(EDGE))
    while True:
        born = held(here + wide * rng.normal(size=(count, n)))
        before = here
        kept, _tall, gone = _split(born, search.ask(born), few)
        here = s.kept * here + (1 - s.kept) * kept.mean(axis=0)

        def math(new=here, old=before, kept=kept, wide=wide):
            x, n_ = kept[:, 0], len(kept)
            share = [line(f"x_{i}/n", v / n_, **{f"x_{i}": v, "n": n_}) for i, v in enumerate(x, 1)]
            return [
                equation(
                    f"Mean of the best {n_}, first coordinate",
                    largest(share, 8, x.mean()),
                    total=("e", x.mean()),
                ),
                equation(
                    "Update",
                    line("m = k*m_old + (1 - k)*e", new[0], k=s.kept, m_old=old[0], e=x.mean()),
                    line(
                        "σ_new = k*σ + (1 - k)*d",
                        s.kept * wide[0] + (1 - s.kept) * x.std(),
                        k=s.kept,
                        σ=wide[0],
                        d=x.std(),
                    ),
                ),
            ]

        yield _cloud(before, here, born, kept, gone, np.diag(wide**2), math)
        wide = s.kept * wide + (1 - s.kept) * kept.std(axis=0)


def cultural(search, s):
    """What the best have in common is a box, and it says to all how far and which way to go."""
    rng, count, n = search.rng, s.members, search.ground.size
    group = search.anywhere(count)
    heights = search.ask(group)
    left, right = np.full(n, -EDGE), np.full(n, EDGE)
    worth_left, worth_right = np.full(n, np.inf), np.full(n, np.inf)
    while True:
        order = np.argsort(heights, kind="stable")[: max(round(count / 5), 2)]
        for k in order:
            x, tall = group[k], heights[k]
            here = (x <= left) | (tall < worth_left)
            left, worth_left = np.where(here, x, left), np.where(here, tall, worth_left)
            here = (x >= right) | (tall < worth_right)
            right, worth_right = np.where(here, x, right), np.where(here, tall, worth_right)
        left, right = np.minimum(left, right), np.maximum(left, right)
        noise = rng.normal(size=group.shape)
        jump = np.maximum(right - left, 1e-9) * noise
        lead = search.at
        jump = np.where(group < lead, np.abs(jump), np.where(group > lead, -np.abs(jump), jump))
        born = held(group + 0.5 * jump)
        new = search.ask(born)
        after, tall, gone = _split(
            np.concatenate([group, born]), np.concatenate([heights, new]), count
        )

        def box(a=left[0], b=left[1], c=right[0], d=right[1]):
            return [lines([[(a, b), (c, b), (c, d), (a, d), (a, b)]], 4, width=1.8, alpha=0.8)]

        wide = right - left
        facts = {"Shared search range": f"{low(wide[0])} × {low(wide[1])}"}

        def math(new=new, g=group, wide=wide, noise=noise, jump=jump):
            k = int(new.argmin())
            x, w, z, way = g[k, 0], max(wide[0], 1e-9), noise[k, 0], np.sign(jump[k, 0])
            return _best(
                new,
                within_edge(
                    "x_new", "x + s*abs(w*z)/2", x + 0.5 * jump[k, 0], x=x, s=way, w=w, z=z
                ),
            )

        yield Brood(group, group[:, None], born, after, gone, cloud=box, facts=facts, math=math)
        group, heights = after, tall


def islands(search, s):
    rng, each, some = search.rng, s.each, s.islands
    groups = [search.anywhere(each) for _ in range(some)]
    heights, k = [search.ask(one) for one in groups], 0
    colors = np.repeat(np.arange(some), each)
    while True:
        parents, crosses_, births, gone, sail, maths = [], [], [], [], [], []
        old = np.concatenate(groups)
        for i in range(some):
            chosen = np.stack([duels(rng, heights[i], each - 1) for _ in range(2)], axis=1)
            seen = {}
            crossed = held(cross(rng, *groups[i][chosen.T], "blend", seen))
            noise = rng.normal(size=crossed.shape)
            born = held(crossed + s.change * noise)
            new, best = search.ask(born), int(np.argmin(heights[i]))
            made = (
                seen,
                *groups[i][chosen.T],
                np.ones(len(born), bool),
                crossed,
                1,
                s.change,
                noise,
            )
            maths.append((new, "blend", *made))
            parents.append(groups[i][chosen])
            crosses_.append(crossed)
            births.append(born)
            gone.append(np.delete(groups[i], best, axis=0))
            groups[i] = np.concatenate([groups[i][best : best + 1], born])
            heights[i] = np.concatenate([heights[i][best : best + 1], new])
        k += 1
        if s.boat and k % s.boat == 0:
            # The best of every island goes to the next one, in the place of its worst.
            best = [(g[np.argmin(h)].copy(), h.min()) for g, h in zip(groups, heights, strict=True)]
            for i in range(some):
                to, worst = (i + 1) % some, int(np.argmax(heights[(i + 1) % some]))
                sail.append((best[i][0], groups[to][worst].copy()))
                groups[to][worst], heights[to][worst] = best[i]
        after = np.concatenate(groups)

        def boats(sail=sail):
            return [ways(*zip(*sail, strict=True), 4, width=2.2, dash=True)] if sail else []

        yield Brood(
            old, np.concatenate(parents), np.concatenate(births), after, np.concatenate(gone),
            np.concatenate(crosses_), colors=colors, cloud=boats,
            math=lambda maths=maths: _mutated(*min(maths, key=lambda one: one[0].min())),
        )  # fmt: skip


def clones(search, s):
    """CLONALG: the better, the smaller the changes of its copies."""
    rng, count = search.rng, s.members
    group = search.anywhere(count)
    heights = search.ask(group)
    while True:
        tall = np.log(heights + 1e-12)
        good = (tall.max() - tall) / max(float(np.ptp(tall)), 1e-12)
        width = EDGE * np.exp(-s.calm * good)
        copies = np.repeat(np.arange(count), s.each)
        noise = rng.normal(size=(len(copies), group.shape[1]))
        born = held(group[copies] + width[copies, None] * noise)
        new = search.ask(born)
        after, tall_after, gone = group.copy(), heights.copy(), []
        for k in range(count):
            own = np.flatnonzero(copies == k)
            best = own[np.argmin(new[own])]
            if new[best] < heights[k]:
                after[k], tall_after[k] = born[best], new[best]
                gone.append(group[k])
            gone.extend(born[own[own != best]])

        def math(new=new, g=group, copies=copies, width=width, noise=noise, tall=tall):
            k = int(new.argmin())
            i = copies[k]
            q = {"q": tall[i], "q_max": tall.max(), "q_min": tall.min()}
            x, w, z = g[i, 0], width[i], noise[k, 0]
            calm = line(f"σ = {EDGE:g}*exp(-c*(q_max - q)/(q_max - q_min))", w, c=s.calm, **q)
            moved = within_edge("x_new", "x + σ*z", x + w * z, x=x, σ=w, z=z)
            size = (
                [equation("Mutation size of its parent, q = log f", calm)]
                if np.ptp(tall) > 1e-12
                else []
            )
            return [*size, *_best(new, moved)]

        if s.fresh:
            worst = np.argsort(tall_after)[-s.fresh :]
            gone.extend(after[worst])
            after[worst] = search.anywhere(s.fresh)
            tall_after[worst] = search.ask(after[worst])
        yield Brood(
            group, group[copies][:, None], born, after, np.array(gone),
            cloud=lambda g=group, w=width: [rounds(g, w, 4, width=1, alpha=0.35)],
            math=math,
        )  # fmt: skip
        group, heights = after, tall_after


def chance(search, s):
    while True:
        born = search.anywhere(s.members)
        new = search.ask(born)

        def math(new=new, born=born):
            x = born[new.argmin(), 0]
            text = f"-{EDGE:g} + {2 * EDGE:g}*u"
            return _best(new, line(f"x = {text}", x, u=(x + EDGE) / (2 * EDGE)))

        yield Brood(born, born[:, None], born, search.at[None], born, math=math)


# ---- What is shown


SAYS = {
    "genetic": ("Selection and crossover: each parent is the better of two random individuals, and the child combines both.", "Mutation: some coordinates of the child get a small random change.", "Replacement: the children take over, and only the best of the old generation is kept (elitism)."),
    "sharing": ("Selection with fitness sharing: individuals in crowded areas are less likely to become parents. Mating is local.", "Mutation: every child gets a small random change.", "Replacement: the whole old generation goes. The population stays spread over several minima."),
    "single": ("", "One parent and one child drawn near it. The circle is the mutation step size.", "The better of the two is kept."),
    "adapting": ("Recombination: every child takes each coordinate from one of two parents, and inherits their step sizes.", "Mutation: the step size is changed first, then used to move the child.", "Selection: only the best children survive, together with the step sizes that produced them (circles)."),
    "programming": ("", "Mutation only: every individual has one child, without crossover.", "Tournament: parents and children are compared with ten random opponents each. Those with the most wins survive."),
    "differential": ("Mutation: the difference of two individuals (yellow) is added to a third one (orange).", "Crossover: some coordinates come from the mutant, the rest from the old individual.", "Selection: the trial vector replaces the old individual only if its cost is lower."),
    "jade": ("Mutation: a step towards one of the best individuals (yellow), plus the difference of two others.", "Crossover: some coordinates come from the mutant, the rest from the old individual.", "Selection, and the settings F and CR that led to improvements are remembered."),
    "matrix": ("", "Sampling: points are drawn from a normal distribution around the mean (yellow).", "Update: the better half defines the new mean (green), the step size and the covariance matrix."),
    "natural": ("", "Sampling: points are drawn from a normal distribution around the mean (yellow).", "Update: every sample contributes to the new mean (green) and covariance, weighted by its rank."),
    "entropy": ("", "Sampling: points are drawn from a normal distribution around the mean (yellow).", "Update: mean and variance of the best fifth define the next distribution."),
    "cultural": ("", "Variation: every individual moves towards the best one. The step is as wide as the shared range (yellow).", "Selection: the better half of old and new individuals survives, and the best of them redefine the range."),
    "islands": ("Selection within each island (colours). Parents always come from the same island.", "Mutation: every child gets a small random change.", "Replacement on every island. From time to time the best individual migrates to the next island (yellow)."),
    "clones": ("", "Cloning and mutation: copies of good individuals change little, copies of bad ones change a lot (circles).", "Selection: the best of every family is kept, and the worst families are replaced by random individuals."),
    "chance": ("", "New random points. Nothing is learned from the previous ones.", "Only the best point is remembered."),
    "shade": ("Mutation: a step towards one of the best individuals (yellow), plus the difference of two others.", "Crossover: some coordinates come from the mutant, the rest from the old individual.", "Selection. Successful settings are stored in one slot of a memory, and new settings are drawn from the whole memory."),
    "lshade": ("Mutation: a step towards one of the best individuals (yellow), plus the difference of two others.", "Crossover: some coordinates come from the mutant, the rest from the old individual.", "Selection. The population shrinks as the evaluations run out, and the worst individuals are removed."),
}  # fmt: skip


def _made(way, s, seed):
    size = 2 * s.pairs
    # The same seed gives every method another chance, but always the same one.
    rng = np.random.default_rng([seed, size, list(SAYS).index(way)])
    search = Search(Ground(s.ground, s.pairs), rng, s.tries)
    return search, WAYS[way](search, s)


def ends(way, s):
    return outcomes(lambda seed: _made(way, s, seed), s.seed)


def _frames(way, s):
    search, births = _made(way, s, s.seed)
    search.telling = True
    history, broods = [], []
    for brood in births:
        broods.append(brood)
        history.append((search.tries, search.best, np.array(search.path)))
        if search.over:
            break
    there, middle, valleys = ends(way, s)
    sky, first, change, drop = search.ground.picture(), *SAYS[way]
    last, wanted = len(broods) - 1, shown(len(broods) - 1, 72)
    single_ = len(broods[0].born) == 1
    # What was known before the first children: nothing, if there was no group.
    first_group = search.ground.heights(broods[0].group).min()
    best_before = first_group if history[0][0] > len(broods[0].born) else np.inf
    for k, brood in enumerate(broods):
        tries, best, path = history[k]
        if k not in wanted:
            continue
        old = brood.group[:, :2]
        trail = [lines([path], 2, width=1.6, alpha=0.6)] if way in ALONE and len(path) > 1 else []
        star = dots(path[-1:], 2, size=1.7)
        many = len(brood.born) > 60
        thin = 0.4 if many else 0.65
        parents = brood.parents
        ends_ = brood.born if brood.crossed is None else brood.crossed
        family = [
            ways(parents[:, i], ends_, i, width=1.2, alpha=thin)
            for i in range(parents.shape[1])
            if way != "chance"
        ]
        if way in ("differential", "jade", "shade", "lshade"):
            family = []
        moved = (
            []
            if brood.crossed is None
            else [ways(brood.crossed, brood.born, 3, width=1.8, alpha=0.9)]
        )
        born = dots(brood.born[:, :2], 1, size=0.9)
        group = dots(old, "soft", size=0.9)
        gone = crosses(brood.gone, alpha=0.35 if many else 0.6)
        after = dots(
            brood.after[:, :2], brood.colors if np.ndim(brood.colors) else "ink", size=1.05
        )
        cloud = brood.cloud()
        parts = []
        if k < SLOW and not single_:
            if first:
                seen = dots(ends_[:, :2], 1, size=0.7, alpha=0.8)
                parts.append((first, [*family, *brood.hints(), group, seen]))
            parts.append((change, [*cloud, *(family if not first else []), group, *moved, born]))
        parts.append((drop, [*trail, *cloud, *(family if k >= SLOW else []), gone, after, star]))
        spread = float(np.median(np.linalg.norm(brood.after - brood.after.mean(axis=0), axis=1)))
        heights, math = search.ground.heights(brood.after), brood.math()
        for phase, (say, layers) in enumerate(parts, 3 - len(parts)):
            over = phase == 2
            now = best if over else best_before
            count = tries if over else history[k - 1][0] if k else tries - len(brood.born)
            if over and k >= SLOW:
                say = _say(
                    way,
                    k == last,
                    search.ground,
                    search.at if k == last else None,
                    spread,
                    best,
                    drop,
                )
            yield Frame(
                3 * k + phase,
                say,
                [*sky, *layers],
                [
                    (
                        low(now) if np.isfinite(now) else "–",
                        "above the global minimum",
                    ),
                    (str(count), f"evaluations, generation {k + 1}"),
                ],
                {
                    "cost above the minimum (log)": {
                        "best so far": power(best),
                        "population median": power(float(np.median(heights))),
                    }
                    if over
                    else {"best so far": None, "population median": None},
                    "spread of the population": spread if over else None,
                },
                {
                    f"With {OTHERS} other seeds": f"{there} converge",
                    "Their final cost, median": low(middle),
                    **_valleys(search.ground, brood.after, valleys),
                    **brood.facts,
                },
                math=math,
            )
        best_before = best


def _valleys(ground, places, others):
    if len(ground.lowest) == 1 or ground.size > 2:
        return {}
    return {
        "Minima occupied": f"{ground.found(places)} of {len(ground.lowest)}",
        "Minima occupied, other seeds": f"{others:.1f} on average",
    }


def _say(way, over, ground, at, spread, best, usual):
    if not over:
        return usual
    if ground.far(at) < NEAR:
        return "Converged to a global minimum."
    if spread < 0.02 and way not in ("single", "chance"):
        return "Premature convergence: all individuals are nearly identical, and not at a global minimum. No new variation can arise."
    if way == "single":
        return "Not converged. A single individual gets no information about other minima."
    if way == "chance":
        return "Close by chance. Random search does not improve with experience."
    return "The evaluations are used up, and it has not converged."


WAYS = {
    "genetic": genetic,
    "sharing": sharing,
    "single": single,
    "adapting": adapting,
    "programming": programming,
    "differential": differential,
    "jade": learning_differential,
    "shade": lambda search, s: remembering(search, s, False),
    "lshade": lambda search, s: remembering(search, s, True),
    "matrix": matrix,
    "natural": natural,
    "entropy": entropy,
    "cultural": cultural,
    "islands": islands,
    "clones": clones,
    "chance": chance,
}


def _method(way):
    return lambda s: _frames(way, s)


def _members(value=24, low=8, high=60):
    return Dial("members", "Population size", value, low, high, whole=True)


CHANGE = Dial("change", "Mutation step size", 0.15, 0, 1)
WIDTH = Dial("width", "Initial step size", 0.5, 0.01, 2)
THROWS = Dial("throws", "Samples per generation", 10, 6, 40, whole=True)

MEMORY = Dial("memory", "Memory size", 5, 1, 20, whole=True)

OFFSPRING = Lab(
    "Evolutionary algorithms",
    "A population searches for the minimum of a function without using gradients. Individuals with a lower cost are selected, recombined and mutated. The first generations are played slowly and show each step: selection, crossover, mutation and replacement.",
    {
        "genetic": Method(
            "Genetic algorithm",
            "Two parents, crossover, a small mutation, and the best individual always survives. The mutation size is constant, so it gets close quickly and then fluctuates around the minimum.",
            _method("genetic"),
            (
                _members(),
                Choice("how", "Crossover", {"sbx": "near one of the parents", "blend": "blend of both parents", "swap": "coordinates from either parent"}),
                Dial("mixing", "Crossover probability", 0.9, 0, 1),
                CHANGE,
            ),
        ),
        "sharing": Method(
            "Genetic algorithm with fitness sharing",
            "Individuals close to each other share their fitness. This keeps the population spread over several minima instead of converging to one.",
            _method("sharing"),
            (_members(40), Dial("radius", "Sharing radius", 0.8, 0.1, 3), Dial("change", "Mutation step size", 0.06, 0, 1)),
        ),
        "single": Method(
            "(1+1) evolution strategy",
            "The oldest evolution strategy (Rechenberg 1965), with the one-fifth rule: if more than a fifth of the children are better, the step size grows, otherwise it shrinks.",
            _method("single"),
            (WIDTH,),
        ),
        "adapting": Method(
            "Evolution strategy (μ/2, λ)",
            "Every individual carries its own step size, which is mutated and inherited. Step sizes that produce good children survive with them (self-adaptation).",
            _method("adapting"),
            (Dial("parents", "Parents μ", 5, 2, 15, whole=True), Dial("each", "Children per parent", 7, 3, 10, whole=True), WIDTH),
        ),
        "programming": Method(
            "Evolutionary programming",
            "No crossover. Every individual has one child, and survivors are chosen by tournaments with ten opponents each. Step sizes are inherited as well.",
            _method("programming"),
            (_members(),),
        ),
        "differential": Method(
            "Differential evolution",
            "Mutation steps are differences between individuals. So the step size adapts to the spread of the population, and the direction to the shape of the valley.",
            _method("differential"),
            (_members(20), Dial("force", "Scale factor F", 0.7, 0.1, 1.5), Dial("mix", "Crossover rate CR", 0.9, 0, 1)),
        ),
        "jade": Method(
            "JADE (self-adapting DE)",
            "Remembers which values of F and CR led to improvements and samples new ones around them.",
            _method("jade"),
            (_members(20),),
        ),
        "shade": Method(
            "SHADE",
            "A variant of JADE. It keeps a memory of several successful settings instead of one mean, so a single bad generation does less damage.",
            _method("shade"),
            (_members(20), MEMORY),
        ),
        "lshade": Method(
            "L-SHADE",
            "SHADE with a population that shrinks linearly to four. Its descendants have won several CEC competitions.",
            _method("lshade"),
            (_members(36), MEMORY),
        ),
        "matrix": Method(
            "CMA-ES",
            "Samples from a normal distribution and adapts its mean, step size and full covariance matrix. It stretches along narrow valleys.",
            _method("matrix"),
            (THROWS, WIDTH),
        ),
        "natural": Method(
            "Natural evolution strategy (xNES)",
            "Also adapts a normal distribution, but the update follows the natural gradient of the expected cost. The result is close to CMA-ES.",
            _method("natural"),
            (THROWS, WIDTH),
        ),
        "entropy": Method(
            "Cross-entropy method",
            "Refits the distribution to the best fifth of the samples. Simple, but the variance often shrinks too early.",
            _method("entropy"),
            (_members(40, 10), Dial("kept", "Smoothing (share of the old distribution)", 0, 0, 0.9)),
        ),
        "cultural": Method(
            "Cultural algorithm",
            "The best individuals define a shared range of good values, the belief space. It guides the step sizes of the whole population.",
            _method("cultural"),
            (_members(20),),
        ),
        "islands": Method(
            "Island model",
            "Several small populations evolve separately. From time to time the best individual migrates to the next island.",
            _method("islands"),
            (Dial("islands", "Islands", 4, 2, 6, whole=True), Dial("each", "Population per island", 8, 4, 16, whole=True), Dial("boat", "Generations between migrations", 5, 0, 20, whole=True), CHANGE),
        ),
        "clones": Method(
            "Clonal selection (CLONALG)",
            "Good individuals are copied with small mutations, bad ones with large mutations, without crossover. Described in terms of immune cells, but effectively an evolution strategy whose step size depends on the rank.",
            _method("clones"),
            (_members(12, 4, 30), Dial("each", "Clones per individual", 5, 1, 10, whole=True), Dial("calm", "Mutation decay for good individuals", 5, 0, 10), Dial("fresh", "Random newcomers per generation", 1, 0, 4, whole=True)),
        ),
        "chance": Method(
            "Random search",
            "Baseline: uniformly random points. A method that is not clearly better has learned nothing.",
            _method("chance"),
            (_members(),),
        ),
    },
    (GROUND, PAIRS, Dial("tries", "Evaluation budget", 600, 100, 3000, whole=True), SEED),
    (
        Example(
            "Four equal minima",
            "Blue and orange lines connect two parents with their child. All four minima are equally deep, but the whole population ends in one of them with every one of 20 seeds. An individual that is ahead by chance gets more children, and the population follows.",
            "genetic",
            {"ground": "four"},
        ),
        Example(
            "Keeping all four minima",
            "In clonal selection the families do not compete with each other. After 1200 evaluations 3.8 of the four minima are occupied on average. Fitness sharing keeps 3.4, an ordinary genetic algorithm one.",
            "clones",
            {"ground": "four", "tries": 1200},
        ),
        Example(
            "CMA-ES in a curved valley",
            "The valley is a hundred times steeper across than along. CMA-ES adapts its covariance to the valley and follows it: 16 of 20 seeds converge within 600 evaluations. The cross-entropy method, which mainly shrinks, converges with one.",
            "matrix",
            {"ground": "valley", "seed": 2},
        ),
        Example(
            "Self-adapting step sizes",
            "Every circle is the step size of one individual, inherited by its children. It is not set by hand. Good step sizes survive because the individuals that carry them do.",
            "adapting",
            {"ground": "ditch"},
        ),
        Example(
            "Differential evolution on Rastrigin",
            "With many local minima most populations end in a wrong one: 10 of 20 runs converge. JADE, which also adapts the step size, converges in all 20, and so does L-SHADE.",
            "differential",
            {"ground": "bowls"},
        ),
        Example(
            "Random search wins",
            "The wide valley leads away from the global minimum. Methods that learn from previous points follow it: the genetic algorithm finds the minimum with 2 of 20 seeds, random search with 7. No method is best on every problem.",
            "genetic",
            {"ground": "trap"},
        ),
        Example(
            "Eight dimensions",
            "Four pairs of coordinates, each with a narrow valley. The picture shows the first pair. Random search ends 5 above the minimum, the genetic algorithm 0.4, and CMA-ES converges with 20 of 20 seeds.",
            "matrix",
            {"ground": "ditch", "pairs": 4, "tries": 2000},
        ),
    ),
    rules=False,
)  # fmt: skip
