"""Generation by generation: who are the parents, what was crossed, what changed, and who is dropped."""

from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from algorithms.populations import CMAES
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


# ---- The parts that many methods share


def duels(rng, heights, count):
    """The better of two, drawn at random, as often as asked."""
    pairs = rng.integers(len(heights), size=(count, 2))
    first = heights[pairs[:, 0]] <= heights[pairs[:, 1]]
    return np.where(first, pairs[:, 0], pairs[:, 1])


def cross(rng, one, other, how):
    if how == "swap":
        return np.where(rng.random(one.shape) < 0.5, one, other)
    if how == "blend":
        # BLX-0.5: anywhere between both, or up to half their distance beyond.
        return one + (other - one) * rng.uniform(-0.5, 1.5, one.shape)
    # Simulated binary crossover: most children are close to one of the parents.
    u = rng.random(one.shape)
    wide = np.where(u <= 0.5, 2 * u, 1 / (2 * (1 - u))) ** (1 / 3)
    side = np.where(rng.random((len(one), 1)) < 0.5, 1, -1)
    return ((1 + side * wide) * one + (1 - side * wide) * other) / 2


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
        crossed = held(np.where(both, cross(rng, one, other, s.how), one))
        changes = rng.random(crossed.shape) < max(0.3, 1 / group.shape[1])
        born = held(crossed + changes * s.change * rng.normal(size=crossed.shape))
        new = search.ask(born)
        best = int(np.argmin(heights))
        after = np.concatenate([group[best : best + 1], born])
        gone = np.delete(group, best, axis=0)
        chosen[:, 1] = np.where(both[:, 0], chosen[:, 1], chosen[:, 0])
        yield Brood(group, group[chosen], born, after, gone, crossed)
        group, heights = after, np.concatenate([heights[best : best + 1], new])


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
        crossed = held(np.where(close, cross(rng, one, other, "blend"), one))
        chosen[:, 1] = np.where(close[:, 0], chosen[:, 1], chosen[:, 0])
        born = held(crossed + s.change * rng.normal(size=crossed.shape))
        new = search.ask(born)
        yield Brood(
            group, group[chosen], born, born, group, crossed,
            cloud=lambda g=group, h=heights: [rounds(g[[np.argmin(h)]], [s.radius], 4, dash=True, alpha=0.5)],
        )  # fmt: skip
        group, heights = born, new


def single(search, s):
    """The (1+1) strategy with the rule of one fifth."""
    rng, width, won = search.rng, s.width, []
    here = search.anywhere(1)
    height = search.ask(here)
    while True:
        born = held(here + width * rng.normal(size=here.shape))
        new = search.ask(born)
        won.append(new[0] <= height[0])
        after, gone = (born, here) if won[-1] else (here, born)
        yield Brood(
            here, here[None], born, after, gone,
            cloud=lambda here=here, width=width: [rounds(here, [width])],
            facts={"Mutation step size": low(width)},
        )  # fmt: skip
        if won[-1]:
            here, height = born, new
        # After every n tries, the last 10 n are counted (Schwefel).
        n = here.size
        if len(won) >= 10 * n and len(won) % n == 0:
            lucky = sum(won[-10 * n :])
            width *= 1 / 0.85 if lucky > 2 * n else 0.85 if lucky < 2 * n else 1


def adapting(search, s):
    """The (μ/2, λ) strategy: every one carries the size of its own steps, and passes it on."""
    rng, few, many = search.rng, s.parents, s.parents * s.each
    group = search.anywhere(few)
    widths, tau = np.full(few, s.width), 1 / np.sqrt(2 * search.ground.size)
    search.ask(group)
    while True:
        chosen = rng.integers(few, size=(many, 2))
        crossed = cross(rng, group[chosen[:, 0]], group[chosen[:, 1]], "swap")
        size = widths[chosen].mean(axis=1) * np.exp(tau * rng.normal(size=many))
        born = held(crossed + size[:, None] * rng.normal(size=crossed.shape))
        new = search.ask(born)
        order = np.argsort(new, kind="stable")
        after, widths = born[order[:few]], size[order[:few]]
        yield Brood(
            group, group[chosen], born, after, np.concatenate([group, born[order[few:]]]), crossed,
            cloud=lambda a=after, w=widths: [rounds(a, w)],
            facts={"Mutation step size, median": low(np.median(widths))},
        )  # fmt: skip
        group = after


def programming(search, s):
    rng, count, n = search.rng, s.members, search.ground.size
    group = search.anywhere(count)
    widths, heights = np.full((count, n), 0.5), search.ask(group)
    while True:
        born = held(group + widths * rng.normal(size=group.shape))
        alike = rng.normal(size=(count, 1)) / np.sqrt(2 * n)
        own = rng.normal(size=(count, n)) / np.sqrt(2 * np.sqrt(n))
        sizes = np.maximum(widths * np.exp(alike + own), 1e-6)
        new = search.ask(born)
        all_, tall = np.concatenate([group, born]), np.concatenate([heights, new])
        rivals = rng.integers(2 * count, size=(2 * count, 10))
        wins = (tall[:, None] <= tall[rivals]).sum(axis=1)
        order = np.lexsort([rng.random(2 * count), -wins])
        keep, gone = order[:count], order[count:]
        yield Brood(group, group[:, None], born, all_[keep], all_[gone])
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

        yield Brood(group, group[:, None], born, after, gone, made, hints=hints)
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
        lead, made, born = _to_the_best(rng, group, heights, old, forces, mixes, 0.1)
        new = search.ask(born)
        better = new < heights
        after = np.where((new <= heights)[:, None], born, group)
        gone = np.where((new <= heights)[:, None], group, born)
        yield Brood(
            group, group[:, None], born, after, gone, made,
            hints=lambda g=group, lead=lead: [ways(g, lead, 4, width=1.2, alpha=0.5, dash=True)],
            facts={"Learned scale factor F": f"{force:.2f}", "Learned crossover rate CR": f"{mix:.2f}"},
        )  # fmt: skip
        if better.any():
            old = np.concatenate([old, group[better]])
            old = old[rng.permutation(len(old))[:count]]
            mix = 0.9 * mix + 0.1 * mixes[better].mean()
            force = 0.9 * force + 0.1 * (forces[better] ** 2).sum() / forces[better].sum()
        group, heights = after, np.minimum(heights, new)


def _to_the_best(rng, group, heights, old, forces, mixes, share):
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
    # Beyond the edge it stops half way between the edge and where it came from.
    made = np.where(
        made > EDGE, (EDGE + group) / 2, np.where(made < -EDGE, (group - EDGE) / 2, made)
    )
    taken = rng.random((count, n)) < mixes[:, None]
    taken[np.arange(count), rng.integers(n, size=count)] = True
    return lead, made, np.where(taken, made, group)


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
        lead, made, born = _to_the_best(rng, group, heights, old, forces, mixes, share)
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
    n = here.size
    while True:
        shape = np.array([memory[f"shape{i}"] for i in range(n)]) if memory else np.eye(n)
        width = float(memory["width"][0]) if memory else s.width
        before = here
        here = way.step(asks, None, here, k, memory)
        born = np.array([memory[f"throw{i}"] for i in range(s.throws)])
        kept, _tall, gone = _split(born, search.ground.heights(born), s.throws // 2)
        yield _cloud(before, here, born, kept, gone, width**2 * shape)
        k += 1


def _cloud(before, here, born, kept, gone, spread):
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
        yield _cloud(before, here, born, kept, gone, whole @ whole.T)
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
        yield _cloud(before, here, born, kept, gone, np.diag(wide**2))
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
        jump = np.maximum(right - left, 1e-9) * rng.normal(size=group.shape)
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
        yield Brood(group, group[:, None], born, after, gone, cloud=box, facts=facts)
        group, heights = after, tall


def islands(search, s):
    rng, each, some = search.rng, s.each, s.islands
    groups = [search.anywhere(each) for _ in range(some)]
    heights, k = [search.ask(one) for one in groups], 0
    colors = np.repeat(np.arange(some), each)
    while True:
        parents, crosses_, births, gone, sail = [], [], [], [], []
        old = np.concatenate(groups)
        for i in range(some):
            chosen = np.stack([duels(rng, heights[i], each - 1) for _ in range(2)], axis=1)
            crossed = held(cross(rng, *groups[i][chosen.T], "blend"))
            born = held(crossed + s.change * rng.normal(size=crossed.shape))
            new, best = search.ask(born), int(np.argmin(heights[i]))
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
        born = held(
            group[copies] + width[copies, None] * rng.normal(size=(len(copies), group.shape[1]))
        )
        new = search.ask(born)
        after, tall_after, gone = group.copy(), heights.copy(), []
        for k in range(count):
            own = np.flatnonzero(copies == k)
            best = own[np.argmin(new[own])]
            if new[best] < heights[k]:
                after[k], tall_after[k] = born[best], new[best]
                gone.append(group[k])
            gone.extend(born[own[own != best]])
        if s.fresh:
            worst = np.argsort(tall_after)[-s.fresh :]
            gone.extend(after[worst])
            after[worst] = search.anywhere(s.fresh)
            tall_after[worst] = search.ask(after[worst])
        yield Brood(
            group, group[copies][:, None], born, after, np.array(gone),
            cloud=lambda g=group, w=width: [rounds(g, w, 4, width=1, alpha=0.35)],
        )  # fmt: skip
        group, heights = after, tall_after


def chance(search, s):
    while True:
        born = search.anywhere(s.members)
        search.ask(born)
        yield Brood(born, born[:, None], born, search.at[None], born)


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
        heights = search.ground.heights(brood.after)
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
