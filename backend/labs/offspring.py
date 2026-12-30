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
    PAIRS,
    SEED,
    Ground,
    Search,
    crosses,
    held,
    low,
    power,
    rounds,
    ways,
)
from labs.lab import Choice, Dial, Example, Frame, Lab, Method, dots, lines, shown

OTHERS = 20  # so many other seeds show whether it is chance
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
            facts={"Size of a step": low(width)},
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
            facts={"Size of a step, in the middle": low(np.median(widths))},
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
            facts={"Learned force": f"{force:.2f}", "Learned share of new numbers": f"{mix:.2f}"},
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
    a, b, _c = _three(rng, count)
    # The second one may also be somebody who was beaten before.
    pool = np.concatenate([group, old])
    far = rng.integers(len(pool), size=count)
    clash = (far == np.arange(count)) | (far == a)
    second = np.where(clash[:, None], group[b], pool[far])
    made = group + forces[:, None] * (lead - group) + forces[:, None] * (group[a] - second)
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
                "Remembered forces": " ".join(f"{one:.2f}" for one in memory[:6, 0]),
                **({"Still in the group": str(len(stay))} if shrinks else {}),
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
        facts={"Width of the cloud": low(float(np.sqrt(np.trace(spread) / len(spread))))},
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
        facts = {"What the best agree on": f"{low(wide[0])} wide, {low(wide[1])} high"}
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
    "genetic": ("Two parents for every child, each the better of two drawn at random. The child is made of both.", "Then some of their numbers change a little, by chance.", "The children take over. Only the best of the old ones stays."),
    "sharing": ("Neighbours have children with each other. Who stands in a crowd has a smaller chance to be a parent.", "Then every child changes a little.", "All the old ones go. The group stays spread over several valleys."),
    "single": ("", "One place, and one child near it. The circle is the size of its steps.", "The better one of the two stays."),
    "adapting": ("Every child takes each of its numbers from one of two parents, and also the size of its steps.", "It changes the size of its steps first, and then takes one.", "Only the best children live on, with the sizes of steps that brought them there (circles)."),
    "programming": ("", "Everyone has one child. Nobody is crossed.", "Old and young meet ten rivals each. Who wins most often stays."),
    "differential": ("Everyone borrows the difference of two others (yellow) and lays it on a third one (orange).", "Some numbers of the new place are taken over, the rest stays.", "The new one replaces the old one only if it is lower."),
    "jade": ("Everyone goes a part of the way to one of the best (yellow), and a difference of two others is added.", "Some numbers of the new place are taken over, the rest stays.", "What was a good size for the jumps is remembered."),
    "matrix": ("", "A cloud of points is thrown around one place (yellow).", "The better half says where the cloud goes next (green), how wide it is and which way it lies."),
    "natural": ("", "A cloud of points is thrown around one place (yellow).", "All of them vote with their rank on where the cloud goes (green), and on its shape."),
    "entropy": ("", "A cloud of points is thrown around one place (yellow).", "The best fifth stays. Their middle and their spread are the next cloud."),
    "cultural": ("", "Everyone jumps towards the best one, as far as the common box is wide (yellow).", "The better half of old and young stays, and the best of them draw the box anew."),
    "islands": ("Every colour is an island. Parents are found only at home.", "Then every child changes a little.", "The children take over on every island. Now and then a boat brings the best one to the next island (yellow)."),
    "clones": ("", "Everyone is copied. The copies of the good ones change little, those of the bad ones much (circles).", "The best of every family stays, and the worst families are replaced by new ones."),
    "chance": ("", "New places, anywhere. Nothing is learned from the old ones.", "Only the best one is remembered."),
    "shade": ("Everyone goes a part of the way to one of the best (yellow), and a difference of two others is added.", "Some numbers of the new place are taken over, the rest stays.", "What worked is written into one place of a small memory, and the jumps are drawn from all of it."),
    "lshade": ("Everyone goes a part of the way to one of the best (yellow), and a difference of two others is added.", "Some numbers of the new place are taken over, the rest stays.", "The group shrinks as the tries run out. The worst ones have to go."),
}  # fmt: skip


def _made(way, s, seed):
    size = 2 * s.pairs
    # The same seed gives every method another chance, but always the same one.
    rng = np.random.default_rng([seed, size, list(SAYS).index(way)])
    search = Search(Ground(s.ground, s.pairs), rng, s.tries)
    return search, WAYS[way](search, s)


def ends(way, s):
    """How the same search ends with other seeds: how many arrive, the height in the middle, and how
    many of the lowest places have somebody at the end."""
    there, heights, valleys = 0, [], []
    for k in range(OTHERS):
        search, births = _made(way, s, 1000 + s.seed + k)
        brood = next(brood for brood in births if search.over)
        valleys.append(search.ground.found(brood.after))
        there += search.ground.far(search.at) < NEAR
        heights.append(search.best)
    return there, float(np.median(heights)), float(np.mean(valleys))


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
                        "above the lowest place",
                    ),
                    (str(count), f"places tried, generation {k + 1}"),
                ],
                {
                    "height (log)": {
                        "best so far": power(best),
                        "middle of the group": power(float(np.median(heights))),
                    }
                    if over
                    else {"best so far": None, "middle of the group": None},
                    "how far the group is spread": spread if over else None,
                },
                {
                    f"Of {OTHERS} other seeds": f"{there} arrive",
                    "Their height, in the middle": low(middle),
                    **_valleys(search.ground, brood.after, valleys),
                    **brood.facts,
                },
            )
        best_before = best


def _valleys(ground, places, others):
    if len(ground.lowest) == 1 or ground.size > 2:
        return {}
    return {
        "Valleys with somebody in them": f"{ground.found(places)} of {len(ground.lowest)}",
        "Valleys, with the other seeds": f"{others:.1f} on average",
    }


def _say(way, over, ground, at, spread, best, usual):
    if not over:
        return usual
    if ground.far(at) < NEAR:
        return "It has arrived at a lowest place."
    if spread < 0.02 and way not in ("single", "chance"):
        return "All of them are nearly the same now, and not at a lowest place. Nothing new can come from them."
    if way == "single":
        return "It has not arrived. One place alone has nobody to tell it of other valleys."
    if way == "chance":
        return "Close by chance, and no closer with time. It does not learn."
    return "The tries are used up, and it has not arrived."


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
    return Dial("members", "Points", value, low, high, whole=True)


CHANGE = Dial("change", "Size of a change", 0.15, 0, 1)
WIDTH = Dial("width", "Size of the first steps", 0.5, 0.01, 2)
THROWS = Dial("throws", "Points in a cloud", 10, 6, 40, whole=True)

MEMORY = Dial("memory", "Settings it remembers", 5, 1, 20, whole=True)

OFFSPRING = Lab(
    "Generation by generation",
    "Points look for the lowest place, and none of them knows the way. The low ones have children, the children change a little, and the others are dropped. The first generations are shown slowly: who the parents are, what the children take from them, what changes, and who goes.",
    {
        "genetic": Method(
            "Genetic algorithm",
            "Two parents, a mixture of both, a small change. The best one always stays. The size of a change never shrinks, so it comes close quickly and then hovers.",
            _method("genetic"),
            (
                _members(),
                Choice("how", "The child is", {"sbx": "close to one of its parents", "blend": "anywhere around both", "swap": "one number from each"}),
                Dial("mixing", "Chance to be crossed", 0.9, 0, 1),
                CHANGE,
            ),
        ),
        "sharing": Method(
            "Genetic algorithm with sharing",
            "Points that stand close together have to share what their place is worth. So the group does not gather in one valley but settles in all of them.",
            _method("sharing"),
            (_members(40), Dial("radius", "How far neighbours are seen", 0.8, 0.1, 3), Dial("change", "Size of a change", 0.06, 0, 1)),
        ),
        "single": Method(
            "One and its child, (1+1)",
            "The oldest evolution strategy (Rechenberg 1965). If more than a fifth of the children are better, the steps grow. If fewer are, they shrink.",
            _method("single"),
            (WIDTH,),
        ),
        "adapting": Method(
            "Evolution strategy, (μ/2, λ)",
            "Everyone carries the size of its own steps and passes it on, with a small change. Sizes that work live on together with the places they found.",
            _method("adapting"),
            (Dial("parents", "Parents", 5, 2, 15, whole=True), Dial("each", "Children for each parent", 7, 3, 10, whole=True), WIDTH),
        ),
        "programming": Method(
            "Evolutionary programming",
            "Nobody is crossed. Everyone has one child, and old and young fight ten duels each. The sizes of the steps are passed on as well.",
            _method("programming"),
            (_members(),),
        ),
        "differential": Method(
            "Differential evolution",
            "The steps are made of the differences between the points themselves. A wide group jumps far, a narrow one jumps short, and along a valley they jump along it.",
            _method("differential"),
            (_members(20), Dial("force", "Force", 0.7, 0.1, 1.5), Dial("mix", "Share of new numbers", 0.9, 0, 1)),
        ),
        "jade": Method(
            "Differential evolution that sets itself (JADE)",
            "It remembers which force and which share of new numbers led to something better, and draws the next ones close to them.",
            _method("jade"),
            (_members(20),),
        ),
        "shade": Method(
            "JADE with a memory (SHADE)",
            "A near copy of JADE. It remembers several good settings instead of one average, so one bad generation spoils less.",
            _method("shade"),
            (_members(20), MEMORY),
        ),
        "lshade": Method(
            "SHADE that shrinks (L-SHADE)",
            "SHADE, but it begins with many and ends with four. Its descendants won several contests.",
            _method("lshade"),
            (_members(36), MEMORY),
        ),
        "matrix": Method(
            "CMA-ES",
            "A cloud that learns its own shape. It grows along the way it goes, and lies down along a narrow valley.",
            _method("matrix"),
            (THROWS, WIDTH),
        ),
        "natural": Method(
            "Natural evolution strategy (xNES)",
            "Also a cloud that learns its shape, but its rule comes from a slope: which change of the cloud would make its throws better. It ends up close to CMA-ES.",
            _method("natural"),
            (THROWS, WIDTH),
        ),
        "entropy": Method(
            "Cross-entropy method",
            "The next cloud is as wide as the best fifth of this one. That is simple, and it often gets narrow too early.",
            _method("entropy"),
            (_members(40, 10), Dial("kept", "Share of the old cloud that is kept", 0, 0, 0.9)),
        ),
        "cultural": Method(
            "Cultural algorithm",
            "The best ones agree on a box in which good places lie. It belongs to all, outlives everybody, and says how far to jump.",
            _method("cultural"),
            (_members(20),),
        ),
        "islands": Method(
            "Islands",
            "Several small groups that know nothing of each other, except for a boat with the best one now and then.",
            _method("islands"),
            (Dial("islands", "Islands", 4, 2, 6, whole=True), Dial("each", "Points on each", 8, 4, 16, whole=True), Dial("boat", "Generations between two boats", 5, 0, 20, whole=True), CHANGE),
        ),
        "clones": Method(
            "Clonal selection (immune system)",
            "Good ones are copied with small changes, bad ones with large changes, and nobody is crossed. Told with cells and antibodies, but it is an evolution strategy whose steps depend on the rank.",
            _method("clones"),
            (_members(12, 4, 30), Dial("each", "Copies of each", 5, 1, 10, whole=True), Dial("calm", "How calm the good ones are", 5, 0, 10), Dial("fresh", "New ones in every generation", 1, 0, 4, whole=True)),
        ),
        "chance": Method(
            "Pure chance",
            "New places anywhere. Whatever is not clearly better than this has not learned anything.",
            _method("chance"),
            (_members(),),
        ),
    },
    (GROUND, PAIRS, Dial("tries", "Places it may try", 600, 100, 3000, whole=True), SEED),
    (
        Example(
            "One valley of four",
            "Blue and orange lines lead from two parents to their child. All four valleys are equally deep, and still the whole group ends in one of them, with every one of 20 seeds. Whoever is ahead by chance has more children.",
            "genetic",
            {"ground": "four"},
        ),
        Example(
            "A place in every valley",
            "Copies of the immune system do not compete with other families. After 1200 tries there is somebody in 3.8 of the four valleys, on average. Sharing keeps 3.4 of them, and an ordinary genetic algorithm one.",
            "clones",
            {"ground": "four", "tries": 1200},
        ),
        Example(
            "A cloud that lies down",
            "The way leads through a bent valley that is a hundred times steeper across than along. The cloud of CMA-ES turns into the valley and walks along it. 16 of 20 seeds arrive with 600 tries. A cloud that only gets narrow, the cross-entropy method, arrives with one.",
            "matrix",
            {"ground": "valley", "seed": 2},
        ),
        Example(
            "Steps that are inherited",
            "Every circle is the size of somebody's steps, and it is passed on to the children. Nobody sets it. Good sizes stay because their owners do.",
            "adapting",
            {"ground": "ditch"},
        ),
        Example(
            "Differences as steps",
            "Among many bowls the steps are drawn from the group itself, and most groups end in a wrong bowl: 10 of 20 arrive. JADE, which also learns how far to jump, arrives with all 20, and so does its shrinking descendant L-SHADE.",
            "differential",
            {"ground": "bowls"},
        ),
        Example(
            "Where chance is better",
            "The wide valley leads away from the deep hole. Most that learn from what they found walk into it: a genetic algorithm finds the hole with 2 of 20 seeds, pure chance with 7. No method is good on every ground.",
            "genetic",
            {"ground": "trap"},
        ),
        Example(
            "Eight numbers at once",
            "Four pairs of numbers, each in a narrow ditch. The picture shows the first pair. Now chance has no chance: it ends 5 above the lowest place, a genetic algorithm 0.4, and CMA-ES arrives with 20 of 20 seeds.",
            "matrix",
            {"ground": "ditch", "pairs": 4, "tries": 2000},
        ),
    ),
    rules=False,
)  # fmt: skip
