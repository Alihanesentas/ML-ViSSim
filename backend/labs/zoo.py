"""New names, old ideas: thirty searches named after animals and other things, beside those they are near copies of.

Every rule is that of its paper, for a ground from −2 to 2. Steps that the papers give as a number of their
own are scaled to it.
"""

import math
from types import SimpleNamespace

import numpy as np

from labs import offspring, swarms
from labs.grounds import (
    EDGE,
    GROUNDS,
    NEAR,
    OTHERS,
    SEED,
    Ground,
    Search,
    held,
    low,
    outcomes,
    power,
    ways,
)
from labs.lab import Choice, Dial, Example, Frame, Lab, Method, dots, shown

WIDE = 2 * EDGE


class Herd:
    """All that a rule may look at. `share` is the part of the tries that is used up."""

    def __init__(self, search, count):
        self.search, self.rng, self.count = search, search.rng, count
        self.size, self.memo = search.ground.size, {}
        self.here = search.anywhere(count)
        self.heights, self.before = search.ask(self.here), None

    @property
    def share(self):
        return min(self.search.tries / self.search.most, 1.0)

    @property
    def rounds(self):
        return max(self.search.most // self.count, 2)

    @property
    def best(self):
        return self.search.at

    def random(self, *more):
        """A number from 0 to 1 for everybody, or with `more` for every one of its numbers."""
        return self.rng.random((self.count, *(more or (self.size,))))

    def go(self, places):
        """All of them move there."""
        self.before = self.here if self.before is None else self.before
        self.here = held(places)
        self.heights = self.search.ask(self.here)

    def try_(self, places, who=None):
        """Only those move for whom it is lower there."""
        who = np.arange(self.count) if who is None else who
        if not len(who):
            return
        self.before = self.here if self.before is None else self.before
        places = held(places)
        tall = self.search.ask(places)
        won = tall < self.heights[who]
        self.here = self.here.copy()
        self.here[who[won]], self.heights[who[won]] = places[won], tall[won]

    def keep(self, places, tall, count=None):
        """The lowest of all these stay."""
        order = np.argsort(tall, kind="stable")[: count or self.count]
        self.here, self.heights = places[order], tall[order]

    def others(self, how=1):
        """Somebody else for everybody, `how` times, and never the same one twice."""
        order = np.argsort(self.random(self.count) + 9 * np.eye(self.count), axis=1)
        return [self.here[order[:, k]] for k in range(how)]


def flight(rng, shape, power_=1.5):
    """Lévy flight after Mantegna: mostly short steps, and now and then a very long one."""
    top = math.gamma(1 + power_) * math.sin(math.pi * power_ / 2)
    under = math.gamma((1 + power_) / 2) * power_ * 2 ** ((power_ - 1) / 2)
    width = (top / under) ** (1 / power_)
    return rng.normal(0, width, shape) / np.abs(rng.normal(size=shape)) ** (1 / power_)


def drawn(rng, weights, count):
    """`count` numbers, each with a chance as large as its weight."""
    total = np.cumsum(weights)
    return np.minimum(np.searchsorted(total, rng.random(count) * total[-1]), len(weights) - 1)


def fit(heights):
    """From 0 for the highest to 1 for the lowest."""
    return (heights.max() - heights) / max(float(np.ptp(heights)), 1e-300)


# ---- Those that are close to a particle swarm


def fireflies(w):
    """Yang 2009."""
    here, r = w.here.copy(), 0.4 * 0.97 ** (w.share * w.rounds)
    for j in np.argsort(-w.heights):
        dark = np.flatnonzero(w.heights > w.heights[j])
        gap = here[j] - here[dark]
        pull = np.exp(-(gap**2).sum(axis=1, keepdims=True) / w.size)
        here[dark] += pull * gap + r * (w.rng.random(gap.shape) - 0.5)
    brightest = np.argmin(w.heights)
    here[brightest] += r * (w.rng.random(w.size) - 0.5)
    w.go(here)


def bats(w):
    """Yang 2010."""
    m = w.memo
    m.setdefault("speed", np.zeros_like(w.here))
    loud, k = m.setdefault("loud", np.ones(w.count)), m.setdefault("k", 0)
    m["speed"] = m["speed"] + (w.here - w.best) * 2 * w.random(1)
    places = w.here + m["speed"]
    near = w.random(1)[:, 0] > 0.5 * (1 - math.exp(-0.9 * k))
    places[near] = w.best + 0.1 * loud.mean() * w.rng.uniform(-1, 1, (near.sum(), w.size))
    places = held(places)
    tall = w.search.ask(places)
    takes = (tall <= w.heights) & (w.random(1)[:, 0] < loud)
    w.here = np.where(takes[:, None], places, w.here)
    w.heights = np.where(takes, tall, w.heights)
    m["loud"], m["k"] = np.where(takes, 0.9 * loud, loud), k + 1


def _leaders(w, count):
    """The best places anybody has ever been at."""
    places = np.concatenate([w.memo.get("lead", w.here[:0]), w.here])
    tall = np.concatenate([w.memo.get("tall", w.heights[:0]), w.heights])
    order = np.argsort(tall, kind="stable")[:count]
    w.memo["lead"], w.memo["tall"] = places[order], tall[order]
    return w.memo["lead"]


def wolves(w):
    """Mirjalili and others 2014."""
    a, goes = 2 * (1 - w.share), 0
    for leader in _leaders(w, 3):
        away = np.abs(2 * w.random() * leader - w.here)
        goes = goes + leader - (2 * a * w.random() - a) * away
    w.go(goes / 3)


def whales(w):
    """Mirjalili and Lewis 2016."""
    a = 2 * (1 - w.share)
    pull, more = 2 * a * w.random(1) - a, 2 * w.random(1)
    turn = (-2 - w.share) * w.random(1) + 1
    prey = np.where(np.abs(pull) < 1, w.best, w.here[w.rng.integers(w.count, size=w.count)])
    straight = prey - pull * np.abs(more * prey - w.here)
    spiral = np.abs(w.best - w.here) * np.exp(turn) * np.cos(2 * np.pi * turn) + w.best
    w.go(np.where(w.random(1) < 0.5, straight, spiral))


def moths(w):
    """Mirjalili 2015."""
    flames = _leaders(w, w.count)
    left = max(round(w.count - w.share * (w.count - 1)), 1)
    flame = flames[np.minimum(np.arange(w.count), left - 1)]
    turn = (-2 - w.share) * w.random() + 1
    w.go(np.abs(flame - w.here) * np.exp(turn) * np.cos(2 * np.pi * turn) + flame)


def salps(w):
    """Mirjalili and others 2017, with half of them as leaders, as in their program."""
    reach = 2 * math.exp(-((4 * w.share) ** 2))
    here, half = w.here.copy(), w.count // 2
    jump = reach * (WIDE * w.random() - EDGE)
    here[:half] = (w.best + np.where(w.random() < 0.5, jump, -jump))[:half]
    for k in range(half, w.count):
        here[k] = (here[k] + here[k - 1]) / 2
    w.go(here)


def waves(w):
    """Sine cosine algorithm, Mirjalili 2016."""
    turn = 2 * np.pi * w.random()
    wave = np.where(w.random() < 0.5, np.sin(turn), np.cos(turn))
    w.go(w.here + 2 * (1 - w.share) * wave * np.abs(2 * w.random() * w.best - w.here))


def hawks(w):
    """Harris hawks, Heidari and others 2019."""
    here, prey, middle = w.here, w.best.copy(), w.here.mean(axis=0)
    force = 2 * (1 - w.share) * w.rng.uniform(-1, 1, (w.count, 1))
    strong, dive = np.abs(force) >= 0.5, w.random(1) < 0.5
    jump = 2 * (1 - w.random(1))
    # Nobody has seen the prey yet.
    one = w.here[w.rng.integers(w.count, size=w.count)]
    looks = np.where(
        w.random(1) >= 0.5,
        one - w.random(1) * np.abs(one - 2 * w.random(1) * here),
        prey - middle - w.random(1) * (WIDE * w.random(1) - EDGE),
    )
    rounds_up = np.where(
        strong,
        prey - here - force * np.abs(jump * prey - here),
        prey - force * np.abs(prey - here),
    )
    far = np.abs(force) >= 1
    w_here, heights = w.here.copy(), w.heights.copy()
    still = np.flatnonzero((far | ~dive)[:, 0])
    if len(still):
        w_here[still] = held(np.where(far, looks, rounds_up))[still]
        heights[still] = w.search.ask(w_here[still])
    dives = np.flatnonzero((~far & dive)[:, 0])
    if len(dives):
        first = held(prey - force * np.abs(jump * prey - np.where(strong, here, middle)))
        tall = w.search.ask(first[dives])
        won = tall < heights[dives]
        w_here[dives[won]], heights[dives[won]] = first[dives[won]], tall[won]
        rest = dives[~won]
        if len(rest):
            leap = 0.01 * w.rng.random((len(rest), w.size)) * flight(w.rng, (len(rest), w.size))
            second = held(first[rest] + leap)
            tall = w.search.ask(second)
            won = tall < heights[rest]
            w_here[rest[won]], heights[rest[won]] = second[won], tall[won]
    w.here, w.heights = w_here, heights


def masses(w):
    """Gravitational search, Rashedi and others 2009."""
    m = w.memo
    weight = fit(w.heights) + 1e-12
    weight = weight / weight.sum()
    pulls = max(round(w.count * (1 - 0.98 * w.share)), 1)
    heavy = np.argsort(-weight, kind="stable")[:pulls]
    gap = w.here[heavy][None] - w.here[:, None]
    far = np.linalg.norm(gap, axis=2, keepdims=True)
    # The ground is fifty times smaller than that of the paper, so 100 becomes 2.
    strength = 2 * math.exp(-20 * w.share)
    push = (
        w.rng.random(gap.shape) * strength * weight[heavy][None, :, None] * gap / (far + 1e-12)
    ).sum(axis=1)
    m["speed"] = w.random() * m.get("speed", 0) + push
    w.go(w.here + m["speed"])


def _tied(w):
    """How strongly two of them pull each other, after their distance."""
    gap = w.here[None] - w.here[:, None]
    return gap, np.linalg.norm(gap, axis=2, keepdims=True) + 1e-12


def grasshoppers(w):
    """Saremi, Mirjalili and Lewis 2017."""
    c = 1 - w.share * (1 - 0.00001)
    gap, far = _tied(w)
    # They bring every distance to between 2 and 4 first.
    span = 2 + np.mod(far, 2)
    social = 0.5 * np.exp(-span / 1.5) - np.exp(-span)
    w.go(c * (c * WIDE / 2 * social * gap / far).sum(axis=1) + w.best)


def dragonflies(w):
    """Mirjalili 2016."""
    m, rng = w.memo, w.rng
    speed = m.get("speed", np.zeros_like(w.here))
    calm = max(0.1 - 0.2 * w.share, 0)
    apart, along, together = (2 * rng.random() * calm for _ in range(3))
    food, enemy, inertia = 2 * rng.random(), calm, 0.9 - 0.5 * w.share
    gap, far = _tied(w)
    sight = WIDE / 4 + WIDE * 2 * w.share
    seen = (np.abs(gap) <= sight).all(axis=2) & ~np.eye(w.count, dtype=bool)
    many = seen.sum(axis=1, keepdims=True)
    near = seen[..., None]
    worst = w.here[np.argmax(w.heights)]
    some = np.maximum(many, 1)
    push = (
        apart * -(gap * near).sum(axis=1)
        + along * np.where(many > 0, (speed[None] * near).sum(axis=1) / some, speed)
        + together * np.where(many > 0, (gap * near).sum(axis=1) / some, 0)
        + food
        * np.where(
            (np.abs(w.best - w.here) <= sight).all(axis=1, keepdims=True), w.best - w.here, 0
        )
        + enemy
        * np.where((np.abs(worst - w.here) <= sight).all(axis=1, keepdims=True), worst + w.here, 0)
    )
    speed = np.clip(push + inertia * speed, -WIDE / 10, WIDE / 10)
    alone = many == 0
    goes = np.where(alone, w.here + 0.01 * flight(rng, w.here.shape) * w.here, w.here + speed)
    m["speed"] = np.where(alone, 0, speed)
    w.go(goes)


def arithmetic(w):
    """Arithmetic optimization, Abualigah and others 2021."""
    turn = 0.2 + 0.8 * w.share
    grow = 1 - w.share ** (1 / 5)
    step = WIDE * 0.499 - EDGE
    divides = w.best / (grow + 1e-12) * step
    times = w.best * grow * step
    coin, looks = w.random() > 0.5, w.random() > turn
    w.go(
        np.where(
            looks,
            np.where(coin, divides, times),
            np.where(coin, w.best - grow * step, w.best + grow * step),
        )
    )


def slime(w):
    """Slime mould algorithm, Li and others 2020."""
    order = np.argsort(w.heights, kind="stable")
    span = w.heights[order[-1]] - w.heights[order[0]] + 1e-300
    grows = np.log10((w.heights[order] - w.heights[order[0]]) / span + 1)[:, None]
    weight, half = np.ones_like(w.here), w.count // 2
    r = w.random()
    weight[order[:half]] = (1 + r * grows)[:half]
    weight[order[half:]] = (1 - r * grows)[half:]
    left = 1 - w.share
    b = math.atanh(min(left, 1 - 1e-9))
    swings, shrinks = w.rng.uniform(-b, b, w.here.shape), w.rng.uniform(-left, left, w.here.shape)
    chance = np.tanh(np.abs(w.heights - w.search.best))[:, None]
    one, other = w.here[w.rng.integers(w.count, size=(2, w.count))]
    goes = np.where(
        w.random(1) < chance, w.best + swings * (weight * one - other), shrinks * w.here
    )
    lost = w.random(1) < 0.03
    w.go(np.where(lost, w.rng.uniform(-EDGE, EDGE, w.here.shape), goes))


def balance(w):
    """Equilibrium optimizer, Faramarzi and others 2020."""
    pool = _leaders(w, 4)
    pool = np.concatenate([pool, pool.mean(axis=0, keepdims=True)])
    goal = pool[w.rng.integers(len(pool), size=w.count)]
    time = (1 - w.share) ** w.share
    fades = w.random() + 1e-12
    change = 2 * np.sign(w.random() - 0.5) * (np.exp(-fades * time) - 1)
    rate = np.where(w.random(1) >= 0.5, 0.5 * w.random(1), 0) * (goal - fades * w.here) * change
    w.try_(goal + (w.here - goal) * change + rate / fades * (1 - change))


def predators(w):
    """Marine predators, Faramarzi and others 2020."""
    top, here, t = w.best, w.here, w.share
    slows = (1 - t) ** (2 * t)
    brown, jumps = w.rng.normal(size=here.shape), 0.05 * flight(w.rng, here.shape)
    quick = here + 0.5 * w.random() * brown * (top - brown * here)
    first = np.arange(w.count)[:, None] < w.count // 2
    if t < 1 / 3:
        goes = quick
    elif t < 2 / 3:
        goes = np.where(
            first,
            here + 0.5 * w.random() * jumps * (top - jumps * here),
            top + 0.5 * slows * brown * (brown * top - here),
        )
    else:
        goes = top + 0.5 * slows * jumps * (jumps * top - here)
    w.try_(goes)
    one, other = w.others(2)
    if w.rng.random() < 0.2:
        away = slows * w.rng.uniform(-EDGE, EDGE, here.shape) * (w.random() < 0.2)
        w.try_(w.here + away)
    else:
        r = w.rng.random()
        w.try_(w.here + (0.2 * (1 - r) + r) * (one - other))


def sparrows(w):
    """Sparrow search, Xue and Shen 2020."""
    rng, count = w.rng, w.count
    order = np.argsort(w.heights, kind="stable")
    here, heights = w.here[order], w.heights[order]
    worst, finds = here[-1].copy(), max(count // 5, 1)
    goes = here.copy()
    if rng.random() < 0.8:
        rank = np.arange(1, finds + 1)[:, None]
        goes[:finds] *= np.exp(-rank / (rng.random((finds, 1)) * w.rounds + 1e-12))
    else:
        goes[:finds] += rng.normal(size=(finds, 1))
    lead, rank = goes[0], np.arange(finds + 1, count + 1)[:, None]
    signs = rng.choice([-1.0, 1.0], (count - finds, w.size))
    # The paper divides by the matrix A Aᵀ, which is only the number of numbers.
    step = (np.abs(here[finds:] - lead) * signs).sum(axis=1, keepdims=True) / w.size
    goes[finds:] = np.where(
        rank > count / 2,
        rng.normal(size=(count - finds, 1))
        * np.exp(np.clip((worst - here[finds:]) / rank**2, -50, 50)),
        lead + step,
    )
    for k in rng.choice(count, max(count // 10, 1), replace=False):
        if heights[k] > w.search.best:
            goes[k] = w.best + rng.normal(size=w.size) * np.abs(goes[k] - w.best)
        else:
            gap = np.abs(goes[k] - worst) / (heights[k] - heights[-1] + 1e-50)
            goes[k] = goes[k] + rng.uniform(-1, 1) * np.clip(gap, -WIDE, WIDE)
    w.here, w.heights = here, heights
    w.try_(goes)


def butterflies(w):
    """Butterfly optimization, Arora and Singh 2019."""
    sense = w.memo.setdefault("sense", 0.01)
    smell = sense * (w.heights[:, None] + 1e-300) ** (0.1 + 0.2 * w.share)
    one, other = w.others(2)
    r = w.random(1) ** 2
    to_best = w.here + (r * w.best - w.here) * smell
    w.try_(np.where(w.random(1) < 0.8, to_best, w.here + (r * one - other) * smell))
    w.memo["sense"] = sense + 0.025 / (sense * w.rounds)


# ---- Those that are close to evolution


def harmony(w):
    """Geem and others 2001: one new tune at a time. A round is as many as there are in the memory."""
    w.here, shape, line = w.here.copy(), w.here.shape, np.arange(w.size)
    shifts = 0.01 * WIDE * w.rng.uniform(-1, 1, shape) * (w.random() < 0.3)
    fresh, frees = w.rng.uniform(-EDGE, EDGE, shape), w.random() >= 0.9
    sources = w.rng.integers(w.count, size=shape)
    for source, shift, new, free in zip(sources, shifts, fresh, frees, strict=True):
        tune = np.where(free, new, held(w.here[source, line] + shift))
        tall, worst = w.search.ask(tune[None])[0], w.heights.argmax()
        if tall < w.heights[worst]:
            w.here[worst], w.heights[worst] = tune, tall


def cuckoos(w):
    """Yang and Deb 2009, as in their program."""
    step = 0.01 * flight(w.rng, w.here.shape) * (w.here - w.best)
    w.try_(w.here + step * w.rng.normal(size=w.here.shape))
    one, other = (w.here[w.rng.permutation(w.count)] for _ in range(2))
    w.try_(w.here + w.rng.random() * (one - other) * (w.random() > 0.25))


def antlions(w):
    """Mirjalili 2015."""
    t, steps = w.share, min(w.rounds, 60)
    k = min(int(t * steps), steps - 1)
    ratio = 1.0
    for since, by in ((0.1, 2), (0.5, 3), (0.75, 4), (0.9, 5), (0.95, 6)):
        if t > since:
            ratio = 10**by * t
    traps = w.here[drawn(w.rng, fit(w.heights) + 1e-12, w.count)]
    goes = 0
    for trap in (traps, np.broadcast_to(w.best, w.here.shape)):
        # A walk of heads and tails, squeezed into a box around the trap.
        sides = np.where(w.random(1) < 0.5, 1, -1) * EDGE / ratio
        under, over = trap - np.abs(sides), trap + np.abs(sides)
        walk = np.cumsum(np.where(w.random(w.size, steps) > 0.5, 1.0, -1.0), axis=2)
        a, b = walk.min(axis=2), walk.max(axis=2)
        goes = goes + under + (walk[..., k] - a) * (over - under) / np.maximum(b - a, 1e-12)
    ants = held(goes / 2)
    w.keep(np.concatenate([w.here, ants]), np.concatenate([w.heights, w.search.ask(ants)]))


def lessons(w):
    """Teaching and learning, Rao and others 2011."""
    factor = w.rng.integers(1, 3, (w.count, 1))
    w.try_(w.here + w.random() * (w.best - factor * w.here.mean(axis=0)))
    who = (np.arange(w.count) + w.rng.integers(1, w.count, w.count)) % w.count
    sign = np.where(w.heights < w.heights[who], 1, -1)[:, None]
    w.try_(w.here + sign * w.random() * (w.here - w.here[who]))


def lands(w):
    """Biogeography, Simon 2008: good islands send, bad ones receive."""
    order = np.argsort(w.heights, kind="stable")
    here, heights = w.here[order], w.heights[order]
    sends = (w.count - np.arange(w.count)) / (w.count + 1)
    source = drawn(w.rng, sends, w.here.shape)
    born = np.where(w.random() < (1 - sends)[:, None], here[source, np.arange(w.size)], here)
    born = np.where(w.random() < 0.05, w.rng.uniform(-EDGE, EDGE, born.shape), born)
    tall = w.search.ask(born)
    # The two best of the old ones stay.
    w.keep(np.concatenate([here[:2], born]), np.concatenate([heights[:2], tall]))


def jaya(w):
    """Rao 2016."""
    size, worst = np.abs(w.here), w.here[np.argmax(w.heights)]
    w.try_(w.here + w.random() * (w.best - size) - w.random() * (worst - size))


def pollen(w):
    """Flower pollination, Yang 2012."""
    one, other = w.others(2)
    far = w.here + 0.1 * flight(w.rng, w.here.shape) * (w.best - w.here)
    w.try_(np.where(w.random(1) < 0.8, far, w.here + w.random(1) * (one - other)))


def hole(w):
    """Black hole, Hatamlou 2013."""
    k = np.argmin(w.heights)
    centre = w.here[k].copy()
    goes = w.here + w.random() * (centre - w.here)
    goes[k] = centre
    w.go(goes)
    # Whoever is lower now is the black hole from here on.
    k = np.argmin(w.heights)
    centre, tall = w.here[k].copy(), w.heights[k]
    size = tall / max(w.heights.sum(), 1e-300)
    eaten = np.linalg.norm(w.here - centre, axis=1) < size
    eaten[k] = False
    if eaten.any():
        w.here[eaten] = w.search.anywhere(int(eaten.sum()))
        w.heights[eaten] = w.search.ask(w.here[eaten])


def weeds(w):
    """Invasive weeds, Mehrabian and Lucas 2006."""
    seeds = np.floor(5 * fit(w.heights)).astype(int)
    width = (1 - w.share) ** 3 * (0.5 - 0.0005) + 0.0005
    born = np.repeat(w.here, seeds, axis=0)
    born = held(born + width * w.rng.normal(size=born.shape))
    w.keep(np.concatenate([w.here, born]), np.concatenate([w.heights, w.search.ask(born)]))


def empires(w):
    """Imperialist competition, Atashpaz-Gargari and Lucas 2007."""
    m, rng = w.memo, w.rng
    if "rules" not in m:
        order = np.argsort(w.heights, kind="stable")
        w.here, w.heights = w.here[order], w.heights[order]
        m["rules"] = list(range(max(w.count // 5, 2)))
        might = w.heights[m["rules"]].max() * 1.3 - w.heights[m["rules"]]
        m["of"] = drawn(rng, might + 1e-12, w.count)
        m["of"][m["rules"]] = m["rules"]
    of, rules = m["of"], m["rules"]
    here = w.here.copy()
    folk = np.flatnonzero(of != np.arange(w.count))
    here[folk] += 2 * rng.random((len(folk), w.size)) * (here[of[folk]] - here[folk])
    # A revolution throws a colony anywhere.
    rises = folk[rng.random(len(folk)) < 0.1]
    here[rises] = w.search.anywhere(len(rises))
    here = held(here)
    heights = w.heights.copy()
    if len(folk):
        heights[folk] = w.search.ask(here[folk])
    else:
        w.search.tries += 1
    for ruler in list(rules):
        own = np.flatnonzero(of == ruler)
        first = own[np.argmin(heights[own])]
        if first != ruler:
            here[[ruler, first]], heights[[ruler, first]] = (
                here[[first, ruler]],
                heights[[first, ruler]],
            )
    if len(rules) > 1:
        cost = [heights[r] + 0.1 * heights[of == r].mean() for r in rules]
        weak = rules[int(np.argmax(cost))]
        own = np.flatnonzero(of == weak)
        loses = own[np.argmax(heights[own])]
        might = max(cost) - np.array(cost)
        wins = rules[int(np.argmax(might / max(might.sum(), 1e-300) - rng.random(len(rules))))]
        if wins != weak:
            of[loses] = wins
            if loses == weak:
                # Its last land: the empire is gone.
                rules.remove(weak)
    w.here, w.heights = here, heights


def cats(w):
    """Cat swarm, Chu and Tsai 2006: most look around, few run."""
    rng, m = w.rng, w.memo
    speed = m.setdefault("speed", rng.uniform(-0.4, 0.4, w.here.shape))
    runs = np.zeros(w.count, dtype=bool)
    runs[rng.choice(w.count, max(round(0.1 * w.count), 1), replace=False)] = True
    here, heights = w.here.copy(), w.heights.copy()
    speed[runs] = np.clip(
        speed[runs] + 2 * rng.random((runs.sum(), w.size)) * (w.best - here[runs]), -0.8, 0.8
    )
    here[runs] = held(here[runs] + speed[runs])
    rest = np.flatnonzero(~runs)
    looks = np.repeat(here[rest][:, None], 4, axis=1)
    change = 1 + 0.2 * rng.choice([-1.0, 1.0], looks.shape)
    looks = held(np.where(rng.random(looks.shape) < 0.8, looks * change, looks))
    heights[runs] = w.search.ask(here[runs])
    tall = w.search.ask(looks.reshape(-1, w.size)).reshape(len(rest), 4)
    all_, talls = (
        np.concatenate([looks, here[rest][:, None]], axis=1),
        np.column_stack([tall, heights[rest]]),
    )
    span = np.ptp(talls, axis=1, keepdims=True)
    chance = np.where(
        span > 0, (talls.max(axis=1, keepdims=True) - talls) / np.maximum(span, 1e-300), 1
    )
    pick = [drawn(rng, one, 1)[0] for one in chance]
    rows = np.arange(len(rest))
    here[rest], heights[rest] = all_[rows, pick], talls[rows, pick]
    w.here, w.heights = here, heights


def universes(w):
    """Multi-verse, Mirjalili and others 2016."""
    worm, far = 0.2 + 0.8 * w.share, 1 - w.share ** (1 / 6)
    order = np.argsort(w.heights, kind="stable")
    here, heights = w.here[order], w.heights[order]
    norm = heights / max(float(np.linalg.norm(heights)), 1e-300)
    source = drawn(w.rng, fit(heights) + 1e-12, here.shape)
    goes = np.where(w.random() < norm[:, None], here[source, np.arange(w.size)], here)
    jump = far * (WIDE * w.random() - EDGE)
    near = np.where(w.random() < 0.5, w.best + jump, w.best - jump)
    goes = np.where(w.random() < worm, near, goes)
    goes[0] = here[0]
    w.here = here
    w.go(goes)


def fireworks(w):
    """Tan and Zhu 2010: good ones make many sparks close by, bad ones few far away."""
    rng = w.rng
    good = w.heights.max() - w.heights + 1e-12
    sparks = np.clip(np.round(3 * w.count * good / good.sum()), 1, w.count).astype(int)
    bad = w.heights - w.heights.min() + 1e-12
    reach = np.repeat(1.6 * bad / bad.sum(), sparks)[:, None]
    home = np.repeat(w.here, sparks, axis=0)
    # About half of the numbers get the same push.
    push = reach * rng.uniform(-1, 1, (len(home), 1)) * (rng.random(home.shape) < 0.5)
    few = w.here[rng.integers(w.count, size=max(w.count // 4, 1))]
    blown = few * np.where(rng.random(few.shape) < 0.5, rng.normal(1, 1, (len(few), 1)), 1)
    born = np.concatenate([home + push, blown])
    out = np.abs(born) > EDGE
    born = np.where(out, -EDGE + np.mod(np.abs(born), WIDE), born)
    places = np.concatenate([w.here, born])
    tall = np.concatenate([w.heights, w.search.ask(born)])
    # The best stays, and of the others rather those that stand alone.
    crowd = np.linalg.norm(places[:, None] - places[None], axis=2).sum(axis=1)
    first = np.argmin(tall)
    crowd[first] = 0
    rest = rng.choice(len(places), w.count - 1, replace=False, p=crowd / crowd.sum())
    stay = np.concatenate([[first], rest])
    w.here, w.heights = places[stay], tall[stay]


def storm(w):
    """Brain storm, Shi 2011: ideas in five groups."""
    rng, groups = w.rng, 5
    centre = w.here[rng.choice(w.count, groups, replace=False)]
    for _ in range(5):
        of = np.linalg.norm(w.here[:, None] - centre[None], axis=2).argmin(axis=1)
        centre = np.array(
            [w.here[of == g].mean(axis=0) if (of == g).any() else centre[g] for g in range(groups)]
        )
    members = [np.flatnonzero(of == g) for g in range(groups) if (of == g).any()]
    best = [own[np.argmin(w.heights[own])] for own in members]
    weights = np.array([len(own) for own in members], dtype=float)

    def ideas(share):
        """One of a group each, and rather its best one the larger `share` is."""
        group = drawn(rng, weights, w.count)
        any_ = [
            members[g][int(r * len(members[g]))]
            for g, r in zip(group, w.random(1)[:, 0], strict=True)
        ]
        return w.here[np.where(w.random(1)[:, 0] < share, np.array(best)[group], any_)]

    mix = w.random(1)
    two = mix * ideas(0.5) + (1 - mix) * ideas(0.5)
    born = np.where((w.random(1) < 0.8) | (len(members) < 2), ideas(0.4), two)
    width = 1 / (1 + math.exp(-(0.5 - w.share) * w.rounds / 20))
    w.try_(born + 0.2 * WIDE / 2 * width * w.random(1) * rng.normal(size=born.shape))


def elephants(w):
    """Elephant herding, Wang and others 2015."""
    order = np.argsort(w.heights, kind="stable")
    here, heights = w.here[order], w.heights[order]
    goes, clans = here.copy(), 5
    for clan in range(clans):
        # Dealt out like cards, so that every clan has good and bad ones.
        own = np.arange(clan, w.count, clans)
        goes[own] = here[own] + 0.5 * w.rng.random((len(own), w.size)) * (here[own[0]] - here[own])
        goes[own[0]] = 0.1 * here[own].mean(axis=0)
        if len(own) > 1:
            goes[own[-1]] = w.rng.uniform(-EDGE, EDGE, w.size)
    w.go(goes)
    # The two worst are replaced by the two best of before.
    places = np.concatenate([here[:2], w.here])
    w.keep(places, np.concatenate([heights[:2], w.heights]))


# ---- What is shown


def _known(ways_, lab, way):
    """One of the other labs, with its usual settings."""
    usual = {one.name: one.value for one in lab.methods[way].settings if isinstance(one, Dial)}
    usual |= {
        one.name: next(iter(one.options))
        for one in lab.methods[way].settings
        if isinstance(one, Choice)
    }
    return lambda search, s: ways_[way](
        search, SimpleNamespace(**{**usual, "members": s.members, "tries": s.tries})
    )


KNOWN = {
    "flock": _known(swarms.WAYS, swarms.SWARMS, "flock"),
    "genetic": _known(offspring.WAYS, offspring.OFFSPRING, "genetic"),
    "differential": _known(offspring.WAYS, offspring.OFFSPRING, "differential"),
    "chance": _known(swarms.WAYS, swarms.SWARMS, "chance"),
}
SWARM, EVOLUTION, OWN = "Particle swarm", "Evolution strategy", "None that is close"
# The rule, its name, what it is close to, what is to be said about it, and whether everybody keeps its
# place in the list, so that a line may lead from where it was.
RULES = {
    "harmony": (harmony, "Harmony search (2001)", EVOLUTION, "Every number of a new tune comes from somebody in the memory, or is new, and the worst tune is forgotten. An evolution strategy that has one child at a time.", False),
    "fireflies": (fireflies, "Firefly algorithm (2009)", SWARM, "Everyone flies to all who are brighter, less to those far away, and trembles. A particle swarm that hears from many.", True),
    "bats": (bats, "Bat algorithm (2010)", SWARM, "A simplified particle swarm that takes a new place only sometimes, like cooling metal. The paper has the sign of the speed the other way round, and so has this one.", True),
    "cuckoos": (cuckoos, "Cuckoo search (2009)", EVOLUTION, "Short steps with a very long one now and then, and then steps made of the difference of two others, as in differential evolution.", True),
    "wolves": (wolves, "Grey wolf optimizer (2014)", SWARM, "Three leaders instead of one. Everyone jumps around the middle of them, closer and closer.", True),
    "whales": (whales, "Whale optimization (2016)", SWARM, "Half of the time as the grey wolf, but with one leader, half of the time in a spiral as the moths.", True),
    "moths": (moths, "Moth-flame optimization (2015)", SWARM, "Everyone circles around one of the best places so far, and there are fewer and fewer of these.", True),
    "antlions": (antlions, "Ant lion optimizer (2015)", EVOLUTION, "Children are thrown around a good parent and around the best one, and the best of old and young stay. The dice are only thrown in a roundabout way.", False),
    "salps": (salps, "Salp swarm (2017)", SWARM, "Half of them jump around the best place, and the others follow the one in front of them.", True),
    "waves": (waves, "Sine cosine algorithm (2016)", SWARM, "Steps around the best place whose length is that of a sine. Any other random number would do.", True),
    "hawks": (hawks, "Harris hawks (2019)", SWARM, "Six kinds of attack on the best place, chosen by chance, most of them like those of the wolves and whales.", True),
    "masses": (masses, "Gravitational search (2009)", SWARM, "Good places are heavy and pull. But the pull does not get weaker with distance, so it is not gravity.", True),
    "lessons": (lessons, "Teaching and learning (2011)", "Differential evolution", "First all move by the difference between the best one and the middle, then by the difference to somebody else.", True),
    "lands": (lands, "Biogeography (2008)", "Genetic algorithm", "Islands with a bad climate take over species of good ones, number by number. A genetic algorithm with many parents for one child.", False),
    "jaya": (jaya, "Jaya (2016)", "Differential evolution", "Towards the best one and away from the worst. There is nothing to set.", True),
    "pollen": (pollen, "Flower pollination (2012)", "Differential evolution", "The cuckoos once more: long flights to the best one, or a step made of the difference of two others.", True),
    "hole": (hole, "Black hole (2013)", SWARM, "All fall towards the best one, and who comes too close is born anew somewhere else. A particle swarm without memory and speed.", True),
    "weeds": (weeds, "Invasive weeds (2006)", EVOLUTION, "Good plants have more seeds, they fall closer and closer, and only the best stay.", False),
    "empires": (empires, "Imperialist competition (2007)", SWARM, "Every colony moves towards the ruler of its empire. Weak empires lose their colonies until one is left.", True),
    "cats": (cats, "Cat swarm (2006)", SWARM, "One in ten runs as a particle does. The others stay, look at four places nearby and go to one of them.", True),
    "universes": (universes, "Multi-verse optimizer (2016)", "Genetic algorithm", "Numbers wander from good ones to bad ones, and some are replaced by one near the best place.", True),
    "fireworks": (fireworks, "Fireworks algorithm (2010)", EVOLUTION, "Good ones make many sparks nearby, bad ones few far away. Some sparks are multiplied by a random number, and that pulls them to the middle.", False),
    "storm": (storm, "Brain storm (2011)", EVOLUTION, "Ideas are put into five groups. A new one is an old one, or a mix of two, with some noise.", True),
    "dragonflies": (dragonflies, "Dragonfly algorithm (2016)", SWARM, "The three rules for a flock of birds, and two more: to the food, and away from the enemy.", True),
    "grasshoppers": (grasshoppers, "Grasshopper optimization (2017)", SWARM, "They push each other away when close and pull when far, all around the best place, in a space that shrinks.", True),
    "slime": (slime, "Slime mould algorithm (2020)", SWARM, "Has little in common with the slime mould that finds short ways. Around the best place, or times a number that shrinks to zero.", True),
    "arithmetic": (arithmetic, "Arithmetic optimization (2021)", OWN, "The best place is multiplied, divided, or a little is added. With a ground as wide on both sides, that little is nearly nothing, and what is multiplied by nothing is the middle.", True),
    "balance": (balance, "Equilibrium optimizer (2020)", SWARM, "Everyone moves towards one of the four best or their middle.", True),
    "predators": (predators, "Marine predators (2020)", SWARM, "Small steps, long steps, and both again, in three acts. The places themselves are part of the length of a step.", True),
    "sparrows": (sparrows, "Sparrow search (2020)", OWN, "The leaders multiply their place by a number below one. That leads to the middle, whatever is there.", True),
    "butterflies": (butterflies, "Butterfly optimization (2019)", "Differential evolution", "A difference in which one side is multiplied by a random number, so it also contains the place itself.", True),
    "elephants": (elephants, "Elephant herding (2015)", SWARM, "The first of every clan goes to a tenth of its middle. That is next to the middle of the ground, wherever the clan is.", False),
}  # fmt: skip
NAMES = {
    "flock": ("Particle swarm (1995)", "For comparison: the one that most of these are close to."),
    "genetic": ("Genetic algorithm", "For comparison: parents, crossing and change, as in Generation by generation."),
    "differential": ("Differential evolution (1997)", "For comparison: steps made of the difference of two others."),
    "chance": ("Pure chance", "For comparison: new places anywhere. Whoever is worse than this has learned nothing."),
}  # fmt: skip
GOALS = {"aside": np.array([0.9, -1.1]), "middle": np.zeros(2)}


def _course(name, search, s):
    if name in KNOWN:
        yield from KNOWN[name](search, s)
    rule, *_more = RULES[name]
    herd = Herd(search, s.members)
    while True:
        before, herd.before = herd.here, None
        rule(herd)
        yield SimpleNamespace(
            before=before if herd.before is None else herd.before, after=herd.here
        )


def _made(name, s, seed, goal):
    shift = GOALS[goal] - GROUNDS[s.ground][2][0]
    rng = np.random.default_rng([seed, 2 * s.pairs, 300 + ORDER.index(name)])
    search = Search(Ground(s.ground, s.pairs, shift), rng, s.tries)
    return search, _course(name, search, s)


def ends(name, s, goal):
    return outcomes(lambda seed: _made(name, s, seed, goal), s.seed)


def _frames(name, s):
    search, course = _made(name, s, s.seed, s.goal)
    moves, history = [], []
    for move in course:
        moves.append(move)
        history.append((search.tries, search.best, search.at[:2]))
        if search.over:
            break
    if len(moves) == 1:
        moves, history = moves * 2, history * 2
    results = {goal: ends(name, s, goal) for goal in GOALS}
    ground, last = search.ground, len(moves) - 1
    sky, wanted, tails = ground.picture(), shown(last, 80), []
    near, lines_ = (
        NAMES[name][1] if name in KNOWN else RULES[name][3],
        name in RULES and RULES[name][4],
    )
    for k, move in enumerate(moves):
        if lines_ or name in ("flock", "differential"):
            before = getattr(move, "before", getattr(move, "group", None))
            tails = [*tails, ways(before, move.after, "ink", width=1.8, alpha=0.4)][-3:]
        if k not in wanted:
            continue
        tries, best, at = history[k]
        trail = [{**one, "alpha": 0.5 / (len(tails) - i)} for i, one in enumerate(tails)]
        heights = ground.heights(held(move.after))
        yield Frame(
            k,
            _say(ground, search.at, results, s.goal) if k == last else near,
            [
                *sky,
                *trail,
                dots([(0, 0)], 4, size=1.3, ring=True, alpha=0.9),
                dots(move.after[:, :2], "ink", size=1),
                dots([at], 2, size=2.1, ring=True),
            ],
            [(low(best), "above the lowest place"), (str(tries), f"places tried, round {k + 1}")],
            {
                "height (log)": {
                    "best so far": power(best),
                    "middle of the group": power(float(np.median(heights))),
                }
            },
            {
                **({"Close relative": RULES[name][2]} if name in RULES else {}),
                f"Goal in the middle, of {OTHERS} seeds": f"{results['middle'][0]} arrive",
                f"Goal elsewhere, of {OTHERS} seeds": f"{results['aside'][0]} arrive",
                "Height, goal in the middle": low(results["middle"][1]),
                "Height, goal elsewhere": low(results["aside"][1]),
            },
        )


def _say(ground, at, results, goal):
    there, elsewhere = results["middle"][0], results["aside"][0]
    if there >= elsewhere + 8:
        return "It finds the middle, not the lowest place. Move the goal, and most of its luck is gone."
    if ground.far(at) < NEAR:
        return "It has arrived, and it makes little difference to it where the goal is."
    return "It has not arrived, and it makes little difference to it where the goal is."


def _method(name):
    return lambda s: _frames(name, s)


ORDER = [*KNOWN, *RULES]
LABELS = {name: one[1] for name, one in RULES.items()} | {
    name: one[0] for name, one in NAMES.items()
}
ABOUT = {
    name: one[3] if one[2] == OWN else f"Close to: {one[2].lower()}. {one[3]}"
    for name, one in RULES.items()
} | {name: one[1] for name, one in NAMES.items()}
MEMBERS = Dial("members", "How many", 20, 10, 50, whole=True)

ZOO = Lab(
    "New names, old ideas",
    "Hundreds of searches carry the name of an animal. Most are near copies of a particle swarm or of an evolution, and many have a flaw: they are drawn to the exact middle of the ground (yellow ring), where most test problems have their lowest place. Move the goal and see who still finds it.",
    {name: Method(LABELS[name], ABOUT[name], _method(name), (MEMBERS,)) for name in [*RULES, *KNOWN]},
    (
        Choice("goal", "The lowest place is", {"aside": "away from the middle", "middle": "exactly in the middle"}),
        Choice("ground", "Ground", {name: GROUNDS[name][0] for name in ("bowls", "ditch", "valley", "trap")}),
        Dial("pairs", "Pairs of numbers", 2, 1, 5, whole=True),
        Dial("tries", "Places it may try", 1500, 100, 3000, whole=True),
        SEED,
    ),
    (
        Example(
            "Whales find the middle",
            "The lowest place lies exactly in the middle of the ground, as in most test problems of the papers. The whales are there in no time, and end closer than a millionth with most seeds. It looks like a very good method.",
            "whales",
            {"goal": "middle", "seed": 5},
        ),
        Example(
            "The same whales, the goal moved",
            "Nothing has changed but where the lowest place is. Now none of 20 seeds arrives, and they end as high as pure chance does. They had not found the goal but the middle.",
            "whales",
            {"goal": "aside"},
        ),
        Example(
            "Multiplied by nearly nothing",
            "The best place, times a number that is nearly zero, is the middle. So it hits it exactly, from the first moment on. With the goal elsewhere it ends about three times as high as pure chance.",
            "arithmetic",
            {"goal": "middle"},
        ),
        Example(
            "An old one that does not care",
            "Harmony search is the oldest of these names. It is a small evolution strategy that changes one number at a time, which suits these bowls. Wherever the goal is, most seeds arrive: 16 of 20 in the middle, 20 elsewhere. No other method here comes close.",
            "harmony",
            {"goal": "aside"},
        ),
        Example(
            "Three wolves lead",
            "Everyone jumps around the middle of the three best places. This too works better when the goal is in the middle: 4 of 20 arrive, and one when it is not.",
            "wolves",
            {"goal": "aside"},
        ),
        Example(
            "Gravity that is none",
            "Heavy bodies pull, but at any distance equally strongly. So all of them fall towards the middle of the group.",
            "masses",
            {"goal": "aside"},
        ),
        Example(
            "Fireworks",
            "Some sparks are the place of a firework times a random number. Around the middle these are small steps, and at the edge large ones. 14 of 20 arrive when the goal is in the middle, and none when it is not.",
            "fireworks",
            {"goal": "middle"},
        ),
    ),
    rules=False,
)  # fmt: skip
