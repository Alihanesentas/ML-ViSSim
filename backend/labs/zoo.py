"""New names, old ideas: thirty searches named after animals and other things, beside those they are near copies of.

Every rule is that of its paper, for a ground from −2 to 2. Steps that the papers give as a number of their
own are scaled to it.
"""

import math
from types import SimpleNamespace

import numpy as np

from core.told import about, equation, inside, largest, line
from labs import offspring, swarms
from labs.grounds import (
    EDGE,
    GROUNDS,
    NEAR,
    OTHERS,
    SEED,
    Ground,
    Search,
    by_chance,
    held,
    low,
    outcomes,
    power,
    ways,
    within_edge,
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
        self.math, self.costs = [], None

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

    def tell(self, text, value, who=None, **given):
        """The rule of this round for the first coordinate of one of them, with everything it was
        calculated from. The lead is only given by those that tell about somebody else than the first."""
        lead = f"New position of {who or 'individual 1'}, first coordinate"
        told = equation(lead, within_edge("x_new", text, float(value), **given))
        self.math.append(told | {"first": not who})

    def also(self, lead, *rows, total=None):
        self.math.insert(0, equation(lead, *rows, total=total))

    def go(self, places):
        """All of them move there."""
        self.before = self.here if self.before is None else self.before
        old, self.here = self.heights[0], held(places)
        self.heights = self.search.ask(self.here)
        self.costs = old, self.heights[0]

    def try_(self, places, who=None):
        """Only those move for whom it is lower there."""
        who = np.arange(self.count) if who is None else who
        if not len(who):
            return
        self.before = self.here if self.before is None else self.before
        places = held(places)
        tall = self.search.ask(places)
        if self.costs is None and who[0] == 0:
            self.costs = self.heights[0], tall[0]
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
        noise = w.rng.random(gap.shape)
        if len(dark):
            last = {
                "x": here[dark[0], 0],
                "d": np.linalg.norm(gap[0]),
                "y": here[j, 0],
                "u": noise[0, 0],
            }
            who = f"firefly {dark[0] + 1}, pulled by a brighter one"
        here[dark] += pull * gap + r * (noise - 0.5)
    brightest = np.argmin(w.heights)
    here[brightest] += r * (w.rng.random(w.size) - 0.5)
    x, y, d, u = last["x"], last["y"], last["d"], last["u"]
    pull = np.exp(-d * d / w.size)
    w.also("Attraction at the distance d", line("β = exp(-d^2/n)", pull, d=d, n=w.size))
    w.tell(
        "x + β*(y - x) + r*(u - 0.5)",
        x + pull * (y - x) + r * (u - 0.5),
        who,
        x=x,
        β=pull,
        y=y,
        r=r,
        u=u,
    )
    w.go(here)


def bats(w):
    """Yang 2010."""
    m = w.memo
    m.setdefault("speed", np.zeros_like(w.here))
    loud, k = m.setdefault("loud", np.ones(w.count)), m.setdefault("k", 0)
    x, g, v, u = w.here[0, 0], w.best[0], m["speed"][0, 0], w.random(1)
    m["speed"] = m["speed"] + (w.here - w.best) * 2 * u
    places = w.here + m["speed"]
    near = w.random(1)[:, 0] > 0.5 * (1 - math.exp(-0.9 * k))
    noise = w.rng.uniform(-1, 1, (near.sum(), w.size))
    places[near] = w.best + 0.1 * loud.mean() * noise
    if near[0]:
        w.tell("g + 0.1*A*e", places[0, 0], g=g, A=loud.mean(), e=noise[0, 0])
    else:
        w.tell("x + v", places[0, 0], x=x, v=m["speed"][0, 0])
    speed = line("v = v_old + (x - g)*2*u", m["speed"][0, 0], v_old=v, x=x, g=g, u=u[0, 0])
    w.also("Velocity of bat 1", speed)
    places = held(places)
    tall = w.search.ask(places)
    takes = (tall <= w.heights) & (w.random(1)[:, 0] < loud)
    w.costs = w.heights[0], tall[0]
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
    a, goes, rows, x = 2 * (1 - w.share), 0, [], w.here[0, 0]
    for k, leader in enumerate(_leaders(w, 3), 1):
        more = 2 * w.random()
        away = np.abs(more * leader - w.here)
        pull = 2 * a * w.random() - a
        goes = goes + leader - pull * away
        names = {f"g_{k}": leader[0], f"A_{k}": pull[0, 0], f"C_{k}": more[0, 0], "x": x}
        text = f"(g_{k} - A_{k}*abs(C_{k}*g_{k} - x))/3"
        rows.append(
            line(text, (leader[0] - pull[0, 0] * abs(more[0, 0] * leader[0] - x)) / 3, **names)
        )
    w.also("Wolf 1 and the three leaders, first coordinate", rows, total=("m", goes[0, 0] / 3))
    w.tell("m", goes[0, 0] / 3, "wolf 1", m=goes[0, 0] / 3)
    w.go(goes / 3)


def whales(w):
    """Mirjalili and Lewis 2016."""
    a = 2 * (1 - w.share)
    pull, more = 2 * a * w.random(1) - a, 2 * w.random(1)
    turn = (-2 - w.share) * w.random(1) + 1
    prey = np.where(np.abs(pull) < 1, w.best, w.here[w.rng.integers(w.count, size=w.count)])
    straight = prey - pull * np.abs(more * prey - w.here)
    spiral = np.abs(w.best - w.here) * np.exp(turn) * np.cos(2 * np.pi * turn) + w.best
    direct = w.random(1) < 0.5
    x, g, p, a, c, u = (
        w.here[0, 0],
        w.best[0],
        np.broadcast_to(prey, w.here.shape)[0, 0],
        pull[0, 0],
        more[0, 0],
        turn[0, 0],
    )
    if direct[0, 0]:
        w.tell("p - A*abs(C*p - x)", straight[0, 0], "whale 1", p=p, A=a, C=c, x=x)
    else:
        w.tell("abs(g - x)*exp(l)*cos(2*pi*l) + g", spiral[0, 0], "whale 1", g=g, x=x, l=u)
    w.go(np.where(direct, straight, spiral))


def moths(w):
    """Mirjalili 2015."""
    flames = _leaders(w, w.count)
    left = max(round(w.count - w.share * (w.count - 1)), 1)
    flame = flames[np.minimum(np.arange(w.count), left - 1)]
    turn = (-2 - w.share) * w.random() + 1
    goes = np.abs(flame - w.here) * np.exp(turn) * np.cos(2 * np.pi * turn) + flame
    names = {"f": flame[0, 0], "x": w.here[0, 0], "l": turn[0, 0]}
    w.tell("abs(f - x)*exp(l)*cos(2*pi*l) + f", goes[0, 0], "moth 1", **names)
    w.go(goes)


def salps(w):
    """Mirjalili and others 2017, with half of them as leaders, as in their program."""
    reach = 2 * math.exp(-((4 * w.share) ** 2))
    here, half = w.here.copy(), w.count // 2
    u = w.random()
    jump = reach * (WIDE * u - EDGE)
    side = np.where(w.random() < 0.5, 1, -1)
    here[:half] = (w.best + side * jump)[:half]
    names = {"g": w.best[0], "s": side[0, 0], "c": reach, "u": u[0, 0]}
    w.also(
        "Reach of the leaders at the share t of the run",
        line("c = 2*exp(-(4*t)^2)", reach, t=w.share),
    )
    w.tell(f"g + s*c*({WIDE:g}*u - {EDGE:g})", here[0, 0], "leader 1", **names)
    for k in range(half, w.count):
        here[k] = (here[k] + here[k - 1]) / 2
    w.go(here)


def waves(w):
    """Sine cosine algorithm, Mirjalili 2016."""
    turn = 2 * np.pi * w.random()
    wave = np.where(w.random() < 0.5, np.sin(turn), np.cos(turn))
    more = 2 * w.random()
    goes = w.here + 2 * (1 - w.share) * wave * np.abs(more * w.best - w.here)
    names = {"x": w.here[0, 0], "t": w.share, "s": wave[0, 0], "C": more[0, 0], "g": w.best[0]}
    w.tell("x + 2*(1 - t)*s*abs(C*g - x)", goes[0, 0], **names)
    w.go(goes)


def hawks(w):
    """Harris hawks, Heidari and others 2019."""
    here, prey, middle = w.here, w.best.copy(), w.here.mean(axis=0)
    force = 2 * (1 - w.share) * w.rng.uniform(-1, 1, (w.count, 1))
    strong, dive = np.abs(force) >= 0.5, w.random(1) < 0.5
    jump = 2 * (1 - w.random(1))
    # Nobody has seen the prey yet.
    one = w.here[w.rng.integers(w.count, size=w.count)]
    coin, r_1, r_2, r_3, r_4 = (w.random(1) for _ in range(5))
    looks = np.where(
        coin >= 0.5,
        one - r_1 * np.abs(one - 2 * r_2 * here),
        prey - middle - r_3 * (WIDE * r_4 - EDGE),
    )
    rounds_up = np.where(
        strong,
        prey - here - force * np.abs(jump * prey - here),
        prey - force * np.abs(prey - here),
    )
    far = np.abs(force) >= 1
    x, g, e, jumps, m = here[0, 0], prey[0], force[0, 0], jump[0, 0], middle[0]
    if far[0, 0] and coin[0, 0] >= 0.5:
        names = {"y": one[0, 0], "r": r_1[0, 0], "q": r_2[0, 0], "x": x}
        w.tell("y - r*abs(y - 2*q*x)", looks[0, 0], "hawk 1, searching", **names)
    elif far[0, 0]:
        names = {"g": g, "m": m, "r": r_3[0, 0], "q": r_4[0, 0]}
        w.tell(f"g - m - r*({WIDE:g}*q - {EDGE:g})", looks[0, 0], "hawk 1, searching", **names)
    elif dive[0, 0]:
        start = x if strong[0, 0] else m
        names = {"g": g, "E": e, "J": jumps, "y": start}
        w.tell("g - E*abs(J*g - y)", g - e * abs(jumps * g - start), "hawk 1, diving", **names)
    elif strong[0, 0]:
        w.tell(
            "g - x - E*abs(J*g - x)", rounds_up[0, 0], "hawk 1, besieging", g=g, x=x, E=e, J=jumps
        )
    else:
        w.tell("g - E*abs(g - x)", rounds_up[0, 0], "hawk 1, besieging", g=g, x=x, E=e)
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
    r = w.rng.random(gap.shape)
    pushes = r * strength * weight[heavy][None, :, None] * gap / (far + 1e-12)
    push = pushes.sum(axis=1)
    old, keeps = np.broadcast_to(m.get("speed", 0), w.here.shape)[0, 0], w.random()
    m["speed"] = keeps * m.get("speed", 0) + push
    x = w.here[0, 0]
    rows = [
        line(
            f"r_{k}*G*M_{k}*(x_{k} - x)/d_{k}",
            pushes[0, i, 0],
            **{
                f"r_{k}": r[0, i, 0],
                "G": strength,
                f"M_{k}": weight[k - 1],
                f"x_{k}": w.here[k - 1, 0],
                "x": x,
                f"d_{k}": far[0, i, 0] + 1e-12,
            },
        )
        for i, k in enumerate(heavy + 1)
    ]
    w.also(
        "Pull of the masses on individual 1", largest(rows, 5, push[0, 0]), total=("a", push[0, 0])
    )
    names = {"x": x, "q": keeps[0, 0], "v_old": old, "a": push[0, 0]}
    w.tell("x + q*v_old + a", x + m["speed"][0, 0], **names)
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
    each = c * (c * WIDE / 2 * social * gap / far)[0, :, 0]
    whole, x = each.sum(), w.here[0, 0]
    rows = []
    for k in range(1, w.count):
        names = {
            "c": c,
            f"s_{k + 1}": social[0, k, 0],
            f"x_{k + 1}": w.here[k, 0],
            "x": x,
            f"d_{k + 1}": far[0, k, 0],
        }
        text = f"{WIDE / 2:g}*c^2*s_{k + 1}*(x_{k + 1} - x)/d_{k + 1}"
        inner = line(
            f"s_{k + 1} = 0.5*exp(-q_{k + 1}/1.5) - exp(-q_{k + 1})",
            social[0, k, 0],
            **{f"q_{k + 1}": span[0, k, 0]},
        )
        rows.append(inside(line(text, each[k], **names), equation("", inner)))
    w.also(
        "Attraction and repulsion between grasshopper 1 and the others",
        largest(rows, 5, whole),
        total=("a", whole),
    )
    w.tell("a + g", whole + w.best[0], "grasshopper 1", a=whole, g=w.best[0])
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
    parts = {
        "s*S": (apart, -(gap * near).sum(axis=1)),
        "a*A": (along, np.where(many > 0, (speed[None] * near).sum(axis=1) / some, speed)),
        "c*C": (together, np.where(many > 0, (gap * near).sum(axis=1) / some, 0)),
        "f*F": (
            food,
            np.where(
                (np.abs(w.best - w.here) <= sight).all(axis=1, keepdims=True), w.best - w.here, 0
            ),
        ),
        "e*E": (
            enemy,
            np.where(
                (np.abs(worst - w.here) <= sight).all(axis=1, keepdims=True), worst + w.here, 0
            ),
        ),
    }
    push = sum(much * way for much, way in parts.values())
    rows = [
        line(text, much * way[0, 0], **dict(zip(text.split("*"), (much, way[0, 0]), strict=True)))
        for text, (much, way) in parts.items()
    ]
    rows.append(line("w*v_old", inertia * speed[0, 0], w=inertia, v_old=speed[0, 0]))
    whole = push[0, 0] + inertia * speed[0, 0]
    speed = np.clip(push + inertia * speed, -WIDE / 10, WIDE / 10)
    alone = many == 0
    long = flight(rng, w.here.shape)
    goes = np.where(alone, w.here + 0.01 * long * w.here, w.here + speed)
    if alone[0, 0]:
        w.tell(
            "x + 0.01*L*x", goes[0, 0], "dragonfly 1, a Lévy flight", x=w.here[0, 0], L=long[0, 0]
        )
    else:
        edge = f"{WIDE / 10:g}"
        w.also("Its velocity", line(f"v = max(-{edge}, min({edge}, u))", speed[0, 0], u=whole))
        lead = "Dragonfly 1: separation, alignment, cohesion, food, enemy, inertia"
        w.also(lead, rows, total=("u", whole))
        w.tell("x + v", goes[0, 0], "dragonfly 1", x=w.here[0, 0], v=speed[0, 0])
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
    g, h = w.best[0], step
    text, value, names = {
        (True, True): ("g/(P + 1e-12)*μ", divides[0], {"g": g, "P": grow, "μ": h}),
        (True, False): ("g*P*μ", times[0], {"g": g, "P": grow, "μ": h}),
        (False, True): ("g - P*μ", g - grow * h, {"g": g, "P": grow, "μ": h}),
        (False, False): ("g + P*μ", g + grow * h, {"g": g, "P": grow, "μ": h}),
    }[bool(looks[0, 0]), bool(coin[0, 0])]
    w.also(
        "Accelerator and probability at the share t of the run",
        line("A = 0.2 + 0.8*t", turn, t=w.share),
        line("P = 1 - t^(1/5)", grow, t=w.share),
    )
    w.tell(text, value, **names)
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
    pulls = w.random(1) < chance
    goes = np.where(pulls, w.best + swings * (weight * one - other), shrinks * w.here)
    lost = w.random(1) < 0.03
    goes = np.where(lost, w.rng.uniform(-EDGE, EDGE, w.here.shape), goes)
    if lost[0, 0]:
        w.math.append(
            equation(
                "Individual 1 is placed at random, first coordinate", by_chance(goes[0, 0], "x_new")
            )
        )
    elif pulls[0, 0]:
        names = {
            "g": w.best[0],
            "v": swings[0, 0],
            "W": weight[0, 0],
            "y": one[0, 0],
            "z": other[0, 0],
        }
        w.tell("g + v*(W*y - z)", goes[0, 0], **names)
    else:
        w.tell("c*x", goes[0, 0], c=shrinks[0, 0], x=w.here[0, 0])
    w.go(goes)


def balance(w):
    """Equilibrium optimizer, Faramarzi and others 2020."""
    pool = _leaders(w, 4)
    pool = np.concatenate([pool, pool.mean(axis=0, keepdims=True)])
    goal = pool[w.rng.integers(len(pool), size=w.count)]
    time = (1 - w.share) ** w.share
    fades = w.random() + 1e-12
    change = 2 * np.sign(w.random() - 0.5) * (np.exp(-fades * time) - 1)
    rate = np.where(w.random(1) >= 0.5, 0.5 * w.random(1), 0) * (goal - fades * w.here) * change
    goes = goal + (w.here - goal) * change + rate / fades * (1 - change)
    names = {
        "g": goal[0, 0],
        "x": w.here[0, 0],
        "F": change[0, 0],
        "G": rate[0, 0],
        "λ": fades[0, 0],
    }
    w.tell("g + (x - g)*F + G/λ*(1 - F)", goes[0, 0], **names)
    w.try_(goes)


def predators(w):
    """Marine predators, Faramarzi and others 2020."""
    top, here, t = w.best, w.here, w.share
    slows = (1 - t) ** (2 * t)
    brown, jumps = w.rng.normal(size=here.shape), 0.05 * flight(w.rng, here.shape)
    r = w.random()
    quick = here + 0.5 * r * brown * (top - brown * here)
    names = {"x": here[0, 0], "r": r[0, 0], "B": brown[0, 0], "g": top[0]}
    text, value = "x + 0.5*r*B*(g - B*x)", quick[0, 0]
    first = np.arange(w.count)[:, None] < w.count // 2
    if t < 1 / 3:
        goes = quick
    elif t < 2 / 3:
        r = w.random()
        goes = np.where(
            first,
            here + 0.5 * r * jumps * (top - jumps * here),
            top + 0.5 * slows * brown * (brown * top - here),
        )
        names = {"x": here[0, 0], "r": r[0, 0], "L": jumps[0, 0], "g": top[0]}
        text, value = "x + 0.5*r*L*(g - L*x)", goes[0, 0]
    else:
        goes = top + 0.5 * slows * jumps * (jumps * top - here)
        names = {"x": here[0, 0], "c": slows, "L": jumps[0, 0], "g": top[0]}
        text, value = "g + 0.5*c*L*(L*g - x)", goes[0, 0]
    w.tell(text, value, "predator 1", **names)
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
        r = rng.random((finds, 1))
        goes[:finds] *= np.exp(-rank / (r * w.rounds + 1e-12))
        told = "x*exp(-1/(r*T + 1e-12))", {"x": here[0, 0], "r": r[0, 0], "T": w.rounds}
    else:
        noise = rng.normal(size=(finds, 1))
        goes[:finds] += noise
        told = "x + z", {"x": here[0, 0], "z": noise[0, 0]}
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
            noise, y = rng.normal(size=w.size), goes[k, 0]
            goes[k] = w.best + noise * np.abs(goes[k] - w.best)
            warned = "g + z*abs(y - g)", {"g": w.best[0], "z": noise[0], "y": y}
        else:
            gap, u, y = (
                np.abs(goes[k] - worst) / (heights[k] - heights[-1] + 1e-50),
                rng.uniform(-1, 1),
                goes[k, 0],
            )
            goes[k] = goes[k] + u * np.clip(gap, -WIDE, WIDE)
            warned = f"y + u*max(-{WIDE:g}, min({WIDE:g}, h))", {"y": y, "u": u, "h": gap[0]}
        told = warned if k == 0 else told
    w.tell(told[0], goes[0, 0], "the best sparrow", **told[1])
    w.here, w.heights = here, heights
    w.try_(goes)


def butterflies(w):
    """Butterfly optimization, Arora and Singh 2019."""
    sense = w.memo.setdefault("sense", 0.01)
    smell = sense * (w.heights[:, None] + 1e-300) ** (0.1 + 0.2 * w.share)
    one, other = w.others(2)
    r = w.random(1) ** 2
    to_best = w.here + (r * w.best - w.here) * smell
    goes = np.where(best_ := w.random(1) < 0.8, to_best, w.here + (r * one - other) * smell)
    i, a, x, f = w.heights[0] + 1e-300, 0.1 + 0.2 * w.share, w.here[0, 0], smell[0, 0]
    w.also("Fragrance of butterfly 1 from its cost I", line("f = c*I^a", f, c=sense, I=i, a=a))
    if best_[0, 0]:
        w.tell("x + (r*g - x)*f", goes[0, 0], "butterfly 1", x=x, r=r[0, 0], g=w.best[0], f=f)
    else:
        names = {"x": x, "r": r[0, 0], "y": one[0, 0], "z": other[0, 0], "f": f}
        w.tell("x + (r*y - z)*f", goes[0, 0], "butterfly 1", **names)
    w.try_(goes)
    w.memo["sense"] = sense + 0.025 / (sense * w.rounds)


# ---- Those that are close to evolution


def harmony(w):
    """Geem and others 2001: one new tune at a time. A round is as many as there are in the memory."""
    w.here, shape, line = w.here.copy(), w.here.shape, np.arange(w.size)
    noise = w.rng.uniform(-1, 1, shape)
    changes = w.random() < 0.3
    shifts = 0.01 * WIDE * noise * changes
    fresh, frees = w.rng.uniform(-EDGE, EDGE, shape), w.random() >= 0.9
    sources = w.rng.integers(w.count, size=shape)
    if frees[0, 0]:
        new = by_chance(fresh[0, 0], "x_new")
        w.math.append(equation("First new solution of the round, first coordinate at random", new))
    else:
        from_, u, m = w.here[sources[0, 0], 0], noise[0, 0], float(changes[0, 0])
        who = f"the first new solution, from solution {sources[0, 0] + 1} of the memory"
        w.tell(f"x + m*{0.01 * WIDE:g}*u", from_ + shifts[0, 0], who, x=from_, m=m, u=u)
    for source, shift, new, free in zip(sources, shifts, fresh, frees, strict=True):
        tune = np.where(free, new, held(w.here[source, line] + shift))
        tall, worst = w.search.ask(tune[None])[0], w.heights.argmax()
        if tall < w.heights[worst]:
            w.here[worst], w.heights[worst] = tune, tall


def cuckoos(w):
    """Yang and Deb 2009, as in their program."""
    long = flight(w.rng, w.here.shape)
    step = 0.01 * long * (w.here - w.best)
    noise = w.rng.normal(size=w.here.shape)
    names = {"x": w.here[0, 0], "L": long[0, 0], "g": w.best[0], "z": noise[0, 0]}
    w.tell("x + 0.01*L*(x - g)*z", w.here[0, 0] + step[0, 0] * noise[0, 0], "cuckoo 1", **names)
    w.try_(w.here + step * noise)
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
    goes, rows = 0, []
    for trap in (traps, np.broadcast_to(w.best, w.here.shape)):
        # A walk of heads and tails, squeezed into a box around the trap.
        sides = np.where(w.random(1) < 0.5, 1, -1) * EDGE / ratio
        under, over = trap - np.abs(sides), trap + np.abs(sides)
        walk = np.cumsum(np.where(w.random(w.size, steps) > 0.5, 1.0, -1.0), axis=2)
        a, b = walk.min(axis=2), walk.max(axis=2)
        part = (walk[..., k] - a) * (over - under) / np.maximum(b - a, 1e-12)
        goes = goes + under + part
        i = len(rows) + 1
        names = {
            f"c_{i}": under[0, 0],
            f"d_{i}": over[0, 0],
            f"w_{i}": walk[0, 0, k],
            f"a_{i}": a[0, 0],
            f"b_{i}": max(b[0, 0], a[0, 0] + 1e-12),
        }
        rows.append(
            line(
                f"R_{i} = c_{i} + (w_{i} - a_{i})*(d_{i} - c_{i})/(b_{i} - a_{i})",
                under[0, 0] + part[0, 0],
                **names,
            )
        )
    ants = held(goes / 2)
    w.also("Random walks of ant 1 around a chosen antlion and around the best", rows)
    w.tell("(R_1 + R_2)/2", goes[0, 0] / 2, "ant 1", R_1=rows[0]["value"], R_2=rows[1]["value"])
    w.keep(np.concatenate([w.here, ants]), np.concatenate([w.heights, w.search.ask(ants)]))


def lessons(w):
    """Teaching and learning, Rao and others 2011."""
    factor = w.rng.integers(1, 3, (w.count, 1))
    r, x, m = w.random(), w.here[0, 0], w.here.mean(axis=0)[0]
    names = {"x": x, "r": r[0, 0], "g": w.best[0], "T": factor[0, 0], "m": m}
    value = x + r[0, 0] * (w.best[0] - factor[0, 0] * m)
    w.tell("x + r*(g - T*m)", value, "student 1, taught by the best", **names)
    w.try_(w.here + r * (w.best - factor * w.here.mean(axis=0)))
    who = (np.arange(w.count) + w.rng.integers(1, w.count, w.count)) % w.count
    sign = np.where(w.heights < w.heights[who], 1, -1)[:, None]
    w.try_(w.here + sign * w.random() * (w.here - w.here[who]))


def lands(w):
    """Biogeography, Simon 2008: good islands send, bad ones receive."""
    order = np.argsort(w.heights, kind="stable")
    here, heights = w.here[order], w.heights[order]
    sends = (w.count - np.arange(w.count)) / (w.count + 1)
    source = drawn(w.rng, sends, w.here.shape)
    comes = w.random() < (1 - sends)[:, None]
    born = np.where(comes, here[source, np.arange(w.size)], here)
    drawn_ = w.random() < 0.05
    born = np.where(drawn_, w.rng.uniform(-EDGE, EDGE, born.shape), born)
    # One in the middle of the list, because the best ones hardly change.
    k = int(comes[:, 0].argmax())
    how = (
        "a random value"
        if drawn_[k, 0]
        else f"from island {source[k, 0] + 1}"
        if comes[k, 0]
        else "unchanged"
    )
    share = line("λ = 1 - (n - k + 1)/(n + 1)", 1 - sends[k], n=w.count, k=k + 1)
    w.also(f"Immigration rate of island {k + 1} of the ranking", share)
    w.math.append(equation(f"Its first coordinate, {how}", line("x_new", born[k, 0])))
    tall = w.search.ask(born)
    # The two best of the old ones stay.
    w.keep(np.concatenate([here[:2], born]), np.concatenate([heights[:2], tall]))


def jaya(w):
    """Rao 2016."""
    size, worst = np.abs(w.here), w.here[np.argmax(w.heights)]
    r, q = w.random(), w.random()
    goes = w.here + r * (w.best - size) - q * (worst - size)
    names = {"x": w.here[0, 0], "r": r[0, 0], "g": w.best[0], "q": q[0, 0], "b": worst[0]}
    w.tell("x + r*(g - abs(x)) - q*(b - abs(x))", goes[0, 0], **names)
    w.try_(goes)


def pollen(w):
    """Flower pollination, Yang 2012."""
    one, other = w.others(2)
    long = flight(w.rng, w.here.shape)
    far = w.here + 0.1 * long * (w.best - w.here)
    coin, u = w.random(1) < 0.8, w.random(1)
    goes, x = np.where(coin, far, w.here + u * (one - other)), w.here[0, 0]
    if coin[0, 0]:
        w.tell("x + 0.1*L*(g - x)", goes[0, 0], "flower 1", x=x, L=long[0, 0], g=w.best[0])
    else:
        w.tell("x + u*(y - z)", goes[0, 0], "flower 1", x=x, u=u[0, 0], y=one[0, 0], z=other[0, 0])
    w.try_(goes)


def hole(w):
    """Black hole, Hatamlou 2013."""
    k = np.argmin(w.heights)
    centre = w.here[k].copy()
    r = w.random()
    goes = w.here + r * (centre - w.here)
    i = int(k == 0)
    names = {"x": w.here[i, 0], "r": r[i, 0], "h": centre[0]}
    w.tell("x + r*(h - x)", goes[i, 0], f"star {i + 1}", **names)
    goes[k] = centre
    w.go(goes)
    # Whoever is lower now is the black hole from here on.
    k = np.argmin(w.heights)
    centre, tall = w.here[k].copy(), w.heights[k]
    size = tall / max(w.heights.sum(), 1e-300)
    whole = max(w.heights.sum(), 1e-300)
    w.math.append(
        equation("Radius within which stars are swallowed", line("R = f/F", size, f=tall, F=whole))
    )
    w.costs = None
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
    noise = w.rng.normal(size=born.shape)
    k = int(seeds.argmax())
    at, x = int(seeds[:k].sum()), w.here[k, 0]
    f, top, low_ = w.heights[k], w.heights.max(), w.heights.min()
    if np.ptp(w.heights) > 1e-300:
        many = line(
            "n = floor(5*((f_max - f)/(f_max - f_min)))", seeds[k], f_max=top, f=f, f_min=low_
        )
        w.also(f"Seeds of weed {k + 1}", many)
    w.also(
        "Spread at the share t of the run",
        line("σ = (1 - t)^3*(0.5 - 0.0005) + 0.0005", width, t=w.share),
    )
    if len(born):
        w.tell(
            "x + σ*z",
            x + width * noise[at, 0],
            f"the first seed of weed {k + 1}",
            x=x,
            σ=width,
            z=noise[at, 0],
        )
    born = held(born + width * noise)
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
    r = rng.random((len(folk), w.size))
    told = [(k, here[k, 0], u, here[of[k], 0]) for k, u in zip(folk, r[:, 0], strict=True)]
    here[folk] += 2 * r * (here[of[folk]] - here[folk])
    # A revolution throws a colony anywhere.
    rises = folk[rng.random(len(folk)) < 0.1]
    here[rises] = w.search.anywhere(len(rises))
    for k, x, u, y in [one for one in told if one[0] not in rises][:1]:
        who = f"colony {k + 1}, towards its empire"
        w.tell("x + 2*r*(y - x)", x + 2 * u * (y - x), who, x=x, r=u, y=y)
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
    r, k = rng.random((runs.sum(), w.size)), int(runs.argmax())
    x, v = here[k, 0], speed[k, 0]
    speed[runs] = np.clip(speed[runs] + 2 * r * (w.best - here[runs]), -0.8, 0.8)
    names = {"v_old": v, "r": r[0, 0], "g": w.best[0], "x": x}
    text = "v = max(-0.8, min(0.8, v_old + 2*r*(g - x)))"
    w.also(f"Velocity of cat {k + 1}, one of those that run", line(text, speed[k, 0], **names))
    w.tell("x + v", x + speed[k, 0], f"cat {k + 1}", x=x, v=speed[k, 0])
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
    u = w.random()
    jump = far * (WIDE * u - EDGE)
    side = np.where(w.random() < 0.5, 1, -1)
    near = w.best + side * jump
    holes = w.random() < worm
    goes = np.where(holes, near, goes)
    goes[0] = here[0]
    # The best one stays, so the first that goes through a wormhole is told about.
    k = int(holes[1:, 0].argmax()) + 1
    w.also(
        "Wormholes at the share t of the run",
        line("W = 0.2 + 0.8*t", worm, t=w.share),
        line("D = 1 - t^(1/6)", far, t=w.share),
    )
    if holes[k, 0]:
        names = {"g": w.best[0], "s": side[k, 0], "D": far, "u": u[k, 0]}
        w.tell(
            f"g + s*D*({WIDE:g}*u - {EDGE:g})",
            near[k, 0],
            f"universe {k + 1} of the ranking",
            **names,
        )
    w.here = here
    w.go(goes)
    w.costs = None


def fireworks(w):
    """Tan and Zhu 2010: good ones make many sparks close by, bad ones few far away."""
    rng = w.rng
    good = w.heights.max() - w.heights + 1e-12
    sparks = np.clip(np.round(3 * w.count * good / good.sum()), 1, w.count).astype(int)
    bad = w.heights - w.heights.min() + 1e-12
    reach = np.repeat(1.6 * bad / bad.sum(), sparks)[:, None]
    home = np.repeat(w.here, sparks, axis=0)
    # About half of the numbers get the same push.
    noise = rng.uniform(-1, 1, (len(home), 1))
    hit = rng.random(home.shape) < 0.5
    push = reach * noise * hit
    names = {"x": home[0, 0], "A": reach[0, 0], "u": noise[0, 0], "m": float(hit[0, 0])}
    w.also(
        "Firework 1: number of sparks and their reach",
        line(
            f"n = max(1, min({w.count}, floor({3 * w.count}*q/Q + 0.5)))",
            sparks[0],
            q=good[0],
            Q=good.sum(),
        ),
        line("A = 1.6*b/B", reach[0, 0], b=bad[0], B=bad.sum()),
    )
    edge = home[0, 0] + push[0, 0]
    w.math.append(
        equation(
            "First spark of firework 1, first coordinate", line("x_new = x + m*A*u", edge, **names)
        )
    )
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
    r, noise = w.random(1), rng.normal(size=born.shape)
    names = {"y": born[0, 0], "ξ": width, "r": r[0, 0], "z": noise[0, 0]}
    calm = line("ξ = 1/(1 + exp(-(0.5 - t)*T/20))", width, t=w.share, T=w.rounds)
    w.also("Step size at the share t of the run", calm)
    value = born[0, 0] + 0.2 * WIDE / 2 * width * r[0, 0] * noise[0, 0]
    w.tell(f"y + {0.2 * WIDE / 2:g}*ξ*r*z", value, "idea 1, from an idea y of a group", **names)
    w.try_(born + 0.2 * WIDE / 2 * width * r * noise)


def elephants(w):
    """Elephant herding, Wang and others 2015."""
    order = np.argsort(w.heights, kind="stable")
    here, heights = w.here[order], w.heights[order]
    goes, clans = here.copy(), 5
    for clan in range(clans):
        # Dealt out like cards, so that every clan has good and bad ones.
        own = np.arange(clan, w.count, clans)
        r = w.rng.random((len(own), w.size))
        goes[own] = here[own] + 0.5 * r * (here[own[0]] - here[own])
        if not clan and len(own) > 2:
            names = {"x": here[own[1], 0], "r": r[1, 0], "m": here[own[0], 0]}
            w.tell("x + 0.5*r*(m - x)", goes[own[1], 0], "elephant 2 of clan 1", **names)
        if not clan:
            middle = here[own].mean(axis=0)[0]
            w.also(
                "Matriarch of clan 1, from the mean c of the clan",
                line("y_new = 0.1*c", 0.1 * middle, c=middle),
            )
        goes[own[0]] = 0.1 * here[own].mean(axis=0)
        if len(own) > 1:
            goes[own[-1]] = w.rng.uniform(-EDGE, EDGE, w.size)
    w.go(goes)
    w.costs = None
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
SWARM, EVOLUTION, OWN = "Particle swarm", "Evolution strategy", "No close relative"
# The rule, its name, what it is close to, what is to be said about it, and whether everybody keeps its
# place in the list, so that a line may lead from where it was.
RULES = {
    "harmony": (harmony, "Harmony search (2001)", EVOLUTION, "Each coordinate of a new solution comes from a solution in the memory or is random, and the worst solution is dropped. An evolution strategy with one child per step.", False),
    "fireflies": (fireflies, "Firefly algorithm (2009)", SWARM, "Every firefly moves towards all brighter ones, less to those far away, plus noise. Similar to a particle swarm with many leaders.", True),
    "bats": (bats, "Bat algorithm (2010)", SWARM, "A simplified particle swarm with an acceptance probability as in simulated annealing. The paper has the sign of the velocity reversed, and so does this implementation.", True),
    "cuckoos": (cuckoos, "Cuckoo search (2009)", EVOLUTION, "Short steps with an occasional very long one (Lévy flight), followed by difference steps as in differential evolution.", True),
    "wolves": (wolves, "Grey wolf optimizer (2014)", SWARM, "Three leaders instead of one. Everyone jumps to positions around their mean, with a shrinking radius.", True),
    "whales": (whales, "Whale optimization (2016)", SWARM, "Half of the moves as in the grey wolf optimizer with one leader, half on a spiral as in moth-flame optimization.", True),
    "moths": (moths, "Moth-flame optimization (2015)", SWARM, "Everyone moves on a spiral around one of the best positions so far, and the number of these positions decreases.", True),
    "antlions": (antlions, "Ant lion optimizer (2015)", EVOLUTION, "Children are sampled around a good parent and around the best one, and the best of old and new survive. The sampling itself is a detour through random walks.", False),
    "salps": (salps, "Salp swarm (2017)", SWARM, "Half of the group jumps around the best position, the others follow the one in front of them.", True),
    "waves": (waves, "Sine cosine algorithm (2016)", SWARM, "Steps around the best position, scaled by a sine or cosine. Any other random factor would work the same way.", True),
    "hawks": (hawks, "Harris hawks (2019)", SWARM, "Six randomly chosen ways to move relative to the best position, most of them similar to the grey wolf and whale rules.", True),
    "masses": (masses, "Gravitational search (2009)", SWARM, "Good positions have a large mass and attract the others. But the force does not decrease with distance, so it is not gravity.", True),
    "lessons": (lessons, "Teaching and learning (2011)", "Differential evolution", "First everyone moves by the difference between the best and the mean, then by the difference to a random individual.", True),
    "lands": (lands, "Biogeography (2008)", "Genetic algorithm", "Bad solutions take over coordinates from good ones. A genetic algorithm with many parents per child.", False),
    "jaya": (jaya, "Jaya (2016)", "Differential evolution", "Moves towards the best solution and away from the worst. No parameters to tune.", True),
    "pollen": (pollen, "Flower pollination (2012)", "Differential evolution", "Close to cuckoo search: Lévy flights towards the best solution, or a difference step between two others.", True),
    "hole": (hole, "Black hole (2013)", SWARM, "Everyone moves towards the best one, and those that come too close restart at random. A particle swarm without velocity and memory.", True),
    "weeds": (weeds, "Invasive weeds (2006)", EVOLUTION, "Better solutions get more offspring, the spread decreases over time, and only the best survive.", False),
    "empires": (empires, "Imperialist competition (2007)", SWARM, "Colonies move towards the best solution of their empire. Weak empires lose colonies until one is left.", True),
    "cats": (cats, "Cat swarm (2006)", SWARM, "One in ten moves like a particle. The others evaluate four nearby positions and move to one of them.", True),
    "universes": (universes, "Multi-verse optimizer (2016)", "Genetic algorithm", "Coordinates are copied from good solutions to bad ones, and some are replaced by values near the best solution.", True),
    "fireworks": (fireworks, "Fireworks algorithm (2010)", EVOLUTION, "Good solutions produce many sparks nearby, bad ones a few far away. Some sparks are the position times a random number, which biases them towards the origin.", False),
    "storm": (storm, "Brain storm (2011)", EVOLUTION, "Solutions are clustered into five groups. A new one is an old solution or a mix of two, plus noise.", True),
    "dragonflies": (dragonflies, "Dragonfly algorithm (2016)", SWARM, "The three flocking rules plus two more: towards the food and away from the enemy.", True),
    "grasshoppers": (grasshoppers, "Grasshopper optimization (2017)", SWARM, "Pairs repel at short distance and attract at long distance, centred on the best position, with a shrinking range.", True),
    "slime": (slime, "Slime mould algorithm (2020)", SWARM, "Has little in common with the slime mould that finds short paths. New positions are near the best one, or the old position times a factor that goes to zero.", True),
    "arithmetic": (arithmetic, "Arithmetic optimization (2021)", OWN, "The best position is multiplied, divided, or shifted by a small amount. On a symmetric search range that amount is close to zero, and multiplying by zero gives the centre.", True),
    "balance": (balance, "Equilibrium optimizer (2020)", SWARM, "Everyone moves towards one of the four best positions or their mean.", True),
    "predators": (predators, "Marine predators (2020)", SWARM, "Three phases with small steps, long steps, and both. The step length depends on the position itself.", True),
    "sparrows": (sparrows, "Sparrow search (2020)", OWN, "The leaders multiply their position by a number below one. This leads to the origin, whatever the cost function is.", True),
    "butterflies": (butterflies, "Butterfly optimization (2019)", "Differential evolution", "A difference step in which one term is multiplied by a random number, so it depends on the position itself.", True),
    "elephants": (elephants, "Elephant herding (2015)", SWARM, "The leader of every clan moves to a tenth of the clan mean. This is close to the origin, wherever the clan is.", False),
}  # fmt: skip
NAMES = {
    "flock": ("Particle swarm (1995)", "Baseline: most methods here are close to this one."),
    "genetic": ("Genetic algorithm", "Baseline: selection, crossover and mutation, as on the page Evolutionary algorithms."),
    "differential": ("Differential evolution (1997)", "Baseline: steps are differences between two other individuals."),
    "chance": ("Random search", "Baseline: uniformly random points. A method that is worse than this has learned nothing."),
}  # fmt: skip
GOALS = {"aside": np.array([0.9, -1.1]), "middle": np.zeros(2)}


def _costs(costs):
    """What the first one had before, and what the new place costs."""
    if costs is None:
        return []
    lead = "Cost of individual 1 before, and at the new position"
    old, new = (line(name, cost) for name, cost in zip(("f_old", "f_new"), costs, strict=True))
    return [equation(lead, old, new, best="min")]


def _course(name, search, s):
    if name in KNOWN:
        yield from KNOWN[name](search, s)
    rule, *_more = RULES[name]
    herd = Herd(search, s.members)
    while True:
        before, herd.before, herd.math, herd.costs = herd.here, None, [], None
        rule(herd)
        yield SimpleNamespace(
            before=before if herd.before is None else herd.before,
            after=herd.here,
            math=lambda told=herd.math, costs=herd.costs: [*told, *_costs(costs)],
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
            [
                (low(best), "above the global minimum"),
                (str(tries), f"evaluations, iteration {k + 1}"),
            ],
            {
                "cost above the minimum (log)": {
                    "best so far": power(best),
                    "population median": power(float(np.median(heights))),
                }
            },
            {
                **({"Closest relative": RULES[name][2]} if name in RULES else {}),
                f"Minimum at the centre, {OTHERS} seeds": f"{results['middle'][0]} converge",
                f"Minimum elsewhere, {OTHERS} seeds": f"{results['aside'][0]} converge",
                "Final cost, minimum at the centre": low(results["middle"][1]),
                "Final cost, minimum elsewhere": low(results["aside"][1]),
            },
            math=[_of_first(one, move.after[0, :2]) for one in move.math()],
        )


def _of_first(told, at):
    """An equation of individual 1 is about the dot of it."""
    first = told.pop("first", False)
    return about(told, at) if first else told


def _say(ground, at, results, goal):
    there, elsewhere = results["middle"][0], results["aside"][0]
    if there >= elsewhere + 8:
        return "It finds the centre, not the minimum. With the minimum elsewhere, most of the success is gone."
    if ground.far(at) < NEAR:
        return "Converged, and the position of the minimum makes little difference."
    return "Not converged, and the position of the minimum makes little difference."


def _method(name):
    return lambda s: _frames(name, s)


ORDER = [*KNOWN, *RULES]
LABELS = {name: one[1] for name, one in RULES.items()} | {
    name: one[0] for name, one in NAMES.items()
}
ABOUT = {
    name: one[3] if one[2] == OWN else f"Closest relative: {one[2].lower()}. {one[3]}"
    for name, one in RULES.items()
} | {name: one[1] for name, one in NAMES.items()}
MEMBERS = Dial("members", "Population size", 20, 10, 50, whole=True)

ZOO = Lab(
    "Nature-inspired metaheuristics",
    "Hundreds of search methods are named after animals or other natural phenomena. Most are close variants of particle swarms or evolutionary algorithms, and many have a centre bias: they are drawn to the middle of the search range (yellow ring), where most benchmark functions have their minimum. Move the minimum to test this.",
    {name: Method(LABELS[name], ABOUT[name], _method(name), (MEMBERS,)) for name in [*RULES, *KNOWN]},
    (
        Choice("goal", "Position of the minimum", {"aside": "away from the centre", "middle": "exactly at the centre"}),
        Choice("ground", "Function", {name: GROUNDS[name][0] for name in ("bowls", "ditch", "valley", "trap")}),
        Dial("pairs", "Pairs of coordinates", 2, 1, 5, whole=True),
        Dial("tries", "Evaluation budget", 1500, 100, 3000, whole=True),
        SEED,
    ),
    (
        Example(
            "Whale optimization, minimum at the centre",
            "The minimum is exactly at the centre of the search range, as in most benchmarks of the original papers. The whales converge almost immediately, with most seeds to less than a millionth. It looks like an excellent method.",
            "whales",
            {"goal": "middle", "seed": 5},
        ),
        Example(
            "The same with a shifted minimum",
            "Only the position of the minimum has changed. Now none of 20 seeds converges, and the result is no better than random search. The method had found the centre, not the minimum.",
            "whales",
            {"goal": "aside"},
        ),
        Example(
            "Arithmetic optimization",
            "The best position times a factor close to zero is the centre, so the centre is hit exactly from the first iteration. With the minimum elsewhere the final cost is about three times that of random search.",
            "arithmetic",
            {"goal": "middle"},
        ),
        Example(
            "Harmony search",
            "The oldest of these names: a small evolution strategy that changes one coordinate at a time, which suits this function. It converges wherever the minimum is: 16 of 20 seeds at the centre, 20 elsewhere. No other method here comes close.",
            "harmony",
            {"goal": "aside"},
        ),
        Example(
            "Grey wolf optimizer",
            "Everyone jumps around the mean of the three best positions. This also works better with the minimum at the centre: 4 of 20 seeds converge, against one with it elsewhere.",
            "wolves",
            {"goal": "aside"},
        ),
        Example(
            "Gravitational search",
            "Heavy masses attract, but the force does not decrease with distance. So the whole group collapses towards its centre.",
            "masses",
            {"goal": "aside"},
        ),
        Example(
            "Fireworks algorithm",
            "Some sparks are the position of a firework times a random number. Near the centre these are small steps, far from it large ones. 14 of 20 seeds converge with the minimum at the centre, and none with it elsewhere.",
            "fireworks",
            {"goal": "middle"},
        ),
    ),
    rules=False,
)  # fmt: skip
