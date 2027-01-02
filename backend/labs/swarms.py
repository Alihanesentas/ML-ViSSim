"""Swarms: many simple ones that look for the lowest place, and tell each other little."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import numpy as np

from core.told import about, equation, line, note
from labs.grounds import (
    EDGE,
    GROUND,
    NEAR,
    OTHERS,
    PAIRS,
    SEED,
    Ground,
    Search,
    by_chance,
    crosses,
    held,
    low,
    outcomes,
    power,
    rounds,
    ways,
    within_edge,
)
from labs.lab import Dial, Example, Frame, Lab, Method, dots, lines, shown


@dataclass
class Move:
    """What happened in one round. `before` and `after` are the same ones, one by one."""

    before: np.ndarray
    after: np.ndarray
    more: Callable[[], list] = list  # layers that show what they know
    colors: object = "ink"
    sizes: object = 1.0
    facts: dict = field(default_factory=dict)
    math: Callable[[], list] = list  # the equations of one of them


# ---- The methods. Each one is a loop that tells about every round.


def flock(search, s, ring):
    """Particle swarm with the inertia and the pulls of Clerc and Kennedy (2002)."""
    rng, count = search.rng, s.members
    here = search.anywhere(count)
    speed = (search.anywhere(count) - here) / 2
    best, lowest = here.copy(), search.ask(here)
    while True:
        if ring:
            # Everybody hears only what the two beside it know.
            near = np.stack([np.roll(lowest, 1), lowest, np.roll(lowest, -1)])
            told = (np.arange(count) + np.argmin(near, axis=0) - 1) % count
        else:
            told = np.full(count, np.argmin(lowest))
        own, all_ = rng.random((2, *here.shape))
        math = partial(
            _flown, s, here[0, 0], speed[0, 0], own[0, 0], all_[0, 0], best[0, 0], best[told[0], 0]
        )
        speed = (
            s.inertia * speed + s.own * own * (best - here) + s.others * all_ * (best[told] - here)
        )
        before, here = here, here + speed
        inside = np.flatnonzero(np.abs(here).max(axis=1) <= EDGE)
        if len(inside):
            heights = search.ask(here[inside])
            better = inside[heights < lowest[inside]]
            best[better], lowest[better] = here[better], heights[heights < lowest[inside]]
        else:
            # All are outside. It counts as a round of tries, or a swarm that flies apart would never end.
            search.tries += count
        top = np.argmin(lowest)
        news = np.linalg.norm(best[told] - best[top], axis=1) < 1e-9
        known = best.copy()
        yield Move(
            before, here,
            lambda known=known: [dots(known[:, :2], 4, size=0.6, alpha=0.8)],
            colors=np.where(news, 2, 1),
            facts={"Know the global best": f"{news.sum()} of {count}", "Velocity, median": low(float(np.median(np.linalg.norm(speed, axis=1))))},
            math=lambda math=math, at=here[0, :2]: [about(one, at) for one in math()],
        )  # fmt: skip


def _flown(s, x, v, r, q, own, best):
    """The first particle: its new velocity as a sum, and where it takes it."""
    parts = [s.inertia * v, s.own * r * (own - x), s.others * q * (best - x)]
    return [
        equation(
            "Velocity of particle 1, first coordinate",
            line("ω*v_old", parts[0], ω=s.inertia, v_old=v),
            line("a*r*(p - x_old)", parts[1], a=s.own, r=r, p=own, x_old=x),
            line("b*q*(g - x_old)", parts[2], b=s.others, q=q, g=best, x_old=x),
            total=("v", sum(parts)),
        ),
        equation("Its position", line("x = x_old + v", x + sum(parts), x_old=x, v=sum(parts))),
    ]


def archive(search, s):
    """Ants on ground without ways (ACO_R, Socha and Dorigo 2008): the scent is a list of good places."""
    rng, keep, count = search.rng, s.archive, s.ants
    good = search.anywhere(keep)
    heights = search.ask(good)
    order = np.argsort(heights, kind="stable")
    good, heights = good[order], heights[order]
    weight = np.exp(-(np.arange(keep) ** 2) / (2 * (s.greed * keep) ** 2))
    while True:
        chosen = rng.choice(keep, count, p=weight / weight.sum())
        # As wide as the chosen place is far from the others, number by number.
        width = s.spread * np.abs(good[chosen][:, None] - good[None]).sum(axis=1) / (keep - 1)
        noise = rng.normal(size=good[chosen].shape)
        born = held(good[chosen] + width * noise)
        new, before = search.ask(born), good[chosen]

        def math(new=new, chosen=chosen, good=good, width=width, noise=noise):
            k = int(new.argmin())
            j = chosen[k]
            x, w, z = good[j, 0], width[k, 0], noise[k, 0]
            apart = np.abs(good[:, 0] - x).sum()
            return [
                equation(
                    f"Archive entry {j + 1}, chosen by the best ant",
                    line("p = w/W", weight[j] / weight.sum(), w=weight[j], W=weight.sum()),
                    line("σ = ξ*S/(n - 1)", w, ξ=s.spread, S=apart, n=keep),
                ),
                equation(
                    "The new point, first coordinate",
                    within_edge("x", "μ + σ*z", x + w * z, μ=x, σ=w, z=z),
                ),
            ]

        all_, tall = np.concatenate([good, born]), np.concatenate([heights, new])
        order = np.argsort(tall, kind="stable")
        kept, gone = all_[order[:keep]], all_[order[keep:]]
        yield Move(
            before, born,
            lambda kept=kept, gone=gone: [crosses(gone, alpha=0.5), dots(kept[:, :2], 4, size=1.0)],
            colors=1, facts={"Archive size": str(keep), "Spread of the archive": low(float(kept.std(axis=0).mean()))},
            math=math,
        )  # fmt: skip
        good, heights = kept, tall[order[:keep]]


def flowers(search, s):
    """Artificial bee colony (Karaboga)."""
    rng, count, n = search.rng, s.members, search.ground.size
    here = search.anywhere(count)
    heights, waited, left = search.ask(here), np.zeros(count, dtype=int), 0

    def visit(who):
        other = (who + rng.integers(1, count, len(who))) % count
        which = rng.integers(n, size=len(who))
        tried = here[who].copy()
        rows = np.arange(len(who))
        u = rng.uniform(-1, 1, len(who))
        x, y, j = here[who[0], which[0]], here[other[0], which[0]], which[0]
        tried[rows, which] += u * (here[who, which] - here[other, which])
        tried, old = held(tried), heights[who[0]]
        for k, tall, place in zip(who, search.ask(tried), tried, strict=True):
            if tall < heights[k]:
                here[k], heights[k], waited[k] = place, tall, 0
            else:
                waited[k] += 1
        return j, x, y, u[0], old, search.ground.heights(tried[:1])[0]

    while True:
        before = here.copy()
        first = visit(np.arange(count))
        worth = 1 / (1 + heights)
        looked = rng.choice(count, count, p=worth / worth.sum())
        visit(looked)
        tired, gone = int(np.argmax(waited)), []
        if waited[tired] > s.patience:
            gone, left = [here[tired].copy()], left + 1
            here[tired] = search.anywhere(1)[0]
            heights[tired], waited[tired] = search.ask(here[tired : tired + 1])[0], 0
            before[tired] = here[tired]
        yield Move(
            before, here.copy(), lambda gone=gone: [crosses(gone, size=0.06, width=2.4)],
            sizes=(0.7 + 0.35 * np.bincount(looked, minlength=count)).round(2).tolist(),
            facts={"Food sources abandoned so far": str(left), "Longest without improvement": f"{waited.max()} visits"},
            math=partial(_visited, *first, worth),
        )  # fmt: skip


def _visited(j, x, y, u, old, new, worth):
    k = int(worth.argmax())
    return [
        equation(
            f"Bee 1 tries a new place, coordinate {j + 1}",
            within_edge("x_new", "x + u*(x - y)", x + u * (x - y), x=x, u=u, y=y),
        ),
        equation(
            "Cost of the old place and of the new one",
            line("f_old", old),
            line("f_new", new),
            best="min",
        ),
        equation(
            f"How often others follow bee {k + 1}, the best",
            line("w = 1/(1 + f)", worth[k], f=1 / worth[k] - 1),
            line("p = w/W", worth[k] / worth.sum(), w=worth[k], W=worth.sum()),
        ),
    ]


def patches(search, s):
    """The Bees Algorithm (Pham and others 2006), with patches that shrink."""
    rng, n = search.rng, search.ground.size
    sites, elite, scouts = s.sites, max(s.sites // 3, 1), s.scouts
    here = search.anywhere(sites + scouts)
    heights = search.ask(here)
    order = np.argsort(heights, kind="stable")[:sites]
    here, heights = here[order], heights[order]
    wide, waited = np.full(sites, s.wide), np.zeros(sites, dtype=int)
    while True:
        before, sent, homes, tries = here.copy(), [], [], []
        # Without scouts nobody takes the place of a patch that was given up.
        for k in range(len(here)):
            noise = rng.uniform(-1, 1, (7 if k < elite else 3, n))
            bees = held(here[k] + wide[k] * noise)
            tall = search.ask(bees)
            tries.append((tall.min(), k, here[k, 0], wide[k], noise[tall.argmin(), 0], heights[k]))
            sent.append(bees)
            homes.append(np.repeat(before[k : k + 1], len(bees), axis=0))
            if tall.min() < heights[k]:
                here[k], heights[k], waited[k] = bees[np.argmin(tall)], tall.min(), 0
            else:
                wide[k], waited[k] = 0.8 * wide[k], waited[k] + 1
        boxes = [(here[k, :2].copy(), wide[k]) for k in range(len(here))]
        fresh = search.anywhere(scouts)
        tall = search.ask(fresh)
        # A patch without luck for long is given up. Scouts that found something better take its place.
        keep = waited <= 10
        keep[np.argmin(heights)] = True
        all_ = np.concatenate([here[keep], fresh])
        talls = np.concatenate([heights[keep], tall])
        widths = np.concatenate([wide[keep], np.full(scouts, s.wide)])
        waits = np.concatenate([waited[keep], np.zeros(scouts, dtype=int)])
        order = np.argsort(talls, kind="stable")[:sites]
        yield Move(
            np.concatenate(homes), np.concatenate(sent),
            lambda boxes=boxes, fresh=fresh: [_squares(boxes), dots(fresh[:, :2], "soft", size=0.9)],
            colors=1, facts={"Patches abandoned in this iteration": str(int((~keep).sum())), "Smallest patch": low(float(wide.min()))},
            math=partial(_sent, *min(tries)),
        )  # fmt: skip
        here, heights, wide, waited = all_[order], talls[order], widths[order], waits[order]


def _sent(new, k, x, wide, u, old):
    found = [
        equation(
            f"Best bee of the iteration, patch {k + 1}, first coordinate",
            within_edge("x_new", "x + w*u", x + wide * u, x=x, w=wide, u=u),
        ),
        equation(
            "Cost at the center of the patch and at the bee",
            line("f_old", old),
            line("f_new", new),
            best="min",
        ),
    ]
    if new >= old:
        found.append(
            equation(
                "No improvement, so the patch shrinks", line("w_new = 0.8*w", 0.8 * wide, w=wide)
            )
        )
    return found


def _squares(boxes):
    corners = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)])
    return lines([centre + wide * corners for centre, wide in boxes], 4, width=1.5, alpha=0.8)


def bacteria(search, s):
    """Bacterial foraging (Passino 2002): tumble, swim on while it helps, divide, and now and then be washed away."""
    rng, count, n = search.rng, s.members + s.members % 2, search.ground.size
    here = search.anywhere(count)
    heights, sick, k = search.ask(here), np.zeros(count), 0
    while True:
        before = here.copy()
        way = rng.normal(size=(count, n))
        x, d, whole = here[0, 0], way[0, 0], np.linalg.norm(way[0])
        way *= s.step / np.linalg.norm(way, axis=1, keepdims=True)
        old = heights[0]
        swims = np.arange(count)
        path = [here.copy()]
        for _ in range(4):
            tried = held(here[swims] + way[swims])
            new = search.ask(tried)
            # The first step is made in any case, the next ones only while it goes down.
            better = new < heights[swims]
            here[swims], heights[swims] = tried, new
            swims = swims[better]
            path.append(here.copy())
            if not len(swims):
                break
        sick += heights
        k += 1

        def math(
            x=x,
            d=d,
            whole=whole,
            old=old,
            path=path,
        ):
            new = search.ground.heights(path[1][:1])[0]
            moved = [(a[0] != b[0]).any() for a, b in zip(path, path[1:], strict=False)]
            swims = sum(moved)
            step = within_edge(
                "x_new", "x + c*d/D", x + s.step * d / whole, x=x, c=s.step, d=d, D=whole
            )
            costs = equation(
                "Cost before and after, it swims on while it falls",
                line("f_old", old),
                line("f_new", new),
                best="min",
            )
            return [
                equation("Tumble of bacterium 1, first coordinate", step),
                costs,
                equation("Its swim", note("steps in this direction", swims)),
            ]

        split, washed = "", []
        if k % 12 == 0:
            order = np.argsort(sick, kind="stable")[: count // 2]
            washed = np.delete(here, order, axis=0)
            here, heights, sick = (
                np.repeat(here[order], 2, axis=0),
                np.repeat(heights[order], 2),
                np.zeros(count),
            )
            split = "Reproduction: the healthier half divides, the other half is removed."
        if k % 48 == 0:
            away = np.flatnonzero(rng.random(count) < s.washed)
            if len(away):
                here[away] = search.anywhere(len(away))
                heights[away] = search.ask(here[away])
        yield Move(
            before, path[-1],
            lambda path=path, washed=washed: [
                lines(np.stack([p[:, :2] for p in path], axis=1), 0, width=1.6, alpha=0.7), crosses(washed),
            ],
            facts={"say": split} if split else {},
            math=math,
        )  # fmt: skip


def lights(search, s):
    """Glowworm swarm (Krishnanand and Ghose), with their constants."""
    rng, count = search.rng, s.members
    here = search.anywhere(count)
    light, sight = np.full(count, 5.0), np.full(count, s.sight)
    heights = search.ask(here)
    while True:
        dim, light = light, 0.6 * light - 0.6 * heights
        away = np.linalg.norm(here[:, None] - here[None], axis=2)
        seen = (away < sight[:, None]) & (light[None] > light[:, None])
        before, after, follows = here, here.copy(), []
        for k in np.flatnonzero(seen.any(axis=1)):
            who = np.flatnonzero(seen[k])
            j = rng.choice(who, p=(light[who] - light[k]) / (light[who] - light[k]).sum())
            after[k] = here[k] + s.step * (here[j] - here[k]) / max(away[k, j], 1e-12)
            follows.append((here[k], here[j]))
        after = held(after)
        math = partial(_glowed, s, dim, light, heights, away, seen, sight, here, after, follows)
        # Who sees many looks less far, who sees nobody looks further.
        sight = np.clip(sight + 0.08 * (5 - seen.sum(axis=1)), 0, s.sight)
        heights = search.ask(after)
        glow = (light - light.min()) / max(float(np.ptp(light)), 1e-12)
        yield Move(
            before, after,
            lambda f=follows, a=after, w=sight: [
                rounds(a, w, "soft", width=0.8, alpha=0.18),
                *([ways(*zip(*f, strict=True), 4, width=1, alpha=0.35)] if f else []),
            ],
            colors=2, sizes=(0.6 + 1.1 * glow).round(2).tolist(),
            facts={"Follow a neighbour": f"{len(follows)} of {count}", "Sensing range": low(float(np.median(sight)))},
            math=math,
        )  # fmt: skip
        here = after


def _glowed(s, dim, light, heights, away, seen, sight, here, after, follows):
    """The first one that follows a brighter one, or the first of all."""
    k = int(seen.any(axis=1).argmax())
    glow = line("l = 0.6*l_old - 0.6*f", light[k], l_old=dim[k], f=heights[k])
    n = seen[k].sum()
    text = "r_new = max(0, min(r_s, r + 0.08*(5 - n)))"
    new = float(np.clip(sight[k] + 0.08 * (5 - n), 0, s.sight))
    found = [
        equation(
            f"Light of glowworm {k + 1}, and how far it sees",
            glow,
            line(text, new, r_s=s.sight, r=sight[k], n=n),
        )
    ]
    if follows:
        x, y = follows[0][0], follows[0][1]
        d = max(np.linalg.norm(x - y), 1e-12)
        moved = within_edge(
            "x_new",
            "x + s*(y - x)/d",
            x[0] + s.step * (y[0] - x[0]) / d,
            x=x[0],
            s=s.step,
            y=y[0],
            d=d,
        )
        found.append(equation("Its step towards a brighter one, first coordinate", moved))
    return found


def school(search, s):
    """Fish school search (Bastos Filho and others 2008)."""
    rng, count, k = search.rng, s.members, 0
    here = search.anywhere(count)
    heights, weight = search.ask(here), np.full(count, 25.0)
    while True:
        # Its steps shrink with the tries that are left.
        share = max(1 - search.tries / search.most, 0.001)
        before = here.copy()
        noise = rng.uniform(-1, 1, here.shape)
        tried = held(here + s.step * share * noise)
        new = search.ask(tried)
        gain = np.maximum(heights - new, 0)
        k_ = int(gain.argmax())
        fish = (
            k_,
            here[k_, 0],
            s.step * share,
            noise[k_, 0],
            heights[k_],
            new[k_],
            weight[k_],
            gain.max(),
        )
        moved = np.where((gain > 0)[:, None], tried - here, 0)
        here = here + moved
        old = weight.sum()
        if gain.max() > 0:
            weight = np.clip(weight + gain / gain.max(), 1, 50)
            here = here + (moved * gain[:, None]).sum(axis=0) / gain.sum()
        middle = (here * weight[:, None]).sum(axis=0) / weight.sum()
        off = here - middle
        far = np.maximum(np.linalg.norm(off, axis=1, keepdims=True), 1e-12)
        ate = weight.sum() > old
        pushed = rng.random((count, 1))
        push = 2 * s.step * share * pushed * off / far
        last = here[k_, 0], middle[0], far[k_, 0], pushed[k_, 0], weight[k_], ate
        here = held(here - push if ate else here + push)
        heights = search.ask(here)
        k += 1
        yield Move(
            before, here.copy(), lambda m=middle: [crosses([m], size=0.07, color=4, width=2.4, alpha=1)],
            sizes=(0.5 + weight / 25).round(2).tolist(),
            facts={"say": "Many fish have improved, so the school contracts." if ate else "No fish has improved, so the school expands.", "Heaviest fish": f"{weight.max():.0f}"},
            math=partial(_swum, *fish, *last),
        )  # fmt: skip


def _swum(k, x, step, u, old, new, weight, gain, y, middle, far, r, heavier, ate):
    """The fish that has gained the most: it swims, eats, and then the school closes in or opens."""
    rows = within_edge("x_new", "x + s*u", x + step * u, x=x, s=step, u=u)
    found = [equation(f"Fish {k + 1} swims, first coordinate", rows)]
    if gain > 0:
        eaten = [
            line("g = f_old - f_new", old - new, f_old=old, f_new=new),
            line(
                "w = max(1, min(50, w_old + g/g_max))",
                heavier,
                w_old=weight,
                g=old - new,
                g_max=gain,
            ),
        ]
        found.append(equation("It has gained the most, and gets heavier", eaten))
    sign, moved = (
        ("-", y - 2 * step * r * (y - middle) / far)
        if ate
        else ("+", y + 2 * step * r * (y - middle) / far)
    )
    lead = "Towards the center m of the school" if ate else "Away from the center m of the school"
    names = {"y": y, "s": step, "r": r, "m": middle, "d": far}
    return [
        *found,
        equation(lead, within_edge("y_new", f"y {sign} 2*s*r*(y - m)/d", moved, **names)),
    ]


def rumour(search, s):
    """Stochastic diffusion search: judge only a part, and ask one other."""
    rng, count, pairs = search.rng, s.members, search.ground.size // 2
    here = search.anywhere(count)
    search.ask(here)
    while True:
        # One pair of numbers is judged, and compared with the same pair of somebody else.
        part = rng.integers(pairs, size=count)
        rival = (np.arange(count) + rng.integers(1, count, count)) % count
        rows = np.arange(count)
        mine = here.reshape(count, pairs, 2)[rows, part]
        its = here.reshape(count, pairs, 2)[rival, part]
        glad = search.ground.heights(mine) < search.ground.heights(its)
        asked = (rows + rng.integers(1, count, count)) % count
        before, after, copied, math = here, here.copy(), [], []
        for k in np.flatnonzero(~glad):
            if glad[asked[k]]:
                noise = rng.normal(size=here.shape[1])
                after[k] = held(here[asked[k]] + s.blur * noise)
                math += [(k, here[asked[k], 0], noise[0])]
                copied.append((here[asked[k]], after[k]))
            else:
                after[k] = search.anywhere(1)[0]
        # Judging a part costs only a part of a try.
        search.tries += -(-count // pairs) if pairs > 1 else 0
        changed = np.flatnonzero(~glad)
        if len(changed):
            search.ask(after[changed])
        else:
            search.tries += 1
        yield Move(
            np.where(glad[:, None], before, after), after,
            lambda c=copied, lost=before[changed]: [
                crosses(lost, alpha=0.4), *([ways(*zip(*c, strict=True), 4, width=1.2, alpha=0.6)] if c else []),
            ],
            colors=np.where(glad, 2, 1), facts={"Active (satisfied)": f"{glad.sum()} of {count}", "Recruited by another": str(len(copied))},
            math=partial(_heard, s, glad, math, search.ground.heights(mine[:1])[0], search.ground.heights(its[:1])[0]),
        )  # fmt: skip
        here = after


def _heard(s, glad, copies, own, other):
    found = [
        equation(
            "Agent 1 compares its cost with one other",
            line("f_own", own),
            line("f_other", other),
            best="min",
        ),
        equation("Satisfied agents", line("A = n/N", glad.mean(), n=glad.sum(), N=len(glad))),
    ]
    if copies:
        k, y, z = copies[0]
        moved = within_edge("x_new", "y + b*z", y + s.blur * z, y=y, b=s.blur, z=z)
        found.append(equation(f"Agent {k + 1} copies a satisfied one, first coordinate", moved))
    return found


def chance(search, s):
    while True:
        here = search.anywhere(s.members)
        new = search.ask(here)

        def math(here=here, new=new):
            x = here[new.argmin(), 0]
            best = equation("Best new point, first coordinate", by_chance(x))
            return [best, equation("Its cost", note(f"lowest of {len(new)}", new.min()))]

        yield Move(here, here, math=math)


WAYS = {
    "flock": lambda search, s: flock(search, s, False),
    "ring": lambda search, s: flock(search, s, True),
    "archive": archive,
    "flowers": flowers,
    "patches": patches,
    "bacteria": bacteria,
    "lights": lights,
    "school": school,
    "rumour": rumour,
    "chance": chance,
}
SAYS = {
    "flock": "Every particle keeps its velocity and is pulled towards its own best position (yellow) and the global best.",
    "ring": "Every particle only knows the best position of its two neighbours. Green particles already know the global best.",
    "archive": "New points are sampled around the entries of the archive (yellow). The worst entries are dropped.",
    "flowers": "Better food sources attract more bees (large dots). A source without improvement for a while is abandoned.",
    "patches": "Most bees search the best patches. A patch without improvement shrinks, and scouts (grey) search at random.",
    "bacteria": "Chemotaxis: tumble in a random direction, and keep swimming while the cost decreases.",
    "lights": "Every glowworm moves towards a brighter one within its range.",
    "school": "Fish that improve gain weight.",
    "rumour": "Every agent compares itself with one other. Satisfied agents stay, and others copy their position (yellow).",
    "chance": "New random points, without any communication.",
}


# ---- What is shown


def _made(way, s, seed):
    rng = np.random.default_rng([seed, 2 * s.pairs, 100 + list(WAYS).index(way)])
    search = Search(Ground(s.ground, s.pairs), rng, s.tries)
    return search, WAYS[way](search, s)


def ends(way, s):
    return outcomes(lambda seed: _made(way, s, seed), s.seed)


def _frames(way, s):
    search, course = _made(way, s, s.seed)
    moves, history = [], []
    for move in course:
        moves.append(move)
        history.append((search.tries, search.best, search.at[:2]))
        if search.over:
            break
    there, middle, valleys = ends(way, s)
    ground, last = search.ground, len(moves) - 1
    sky, wanted, tails = ground.picture(), shown(last, 90), []
    for k, move in enumerate(moves):
        tails = [*tails, ways(move.before, move.after, move.colors, width=1.8, alpha=0.5)][-3:]
        if k not in wanted:
            continue
        tries, best, at = history[k]
        # The way of the last rounds fades. One that is only thrown somewhere has none.
        trail = (
            []
            if way in ("chance", "rumour")
            else [{**one, "alpha": 0.55 / (len(tails) - i)} for i, one in enumerate(tails)]
        )
        facts = dict(move.facts)
        say = facts.pop("say", SAYS[way])
        spread = float(
            np.median(np.linalg.norm(move.after - np.median(move.after, axis=0), axis=1))
        )
        heights = ground.heights(held(move.after))
        yield Frame(
            k,
            _say(way, ground, search.at, spread, ground.found(move.after)) if k == last else say,
            [
                *sky, *trail, *move.more(),
                dots(move.after[:, :2], move.colors, size=move.sizes),
                dots([at], 2, size=2.1, ring=True),
            ],
            [(low(best), "above the global minimum"), (str(tries), f"evaluations, iteration {k + 1}")],
            {
                "cost above the minimum (log)": {"best so far": power(best), "swarm median": power(float(np.median(heights)))},
                "spread of the swarm": spread,
            },
            {
                f"With {OTHERS} other seeds": f"{there} converge",
                "Their final cost, median": low(middle),
                **(
                    {"Minima occupied": f"{ground.found(move.after)} of {len(ground.lowest)}", "Minima occupied, other seeds": f"{valleys:.1f} on average"}
                    if len(ground.lowest) > 1 and ground.size == 2
                    else {}
                ),
                **facts,
            },
            math=move.math(),
        )  # fmt: skip


def _say(way, ground, at, spread, valleys):
    if ground.far(at) < NEAR:
        if valleys > 1:
            return f"Converged, with {valleys} minima occupied at once."
        return "Converged to a global minimum."
    if way == "chance":
        return "Close by chance. Random search does not improve with experience."
    if spread < 0.05:
        return "The swarm has collapsed to one point, which is not a global minimum."
    return "The evaluations are used up, and it has not converged."


def _method(way):
    return lambda s: _frames(way, s)


def _members(value, low=6, high=60):
    return Dial("members", "Swarm size", value, low, high, whole=True)


PULLS = (
    Dial("inertia", "Inertia weight", 0.7298, 0, 1, most=1.5),
    Dial("own", "Cognitive weight (own best)", 1.4962, 0, 3, most=5),
    Dial("others", "Social weight (best of the others)", 1.4962, 0, 3, most=5),
)

SWARMS = Lab(
    "Swarm optimization",
    "A group of simple agents searches for the minimum of a function. The methods differ in what the agents share: the global best, only the best of two neighbours, a visible brightness, or a random comparison. The lines are the paths of the last iterations.",
    {
        "flock": Method(
            "Particle swarm (global best)",
            "Every particle is pulled towards its own best position and the best position of the whole swarm (Kennedy and Eberhart 1995).",
            _method("flock"),
            (_members(20), *PULLS),
        ),
        "ring": Method(
            "Particle swarm (ring topology)",
            "The same, but every particle only knows two neighbours. Information spreads slowly, which leaves more time for exploration.",
            _method("ring"),
            (_members(20), *PULLS),
        ),
        "archive": Method(
            "Ant colony for continuous domains (ACO_R)",
            "The pheromone is replaced by an archive of good solutions, and new points are sampled around them. Closely related to an evolution strategy.",
            _method("archive"),
            (Dial("ants", "Ants", 10, 2, 40, whole=True), Dial("archive", "Archive size", 20, 5, 50, whole=True), Dial("greed", "Selection of lower ranks (q)", 0.3, 0.01, 1), Dial("spread", "Sampling width ξ", 0.85, 0.1, 2)),
        ),
        "flowers": Method(
            "Artificial bee colony",
            "Bees modify one coordinate of a food source at a time. Good sources attract more bees, and a source without improvement is replaced by a random one.",
            _method("flowers"),
            (_members(12, 4, 40), Dial("patience", "Visits without improvement before abandoning", 24, 2, 200, whole=True)),
        ),
        "patches": Method(
            "Bees Algorithm",
            "A different algorithm from the same years. Many bees search around the best sites, and a patch shrinks if nothing better is found.",
            _method("patches"),
            (Dial("sites", "Patches", 4, 1, 12, whole=True), Dial("scouts", "Scouts", 8, 0, 30, whole=True), Dial("wide", "Patch size", 0.6, 0.05, 2)),
        ),
        "bacteria": Method(
            "Bacterial foraging",
            "A bacterium tumbles into a random direction and keeps swimming while the cost decreases. The healthier half divides.",
            _method("bacteria"),
            (_members(20), Dial("step", "Swim length", 0.1, 0.005, 0.5), Dial("washed", "Elimination probability", 0.1, 0, 1)),
        ),
        "lights": Method(
            "Glowworm swarm",
            "A low cost means high brightness. Every glowworm follows a brighter one in range, and the range shrinks if many are visible. So the swarm splits into groups, one per minimum.",
            _method("lights"),
            (_members(40, 10, 80), Dial("sight", "Maximum sensing range", 1.2, 0.2, 4), Dial("step", "Step size", 0.06, 0.01, 0.3)),
        ),
        "school": Method(
            "Fish school search",
            "Fish that improve gain weight, and heavier fish count more for the centre of the school. The school contracts after a successful iteration and expands otherwise.",
            _method("school"),
            (_members(20), Dial("step", "Initial step size", 0.4, 0.01, 1)),
        ),
        "rumour": Method(
            "Stochastic diffusion search",
            "Agents only do cheap partial comparisons. An agent that is not satisfied copies the position of another one or restarts at random, so good positions spread through the population.",
            _method("rumour"),
            (_members(40, 10, 100), Dial("blur", "Precision of the copy", 0.1, 0, 0.5)),
        ),
        "chance": Method("Random search", "Baseline: uniformly random points.", _method("chance"), (_members(20),)),
    },
    (GROUND, PAIRS, Dial("tries", "Evaluation budget", 1200, 100, 5000, whole=True), SEED),
    (
        Example(
            "Global best PSO",
            "Four equally deep minima. All particles know the global best immediately, so the whole swarm converges to one minimum with every one of 20 seeds. Yellow dots are the personal best positions.",
            "flock",
            {"ground": "four"},
        ),
        Example(
            "Ring topology",
            "Every particle only knows two neighbours. Turquoise particles already know the global best. On average 2.8 of the four minima are found instead of one. The price is speed: in the curved valley 8 of 20 runs converge, against 16 with the global best.",
            "ring",
            {"ground": "four", "seed": 1},
        ),
        Example(
            "Glowworms find several minima",
            "Glowworms follow a brighter one within their range only. The swarm splits into groups, and 3.1 of the four minima are occupied on average.",
            "lights",
            {"ground": "four"},
        ),
        Example(
            "PSO in a deceptive landscape",
            "The wide valley leads away from the global minimum. A swarm that shares everything follows it together: 3 of 20 runs find the minimum, against 7 with random search.",
            "flock",
            {"ground": "trap"},
        ),
        Example(
            "Stochastic diffusion on the same landscape",
            "No best position is stored. Unsatisfied agents copy another agent or restart at random, so exploration never stops, and 18 of 20 runs find the minimum.",
            "rumour",
            {"ground": "trap"},
        ),
        Example(
            "Bee colony on Rastrigin",
            "A bee changes one coordinate at a time, and the local minima lie on an axis-parallel grid. That fits: 20 of 20 runs converge. In a narrow diagonal valley only 10 do.",
            "flowers",
            {"ground": "bowls"},
        ),
        Example(
            "Tumble and swim",
            "A bacterium has no gradient. It only knows whether the cost has decreased since the last step. Long straight lines are successful swims. From time to time the healthier half divides.",
            "bacteria",
            {"ground": "ditch"},
        ),
        Example(
            "Fish school search",
            "Fish that improve gain weight. The cross is the weighted centre of the school. All steps get shorter as the budget runs out.",
            "school",
            {"ground": "ditch"},
        ),
        Example(
            "Inertia without damping",
            "With an inertia of 1 the second moments of the particles grow from step to step. The velocities get larger and larger, and the swarm scatters instead of converging.",
            "flock",
            {"inertia": 1},
        ),
    ),
    rules=False,
)  # fmt: skip
