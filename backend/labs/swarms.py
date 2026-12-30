"""Swarms: many simple ones that look for the lowest place, and tell each other little."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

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
            # All are outside. That is a round without a try, but it must end some day.
            search.tries += 1
        top = np.argmin(lowest)
        news = np.linalg.norm(best[told] - best[top], axis=1) < 1e-9
        known = best.copy()
        yield Move(
            before, here,
            lambda known=known: [dots(known[:, :2], 4, size=0.6, alpha=0.8)],
            colors=np.where(news, 2, 1),
            facts={"Know of the best place": f"{news.sum()} of {count}", "Speed, in the middle": low(float(np.median(np.linalg.norm(speed, axis=1))))},
        )  # fmt: skip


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
        born = held(good[chosen] + width * rng.normal(size=good[chosen].shape))
        new, before = search.ask(born), good[chosen]
        all_, tall = np.concatenate([good, born]), np.concatenate([heights, new])
        order = np.argsort(tall, kind="stable")
        kept, gone = all_[order[:keep]], all_[order[keep:]]
        yield Move(
            before, born,
            lambda kept=kept, gone=gone: [crosses(gone, alpha=0.5), dots(kept[:, :2], 4, size=1.0)],
            colors=1, facts={"Good places on the list": str(keep), "Width of the list": low(float(kept.std(axis=0).mean()))},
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
        tried[rows, which] += rng.uniform(-1, 1, len(who)) * (here[who, which] - here[other, which])
        tried = held(tried)
        for k, tall, place in zip(who, search.ask(tried), tried, strict=True):
            if tall < heights[k]:
                here[k], heights[k], waited[k] = place, tall, 0
            else:
                waited[k] += 1

    while True:
        before = here.copy()
        visit(np.arange(count))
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
            facts={"Flowers given up so far": str(left), "Longest without luck": f"{waited.max()} visits"},
        )  # fmt: skip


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
        before, sent, homes = here.copy(), [], []
        for k in range(sites):
            bees = held(here[k] + wide[k] * rng.uniform(-1, 1, (7 if k < elite else 3, n)))
            tall = search.ask(bees)
            sent.append(bees)
            homes.append(np.repeat(before[k : k + 1], len(bees), axis=0))
            if tall.min() < heights[k]:
                here[k], heights[k], waited[k] = bees[np.argmin(tall)], tall.min(), 0
            else:
                wide[k], waited[k] = 0.8 * wide[k], waited[k] + 1
        boxes = [(here[k, :2].copy(), wide[k]) for k in range(sites)]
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
            colors=1, facts={"Patches given up in this round": str(int((~keep).sum())), "Smallest patch": low(float(wide.min()))},
        )  # fmt: skip
        here, heights, wide, waited = all_[order], talls[order], widths[order], waits[order]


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
        way *= s.step / np.linalg.norm(way, axis=1, keepdims=True)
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
        split, washed = "", []
        if k % 12 == 0:
            order = np.argsort(sick, kind="stable")[: count // 2]
            washed = np.delete(here, order, axis=0)
            here, heights, sick = (
                np.repeat(here[order], 2, axis=0),
                np.repeat(heights[order], 2),
                np.zeros(count),
            )
            split = "The healthier half divides, the other half dies."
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
        )  # fmt: skip


def lights(search, s):
    """Glowworm swarm (Krishnanand and Ghose), with their constants."""
    rng, count = search.rng, s.members
    here = search.anywhere(count)
    light, sight = np.full(count, 5.0), np.full(count, s.sight)
    heights = search.ask(here)
    while True:
        light = 0.6 * light - 0.6 * heights
        away = np.linalg.norm(here[:, None] - here[None], axis=2)
        seen = (away < sight[:, None]) & (light[None] > light[:, None])
        before, after, follows = here, here.copy(), []
        for k in np.flatnonzero(seen.any(axis=1)):
            who = np.flatnonzero(seen[k])
            j = rng.choice(who, p=(light[who] - light[k]) / (light[who] - light[k]).sum())
            after[k] = here[k] + s.step * (here[j] - here[k]) / max(away[k, j], 1e-12)
            follows.append((here[k], here[j]))
        after = held(after)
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
            facts={"Follow somebody": f"{len(follows)} of {count}", "They see as far as": low(float(np.median(sight)))},
        )  # fmt: skip
        here = after


def school(search, s):
    """Fish school search (Bastos Filho and others 2008)."""
    rng, count, k = search.rng, s.members, 0
    here = search.anywhere(count)
    heights, weight = search.ask(here), np.full(count, 25.0)
    while True:
        # Its steps shrink with the tries that are left.
        share = max(1 - search.tries / search.most, 0.001)
        before = here.copy()
        tried = held(here + s.step * share * rng.uniform(-1, 1, here.shape))
        new = search.ask(tried)
        gain = np.maximum(heights - new, 0)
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
        push = 2 * s.step * share * rng.random((count, 1)) * off / far
        here = held(here - push if ate else here + push)
        heights = search.ask(here)
        k += 1
        yield Move(
            before, here.copy(), lambda m=middle: [crosses([m], size=0.07, color=4, width=2.4, alpha=1)],
            sizes=(0.5 + weight / 25).round(2).tolist(),
            facts={"say": "Many have eaten, so the school draws together." if ate else "Nobody has found anything better, so the school opens.", "Heaviest fish": f"{weight.max():.0f}"},
        )  # fmt: skip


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
        before, after, copied = here, here.copy(), []
        for k in np.flatnonzero(~glad):
            if glad[asked[k]]:
                after[k] = held(here[asked[k]] + s.blur * rng.normal(size=here.shape[1]))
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
            colors=np.where(glad, 2, 1), facts={"Content with their place": f"{glad.sum()} of {count}", "Told by another": str(len(copied))},
        )  # fmt: skip
        here = after


def chance(search, s):
    while True:
        here = search.anywhere(s.members)
        search.ask(here)
        yield Move(here, here)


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
    "flock": "Each one flies on, and is drawn to the best place it has seen itself (yellow) and to the best of all.",
    "ring": "Each one hears only from its two neighbours. Green ones already know of the best place.",
    "archive": "New places are thrown around those on the list (yellow). The worst ones drop out of it.",
    "flowers": "The better a flower, the more bees come to look (large). One without luck for long is given up.",
    "patches": "Most bees search the best patches. A patch without luck shrinks, and scouts (grey) look elsewhere.",
    "bacteria": "Tumble, and swim on while it gets better.",
    "lights": "Each one goes towards somebody brighter whom it can see. Far away ones do not count.",
    "school": "Who finds something better eats and gets heavier.",
    "rumour": "Everybody compares its place with one other. Who is content stays and is copied (yellow).",
    "chance": "New places, anywhere. Nobody tells anybody anything.",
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
            [(low(best), "above the lowest place"), (str(tries), f"places tried, round {k + 1}")],
            {
                "height (log)": {"best so far": power(best), "middle of the swarm": power(float(np.median(heights)))},
                "how far the swarm is spread": spread,
            },
            {
                f"Of {OTHERS} other seeds": f"{there} arrive",
                "Their height, in the middle": low(middle),
                **(
                    {"Valleys with somebody in them": f"{ground.found(move.after)} of {len(ground.lowest)}", "Valleys, with the other seeds": f"{valleys:.1f} on average"}
                    if len(ground.lowest) > 1 and ground.size == 2
                    else {}
                ),
                **facts,
            },
        )  # fmt: skip


def _say(way, ground, at, spread, valleys):
    if ground.far(at) < NEAR:
        if valleys > 1:
            return f"It has arrived, in {valleys} of the valleys at once."
        return "It has arrived at a lowest place."
    if way == "chance":
        return "Close by chance, and no closer with time. It does not learn."
    if spread < 0.05:
        return "They have all met, and not at a lowest place."
    return "The tries are used up, and it has not arrived."


def _method(way):
    return lambda s: _frames(way, s)


def _members(value, low=6, high=60):
    return Dial("members", "How many", value, low, high, whole=True)


PULLS = (
    Dial("inertia", "Inertia", 0.7298, 0, 1),
    Dial("own", "Pull of its own best", 1.4962, 0, 3),
    Dial("others", "Pull of the others", 1.4962, 0, 3),
)

SWARMS = Lab(
    "Swarms",
    "Many simple ones look for the lowest place. None of them has a map. What makes them a swarm is what they tell each other: the best place of all, only what a neighbour knows, a light in the dark, or a mere rumour. The lines are the ways of the last rounds.",
    {
        "flock": Method(
            "Particle swarm",
            "Everyone remembers its own best place and hears at once of the best one of all (Kennedy and Eberhart 1995).",
            _method("flock"),
            (_members(20), *PULLS),
        ),
        "ring": Method(
            "Particle swarm in a ring",
            "The same, but everyone hears only from two neighbours. News travels slowly, so there is more time to look elsewhere.",
            _method("ring"),
            (_members(20), *PULLS),
        ),
        "archive": Method(
            "Ants without ways (ACO_R)",
            "Where there are no ways, scent becomes a list of good places, and ants set out near one of them. It is close to an evolution that learns a cloud.",
            _method("archive"),
            (Dial("ants", "Ants", 10, 2, 40, whole=True), Dial("archive", "Places on the list", 20, 5, 50, whole=True), Dial("greed", "Chance for places far down the list", 0.3, 0.01, 1), Dial("spread", "Width of a throw", 0.85, 0.1, 2)),
        ),
        "flowers": Method(
            "Artificial bee colony",
            "Bees look near a flower, in one direction at a time. Good flowers draw more bees, and one that does not get better is left for a new one anywhere.",
            _method("flowers"),
            (_members(12, 4, 40), Dial("patience", "Visits without luck before it is given up", 24, 2, 200, whole=True)),
        ),
        "patches": Method(
            "Bees Algorithm",
            "Another one with bees, of the same years. Many bees search around the best places, and the patch gets smaller when nothing better is found.",
            _method("patches"),
            (Dial("sites", "Patches", 4, 1, 12, whole=True), Dial("scouts", "Scouts", 8, 0, 30, whole=True), Dial("wide", "Width of a patch", 0.6, 0.05, 2)),
        ),
        "bacteria": Method(
            "Bacterial foraging",
            "A bacterium cannot steer. It tumbles into a random direction and swims on while things get better. The healthy ones divide.",
            _method("bacteria"),
            (_members(20), Dial("step", "Length of a stroke", 0.1, 0.005, 0.5), Dial("washed", "Chance to be washed away", 0.1, 0, 1)),
        ),
        "lights": Method(
            "Glowworm swarm",
            "Low places make bright. Everyone follows somebody brighter in sight, and looks less far when it sees many. So the swarm falls apart into groups, one for each valley.",
            _method("lights"),
            (_members(40, 10, 80), Dial("sight", "How far they can see at most", 1.2, 0.2, 4), Dial("step", "Length of a step", 0.06, 0.01, 0.3)),
        ),
        "school": Method(
            "Fish school",
            "Fish that find better places get heavy, and the heavy ones say where the middle of the school is. It draws together when they have eaten, and opens when not.",
            _method("school"),
            (_members(20), Dial("step", "Length of the first steps", 0.4, 0.01, 1)),
        ),
        "rumour": Method(
            "Stochastic diffusion",
            "Nobody measures anything exactly. Everyone judges a part of its place against one other, and who is not content asks somebody else. Good places spread like a rumour.",
            _method("rumour"),
            (_members(40, 10, 100), Dial("blur", "How exactly it is told", 0.1, 0, 0.5)),
        ),
        "chance": Method("Pure chance", "New places anywhere. A swarm has to be better than this.", _method("chance"), (_members(20),)),
    },
    (GROUND, PAIRS, Dial("tries", "Places it may try", 1200, 100, 5000, whole=True), SEED),
    (
        Example(
            "News travels at once",
            "Four valleys of the same depth. Everybody hears of the best place in the same moment, so the whole swarm lands in one of them, with every one of 20 seeds. Yellow dots are the best places that each one has seen itself.",
            "flock",
            {"ground": "four"},
        ),
        Example(
            "News from neighbour to neighbour",
            "Everyone hears only from two others. Turquoise ones know of the best place already. 2.8 of the four valleys are found on average, not one. It takes longer for that: in the bent valley 8 of 20 arrive, and 16 when news travels at once.",
            "ring",
            {"ground": "four", "seed": 1},
        ),
        Example(
            "A light for every valley",
            "Glowworms follow a brighter one, but only as far as they can see. So the swarm falls apart into groups, and most valleys have one: 3.1 of four on average.",
            "lights",
            {"ground": "four"},
        ),
        Example(
            "A swarm in the trap",
            "The wide valley leads away from the deep hole. A swarm that shares everything runs into it together: 3 of 20 find the hole, fewer than by pure chance, where it is 7.",
            "flock",
            {"ground": "trap"},
        ),
        Example(
            "A rumour finds the hole",
            "The same ground. Nobody here remembers a best place. Who is not content asks somebody, or looks anywhere. Always some look elsewhere, and 18 of 20 find the hole.",
            "rumour",
            {"ground": "trap"},
        ),
        Example(
            "Bees among many bowls",
            "A bee changes one number at a time, and the bowls stand in rows and columns. That suits it: 20 of 20 arrive. In a narrow ditch that lies across, only 10 do.",
            "flowers",
            {"ground": "bowls"},
        ),
        Example(
            "Tumble and swim",
            "A bacterium does not know where it is better, only whether it is better than a moment ago. Long lines are those that swam on. Now and then the healthier half divides.",
            "bacteria",
            {"ground": "ditch"},
        ),
        Example(
            "Fish that get heavy",
            "Who finds something better eats and grows. The cross is the middle of the school, and heavy fish count more in it. All steps get shorter as the tries run out.",
            "school",
            {"ground": "ditch"},
        ),
    ),
    rules=False,
)  # fmt: skip
