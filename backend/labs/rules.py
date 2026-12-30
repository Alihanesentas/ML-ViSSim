"""Rules that fight: a crowd of small rules that together know the answer, and detectors that fill up
all that is not normal."""

from dataclasses import dataclass

import numpy as np

from labs.lab import Choice, Dial, Example, Frame, Lab, Method, cells, dots, lines, percent, shown

OTHERS = 3  # so many other seeds show whether it is chance
SIDE = 40  # the plane is checked at so many places in each direction
REWARD = 1000.0  # what a right answer is worth

TASKS = {
    "squares": ("nine squares", lambda x, y: (np.floor(3 * x) + np.floor(3 * y)) % 2 < 1),
    "slope": ("a slanted line", lambda x, y: y > 0.75 * x + 0.12),
    "ring": ("a ring", lambda x, y: np.abs(np.hypot(x - 0.5, y - 0.5) - 0.3) < 0.1),
    "corner": ("one box", lambda x, y: (x > 0.3) & (x < 0.8) & (y > 0.2) & (y < 0.6)),
}


def truth(task, at):
    """1 for orange and 0 for blue."""
    return TASKS[task][1](at[:, 0], at[:, 1]).astype(int)


def places():
    middle = (np.arange(SIDE) + 0.5) / SIDE
    return np.stack(np.meshgrid(middle, middle), axis=-1).reshape(-1, 2)


ALL = places()

# ---- XCS, as in the description by Butz and Wilson (2001), with boxes as in Stone and Bull (2003)

BETA, ALPHA, ERROR, POWER = 0.2, 0.1, 10.0, 5
GA_EVERY, CROSSED, CHANGED, JUMP = 12, 0.8, 0.04, 0.1
OLD, DELTA = 20, 0.1  # when a rule is old enough to be judged, and what a weak one is
WHERE = {"says": 4, "worth": 5, "error": 6, "fit": 7, "count": 8, "age": 9, "stamp": 10, "size": 11}


def _column(k):
    return property(lambda self: self.table[: self.many, k])


class Rules:
    """All rules in one table. A rule is a box and an answer, and it can stand for several equal
    ones. `stamp` is when it was last allowed to breed, `size` how many rules it meets at a place."""

    low, high = _column(slice(0, 2)), _column(slice(2, 4))
    says, worth, error, fit, count, age, stamp, size = (_column(k) for k in WHERE.values())

    def __init__(self, most=2000):
        self.table, self.many = np.zeros((most, 12)), 0

    def add(self, low, high, says, worth, error, fit, stamp, size):
        self.table[self.many] = (*low, *high, says, worth, error, fit, 1, 0, stamp, size)
        self.many += 1

    def drop(self, gone):
        keep = np.ones(self.many, dtype=bool)
        keep[gone] = False
        left = self.table[: self.many][keep]
        self.many = len(left)
        self.table[: self.many] = left

    def fits(self, at):
        """Which boxes hold which place: a table, places down and rules across."""
        x, y = np.atleast_2d(at).T[..., None]
        left, low, right, high = self.table[: self.many, :4].T
        return (x >= left) & (x <= right) & (y >= low) & (y <= high)


def told(rules, inside, reward):
    """What the rules of an action set learn from one reward, in the order of the description."""
    ages = rules.age[inside] + 1
    rules.age[inside] = ages
    # A young rule takes the plain mean, and an old one moves by a fifth.
    rate = np.maximum(1 / ages, BETA)
    rules.error[inside] += rate * (np.abs(reward - rules.worth[inside]) - rules.error[inside])
    rules.worth[inside] += rate * (reward - rules.worth[inside])
    crowd = rules.count[inside].sum()
    rules.size[inside] += rate * (crowd - rules.size[inside])
    share = sharp(rules.error[inside]) * rules.count[inside]
    rules.fit[inside] += BETA * (share / share.sum() - rules.fit[inside])


def sharp(error):
    """How accurate a rule is: 1 if its error is small, and then it falls off quickly."""
    return np.where(error < ERROR, 1.0, ALPHA * (np.maximum(error, ERROR) / ERROR) ** -POWER)


def wider(rules, k):
    """The rules that say the same as k and hold its whole box, if they are old and accurate."""
    left, low, right, high, says = rules.table[: rules.many, :5].T
    fits = (
        (says == says[k])
        & (rules.age > OLD)
        & (rules.error < ERROR)
        & (left <= left[k])
        & (low <= low[k])
        & (right >= right[k])
        & (high >= high[k])
    )
    fits[k] = False
    return np.flatnonzero(fits)


class XCS:
    def __init__(self, s, rng):
        self.s, self.rng, self.now, self.rules = s, rng, 0, Rules()

    def see(self, at, orange):
        """One example: match, choose, get the reward, learn, and now and then breed."""
        self.now += 1
        rules, rng = self.rules, self.rng
        for says in (0, 1):
            match = rules.fits(at)[0]
            if not (match & (rules.says == says)).any():
                spread = rng.random((2, 2)) * self.s.box
                rules.add(at - spread[0], at + spread[1], says, 10, 0, 0.01, self.now, 1)
                self.shrink()
        match = rules.fits(at)[0]
        chosen = int(rng.integers(2))
        inside = np.flatnonzero(match & (rules.says == chosen))
        if not len(inside):
            return
        told(rules, inside, REWARD * (chosen == orange))
        inside = self.merge(inside)
        count = rules.count[inside]
        if self.now - (rules.stamp[inside] * count).sum() / count.sum() > GA_EVERY:
            self.breed(inside)

    def merge(self, inside):
        """An accurate rule swallows the smaller boxes inside it."""
        rules = self.rules
        good = inside[(rules.age[inside] > OLD) & (rules.error[inside] < ERROR)]
        if not len(good):
            return inside
        one = good[np.argmax(np.prod(rules.high[good] - rules.low[good], axis=1))]
        within = (rules.low[inside] >= rules.low[one]) & (rules.high[inside] <= rules.high[one])
        held = inside[within.all(axis=1) & (inside != one)]
        if not len(held):
            return inside
        rules.count[one] += rules.count[held].sum()
        kept = np.setdiff1d(inside, held)
        rules.drop(held)
        return kept - np.searchsorted(held, kept)

    def breed(self, inside):
        """Two parents by lot, the fitter ones more often, two children, and somebody has to go."""
        rules, rng = self.rules, self.rng
        rules.stamp[inside] = self.now
        fit = np.maximum(rules.fit[inside], 1e-12)
        parents = inside[rng.choice(len(inside), 2, p=fit / fit.sum())]
        boxes = [np.stack([rules.low[k], rules.high[k]], axis=1) for k in parents]
        crossed = rng.random() < CROSSED
        if crossed:
            swap = rng.random((2, 2)) < 0.5
            boxes = [np.where(swap, boxes[1], boxes[0]), np.where(swap, boxes[0], boxes[1])]
        old = {
            name: [getattr(rules, name)[k] for k in parents]
            for name in ("says", "worth", "error", "fit", "size")
        }
        born = []
        for j in (0, 1):
            box = boxes[j] + (rng.random((2, 2)) < CHANGED) * rng.uniform(-JUMP, JUMP, (2, 2))
            box = np.sort(box, axis=1)
            says = old["says"][j] if rng.random() >= CHANGED else 1 - old["says"][j]
            both = (0, 1) if crossed else (j,)
            worth, error, fit = (sum(old[name][i] for i in both) / len(both) for name in ("worth", "error", "fit"))  # fmt: skip
            born.append(
                (box[:, 0], box[:, 1], says, worth, error, 0.1 * fit, self.now, old["size"][j])
            )
        for one in born:
            rules.add(*one)
            k = rules.many - 1
            same = wider(rules, k)
            if len(same):
                rules.count[same[rng.integers(len(same))]] += 1
                rules.drop(k)
            self.shrink()

    def shrink(self):
        """If there are too many, one goes: rather one from a full place, and rather a weak one."""
        rules = self.rules
        if rules.count.sum() <= self.s.crowd:
            return
        mean = rules.fit.sum() / rules.count.sum()
        each = rules.fit / rules.count
        vote = rules.size * rules.count
        weak = (rules.age > OLD) & (each < DELTA * mean)
        vote = np.where(weak, vote * mean / np.maximum(each, 1e-12), vote)
        k = int(self.rng.choice(len(vote), p=vote / vote.sum()))
        if rules.count[k] > 1:
            rules.count[k] -= 1
        else:
            rules.drop(k)

    def answers(self, at):
        """1, 0, or 0.5 where no box is. Every rule that fits speaks as loudly as it is fit."""
        rules, fits = self.rules, self.rules.fits(at)
        said = []
        for says in (0, 1):
            loud = fits * (rules.says == says) * rules.fit
            total = loud.sum(axis=1)
            said.append(np.where(total > 0, (loud * rules.worth).sum(axis=1) / np.maximum(total, 1e-12), -1))  # fmt: skip
        return np.where(said[0] == said[1], 0.5, (said[1] > said[0]).astype(float))


class ZCS:
    """The simpler one: a rule is as strong as what it earned, and the reward is shared."""

    TAX, START, BREEDS, CROSSES = 0.1, 20.0, 0.25, 0.5

    def __init__(self, s, rng):
        self.s, self.rng, self.now, self.rules = s, rng, 0, Rules()

    def see(self, at, orange):
        self.now += 1
        rules, rng = self.rules, self.rng
        match = rules.fits(at)[0]
        mean = rules.fit.mean() if rules.many else self.START
        if rules.fit[match].sum() < 0.5 * mean or not match.any():
            spread = rng.random((2, 2)) * self.s.box
            self.add(at - spread[0], at + spread[1], int(rng.integers(2)), mean)
            match = rules.fits(at)[0]
        here = np.flatnonzero(match)
        strong = rules.fit[here]
        says = rules.says[rng.choice(here, p=strong / strong.sum())]
        inside, others = here[rules.says[here] == says], here[rules.says[here] != says]
        rules.fit[inside] += BETA * (REWARD * (says == orange) / len(inside) - rules.fit[inside])
        rules.fit[others] *= 1 - self.TAX
        if rng.random() < self.BREEDS:
            self.breed()

    def breed(self):
        rules, rng = self.rules, self.rng
        two = rng.choice(rules.many, 2, p=rules.fit / rules.fit.sum())
        rules.fit[two] /= 2
        strong = rules.fit[two].copy()
        boxes = [np.stack([rules.low[k], rules.high[k]], axis=1) for k in two]
        says = rules.says[two].copy()
        if rng.random() < self.CROSSES:
            swap = rng.random((2, 2)) < 0.5
            boxes = [np.where(swap, boxes[1], boxes[0]), np.where(swap, boxes[0], boxes[1])]
            strong[:] = strong.mean()
        for box, one, fit in zip(boxes, says, strong, strict=True):
            box = box + (rng.random((2, 2)) < CHANGED) * rng.uniform(-JUMP, JUMP, (2, 2))
            box = np.sort(box, axis=1)
            self.add(box[:, 0], box[:, 1], one if rng.random() >= CHANGED else 1 - one, fit)

    def add(self, low, high, says, fit):
        rules = self.rules
        if rules.many >= self.s.crowd:
            weak = 1 / np.maximum(rules.fit, 1e-9)
            rules.drop(int(self.rng.choice(rules.many, p=weak / weak.sum())))
        rules.add(low, high, says, 0, 0, max(fit, 1e-9), self.now, 1)

    def answers(self, at):
        rules, fits = self.rules, self.rules.fits(at)
        said = [(fits * (rules.says == says) * rules.fit).sum(axis=1) for says in (0, 1)]
        return np.where(said[0] == said[1], 0.5, (said[1] > said[0]).astype(float))


@dataclass
class Look:
    seen: int  # so many examples
    answers: np.ndarray
    boxes: list  # low, high, what it says, how much it counts
    rules: int
    facts: dict


def _crowd(kind):
    def run(s, seed, brief=False):
        rng = np.random.default_rng([seed, 51])
        one = kind(s, rng)
        at = rng.random((s.examples, 2))
        orange = truth(s.task, at).tolist()
        pace = s.examples if brief else max(s.examples // 100, 1)
        for begin in range(0, s.examples, pace):
            for k in range(begin, min(begin + pace, s.examples)):
                one.see(at[k], orange[k])
            rules = one.rules
            loud, facts = rules.fit, {}
            if kind is XCS:
                good = (rules.error < ERROR) & (rules.age > OLD) & (rules.worth > REWARD / 2)
                # Rules that are always wrong are of use too, but they would be drawn in the wrong colour.
                loud = np.where(rules.worth > REWARD / 2, loud * (0.4 + 0.6 * good), 0)
                facts = {"Accurate rules": str(int(good.sum()))}
            best = [k for k in np.argsort(-loud, kind="stable")[:30] if loud[k] > 0]
            top = max(loud.max(), 1e-9)
            boxes = [(rules.low[k].copy(), rules.high[k].copy(), int(rules.says[k]), float(loud[k] / top)) for k in best]  # fmt: skip
            yield Look(one.now, one.answers(ALL), boxes, rules.many, facts)

    return run


# ---- whole lists of rules breed


def obeyed(lists, at):
    """What every list says: the first rule that fits decides, and where none fits it is blue."""
    x, y = at.T
    box = lists[..., :4, None]
    fits = (x >= box[:, :, 0]) & (y >= box[:, :, 1]) & (x <= box[:, :, 2]) & (y <= box[:, :, 3])
    says = np.where(fits.any(axis=1), np.take_along_axis(lists[..., 4], fits.argmax(axis=1), axis=1), 0)  # fmt: skip
    return says.astype(int)


def _any_lists(s, rng, count):
    middle, half = rng.random((count, s.long, 2)), rng.random((count, s.long, 2)) * s.box
    says = rng.integers(2, size=(count, s.long, 1))
    return np.concatenate([middle - half, middle + half, says], axis=2)


def _shown(lists, points, seen):
    best = lists[int(np.argmax(points))]
    boxes = [(one[:2], one[2:4], int(one[4]), 1 - 0.6 * k / len(best)) for k, one in enumerate(best)]  # fmt: skip
    facts = {"Its examples right": percent(float(points.max()))}
    return Look(seen, obeyed(best[None], ALL)[0], boxes, len(best), facts)


def lists(s, seed, brief=False):
    """Every member is a whole list of rules. Lists are crossed rule by rule."""
    rng = np.random.default_rng([seed, 52])
    at = rng.random((s.points, 2))
    orange = truth(s.task, at)
    group = _any_lists(s, rng, s.members)
    points = (obeyed(group, at) == orange).mean(axis=1)
    yield _shown(group, points, s.members)
    for k in range(1, s.rounds):
        pairs = rng.integers(s.members, size=(2, s.members, 3))
        one, other = (trio[np.arange(s.members), np.argmax(points[trio], axis=1)] for trio in pairs)
        # Two cuts, so that a piece of the second list comes into the first one.
        cuts = np.sort(rng.integers(s.long + 1, size=(s.members, 2)), axis=1)
        place = np.arange(s.long)
        swap = (place >= cuts[:, :1]) & (place < cuts[:, 1:]) & (rng.random((s.members, 1)) < 0.7)
        born = np.where(swap[..., None], group[other], group[one])
        shape = (s.members, s.long, 4)
        born[..., :4] += rng.normal(0, JUMP, shape) * (rng.random(shape) < 1 / s.long)
        flip = rng.random(shape[:2]) < 0.3 / s.long
        born[..., 4] = np.where(flip, 1 - born[..., 4], born[..., 4])
        born[0] = group[int(np.argmax(points))]
        group, points = born, (obeyed(born, at) == orange).mean(axis=1)
        if not brief or k == s.rounds - 1:
            yield _shown(group, points, s.members * (k + 1))


def chance(s, seed, brief=False):
    """As many lists as breed in the other method, all of them thrown together."""
    rng = np.random.default_rng([seed, 53])
    at = rng.random((s.points, 2))
    orange, best = truth(s.task, at), None
    for k in range(s.rounds):
        group = _any_lists(s, rng, s.members)
        if best is not None:
            group[0] = best
        points = (obeyed(group, at) == orange).mean(axis=1)
        best = group[int(np.argmax(points))].copy()
        if not brief or k == s.rounds - 1:
            yield _shown(group, points, s.members * (k + 1))


# ---- negative selection with detectors of any size (V-detector, Ji and Dasgupta 2004)


def detectors(s, seed, brief=False):
    """It only ever sees normal examples. A detector may be as large as it can be without touching
    one, and once nearly every try lands inside one, it is enough."""
    rng = np.random.default_rng([seed, 54])
    at = rng.random((20 * s.normal, 2))
    normal = at[truth(s.task, at) == 1][: s.normal]
    middles, sizes = np.zeros((0, 2)), np.zeros(0)
    tries, held, idle, enough = 0, 0, 0, round(1 / (1 - s.cover))
    answers = np.ones(len(ALL))
    # It also gives up if there is no room, because everything is close to a normal one.
    while held < enough and len(sizes) < 300 and idle < 1000:
        place = rng.random(2)
        tries += 1
        if len(sizes) and (np.hypot(*(middles - place).T) < sizes).any():
            held += 1
            continue
        idle += 1
        size = float(np.hypot(*(normal - place).T).min()) - s.near
        if size <= 0:
            continue
        held = idle = 0
        middles, sizes = np.vstack([middles, place]), np.append(sizes, size)
        answers = np.where(np.hypot(*(ALL - place).T) < size, 0, answers)
        if not brief:
            yield Look(tries, answers, [(normal, middles.copy(), sizes.copy())], len(sizes), {})
    yield Look(tries, answers, [(normal, middles.copy(), sizes.copy())], len(sizes), {})


WAYS = {"xcs": _crowd(XCS), "zcs": _crowd(ZCS), "lists": lists, "detectors": detectors, "chance": chance}  # fmt: skip


def right(look, task):
    return float((look.answers == truth(task, ALL)).mean())


def ends(way, s):
    """How much of the plane is right with the other seeds, in the middle and at worst, and how many
    rules they have in the middle."""
    all_ = [[*WAYS[way](s, 1000 + s.seed + k, brief=True)][-1] for k in range(OTHERS)]
    parts = [right(one, s.task) for one in all_]
    return float(np.median(parts)), min(parts), int(np.median([one.rules for one in all_]))


# ---- pictures


def _ring(middle, size):
    turn = np.linspace(0, 2 * np.pi, 19)
    return np.column_stack([middle[0] + size * np.cos(turn), middle[1] + size * np.sin(turn)])


def _frames(way, s):
    history = [*WAYS[way](s, s.seed)]
    if len(history) == 1:
        history *= 2
    middle, worst, rules = ends(way, s)
    real, last = truth(s.task, ALL), len(history) - 1
    examples = np.random.default_rng([s.seed, 55]).random((140, 2))
    color = np.where(truth(s.task, examples) == 1, 1, 0)
    share = max(real.mean(), 1 - real.mean())
    for k in sorted(shown(last, 80)):
        one = history[k]
        part = right(one, s.task)
        gaps = float((one.answers == 0.5).mean())
        ground = cells((0.5 - one.answers).reshape(SIDE, SIDE)[::-1], (0, 0, 1, 1), alpha=0.55)
        if way == "detectors":
            normal, middles, sizes = one.boxes[0]
            over = [
                lines([_ring(m, r) for m, r in zip(middles, sizes, strict=True)], 0, width=1.3, alpha=0.7),
                dots(normal, 1, size=0.9),
            ] if len(sizes) else [dots(normal, 1, size=0.9)]  # fmt: skip
        else:
            over = [dots(examples, color, size=0.75, alpha=0.8)]
            if one.boxes:
                sides = [
                    np.clip([(a, b), (c, b), (c, d), (a, d), (a, b)], -0.01, 1.01)
                    for (a, b), (c, d), _says, _loud in one.boxes
                ]
                tones = [says for _low, _high, says, _loud in one.boxes]
                loud = [round(0.25 + 0.75 * x[3], 2) for x in one.boxes]
                over.append(lines(sides, tones, width=[1 + 2 * x for x in loud], alpha=loud))
        yield Frame(
            k,
            _say(way, part, share, gaps) if k == last else SAYS[way],
            [ground, *over],
            [
                (percent(part), "of the plane right"),
                (str(one.rules), COUNTS[way]),
            ],
            {"of the plane right, in %": 100 * part, COUNTS[way]: one.rules},
            {
                SEEN[way]: str(one.seen),
                **one.facts,
                f"{OTHERS} other seeds, middle": percent(middle),
                "The worst of them": percent(worst),
                "Always the same answer": percent(share),
            },
            (-0.03, -0.03, 1.03, 1.03),
        )


SEEN = {
    "xcs": "Examples seen",
    "zcs": "Examples seen",
    "lists": "Lists tried",
    "chance": "Lists tried",
    "detectors": "Places tried",
}
COUNTS = {
    "xcs": "different rules",
    "zcs": "rules",
    "lists": "rules in the best list",
    "chance": "rules in the best list",
    "detectors": "detectors",
}
SAYS = {
    "xcs": "Every box is a rule with an answer. A rule breeds if it is never wrong about what it is worth.",
    "zcs": "Every box is a rule with an answer. A rule breeds if it earned much.",
    "lists": "This is the best list of rules. The first box that holds a place decides, and outside of all it is blue.",
    "chance": "This is the best of all lists that were thrown together so far.",
    "detectors": "It only knows the orange dots. A detector grows until it nearly touches one.",
}


def _say(way, part, share, gaps):
    if way == "detectors":
        return "What no detector covers counts as normal. Nobody ever showed it what is not normal."
    if part <= share + 0.02:
        return (
            f"No better than giving the same answer everywhere, which is right in {percent(share)}."
        )
    if gaps > 0.03:
        return (
            f"For {percent(gaps)} of the plane the rules don't agree on an answer or there is none."
        )
    if part > 0.98:
        return "Nearly the whole plane is right. The rules can be read one by one."
    return "Most of the plane is right. What is still wrong lies along the borders."


def _method(way):
    return lambda s: _frames(way, s)


CROWD = (
    Dial("examples", "Places to learn from", 5000, 200, 8000, whole=True),
    Dial("crowd", "Rules at most", 400, 50, 800, whole=True),
    Dial("box", "Size of a new box", 0.3, 0.05, 1.0),
)
LISTS = (
    Dial("rounds", "Rounds", 100, 5, 200, whole=True),
    Dial("members", "Lists in a round", 60, 10, 100, whole=True),
    Dial("long", "Rules in a list", 12, 2, 20, whole=True),
    Dial("points", "Places to learn from", 300, 50, 600, whole=True),
    Dial("box", "Size of a new box", 0.3, 0.05, 1.0),
)
RULES = Lab(
    "Rules that fight",
    "Here nobody has the whole answer. Each rule is a box on the plane and says orange or blue inside it. In a crowd the rules live next to each other, compete for the same places and breed. In the end they are an answer only together, and one that can be read.",
    {
        "xcs": Method("A crowd of accurate rules (XCS)", "A rule counts if it knows exactly what its answer is worth, even if that is nothing. So wide rules that are only often right die out, and wide ones that are always right swallow the small ones (Wilson 1995, with boxes as in Stone and Bull 2003).", _method("xcs"), CROWD),
        "zcs": Method("A crowd of rich rules (ZCS)", "The one before it: a rule counts as much as it earns, and rules that are right at the same place share the pay (Wilson 1994).", _method("zcs"), CROWD),
        "lists": Method("Whole lists breed", "Every member is a whole list of rules, and the lists compete, not the rules (Smith 1980, the way of Pittsburgh).", _method("lists"), LISTS),
        "detectors": Method("Detectors for what is not normal", "As the body learns to tell itself from others: detectors that touch something of its own are thrown away. These may have any size (Forrest and others 1994, Ji and Dasgupta 2004).", _method("detectors"), (
            Dial("normal", "Normal examples", 200, 10, 600, whole=True),
            Dial("near", "Distance to a normal one", 0.05, 0.0, 0.2),
            Dial("cover", "Covered when it stops", 0.99, 0.5, 0.995),
        )),
        "chance": Method("Lists by pure chance", "As many lists, but nobody breeds.", _method("chance"), LISTS),
    },
    (
        Choice("task", "What is orange", {name: one[0] for name, one in TASKS.items()}),
        Dial("seed", "Seed", 1, 0, 99, whole=True),
    ),
    (
        Example("Nine squares", "Orange boxes say orange, blue ones blue. Each rule only looks after its own place. At first there are far too many of them, and then a few good ones take over.", "xcs", {"task": "squares"}),
        Example("One box", "The answer is a single box. The crowd finds it, and most of the other rules are swallowed.", "xcs", {"task": "corner"}),
        Example("Boxes on a slope", "Boxes have to build a slanted line out of steps. It works, but it takes many of them.", "xcs", {"task": "slope"}),
        Example("Rich is not right", "Here a rule breeds if it earned much. A huge box that is right most of the time earns a lot, and the small exact ones starve. In the end the answer is the same everywhere.", "zcs", {"task": "corner"}),
        Example("Lists against lists", "Whole lists of twelve rules breed. The first box that holds a place decides, so the order counts too.", "lists", {"task": "squares"}),
        Example("Only the normal ones", "These detectors have never seen a blue example. They fill up all the room that the normal ones leave.", "detectors", {"task": "ring"}),
    ),
    equal=False,
)  # fmt: skip
