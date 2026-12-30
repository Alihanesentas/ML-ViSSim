"""How much of a network can be cut away before it stops reading digits."""

from functools import lru_cache

import numpy as np

from labs.digits import SIDE, pictures
from labs.flat import Flat, Steps, chances
from labs.lab import (
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    cells,
    curve,
    dots,
    lines,
    percent,
    words,
)

LEARN, ROWS, STEPS, RATE = 1300, 48, 500, 0.01
NEURONS = 32
SIZES = (SIDE**2, NEURONS, 10)
ANSWERS = np.eye(10)


def data():
    x, y = pictures()
    return x[:LEARN], y[:LEARN], x[LEARN:], y[LEARN:]


def learn(net, mask, steps, rng):
    """Goes on learning. What was cut stays cut."""
    x, y, *_ = data()
    adam = Steps(len(net.w), RATE)
    net.w = net.w * mask
    for _ in range(steps):
        some = rng.integers(0, len(x), ROWS)
        seen = net.through(x[some])
        pull = (chances(seen[-1]) - ANSWERS[y[some]]) / ROWS
        net.w = (net.w + adam.step(net.slopes(seen, pull) * mask)) * mask


def right(net):
    *_, x, y = data()
    return float((net(x).argmax(axis=1) == y).mean())


# What a weight is worth. The smallest ones go first.


def by_size(net, _rng):
    return np.abs(net.w)


def by_slope(net, _rng):
    """How much the cost would change if it fell along a straight line."""
    x, y, *_ = data()
    seen = net.through(x)
    return np.abs(net.w * net.slopes(seen, (chances(seen[-1]) - ANSWERS[y]) / len(x)))


def by_harm(net, _rng):
    """Optimal brain damage: in a valley the slope is 0, and the bend says how much the cost rises."""
    x, *_ = data()
    seen, bend = net.through(x), 0
    sure = chances(seen[-1])
    for k in range(10):
        pull = np.sqrt(sure[:, [k]]) * (ANSWERS[k] - sure)
        bend = bend + net.slopes(seen, pull, "squares") / len(x)
    return bend * net.w**2 / 2


def by_chance(net, rng):
    return rng.random(len(net.w))


def by_neuron(net, _rng):
    """All weights of a neuron are worth the same: what comes in times what goes out."""
    (into, shift), (out, end) = net.parts()
    worth = np.linalg.norm(into, axis=0) * np.linalg.norm(out, axis=1)
    return np.concatenate(
        [np.tile(worth, SIDE**2), 0 * shift, np.repeat(worth, 10), 0 * end]
    ) + 1e-9 * np.arange(len(net.w))


def cut(net, mask, worth, left):
    """Keeps this share of all connections. Shifts are never cut."""
    free = ~net.shifts
    order = np.where(free & (mask > 0), worth, -np.inf)
    keep = np.argsort(-order, kind="stable")[: max(round(left * free.sum()), 1)]
    out = net.shifts.astype(float)
    out[keep] = mask[keep]
    return out


@lru_cache(maxsize=8)
def _whole(seed):
    """The network before anything is cut, and its first weights."""
    rng = np.random.default_rng([seed, 21])
    net = Flat(SIZES, rng)
    start = net.w.copy()
    learn(net, np.ones(len(start)), STEPS, rng)
    return start, net.w


def _rounds(way, s):
    """After every cut, and after learning on: (share left, was it only just cut, weights, mask, right)."""
    rng = np.random.default_rng([s.seed, 22])
    start, learned = _whole(s.seed)
    net = Flat(SIZES, np.random.default_rng([s.seed, 23]))
    other = net.w.copy()
    net.w, mask = learned.copy(), np.ones(len(start))
    yield 1.0, False, net.w, mask, right(net)
    worth = {"slope": by_slope, "harm": by_harm, "chance": by_chance, "neurons": by_neuron}.get(
        way, by_size
    )
    for k in range(1, s.rounds + 1):
        left = (s.left / 100) ** (k / s.rounds)
        mask = cut(net, mask, worth(net, rng), left)
        if way in ("ticket", "fresh"):
            net.w = (start if way == "ticket" else other) * mask
            yield left, True, net.w, mask, right(net)
            learn(net, mask, STEPS, rng)
            yield left, False, net.w, mask, right(net)
            if way == "fresh":
                # The connections are those of the ticket, so the next cut needs its weights.
                net.w = start * mask
                learn(net, mask, STEPS, np.random.default_rng([s.seed, 24, k]))
            continue
        net.w = net.w * mask
        yield left, True, net.w, mask, right(net)
        learn(net, mask, s.again, rng)
        yield left, False, net.w, mask, right(net)


BOX = (0, 1.6, 16, 9)
GAP, TILE = 1.12, 1.0
LEFT, WIDE = 10.5, 5.2


def _tile(k):
    column, row = k % 8, k // 8
    return [0.15 + GAP * column, 7.6 - 1.45 * row, 0.15 + GAP * column + TILE, 8.6 - 1.45 * row]


def _across(share, last):
    return LEFT + WIDE * np.log(1 / np.asarray(share)) / np.log(1 / min(last, 0.99))


def _up(good):
    return 3.4 + 5.1 * np.asarray(good)


def _frames(way):
    def run(s):
        last = s.left / 100
        marks = [v for v in (1, 0.3, 0.1, 0.03, 0.01) if v >= 0.98 * last]
        paper = [
            *(cells([[1]], _tile(k), tint="soft", alpha=0.16) for k in range(NEURONS)),
            lines([[(LEFT, _up(v)), (LEFT + WIDE, _up(v))] for v in (0, 0.5, 1)], "soft", width=1, alpha=0.3),
            words([(LEFT - 0.5, _up(v)) for v in (0.5, 1)], ["50 %", "100 %"], color="soft", size=11),
            words([(_across(v, last), 3.05) for v in marks], [percent(v).replace(".0", "") for v in marks], color="soft", size=11),
            words([(4.6, 2.85), (LEFT + WIDE / 2, 2.55)], ["32 neurons", "what is left"], color="soft", size=12),
        ]  # fmt: skip
        free = ~Flat(SIZES, np.random.default_rng(0)).shifts
        x, *_ = data()
        dark = np.repeat(x.mean(axis=0) < 0.01, NEURONS)
        cuts, after, big, whole = [], [], None, None
        rounds = list(_rounds(way, s))
        for step, (left, just, w, mask, good) in enumerate(rounds):
            net = Flat(SIZES, np.random.default_rng(0))
            net.w = w
            table = net.parts()[0][0]
            kept = net.parts(mask)[0][0]
            big = big or float(np.abs(table).max())
            whole = good if whole is None else whole
            (cuts if just else after).append((left, good))
            tiles = np.sign(table) * np.sqrt(np.minimum(np.abs(table) / big, 1)) * kept
            layers = [
                *paper,
                *(
                    cells(tiles[:, k].reshape(SIDE, SIDE), _tile(k), alpha=1)
                    for k in range(NEURONS)
                ),
            ]
            if cuts:
                at = np.array([(1.0, whole), *cuts])
                layers.append(curve(_across(at[:, 0], last), _up(at[:, 1]), 1, width=2, dash=True))
            at = np.array(after)
            layers += [
                curve(_across(at[:, 0], last), _up(at[:, 1]), 0, width=3),
                dots(np.column_stack([_across(at[:, 0], last), _up(at[:, 1])]), 0),
                dots([(_across(left, last), _up(good))], 1 if just else 0, size=1.7),
            ]
            used = int((kept.any(axis=0) & net.parts(mask)[1][0].any(axis=1)).sum())
            idle = float(dark[kept.ravel() > 0].mean()) if kept.any() else 0.0
            yield Frame(
                step,
                _say(way, just, good, whole, left, step == len(rounds) - 1, s.again),
                layers,
                [
                    (percent(good), "of new digits are right"),
                    (percent(left), "of the connections are left"),
                ],
                {
                    "right in %": {
                        "after learning on": 100 * after[-1][1],
                        "just cut": 100 * cuts[-1][1] if cuts else 100 * whole,
                    }
                },
                {
                    "Connections": f"{int(mask[free].sum())} of {int(free.sum())}",
                    "Neurons still in use": f"{used} of {NEURONS}",
                    "Of what is kept, from dots that are nearly always dark": percent(idle),
                },
                BOX,
            )

    return run


def _say(way, just, good, whole, left, over, again):
    if left == 1:
        return "The whole network. Every connection is there."
    if just:
        if way == "ticket":
            return "The smallest are cut, and all others go back to where they once began."
        if way == "fresh":
            return "The same connections as with the ticket, and all of them begin somewhere else."
        return (
            "It is cut, and that hurts. Now the rest may learn on."
            if whole - good > 0.1
            else "It is cut, and hardly anything happens."
        )
    if good > whole - 0.02:
        return f"{percent(1 - left)} are gone, and it reads as well as before."
    if good > 0.8:
        return "What is left makes up for most of it."
    if over and good < 0.5:
        return "Now too much is gone."
    return "Learning on helps, but no longer enough." if again else "Nobody lets it learn on."


PRUNING = Lab(
    "Cutting a network down",
    "On the left is what each neuron looks for in a digit: blue wants light, orange wants dark, gray is cut. On the right, how many new digits are read right as less and less is left. The dashed line is right after each cut, the other one after the rest has learned on.",
    {
        "size": Method(
            "The smallest go",
            "A weight close to zero does little, so it goes first. This is what is mostly done.",
            _frames("size"),
        ),
        "slope": Method(
            "Size times slope",
            "What the cost would change if it went along a straight line down to zero (SNIP).",
            _frames("slope"),
        ),
        "harm": Method(
            "The least harm (OBD)",
            "In a valley the slope is zero and says nothing. The bend of the valley tells how much the cost will rise.",
            _frames("harm"),
        ),
        "neurons": Method(
            "Whole neurons",
            "All connections of a neuron go at once. A computer saves time only with this kind.",
            _frames("neurons"),
        ),
        "ticket": Method(
            "Back to the start (lottery ticket)",
            "After each cut what is left goes back to its very first values and learns everything again.",
            _frames("ticket"),
        ),
        "fresh": Method(
            "The same, from another start",
            "The connections of the ticket, but with new first values. Is it the connections or where they began?",
            _frames("fresh"),
        ),
        "chance": Method(
            "Pure chance",
            "Any connection may go.",
            _frames("chance"),
        ),
    },
    (
        Dial("left", "What is left at the end, in %", 2.5, 1, 50, fine=True),
        Dial("rounds", "Cuts until then", 12, 1, 20, whole=True),
        Dial("again", "Steps to learn after each cut", 120, 0, 300, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Four fifths for nothing",
            "The smallest weights go, a few at a time, and the rest learns on after each cut. With a fifth of the connections it still reads 96 % of the new digits, with all of them 98 %. After that it goes downhill.",
            "size",
        ),
        Example(
            "Large and useless",
            "Now what counts is how much harm a cut does. With a tenth of the connections 96 % are right, against 89 % when the smallest go. Look at the edges of the pictures: the smallest-first rule keeps many weights that look at dots which are always dark. They have never learned anything, so they are as large as on the first day.",
            "harm",
        ),
        Example(
            "Any connection may go",
            "By pure chance it falls much sooner: 78 % are right with a tenth of the connections. Half of them can go even so.",
            "chance",
        ),
        Example(
            "The lottery ticket",
            "What is left goes back to its first values, learns again, and does very well. It was said that these connections had won in a lottery by where they began. See the next example.",
            "ticket",
            {"left": 5, "rounds": 8},
        ),
        Example(
            "Another start does as well",
            "The same connections with other first values are just as good here. In this small network it matters which connections are left, not where they began. In larger ones on harder pictures the start did matter.",
            "fresh",
            {"left": 5, "rounds": 8},
        ),
        Example(
            "Nobody lets it learn on",
            "Cut at once and never taught again. The dashed line and the other one are the same, and a fifth of the connections is no longer enough.",
            "size",
            {"again": 0, "left": 5, "rounds": 8},
        ),
    ),
    rules=False,
)  # fmt: skip
