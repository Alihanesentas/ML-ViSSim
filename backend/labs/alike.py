"""Learning without names: two views of the same digit belong together, and that is all it is told."""

from functools import lru_cache

import numpy as np

from labs.digits import SIDE, pictures
from labs.flat import Flat, Steps
from labs.lab import (
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    cells,
    lines,
    percent,
    shown,
    words,
)

LEARN, ROWS, RATE, HIDDEN = 1300, 96, 0.005, 128
SETS = {"five": (0, 1, 2, 4, 7), "four": (3, 5, 8, 9), "all": tuple(range(10))}
WARM = 0.5  # how much the nearest strangers count more than the others, on the circle


@lru_cache(maxsize=4)
def digits(some):
    x, y = pictures()
    mine = np.isin(y, SETS[some])
    old, new = np.flatnonzero(mine[:LEARN]), LEARN + np.flatnonzero(mine[LEARN:])
    return x[old], y[old], x[new], y[new]


def view(x, rng, push, noise):
    """The same digits a little moved, darker or lighter, and with some noise."""
    n, edge = len(x), 2
    wide = np.pad(x.reshape(n, SIDE, SIDE), ((0, 0), (edge, edge), (edge, edge)))
    row, column = rng.integers(edge - push, edge + push + 1, (2, n))
    rows = row[:, None, None] + np.arange(SIDE)[None, :, None]
    columns = column[:, None, None] + np.arange(SIDE)[None, None, :]
    out = wide[np.arange(n)[:, None, None], rows, columns].reshape(n, -1)
    return np.clip(out * rng.uniform(0.7, 1.2, (n, 1)) + noise * rng.normal(size=out.shape), 0, 1.2)


# Every rule gets the places of both views, one below the other, and gives its cost and its slope.


def _partners(z):
    n = len(z) // 2
    return np.concatenate([np.arange(n) + n, np.arange(n)])


def on_the_plane(z):
    """Whoever is near counts 1 / (1 + distance squared). The partner's part of all that shall grow."""
    pair, rows = _partners(z), np.arange(len(z))
    away = ((z[:, None] - z) ** 2).sum(axis=2)
    near = 1 / (1 + away)
    near[rows, rows] = 0
    whole = near.sum(axis=1)
    cost = -np.log(near[rows, pair] / whole).mean()
    pull = -(near**2) / whole[:, None]
    pull[rows, pair] += near[rows, pair]
    both = 2 * (pull + pull.T) / len(z)
    return cost, both.sum(axis=1)[:, None] * z - both @ z


def on_the_circle(z):
    """The same idea with directions only: how sure is it which of all others is the partner? (SimCLR)"""
    pair, rows = _partners(z), np.arange(len(z))
    long = np.sqrt((z**2).sum(axis=1, keepdims=True)) + 1e-9
    way = z / long
    like = way @ way.T / WARM
    like[rows, rows] = -np.inf
    sure = np.exp(like - like.max(axis=1, keepdims=True))
    sure /= sure.sum(axis=1, keepdims=True)
    cost = -np.log(sure[rows, pair]).mean()
    pull = sure.copy()
    pull[rows, pair] -= 1
    slope = (pull + pull.T) @ way / WARM / len(z)
    return cost, (slope - (slope * way).sum(axis=1, keepdims=True) * way) / long


def only_together(z):
    away = z - z[_partners(z)]
    return float((away**2).sum(axis=1).mean()), 4 * away / len(z)


def keep_the_spread(z):
    """No strangers are pushed. Instead each number has to keep its spread and say something of its own (VICReg)."""
    cost, slope = only_together(z)
    slope, n = slope.copy(), len(z) // 2
    for half in (slice(None, n), slice(n, None)):
        away = z[half] - z[half].mean(axis=0)
        shared = away.T @ away / (n - 1)
        wide = np.sqrt(np.diag(shared) + 1e-4)
        other = shared - np.diag(np.diag(shared))
        cost += np.maximum(1 - wide, 0).sum() + 0.5 * (other**2).sum()
        back = -((wide < 1) / wide) * away + 2 * away @ other
        slope[half] += (back - back.mean(axis=0)) / (n - 1)
    return cost, slope


RULES = {
    "plane": on_the_plane,
    "circle": on_the_circle,
    "spread": keep_the_spread,
    "together": only_together,
}


def neighbours(at, names, new_at, new_names):
    """How many new digits have most of their ten nearest learned ones of the same kind."""
    away = ((new_at[:, None] - at) ** 2).sum(axis=2)
    ten = np.argpartition(away, 10, axis=1)[:, :10]
    votes = (names[ten][:, :, None] == np.arange(10)).sum(axis=1)
    return float((votes.argmax(axis=1) == new_names).mean())


@lru_cache(maxsize=16)
def learned(way, some, steps, push, noise, seed):
    """After every shown step: where it puts the learned and the new digits, and its cost."""
    x, _, new, _ = digits(some)
    moved = view(new, np.random.default_rng(3), 1, 0.0)
    if way == "straight":
        middle = x.mean(axis=0)
        ways = np.linalg.svd(x - middle, full_matrices=False)[2][:2].T
        ends = [(one - middle) @ ways for one in (x, new, moved)]
        turned = np.random.default_rng(0).normal(size=(SIDE**2, 2)) * 0.15
        first = [(one - middle) @ turned for one in (x, new, moved)]
        return [(0, *first, None), (1, *ends, None)]
    rng = np.random.default_rng([seed, 61])
    net = Flat((SIDE**2, HIDDEN, 2), rng, last=1.0)
    adam, out, cost = Steps(len(net.w), RATE), [], None
    pictures_of = shown(steps, 34)
    for step in range(steps + 1):
        if step in pictures_of:
            ends = [net(one) for one in (x, new, moved)]
            if way == "circle":
                ends = [one / (np.linalg.norm(one, axis=1, keepdims=True) + 1e-9) for one in ends]
            out.append((step, *ends, cost))
        if step == steps:
            return out
        batch = x[rng.integers(0, len(x), ROWS)]
        both = np.concatenate([view(batch, rng, push, noise), view(batch, rng, push, noise)])
        seen = net.through(both)
        cost, pull = RULES[way](seen[-1])
        net.w = net.w + adam.step(net.slopes(seen, pull))


BOX = (0, 0, 16, 9)
PLANE = (0.3, 0.3, 10.7, 8.7)
BANK, SHOWN = 700, 260  # learned digits to compare with, and new ones in the picture


def _frames(way):
    def run(s):
        x, y, new, new_y = digits(s.some)
        ends = learned(way, s.some, s.steps, s.push, s.noise, s.seed)
        kinds = SETS[s.some]
        color = np.array([kinds.index(k) for k in new_y[:SHOWN]])
        texts = [str(k) for k in new_y[:SHOWN]]
        rng = np.random.default_rng([s.seed, 62])
        one = new[[s.which % len(new)]]
        left, bottom, right, top = PLANE
        side = [
            words([(13.6, 8.55)], ["seen twice"], color="soft", size=12),
            *(
                cells(view(one, rng, s.push, s.noise)[0].clip(0, 1).reshape(SIDE, SIDE), [at, 5.75, at + 2.4, 8.15], gray=True)
                for at in (11.4, 14.0)
            ),
            lines([[(left, bottom), (right, bottom), (right, top), (left, top), (left, bottom)]], "soft", width=1, alpha=0.35),
        ]  # fmt: skip
        least = None
        for step, at, new_at, moved_at, cost in ends:
            good = neighbours(at[:BANK], y[:BANK], new_at, new_y)
            still = neighbours(at[:BANK], y[:BANK], moved_at, new_y)
            middle = np.median(new_at, axis=0)
            size = np.quantile(np.abs(new_at - middle), 0.98, axis=0).max()
            # What falls together is shown that way and not blown up again.
            least = least or size / 2
            size = max(size, least) * 1.12
            some = np.clip((new_at[:SHOWN] - middle) / size, -1, 1)
            scale = min(right - left, top - bottom) / 2 - 0.25
            places = some * [scale * 1.15, scale] + [(left + right) / 2, (bottom + top) / 2]
            spread = float(np.sqrt(new_at.var(axis=0).mean()))
            layers = [
                *side,
                words(places, texts, color=color, size=14),
                *_bar(11.7, good, "new", 0),
                *_bar(14.3, still, "moved", 1),
                words([(13.6, 0.35)], ["among their own kind"], color="soft", size=12),
            ]  # fmt: skip
            yield Frame(
                step,
                _say(way, step, s.steps, good, still, spread, s.push),
                layers,
                [
                    (percent(good), "of new digits stand among their own kind"),
                    (percent(still), "if they are moved by one dot"),
                ],
                {
                    "among their own kind in %": {"new digits": 100 * good, "moved": 100 * still},
                    "cost": cost,
                },
                {
                    "Digits without names to learn from": str(len(x)),
                    "By guessing": percent(1 / len(kinds)),
                    "Spread of all places": f"{spread:.2g}",
                },
                BOX,
            )

    return run


def _bar(left, part, name, color):
    tall = 3.4 * max(part, 0.004)
    box = [left, 1.2, left + 1.5, 1.2 + tall]
    paint = cells([[1 if color == 0 else -1]], box, alpha=1)
    return [
        paint,
        words([(left + 0.75, 0.85)], [name], color="soft", size=11),
        words([(left + 0.75, 1.45 + tall)], [f"{100 * part:.0f} %"], size=13),
    ]


def _say(way, step, steps, good, still, spread, push):
    if way == "straight":
        return (
            "Any direction. Nothing has been looked for yet."
            if step == 0
            else "The two directions in which the digits differ most. No learning, and nobody told it that a moved digit is still the same."
        )
    if step == 0:
        return "A new network puts the digits anywhere. The colours are only for you, it never sees them."
    if spread < 0.05:
        return "Everything lies on one spot. Then two views always agree, and the cost is zero. It has learned nothing."
    if step < steps:
        return "Two views of one digit come closer, and everything else is pushed apart."
    if good > 0.8:
        return (
            "Groups have formed, and nobody ever said how many there are or what they are called."
        )
    if way == "circle":
        return "On a circle there is only one way round, and too little room for all groups."
    return "Some groups have formed, others lie on top of each other. A plane is small for so many."


ALIKE = Lab(
    "Learning without names",
    "The network puts every digit somewhere on a plane. It is never told which digit it is. It is only shown two views of one picture, a little moved and with noise, and shall put them close together. The numbers and colours are for you, they come from digits it has never seen.",
    {
        "plane": Method(
            "Pull and push, on a plane",
            "Two views of one digit pull each other, all others push each other away. Near ones count much and far ones little (t-SimCNE).",
            _frames("plane"),
        ),
        "circle": Method(
            "Pull and push, on a circle",
            "Only the direction counts, as in SimCLR. There one takes 128 directions and not two.",
            _frames("circle"),
        ),
        "spread": Method(
            "Pull, and keep the spread",
            "Nobody is pushed. But both numbers must keep their spread, and must not say the same (VICReg).",
            _frames("spread"),
        ),
        "together": Method(
            "Only pull",
            "Two views shall be close, and that is all. Watch what it makes of this.",
            _frames("together"),
        ),
        "straight": Method(
            "Without learning (PCA)",
            "The two directions in which the pictures differ most. It is here to compare.",
            _frames("straight"),
        ),
    },
    (
        Choice("some", "Which digits", {"five": "0, 1, 2, 4 and 7", "four": "3, 5, 8 and 9", "all": "All ten"}),
        Dial("push", "How far a view may be moved, in dots", 1, 0, 2, whole=True),
        Dial("noise", "Noise in a view", 0.1, 0, 0.5),
        Dial("steps", "Steps", 500, 20, 900, whole=True),
        Dial("which", "Which digit to show at the side", 0, 0, 100, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Groups without names",
            "Five groups form, and nobody has said that there are five. Of new digits 90 % stand among their own kind (middle of 6 networks), by guessing it would be 20 %. If they are moved by one dot, it is still 88 %.",
            "plane",
        ),
        Example(
            "Nobody pushes",
            "The two views come as close as they can, and so does everything else. The cost is nearly zero, and the picture is worth nothing. This is why the others push, or have to keep their spread.",
            "together",
        ),
        Example(
            "The views say what does not matter",
            "Here the two views are never moved. New digits are sorted as well as before, 91 %. But moved by one dot only 48 % are, because nobody has told the network that this is still the same digit.",
            "plane",
            {"push": 0},
        ),
        Example(
            "Without learning",
            "The two directions in which the pictures differ most sort 72 % of the digits. Moved by one dot it is 35 %.",
            "straight",
        ),
        Example(
            "All ten at once",
            "Ten groups on one plane are too many for this small network. With 60 % it is behind the simple directions with 64 %, and ahead of them only when the digits are moved, 56 % against 26 %.",
            "plane",
            {"some": "all"},
        ),
    ),
    rules=False,
)  # fmt: skip
