"""Learning without names: two views of the same digit belong together, and that is all it is told."""

from functools import lru_cache

import numpy as np

from core.losses import share
from core.told import equation, line, terms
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
from labs.pictures import SIDE, pictures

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


def told(way, z, cost):
    """The rule for the first digit of the last batch: its two views, and the loss."""
    n = len(z) // 2
    a, b = z[0], z[n]
    names = {"a_1": a[0], "a_2": a[1], "b_1": b[0], "b_2": b[1]}
    if way in ("plane", "circle"):
        if way == "plane":
            near = 1 / (1 + ((z - a) ** 2).sum(axis=1))
            near[0], text = 0, "s = 1/(1 + (a_1 - b_1)^2 + (a_2 - b_2)^2)"
            lead = "Similarity of the two views a and b of digit 1"
            one = [line(text, near[n], **names)]
        else:
            long = np.sqrt((z**2).sum(axis=1)) + 1e-9
            near = np.exp((z @ a) / long / long[0] / WARM)
            near[0] = 0
            lead = "Cosine similarity of the two views a and b of digit 1, and exp(q/T)"
            like = (z[n] @ a) / long[n] / long[0]
            text = "q = (a_1*b_1 + a_2*b_2)/(sqrt(a_1^2 + a_2^2)*sqrt(b_1^2 + b_2^2))"
            one = [line(text, like, **names), line("s = exp(q/T)", near[n], q=like, T=WARM)]
        whole = near.sum()
        lead_ = f"Its loss: S is the sum of its similarities to all {len(z) - 1} other views"
        return [
            equation(lead, *one),
            equation(lead_, line("l = -log(s/S)", -np.log(near[n] / whole), s=near[n], S=whole)),
            equation(f"Loss: mean over {len(z)} views", line("L", cost)),
        ]
    away = z[:n] - z[n:]
    pulled = 2 * (away**2).sum(axis=1).sum() / len(z)
    first = line("l = (a_1 - b_1)^2 + (a_2 - b_2)^2", (away[0] ** 2).sum(), **names)
    mean = line("I = D/n", pulled, D=(away**2).sum(), n=n)
    found = [equation("Squared distance between the two views a and b of digit 1", first)]
    if way == "together":
        return [*found, equation(f"Loss: mean over {n} pairs, D is the sum of the distances", mean)]
    rows = [mean]
    for name, half in (("a", z[:n]), ("b", z[n:])):
        off = half - half.mean(axis=0)
        shared = off.T @ off / (n - 1)
        wide = np.sqrt(np.diag(shared) + 1e-4)
        for j in (0, 1):
            letter = f"σ_{name}{j + 1}"
            rows.append(line(f"max(1 - {letter}, 0)", max(1 - wide[j], 0), **{letter: wide[j]}))
        rows.append(line(f"k_{name}^2", shared[0, 1] ** 2, **{f"k_{name}": shared[0, 1]}))
    lead = "Loss: mean distance I, a penalty for a small standard deviation σ, and the squared covariance k"
    return [*found, equation(lead, rows, total=("L", cost))]


def _thrown(x, middle, ways, at):
    """A digit on two directions."""
    parts = [
        terms(f"Test digit 1, coordinate {j + 1}: its pixels x, minus their mean, times direction {j + 1}",
              f"d_{{}}*v_{{}}{'ab'[j]}", zip(x - middle, ways[:, j], strict=True), (f"y_{j + 1}", at[j]), 6)
        for j in (0, 1)
    ]  # fmt: skip
    return parts


def neighbours(at, names, new_at, new_names):
    """How many new digits have most of their ten nearest learned ones of the same kind."""
    away = ((new_at[:, None] - at) ** 2).sum(axis=2)
    ten = np.argpartition(away, 10, axis=1)[:, :10]
    votes = (names[ten][:, :, None] == np.arange(10)).sum(axis=1)
    return float((votes.argmax(axis=1) == new_names).mean())


def learned(way, some, steps, push, noise, seed):
    """After every shown step: where it puts the learned and the new digits, and its cost."""
    return _learned(way, some, steps, push, noise, seed)[0]


@lru_cache(maxsize=16)
def _learned(way, some, steps, push, noise, seed):
    """The same, and the equations of each of these steps."""
    x, _, new, _ = digits(some)
    moved = view(new, np.random.default_rng(3), 1, 0.0)
    if way == "straight":
        middle = x.mean(axis=0)
        ways = np.linalg.svd(x - middle, full_matrices=False)[2][:2].T
        ends = [(one - middle) @ ways for one in (x, new, moved)]
        turned = np.random.default_rng(0).normal(size=(SIDE**2, 2)) * 0.15
        first = [(one - middle) @ turned for one in (x, new, moved)]
        math = [
            _thrown(new[0], middle, how, at[1][0]) for how, at in ((turned, first), (ways, ends))
        ]
        return [(0, *first, None), (1, *ends, None)], math
    rng = np.random.default_rng([seed, 61])
    net = Flat((SIDE**2, HIDDEN, 2), rng, last=1.0)
    adam, out, cost, math, last = Steps(len(net.w), RATE), [], None, [], []
    pictures_of = shown(steps, 34)
    for step in range(steps + 1):
        if step in pictures_of:
            ends = [net(one) for one in (x, new, moved)]
            if way == "circle":
                ends = [one / (np.linalg.norm(one, axis=1, keepdims=True) + 1e-9) for one in ends]
            out.append((step, *ends, cost))
            math.append(told(way, last, cost) if step else [])
        if step == steps:
            return out, math
        batch = x[rng.integers(0, len(x), ROWS)]
        both = np.concatenate([view(batch, rng, push, noise), view(batch, rng, push, noise)])
        seen = net.through(both)
        cost, pull = RULES[way](seen[-1])
        last = seen[-1]
        net.w = net.w + adam.step(net.slopes(seen, pull))


BOX = (0, 0, 16, 9)
PLANE = (0.3, 0.3, 10.7, 8.7)
BANK, SHOWN = 700, 260  # learned digits to compare with, and new ones in the picture


def _frames(way):
    def run(s):
        x, y, new, new_y = digits(s.some)
        ends, math = _learned(way, s.some, s.steps, s.push, s.noise, s.seed)
        kinds = SETS[s.some]
        color = np.array([kinds.index(k) for k in new_y[:SHOWN]])
        texts = [str(k) for k in new_y[:SHOWN]]
        rng = np.random.default_rng([s.seed, 62])
        one = new[[s.which % len(new)]]
        left, bottom, right, top = PLANE
        side = [
            words([(13.6, 8.55)], ["two views"], color="soft", size=12),
            *(
                cells(view(one, rng, s.push, s.noise)[0].clip(0, 1).reshape(SIDE, SIDE), [at, 5.75, at + 2.4, 8.15], gray=True)
                for at in (11.4, 14.0)
            ),
            lines([[(left, bottom), (right, bottom), (right, top), (left, top), (left, bottom)]], "soft", width=1, alpha=0.35),
        ]  # fmt: skip
        least = None
        for (step, at, new_at, moved_at, cost), worked in zip(ends, math, strict=True):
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
                words([(13.6, 0.35)], ["10-NN accuracy"], color="soft", size=12),
            ]  # fmt: skip
            yield Frame(
                step,
                _say(way, step, s.steps, good, still, spread, s.push),
                layers,
                [
                    (percent(good), "10-NN accuracy on test digits"),
                    (percent(still), "the same, shifted by one pixel"),
                ],
                {
                    "10-NN accuracy, in %": {"test digits": 100 * good, "moved": 100 * still},
                    "cost": cost,
                },
                {
                    "Unlabelled training digits": str(len(x)),
                    "Chance level": percent(1 / len(kinds)),
                    "Spread of the embedding": f"{spread:.2g}",
                },
                BOX,
                [
                    *worked,
                    share(round(good * len(new_y)), len(new_y), "10-NN accuracy on test digits"),
                ],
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
            "A random projection. Not optimized yet."
            if step == 0
            else "The first two principal components. No training, and no information that a shifted digit is the same digit."
        )
    if step == 0:
        return "The embedding of an untrained network. The colours are the true classes, which the network never sees."
    if spread < 0.05:
        return "Collapse: every input is mapped to the same point. Two views then always match and the loss is zero, but the embedding is useless."
    if step < steps:
        return "Two views of the same digit move together, everything else is pushed apart."
    if good > 0.8:
        return "Clusters have formed, without labels and without a given number of clusters."
    if way == "circle":
        return "A circle has only one dimension, which is not enough room for all clusters."
    return (
        "Some clusters have formed, others overlap. Two dimensions are few for this many classes."
    )


ALIKE = Lab(
    "Self-supervised learning",
    "A network maps every digit to a point in the plane without knowing its label. The only training signal: two augmented views of the same image (shifted, with noise) should be close together. Colours and scores use the true labels of test digits and are for evaluation only.",
    {
        "plane": Method(
            "Contrastive, Euclidean (t-SimCNE)",
            "Views of the same digit attract, all other pairs repel. Close pairs have a strong effect, distant ones a weak one.",
            _frames("plane"),
        ),
        "circle": Method(
            "Contrastive, on the unit circle (SimCLR)",
            "Only the direction of the embedding counts (cosine similarity). SimCLR uses 128 dimensions instead of two.",
            _frames("circle"),
        ),
        "spread": Method(
            "VICReg",
            "No negative pairs. Instead both dimensions must keep their variance and stay uncorrelated.",
            _frames("spread"),
        ),
        "together": Method(
            "Positive pairs only",
            "The two views should be close, without any other term in the loss. This leads to collapse.",
            _frames("together"),
        ),
        "straight": Method(
            "PCA (no training)",
            "The two directions with the largest variance, as a baseline.",
            _frames("straight"),
        ),
    },
    (
        Choice("some", "Digits", {"five": "0, 1, 2, 4 and 7", "four": "3, 5, 8 and 9", "all": "all ten"}),
        Dial("push", "Maximum shift between views, in pixels", 1, 0, 2, whole=True),
        Dial("noise", "Noise in the views", 0.1, 0, 0.5),
        Dial("steps", "Training steps", 500, 20, 900, whole=True),
        Dial("which", "Digit shown at the side", 0, 0, 100, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Contrastive learning",
            "Five clusters form without any label. 90 % of the test digits have mostly neighbours of their own class (median of 6 networks). Chance level is 20 %. For digits shifted by one pixel it is still 88 %.",
            "plane",
        ),
        Example(
            "Collapse without negatives",
            "The two views become identical, and so does everything else. The loss is almost zero and the embedding contains no information. The other methods avoid this with repulsion or a variance term.",
            "together",
        ),
        Example(
            "Augmentations define the invariances",
            "Here the views are never shifted. The accuracy on test digits is still 91 %, but for digits shifted by one pixel it drops to 48 %. The network was never told that a shift does not change the digit.",
            "plane",
            {"push": 0},
        ),
        Example(
            "PCA as a baseline",
            "The first two principal components reach 72 %. For digits shifted by one pixel it is 35 %.",
            "straight",
        ),
        Example(
            "All ten digits",
            "Ten classes in two dimensions are too many for this small network. Its 60 % is below PCA with 64 %. Only for shifted digits it is ahead, with 56 % against 26 %.",
            "plane",
            {"some": "all"},
        ),
    ),
    rules=False,
)  # fmt: skip
