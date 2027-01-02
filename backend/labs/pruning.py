"""How much of a network can be cut away before it stops reading digits."""

from functools import lru_cache

import numpy as np

from core.losses import cross_entropy, share
from core.told import equation, line, note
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
from labs.pictures import SIDE, pictures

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
    adam, last = Steps(len(net.w), RATE), None
    net.w = net.w * mask
    for _ in range(steps):
        some = rng.integers(0, len(x), ROWS)
        seen = net.through(x[some])
        last = chances(seen[-1])[np.arange(ROWS), y[some]]
        pull = (chances(seen[-1]) - ANSWERS[y[some]]) / ROWS
        net.w = (net.w + adam.step(net.slopes(seen, pull) * mask)) * mask
    return last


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


def _rounds(way, s, math=None):
    """After every cut, and after learning on: (share left, was it only just cut, weights, mask, right)."""
    rng = np.random.default_rng([s.seed, 22])
    start, learned = _whole(s.seed)
    net = Flat(SIZES, np.random.default_rng([s.seed, 23]))
    other = net.w.copy()
    net.w, mask = learned.copy(), np.ones(len(start))
    math = [] if math is None else math
    math.append([])
    yield 1.0, False, net.w, mask, right(net)
    worth = {"slope": by_slope, "harm": by_harm, "chance": by_chance, "neurons": by_neuron}.get(
        way, by_size
    )
    for k in range(1, s.rounds + 1):
        left = (s.left / 100) ** (k / s.rounds)
        old, points = mask, worth(net, rng)
        mask = cut(net, mask, points, left)
        math.append(_weighed(way, net, points, old, mask, s, k))
        if way in ("ticket", "fresh"):
            net.w = (start if way == "ticket" else other) * mask
            yield left, True, net.w, mask, right(net)
            math.append(_trained(learn(net, mask, STEPS, rng)))
            yield left, False, net.w, mask, right(net)
            if way == "fresh":
                # The connections are those of the ticket, so the next cut needs its weights.
                net.w = start * mask
                learn(net, mask, STEPS, np.random.default_rng([s.seed, 24, k]))
            continue
        net.w = net.w * mask
        yield left, True, net.w, mask, right(net)
        math.append(_trained(learn(net, mask, s.again, rng)))
        yield left, False, net.w, mask, right(net)


def _trained(last):
    """The loss of the last step of learning."""
    if last is None:
        return []
    return [
        cross_entropy(last, f"Loss of the last fine-tuning step, batch of {ROWS} (cross-entropy)")
    ]


def _weighed(way, net, points, old, mask, s, k):
    """How many weights stay, and what the last one that stays and the first one that goes are worth."""
    free = ~net.shifts
    count, whole = int(mask[free].sum()), int(free.sum())
    part = (s.left / 100) ** (k / s.rounds)
    found = [
        equation(
            f"Weights that stay after round {k} of {s.rounds}",
            line("q = r^(k/R)", part, r=s.left / 100, k=k, R=s.rounds),
            line("K = floor(q*N + 0.5)", count, q=part, N=whole) if count > 1 else line("K", count),
        )
    ]
    stays = np.flatnonzero(free & (mask > 0))
    goes = np.flatnonzero(free & (old > 0) & (mask == 0))
    names = {"weakest that stays": stays[points[stays].argmin()]}
    if len(goes):
        names["strongest that goes"] = goes[points[goes].argmax()]
    x, y, *_ = data()
    seen, sure, rows = net.through(x), None, []
    if way == "harm":
        sure = by_harm(net, None)
    if way == "slope":
        sure = net.slopes(seen, (chances(seen[-1]) - ANSWERS[y]) / len(x))
    for name, i in names.items():
        letter = "ab"[len(rows)]
        w = {f"w_{letter}": net.w[i]}
        if way == "harm":
            row = line(
                f"h_{letter}*w_{letter}^2/2",
                points[i],
                **w,
                **{f"h_{letter}": 2 * sure[i] / net.w[i] ** 2 if net.w[i] else 0},
            )
        elif way == "slope":
            row = line(f"abs(w_{letter}*g_{letter})", points[i], **w, **{f"g_{letter}": sure[i]})
        elif way == "neurons":
            (into, _), (out, _) = net.parts()
            at = i % NEURONS if i < SIDE**2 * NEURONS else (i - (SIDE**2 + 1) * NEURONS) // 10
            a, b = np.linalg.norm(into[:, at]), np.linalg.norm(out[at])
            row = line(f"u_{letter}*v_{letter}", a * b, **{f"u_{letter}": a, f"v_{letter}": b})
        elif way == "chance":
            row = note(name, points[i])
        else:
            row = line(f"abs(w_{letter})", points[i], **w)
        rows.append(row)
    leads = {
        "harm": "Estimated increase of the loss, h is the second derivative",
        "slope": "Weight times gradient",
        "neurons": "Norm of the input weights u times norm of the output weights v of a neuron",
        "chance": "Random number of each weight",
    }
    lead = leads.get(way, "Magnitude")
    return [*found, equation(f"{lead}: {', '.join(names)}", *rows)]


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
            words([(4.6, 2.85), (LEFT + WIDE / 2, 2.55)], ["32 neurons", "remaining weights"], color="soft", size=12),
        ]  # fmt: skip
        free = ~Flat(SIZES, np.random.default_rng(0)).shifts
        x, *_, fresh = data()
        dark = np.repeat(x.mean(axis=0) < 0.01, NEURONS)
        cuts, after, big, whole = [], [], None, None
        math = []
        rounds = list(_rounds(way, s, math))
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
                    (percent(good), "test accuracy"),
                    (percent(left), "of the weights left"),
                ],
                {
                    "test accuracy, in %": {
                        "after fine-tuning": 100 * after[-1][1],
                        "right after pruning": 100 * cuts[-1][1] if cuts else 100 * whole,
                    }
                },
                {
                    "Weights": f"{int(mask[free].sum())} of {int(free.sum())}",
                    "Active neurons": f"{used} of {NEURONS}",
                    "Remaining weights on pixels that are nearly always dark": percent(idle),
                },
                BOX,
                [*math[step], share(round(good * len(fresh)), len(fresh), "Test accuracy")],
            )

    return run


def _say(way, just, good, whole, left, over, again):
    if left == 1:
        return "The full network before pruning."
    if just:
        if way == "ticket":
            return "The smallest weights are removed, and all others are reset to their initial values."
        if way == "fresh":
            return "The mask of the winning ticket with new random initial weights."
        return (
            "Weights removed, and accuracy drops. Fine-tuning follows."
            if whole - good > 0.1
            else "Weights removed, with almost no effect on accuracy."
        )
    if good > whole - 0.02:
        return f"{percent(1 - left)} of the weights are gone, without a loss of accuracy."
    if good > 0.8:
        return "Fine-tuning recovers most of the accuracy."
    if over and good < 0.5:
        return "Too many weights have been removed."
    return (
        "Fine-tuning helps, but it no longer recovers the accuracy." if again else "No fine-tuning."
    )


PRUNING = Lab(
    "Network pruning",
    "Left: the input weights of each neuron (blue positive, orange negative, gray removed). Right: test accuracy as more and more weights are removed. Dashed: right after pruning. Solid: after fine-tuning.",
    {
        "size": Method(
            "Magnitude pruning",
            "Removes the weights with the smallest absolute value. The standard method.",
            _frames("size"),
        ),
        "slope": Method(
            "Weight times gradient (SNIP)",
            "First-order estimate of how the loss changes if a weight is set to zero.",
            _frames("slope"),
        ),
        "harm": Method(
            "Optimal brain damage (OBD)",
            "At a minimum the gradient is zero and carries no information. OBD uses the second derivative to estimate the increase of the loss.",
            _frames("harm"),
        ),
        "neurons": Method(
            "Neuron pruning",
            "Removes whole neurons with all their weights (structured pruning). Only this makes ordinary hardware faster.",
            _frames("neurons"),
        ),
        "ticket": Method(
            "Lottery ticket (rewind)",
            "After each round the remaining weights are reset to their initial values and trained again.",
            _frames("ticket"),
        ),
        "fresh": Method(
            "Lottery ticket mask, new weights",
            "The same mask with new random initial values. Tests whether the mask or the initialization matters.",
            _frames("fresh"),
        ),
        "chance": Method(
            "Random pruning",
            "Removes weights at random.",
            _frames("chance"),
        ),
    },
    (
        Dial("left", "Remaining weights at the end, in %", 2.5, 1, 50, fine=True, least=0.05),
        Dial("rounds", "Pruning rounds", 12, 1, 20, whole=True),
        Dial("again", "Fine-tuning steps per round", 120, 0, 300, whole=True),
        Dial("seed", "Seed", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Iterative magnitude pruning",
            "The smallest weights are removed in rounds, with fine-tuning in between. With a fifth of the weights the accuracy is 96 %, with all of them 98 %. Below that it drops.",
            "size",
        ),
        Example(
            "Magnitude is not importance",
            "OBD ranks weights by the expected increase of the loss. With a tenth of the weights it keeps 96 % accuracy, magnitude pruning 89 %. Look at the image borders: magnitude pruning keeps many weights on pixels that are always dark. They never received a gradient and still have their initial size.",
            "harm",
        ),
        Example(
            "Random pruning",
            "Accuracy drops much earlier: 78 % with a tenth of the weights. But even here half of the weights can be removed without harm.",
            "chance",
        ),
        Example(
            "Lottery ticket hypothesis",
            "The remaining weights are reset to their initial values and trained again, with very good results. The claim is that these subnetworks were lucky in their initialization. Compare the next example.",
            "ticket",
            {"left": 5, "rounds": 8},
        ),
        Example(
            "Lottery ticket, control experiment",
            "The same mask with other initial values does equally well here. In this small network the mask matters, not the initialization. In larger networks on harder images the initialization did matter.",
            "fresh",
            {"left": 5, "rounds": 8},
        ),
        Example(
            "One-shot, without fine-tuning",
            "All weights are removed at once, without training afterwards, so both lines are identical. A fifth of the weights is no longer enough.",
            "size",
            {"again": 0, "left": 5, "rounds": 8},
        ),
        Example(
            "One weight in a thousand",
            "So few weights are left that hardly any path leads from the image to an output. The accuracy falls to that of guessing.",
            "size",
            {"left": 0.1},
        ),
    ),
    rules=False,
)  # fmt: skip
