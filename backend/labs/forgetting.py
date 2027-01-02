"""A network that learns one thing after the other, and what is left of the first when it has learned the last."""

from functools import lru_cache

import numpy as np

from core.losses import cross_entropy, mean_square
from core.told import equation, line, note
from labs.flat import Flat, Steps, chances
from labs.lab import (
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    band,
    cells,
    curve,
    dots,
    lines,
    percent,
    shown,
    within,
    words,
)
from labs.pictures import SIDE, pictures

BOX = (0, 0, 16, 9)
X = np.linspace(-1, 1, 241)
DOTS, NOISE = 20, 0.05  # points of every piece, and how far they are off
ROWS = 32  # so many digits are looked at in one step
EVERY = 14  # so many pictures of every piece


def right(x):
    return 0.7 * np.sin(4 * x) + 0.35 * np.cos(9 * x)


SIZE = float(np.sqrt((right(X) ** 2).mean()))


class Curve:
    """A curve in pieces from left to right."""

    rate, hidden = 0.01, (24, 24)

    def __init__(self, s, rng):
        self.pieces = s.pieces
        self.ends = np.linspace(-1, 1, s.pieces + 1)
        self.x, self.y = [], []
        for low, high in zip(self.ends, self.ends[1:], strict=False):
            x = np.sort(rng.uniform(low, high, DOTS))[:, None]
            self.x.append(x)
            self.y.append(right(x) + NOISE * rng.normal(size=x.shape))
        self.net = Flat((1, *self.hidden, 1), rng, steep=3.0, last=1.0)

    def some(self, x, _rng):
        return slice(None)

    def pull(self, said, wanted):
        """How the mean squared error changes with every answer."""
        return 2 * (said - wanted) / len(said)

    def bends(self, net, x, way):
        """How strongly the cost of these points holds each weight: the bend of the valley."""
        seen = net.through(x)
        found = net.slopes(seen, np.ones((len(x), 1)), way)
        return 2 * (found.T @ found if way == "rows" else found) / len(x)

    def keep(self, k, count):
        """Which points of a piece are written down: evenly from its first to its last one."""
        return np.unique(np.linspace(0, DOTS - 1, count).round().astype(int))

    def off(self, net):
        """How far it is off on every piece."""
        wrong = (net(X[:, None])[:, 0] - right(X)) ** 2
        parts = np.minimum(((X + 1) / 2 * self.pieces).astype(int), self.pieces - 1)
        return np.sqrt([wrong[parts == k].mean() for k in range(self.pieces)]) / SIZE


class Digits:
    """Two new digits in every piece. At the end it has to tell all of them apart."""

    rate, hidden = 0.005, (16,)

    def __init__(self, s, rng):
        self.pieces = min(s.pieces, 5)
        x, y = pictures()
        self.x, self.y, self.new = [], [], []
        for k in range(self.pieces):
            mine = np.flatnonzero(y[:1300] // 2 == k)
            fresh = 1300 + np.flatnonzero(y[1300:] // 2 == k)
            self.x.append(x[mine])
            self.y.append(np.eye(10)[y[mine]])
            self.new.append((x[fresh], y[fresh]))
        self.net = Flat((SIDE**2, *self.hidden, 10), rng)

    def some(self, x, rng):
        return rng.integers(0, len(x), ROWS)

    def pull(self, said, wanted):
        """How minus the logarithm of the right chance changes with every answer."""
        return (chances(said) - wanted) / len(said)

    def bends(self, net, x, way):
        # For the large table a part of the digits has to do.
        x = x[:60] if way == "rows" else x
        seen, whole = net.through(x), 0
        sure = chances(seen[-1])
        for k in range(10):
            found = net.slopes(seen, np.sqrt(sure[:, [k]]) * (np.eye(10)[k] - sure), way)
            whole = whole + (found.T @ found if way == "rows" else found)
        return whole / len(x)

    def keep(self, k, count):
        kinds = self.y[k].argmax(axis=1)
        return np.concatenate([np.flatnonzero(kinds == one)[:count] for one in (2 * k, 2 * k + 1)])

    def off(self, net):
        return np.array([(net(x).argmax(axis=1) != y).mean() for x, y in self.new])


WORLDS = {"curve": Curve, "digits": Digits}


def _learned(way, s, strength=0.0, much=0, old=True):
    """After every shown step: which piece, the weights, and how far it is off everywhere."""
    rng = np.random.default_rng([s.seed, 7])
    world = WORLDS[s.world](s, rng)
    net, count = world.net, len(world.net.w)
    hold = np.zeros((count, count)) if way == "table" else np.zeros(count)
    before = net.w.copy()
    kept_x, kept_y = [], []
    steps = [0, *(k for k in sorted(shown(s.steps, EVERY)) if k)]
    told = [(0, 0, net.w, world.off(net))]
    world.math = [[]]  # the loss at every shown step, in equations
    for piece in range(world.pieces):
        adam, start, walked = Steps(count, world.rate), net.w.copy(), np.zeros(count)
        x, y = world.x[piece], world.y[piece]
        if way == "together":
            x, y = np.concatenate(world.x[: piece + 1]), np.concatenate(world.y[: piece + 1])
        asked = None
        if piece and way == "kept":
            asked = np.concatenate(kept_x), np.concatenate(kept_y)
        elif piece and way == "answers":
            places = np.concatenate(world.x[:piece]) if old else x
            asked = places, net(places)
        for step in range(1, s.steps + 1):
            some = world.some(x, rng)
            seen = net.through(x[some])
            pull, again = world.pull(seen[-1], y[some]), None
            slope = net.slopes(seen, pull * (piece + 1 if way == "together" else 1))
            pushed = slope
            if asked is not None:
                part = world.some(asked[0], rng)
                again, wanted = net.through(asked[0][part]), asked[1][part]
                if way == "answers" and s.world == "digits":
                    wanted = chances(wanted)
                # Every old piece counts as much as the new one.
                slope = slope + piece * net.slopes(again, world.pull(again[-1], wanted))
            if piece and way == "table":
                slope = slope + strength * (hold @ (net.w - before))
            elif piece and way in ("same", "path", "important"):
                slope = slope + strength * hold * (net.w - before)
            if step in steps:
                old_ = (again[-1], wanted) if again is not None else None
                pulls = way in ("same", "path", "important", "table")
                held = strength * hold if piece and pulls else None
                much_ = piece + 1 if way == "together" else 1
                new = _cost(world, seen[-1], y[some], much_, old_, piece, held, net.w - before)
                world.math.append(new)
            move = adam.step(slope)
            walked -= pushed * move
            net.w = net.w + move
            if step in steps:
                told.append((piece * s.steps + step, piece, net.w, world.off(net)))
        before = net.w.copy()
        if way == "same":
            hold = np.ones(count)
        elif way == "path":
            # How much of the way down each weight has made, for the length it went.
            hold = hold + 2 * np.maximum(walked, 0) / ((net.w - start) ** 2 + 1e-3)
        elif way in ("important", "table"):
            hold = hold + world.bends(net, x, "rows" if way == "table" else "squares")
        elif way == "kept":
            mine = world.keep(piece, much)
            kept_x.append(x[mine])
            kept_y.append(y[mine])
    return world, told, kept_x


def _loss(world, said, wanted, lead, name, letters="fy", letter="p", count="n"):
    if isinstance(world, Curve):
        return mean_square(
            said, wanted, lead + " (mean squared error)", name, letters=letters, count=count
        )
    if not np.isin(wanted, (0, 1)).all():
        # The targets are the probabilities of the old network.
        parts = -(wanted * np.log(np.maximum(chances(said), 1e-300))).sum(axis=1) / len(said)
        whole = line(name, parts.sum())
        return equation(lead + f" (cross-entropy, mean of {len(said)} examples)", whole)
    right = (chances(said) * wanted).sum(axis=1)
    return cross_entropy(right, lead + " (cross-entropy)", name, letter=letter, count=count)


def _cost(world, said, wanted, much, old, piece, held, gone):
    """What the step works against: the loss of the task, that of the old ones, and the penalty."""
    lead = "Loss on all tasks so far" if much > 1 else "Loss on the current task"
    found = [_loss(world, said, wanted, lead + " before this step", "L")]
    text, names = ("J = m*L", {"m": much}) if much > 1 else ("J = L", {})
    names["L"] = loss = found[0]["total"]["value"]
    whole = much * loss
    if old is not None:
        lead = "Loss against what was kept from the old tasks"
        found.append(_loss(world, *old, lead, "R", "gv", "q", "n_0"))
        kept = (found[-1].get("total") or found[-1]["rows"][0])["value"]
        text, whole = text + " + t*R", whole + piece * kept
        names |= {"t": piece, "R": kept}
    if held is not None:
        rows = _penalty(held, gone)
        total = sum(one["value"] for one in rows)
        lead = "Penalty: d is how far a weight has moved since the last task"
        lead += (
            ", h its importance"
            if held.ndim == 1
            else ", q its row of the curvature matrix times d"
        )
        found.append(
            equation(
                lead,
                rows,
                total=("P", total),
            )
        )
        text, whole = text + " + P", whole + total
        names["P"] = total
    if len(names) > 1:
        found.append(equation("What the step minimizes", line(text, whole, **names)))
    return found


def _penalty(held, gone, most=5):
    """The largest terms of the penalty. A table joins every weight with all others."""
    pulled = held * gone if held.ndim == 1 else held @ gone
    parts = gone * pulled / 2
    order = np.argsort(-np.abs(parts), kind="stable")
    rows = [
        line(f"h_{i}*d_{i}^2/2", parts[i], **{f"h_{i}": held[i], f"d_{i}": gone[i]})
        if held.ndim == 1
        else line(f"d_{i}*q_{i}/2", parts[i], **{f"d_{i}": gone[i], f"q_{i}": pulled[i]})
        for i in order[:most]
    ]
    return [*rows, note(f"{len(parts) - most} more weights", parts[order[most:]].sum())]


@lru_cache(maxsize=32)
def _run(way, world, pieces, steps, seed, strength, much, old):
    from types import SimpleNamespace

    s = SimpleNamespace(world=world, pieces=pieces, steps=steps, seed=seed)
    return _learned(way, s, strength, much, old)


def _across(x):
    return 0.4 + 7.6 * (np.asarray(x) + 1)


def _up(y):
    return 4.9 + 2.3 * np.asarray(y)


LOW, HIGH = -1.55, 1.55


def _curve_ground(world):
    walls = [[(_across(e), _up(LOW)), (_across(e), _up(HIGH))] for e in world.ends[1:-1]]
    return [
        curve(_across(X), _up(right(X)), "ink", width=6, alpha=0.25),
        lines(walls, "soft", width=1, alpha=0.3),
    ]


def _curve_layers(world, ground, piece, w, last, kept):
    ends = _across(world.ends[piece : piece + 2])
    said = world.net(X[:, None], w)[:, 0]
    layers = [band(ends, [_up(LOW)] * 2, [_up(HIGH)] * 2, 0), *ground]
    if last is not None:
        old = _up(world.net(X[:, None], last)[:, 0])
        layers.append(
            lines(within(_across(X), [old], _up(LOW), _up(HIGH)), "soft", width=1.4, dash=True)
        )
    for k in range(piece + 1):
        at = np.column_stack([_across(world.x[k][:, 0]), _up(world.y[k][:, 0])])
        now = k == piece
        layers.append(
            dots(at, "ink" if now else "soft", size=1.2 if now else 0.8, alpha=1 if now else 0.6)
        )
    for x in kept[:piece]:
        layers.append(
            dots(np.column_stack([_across(x[:, 0]), _up(right(x[:, 0]))]), 1, ring=True, size=0.8)
        )
    layers.append(
        lines(within(_across(X), [_up(said)], _up(LOW), _up(HIGH)), 0, width=3.4, alpha=1)
    )
    return layers


def _digit_ground(world):
    layers = []
    for k in range(world.pieces):
        x, y = world.new[k]
        for j in (0, 1):
            one = x[np.flatnonzero(y == 2 * k + j)[0]].reshape(SIDE, SIDE)
            left = _middle(world, k) - 1.15 + 1.2 * j
            layers.append(cells(one, [left, 6.9, left + 1.1, 8], gray=True))
    levels = [[(0.4, 1.4 + 4.6 * v), (15.6, 1.4 + 4.6 * v)] for v in (0, 0.5, 1)]
    return [*layers, lines(levels, "soft", width=1, alpha=0.3)]


def _middle(world, k):
    return 0.4 + 15.2 * (k + 0.5) / world.pieces


def _bar(x, wide, tall, tint, alpha):
    box = [x - wide / 2, 1.4, x + wide / 2, 1.4 + 4.6 * max(tall, 1e-3)]
    return cells([[1]], box, tint=tint, alpha=alpha)


def _digit_layers(world, ground, piece, off, best):
    left = 0.4 + 15.2 * piece / world.pieces
    wide = 15.2 / world.pieces
    layers = [band([left, left + wide], [1.4, 1.4], [8.2, 8.2], 0), *ground]
    for k in range(piece + 1):
        x = _middle(world, k)
        layers.append(_bar(x, 0.75, 1 - best[k], "soft", 0.3))
        good = 1 - off[k]
        if good > 0:
            layers.append(_bar(x, 0.5, good, "bad" if good < 0.7 else None, 1))
    return layers


def _frames(way):
    def run(s):
        old = getattr(s, "where", "old") == "old"
        world, told, kept = _run(
            way, s.world, s.pieces, s.steps, s.seed, 10.0 ** getattr(s, "strength", 0), getattr(s, "much", 0), old
        )  # fmt: skip
        drawn = s.world == "curve"
        ground = _curve_ground(world) if drawn else _digit_ground(world)
        names = [
            f"task {k + 1}" if drawn else f"{2 * k} and {2 * k + 1}" for k in range(world.pieces)
        ]
        best, last, earlier = {}, None, 0
        for n, (step, piece, w, off) in enumerate(told):
            if piece != earlier:
                last, earlier = told[n - 1][2], piece
            best[piece] = off[piece]
            seen = off[: piece + 1]
            lost = float(np.mean([off[k] - best[k] for k in range(piece)])) if piece else 0.0
            layers = (
                _curve_layers(world, ground, piece, w, last, kept if way == "kept" else [])
                if drawn
                else _digit_layers(world, ground, piece, off, best)
            )
            if drawn:
                notes = [f"{100 * v:.0f} % error" for v in off]
            else:
                notes = [f"{100 * (1 - v):.0f} % correct" for v in off]
            notes = [one if k <= piece else "not yet" for k, one in enumerate(notes)]
            bad = [k <= piece and off[k] > 0.3 for k in range(world.pieces)]
            layers.append(
                words(
                    [(_middle(world, k), 0.75) for k in range(world.pieces)],
                    notes,
                    color=[
                        "soft" if k > piece else "bad" if bad[k] else "ink"
                        for k in range(world.pieces)
                    ],
                    size=14 if world.pieces < 6 else 12,
                )
            )
            mean = float(np.mean(seen))
            yield Frame(
                step,
                _say(way, piece, world.pieces, lost, off[piece], n == len(told) - 1, drawn),
                layers,
                [
                    (percent(mean), "error on all tasks so far")
                    if drawn
                    else (percent(1 - mean), "accuracy on all tasks so far"),
                    (percent(max(lost, 0)), "forgetting on earlier tasks"),
                ],
                {
                    "error, in %" if drawn else "error rate, in %": {
                        name: 100 * float(off[k]) if n and k <= piece else None
                        for k, name in enumerate(names)
                    }
                },
                {
                    "Current task": names[piece],
                    "Weights": str(len(w)),
                    "Stored from earlier tasks": _stored(way, world, kept, piece, len(w)),
                },
                BOX,
                [*world.math[n], *_so_far(seen, best, piece, mean, lost, drawn)],
            )

    return run


def _so_far(off, best, piece, mean, lost, drawn):
    """The mean error over the tasks so far, and how much worse the old ones have become."""
    count = piece + 1
    rows = [
        line(f"e_{k + 1}/{count}", one / count, **{f"e_{k + 1}": one}) for k, one in enumerate(off)
    ]
    found = [equation("Mean error of the tasks so far", rows, total=("E", mean))]
    if piece:
        rows = [
            line(f"(e_{k + 1} - b_{k + 1})/{piece}", (off[k] - best[k]) / piece, **{f"e_{k + 1}": off[k], f"b_{k + 1}": best[k]})
            for k in range(piece)
        ]  # fmt: skip
        found.append(
            equation(
                "Forgetting: error now, minus the error right after the task",
                rows,
                total=("F", lost),
            )
        )
    return found


def _stored(way, world, kept, piece, count):
    if way == "kept":
        return f"{sum(len(x) for x in kept[:piece])} of {sum(map(len, world.x[:piece]))} examples"
    if way in ("together", "answers"):
        return f"all {sum(map(len, world.x[:piece]))} inputs"
    kinds = {"plain": 0, "same": count, "path": 2 * count, "important": 2 * count}
    return f"{kinds.get(way, count + count**2) if piece else 0} numbers"


def _say(way, piece, pieces, lost, now, over, drawn):
    what = "piece" if drawn else "pair of digits"
    if piece == 0:
        return f"Training on the first {what}. There is nothing to forget yet."
    if way == "together":
        return "Trained on all data of all tasks so far. This is the upper bound, and it needs every old example."
    if now > 0.35 and over:
        return "The penalty is too strong: the old tasks are kept, but the new one is not learned."
    if lost > 0.3:
        return (
            f"The new {what} is learned, and the earlier ones are lost. Nothing in the loss protects them."
            if way == "plain"
            else f"The new {what} is learned, but much of the earlier ones is lost."
        )
    if lost > 0.08:
        return "The earlier tasks are partly lost."
    if over:
        return f"All {pieces} tasks were trained one after the other, and the first is still known."
    return f"The new {what} is learned, and the earlier ones are kept."


def _strength(value):
    return Dial("strength", "Penalty strength (log10)", value, -2, 4, most=8)


WHERE = Choice(
    "where",
    "Inputs for distillation",
    {"old": "Inputs of the old tasks", "new": "Inputs of the new task only"},
)

FORGETTING = Lab(
    "Catastrophic forgetting",
    "A network is trained on one task after another, without access to the earlier data. Gray: target. Blue: current output. Dashed: output before the current task. Below, the error on every task.",
    {
        "plain": Method(
            "Fine-tuning (no protection)",
            "Ordinary training on the current task only.",
            _frames("plain"),
        ),
        "same": Method(
            "L2 penalty on all weights",
            "Every weight is pulled back to its old value with the same strength.",
            _frames("same"),
            (_strength(-1.5),),
        ),
        "important": Method(
            "Elastic weight consolidation (EWC)",
            "Weights that matter for the old tasks get a strong penalty, the others a weak one. The importance is the diagonal of the Fisher information.",
            _frames("important"),
            (_strength(1),),
        ),
        "path": Method(
            "Synaptic intelligence (SI)",
            "The same penalty, but the importance of a weight is its contribution to the decrease of the loss during training.",
            _frames("path"),
            (_strength(-1),),
        ),
        "table": Method(
            "Full Laplace approximation",
            "Weights can compensate for each other. This method uses the full curvature matrix instead of its diagonal, with one row and one column per weight.",
            _frames("table"),
            (_strength(1),),
        ),
        "answers": Method(
            "Learning without forgetting (LwF)",
            "Knowledge distillation from the old network: its outputs before the task serve as targets. No old labels are needed, only inputs.",
            _frames("answers"),
            (WHERE,),
        ),
        "kept": Method(
            "Experience replay",
            "A few examples of every task are stored and mixed into every training step.",
            _frames("kept"),
            (Dial("much", "Stored examples per task or digit", 5, 1, 20, whole=True),),
        ),
        "together": Method(
            "Joint training",
            "All data stays available. The upper bound for the other methods.",
            _frames("together"),
        ),
    },
    (
        Choice("world", "Tasks", {"curve": "Regression, one interval at a time", "digits": "Digits, two classes at a time"}),
        Dial("pieces", "Number of tasks (digits: at most 5)", 4, 2, 6, whole=True),
        Dial("steps", "Steps per task", 500, 50, 1000, whole=True),
        Dial("seed", "Seed", 2, 0, 99, whole=True),
    ),
    (
        Example(
            "Catastrophic forgetting",
            "Each task is learned well, and each time the earlier ones are overwritten. Median over 20 seeds: 83 % error at the end, although every task was within a few percent right after its training.",
            "plain",
        ),
        Example(
            "Elastic weight consolidation",
            "Important weights are held, the others can adapt. Median over 20 seeds: 21 % error instead of 83 %. With the full curvature matrix (Laplace) it is 13 %.",
            "important",
        ),
        Example(
            "Penalty too strong",
            "Nothing is forgotten, but the last task is not learned either. The penalty trades stability against plasticity. Change its strength and compare both numbers.",
            "important",
            {"strength": 4},
        ),
        Example(
            "Replay with five points per task",
            "Only the orange rings are stored. They are part of every training step, which is enough for 10 % error. It is the simplest method, and often the best.",
            "kept",
        ),
        Example(
            "Distillation on the wrong inputs",
            "The network should keep its old outputs, but they are only compared at the inputs of the new task. There the old tasks hardly show. With the old inputs the error is 5 %, here it is 73 % (median over 20 seeds).",
            "answers",
            {"where": "new"},
        ),
        Example(
            "Class-incremental digits",
            "Weight penalties fail here. After the last pair the network has to separate 0 and 1 from 8 and 9 for the first time, and no old weight was trained for that. The best penalty reaches 42 % accuracy, fine-tuning 19 %, which is only the last pair.",
            "important",
            {"world": "digits", "pieces": 5, "steps": 250, "strength": 3},
        ),
        Example(
            "Replay with five images per digit",
            "The same tasks. Five stored images per digit give 87 % accuracy, all images 96 %.",
            "kept",
            {"world": "digits", "pieces": 5, "steps": 250},
        ),
    ),
    rules=False,
)  # fmt: skip
