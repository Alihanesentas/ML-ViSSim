"""A network that learns one thing after the other, and what is left of the first when it has learned the last."""

from functools import lru_cache

import numpy as np

from labs.digits import SIDE, pictures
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
            pull = world.pull(seen[-1], y[some])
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
            f"piece {k + 1}" if drawn else f"{2 * k} and {2 * k + 1}" for k in range(world.pieces)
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
                notes = [f"{100 * v:.0f} % off" for v in off]
            else:
                notes = [f"{100 * (1 - v):.0f} % right" for v in off]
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
                    (percent(mean), "off on what it has seen")
                    if drawn
                    else (percent(1 - mean), "of what it has seen is right"),
                    (percent(max(lost, 0)), "lost again of the older pieces"),
                ],
                {
                    "off in %" if drawn else "wrong in %": {
                        name: 100 * float(off[k]) if n and k <= piece else None
                        for k, name in enumerate(names)
                    }
                },
                {
                    "Learns now": names[piece],
                    "Weights": str(len(w)),
                    "Kept from older pieces": _stored(way, world, kept, piece, len(w)),
                },
                BOX,
            )

    return run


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
        return f"It learns the first {what}. Nothing can be forgotten yet."
    if way == "together":
        return "It is shown everything again each time. This is as good as it can get, and it needs all the old examples."
    if now > 0.35 and over:
        return "What is held too tightly cannot learn anything new either."
    if lost > 0.3:
        return (
            f"The new {what} is learned, and the older ones are gone. Nobody told it to keep them."
            if way == "plain"
            else f"The new {what} is learned, but much of the older ones is lost."
        )
    if lost > 0.08:
        return "A part of the older ones is lost."
    if over:
        return f"All {pieces} are learned, one after the other, and the first is still there."
    return f"It learns the new {what}, and the older ones hold."


def _strength(value):
    return Dial("strength", "How tightly, as a power of ten", value, -2, 4)


WHERE = Choice(
    "where",
    "Where it asks its old self",
    {"old": "At the old inputs", "new": "At the new inputs only"},
)

FORGETTING = Lab(
    "What is forgotten",
    "The network learns one piece after the other and never sees the older ones again. The gray curve is right, the blue one is what the network says, and the dashed one is what it said before this piece. Below stands how far it is off on every piece.",
    {
        "plain": Method(
            "Just go on learning",
            "The weights go wherever the new piece wants them.",
            _frames("plain"),
        ),
        "same": Method(
            "Hold all weights",
            "Every weight is held at its old value by a spring, all equally strong (L2).",
            _frames("same"),
            (_strength(-1.5),),
        ),
        "important": Method(
            "Hold the important ones (EWC)",
            "A weight that the old pieces depend on gets a strong spring, any other one a weak one. How strong comes from the bend of the old cost.",
            _frames("important"),
            (_strength(1),),
        ),
        "path": Method(
            "Hold what did the work (SI)",
            "The same springs, but how important a weight is comes from how much of the way down it has made while it learned.",
            _frames("path"),
            (_strength(-1),),
        ),
        "table": Method(
            "Hold them together (Laplace)",
            "Weights can replace each other. This one also keeps how every two of them go together, a table with a row and a column for each weight.",
            _frames("table"),
            (_strength(1),),
        ),
        "answers": Method(
            "Ask the old self (LwF)",
            "Before each piece it writes down what it says now, and must go on saying it. No old answers are needed, only places to ask.",
            _frames("answers"),
            (WHERE,),
        ),
        "kept": Method(
            "Keep a few examples",
            "A few examples of every piece are written down and shown again and again.",
            _frames("kept"),
            (Dial("much", "Examples to keep of each piece or digit", 5, 1, 20, whole=True),),
        ),
        "together": Method(
            "Everything again",
            "No piece ever goes away. It shows what would be possible.",
            _frames("together"),
        ),
    },
    (
        Choice("world", "What it learns", {"curve": "A curve, piece by piece", "digits": "Digits, two at a time"}),
        Dial("pieces", "Pieces, with digits at most 5", 4, 2, 6, whole=True),
        Dial("steps", "Steps for each piece", 500, 50, 1000, whole=True),
        Dial("seed", "Seed", 2, 0, 99, whole=True),
    ),
    (
        Example(
            "Learned, and gone",
            "Each piece is learned well, and each time the older ones are ruined. In the middle of 20 seeds the curve is 83 % off at the end, although every piece was within a few percent when it was new. This is called catastrophic forgetting.",
            "plain",
        ),
        Example(
            "Springs on what matters",
            "The important weights are held, and the others are free to learn. In the middle of 20 seeds 21 % off instead of 83 %. The next method also keeps how the weights go together, and comes to 13 %.",
            "important",
        ),
        Example(
            "Held too tightly",
            "Nothing is lost any more, but the last piece is not learned either. Between holding and learning there is no free choice: move the strength and watch both numbers.",
            "important",
            {"strength": 4},
        ),
        Example(
            "Five points of each piece",
            "The orange rings are all that is kept. They are shown again with every step, and that is enough for 10 % off. It is the simplest way, and often the best one.",
            "kept",
        ),
        Example(
            "Asked in the wrong place",
            "The network must go on saying what it said before, but it is only asked where the new points are. There the old piece hardly shows. Asked at the old places it is 5 % off, here 73 % in the middle of 20 seeds.",
            "answers",
            {"where": "new"},
        ),
        Example(
            "Ten digits, two at a time",
            "Here the springs fail. After the last pair it reads 0 and 1 against 8 and 9 for the first time, and no old weight has ever learned that. With the best strength 42 % are right, and without springs 19 %, only the last pair.",
            "important",
            {"world": "digits", "pieces": 5, "steps": 250, "strength": 3},
        ),
        Example(
            "Five examples of each digit",
            "The same task. Five kept pictures of each digit bring it to 87 %, and all pictures again to 96 %.",
            "kept",
            {"world": "digits", "pieces": 5, "steps": 250},
        ),
    ),
    rules=False,
)  # fmt: skip
