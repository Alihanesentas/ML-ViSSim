"""Networks that read real handwritten digits, and what they see in them."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from labs.lab import Dial, Example, Frame, Lab, Method, cells, lines, percent, shown, words
from labs.slopes import Adam, Layers, Value

SIDE = 8
BOX = (0, 0, 16, 9)
FILE = Path(__file__).parent.parent / "services" / "data" / "digits.npz"


@lru_cache(maxsize=1)
def pictures():
    """1797 digits of 8 x 8 dots, written by 13 people (UCI). Values from 0 to 1.

    They are those of scikit-learn, in a file of their own: without a server its package is large.
    """
    with np.load(FILE) as kept:
        dots, digit = kept["dots"].astype(float), kept["digit"].astype(int)
    order = np.random.default_rng(0).permutation(len(digit))
    return dots[order] / 16, digit[order]


def _data(s):
    x, y = pictures()
    return x[: s.rows], y[: s.rows], x[1300:], y[1300:]


def _moved(x, s):
    """The same digits pushed to the right and down, to see who minds."""
    if not s.push:
        return x
    wide = x.reshape(-1, SIDE, SIDE)
    out = np.zeros_like(wide)
    out[:, :, s.push :] = wide[:, :, : -s.push]
    return out.reshape(x.shape)


class Convolution:
    """Small windows that slide over the picture, then a layer that counts what they found."""

    def __init__(self, s, rng):
        self.windows, self.wide = s.windows, s.wide
        n = s.windows
        self.look = Value(rng.normal(size=(s.wide**2, n)) / s.wide)
        self.shift = Value(np.zeros(n))
        self.places = SIDE + 2 - s.wide + 1  # the picture has an empty edge of one dot
        self.parts = self.places // 2
        self.end = Layers((self.parts**2 * n, 10), rng, last=0.3)
        self.weights = [self.look, self.shift, *self.end.weights]
        row, column = np.divmod(np.arange(self.places**2), self.places)
        a, b = np.divmod(np.arange(s.wide**2), s.wide)
        self.at = (row[:, None] + a) * (SIDE + 2) + column[:, None] + b
        # Which places belong to each part of two by two.
        r, c = np.divmod(np.arange(self.parts**2), self.parts)
        self.four = ((2 * r[:, None] + [0, 0, 1, 1]) * self.places) + 2 * c[:, None] + [0, 1, 0, 1]

    def maps(self, x):
        edged = np.zeros((len(x), SIDE + 2, SIDE + 2))
        edged[:, 1:-1, 1:-1] = x.reshape(-1, SIDE, SIDE)
        seen = edged.reshape(len(x), -1)[:, self.at]
        flat = Value(seen.reshape(-1, self.wide**2)) @ self.look + self.shift
        return flat.relu()

    def __call__(self, x):
        found = self.maps(x)
        by_place = found.reshape(len(x), self.places**2, self.windows)
        parts = by_place[:, self.four]
        # The strongest answer of every four places.
        best = parts.data.argmax(axis=2)
        i, j, k = np.ogrid[: len(x), : self.parts**2, : self.windows]
        return self.end(parts[i, j, best, k].reshape(len(x), -1))

    def inside(self, picture):
        maps = self.maps(picture[None]).data.reshape(self.places, self.places, self.windows)
        return self.look.data.reshape(self.wide, self.wide, self.windows), maps


class Full:
    """Every neuron sees the whole picture at once."""

    def __init__(self, s, rng):
        self.windows = s.windows
        self.layers = Layers((SIDE**2, s.windows, 10), rng, last=0.3)
        self.weights = self.layers.weights

    def __call__(self, x):
        return self.layers(x)

    def inside(self, picture):
        look = self.weights[0].data
        said = np.tanh(picture @ look + self.weights[1].data)
        return look.reshape(SIDE, SIDE, -1), np.broadcast_to(said, (2, 2, self.windows))


class Straight:
    """Only a sum for every digit (softmax regression)."""

    def __init__(self, s, rng):
        self.layers = Layers((SIDE**2, 10), rng, last=0.1)
        self.weights = self.layers.weights

    def __call__(self, x):
        return self.layers(x)

    def inside(self, picture):
        look = self.weights[0].data
        return look.reshape(SIDE, SIDE, -1), (picture[:, None] * look).reshape(SIDE, SIDE, -1)


def _tiles(tables, left, bottom, width, size, gray=False):
    """Tables next to each other, all with the same scale of colour."""
    many, most = tables.shape[2], np.abs(tables).max() or 1.0
    gap = min(width / many, size * 1.12)
    return [
        cells(
            tables[:, :, i] / most,
            [left + i * gap, bottom, left + i * gap + gap / 1.12, bottom + gap / 1.12],
            gray=gray,
            alpha=1,
        )
        for i in range(many)
    ], gap


def _learn(kind, sees, does):
    def run(s):
        x, y, new_x, new_y = _data(s)
        new_x = _moved(new_x, s)
        rng = np.random.default_rng(s.seed)
        net = kind(s, rng)
        adam, seen = Adam(net.weights, s.rate), shown(s.steps, 45)
        one = min(s.digit, len(new_x) - 1)
        picture = new_x[one]
        paper = [cells(picture.reshape(SIDE, SIDE), [0.3, 4.6, 4.3, 8.6], gray=True)]
        paper.append(
            words(
                [[2.3, 4.3], [10.2, 8.8], [10.2, 5.55], [8, 0.18]],
                [f"a new digit, it is a {new_y[one]}", sees, does, "how sure it is of every digit"],
                color="soft",
            )
        )
        for step in range(s.steps + 1):
            if step in seen:
                said = net(new_x).data
                chances = np.exp(said - said.max(axis=1, keepdims=True))
                chances /= chances.sum(axis=1, keepdims=True)
                good = float((said.argmax(axis=1) == new_y).mean())
                learned = float((net(x).data.argmax(axis=1) == y).mean())
                looks, found = net.inside(picture)
                first, _ = _tiles(looks, 5, 6.1, 10.8, 2.3)
                second, _ = _tiles(found, 5, 2.85, 10.8, 2.3)
                mine, guess = chances[one], int(chances[one].argmax())
                seen_bars = [d for d in range(10) if mine[d] > 0.005]
                bars = lines(
                    [
                        [[1.25 + 1.5 * d, 0.95], [1.25 + 1.5 * d, 0.95 + 1.35 * float(mine[d])]]
                        for d in seen_bars
                    ],
                    [2 if d == new_y[one] else 1 for d in seen_bars],
                    width=16,
                )
                names = words(
                    [[1.25 + 1.5 * d, 0.6] for d in range(10)], [str(d) for d in range(10)], size=14
                )
                yield Frame(
                    step,
                    f"It takes this for a {guess}"
                    + (
                        ". That is right."
                        if guess == new_y[one]
                        else f", but it is a {new_y[one]}."
                    ),
                    [*paper, *first, *second, bars, names],
                    [
                        (percent(good), "of new digits are right"),
                        (percent(learned), "of the learned ones"),
                    ],
                    {"right in %": {"new digits": 100 * good, "learned digits": 100 * learned}},
                    {
                        "Weights": str(sum(w.data.size for w in net.weights)),
                        "Sure of its answer": percent(float(mine[guess])),
                        "New digits": str(len(new_y)),
                    },
                    BOX,
                )
            if step < s.steps:
                some = rng.integers(0, len(x), 48)
                told = net(x[some]).log_chances()
                adam.step(-told[np.arange(48), y[some]].mean(), longest=5.0)

    return run


RATE = Dial("rate", "Learning rate", 0.01, 0.0005, 0.1, fine=True)
STEPS = Dial("steps", "Steps", 250, 10, 500, whole=True)
SEED = Dial("seed", "Seed of the weights", 0, 0, 99, whole=True)

DIGITS = Lab(
    "Reading digits",
    "Real digits, written by hand. Above are the patterns a network looks for, below where it finds them in this digit, and at the bottom how sure it is.",
    {
        "convolution": Method(
            "Convolutional network (CNN)",
            "Small windows slide over the picture. Each looks for one pattern, everywhere. Of four places next to each other only the strongest answer counts.",
            _learn(
                Convolution,
                "the patterns its windows look for",
                "where each window finds its pattern",
            ),
            (
                Dial("windows", "Windows", 8, 1, 12, whole=True),
                Dial("wide", "Width of a window", 3, 2, 5, whole=True),
                RATE,
                STEPS,
                SEED,
            ),
        ),
        "full": Method(
            "Full network",
            "Every neuron sees the whole picture at once. It has to learn a pattern anew for each place.",
            _learn(
                Full, "the whole pictures its neurons look for", "how strongly each neuron answers"
            ),
            (Dial("windows", "Neurons", 10, 1, 12, whole=True), RATE, STEPS, SEED),
        ),
        "straight": Method(
            "Softmax regression",
            "No hidden neurons: one sum for every digit. Blue dots speak for it, orange ones against it.",
            _learn(
                Straight,
                "what speaks for 0 to 9 (blue) and against it",
                "what speaks for and against it here",
            ),
            (RATE, STEPS, SEED),
        ),
    },
    (
        Dial("digit", "Which new digit to look at", 0, 0, 496, whole=True),
        Dial("rows", "Digits to learn from", 600, 10, 1300, whole=True),
        Dial("push", "Push the new digits to the right by", 0, 0, 2, whole=True),
    ),
    (
        Example(
            "Windows learn to see",
            "At first the patterns are noise. Soon some of them look for edges, and the rows below show where they are.",
            "convolution",
        ),
        Example(
            "One picture for each digit",
            "Without hidden neurons one can read the weights: the zero has a hole in its middle.",
            "straight",
        ),
        Example(
            "Pushed by one dot",
            "The network has only seen digits in the middle. Pushed by one dot, many are read wrong. Compare all methods.",
            "full",
            {"push": 1},
        ),
        Example(
            "Only thirty digits to learn from",
            "All thirty are learned by heart, and the new ones are read much worse.",
            "convolution",
            {"rows": 30},
        ),
    ),
    rules=False,
)
