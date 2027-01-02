"""Networks that read real handwritten digits, and what they see in them."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from core.losses import cross_entropy, share, softmax
from core.told import line, terms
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

    def taken(self, x):
        """What the last layer gets."""
        found = self.maps(x)
        by_place = found.reshape(len(x), self.places**2, self.windows)
        parts = by_place[:, self.four]
        # The strongest answer of every four places.
        best = parts.data.argmax(axis=2)
        i, j, k = np.ogrid[: len(x), : self.parts**2, : self.windows]
        return parts[i, j, best, k].reshape(len(x), -1)

    def __call__(self, x):
        return self.end(self.taken(x))

    def inside(self, picture):
        maps = self.maps(picture[None]).data.reshape(self.places, self.places, self.windows)
        return self.look.data.reshape(self.wide, self.wide, self.windows), maps


class Full:
    """Every neuron sees the whole picture at once."""

    def __init__(self, s, rng):
        self.windows = s.windows
        self.layers = Layers((SIDE**2, s.windows, 10), rng, last=0.3)
        self.weights = self.layers.weights

    def taken(self, x):
        return (Value(x) @ self.weights[0] + self.weights[1]).tanh()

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

    def taken(self, x):
        return Value(x)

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


def _read(net, picture, scores, guess, right, good, many):
    """How the shown digit gets its class: the last sum, the softmax, and the loss of the last batch."""
    into, (table, shift) = net.taken(picture[None]).data[0], net.weights[-2:]
    lead = f"Output for class {guess}: " + (
        "pixels times weights"
        if isinstance(net, Straight)
        else "what the layer before found, times weights"
    )
    pairs = zip(into, table.data[:, guess], strict=True)
    total, shift = (f"z_{guess}", scores[guess]), line("b", shift.data[guess])
    last = terms(lead, "h_{}*w_{}", pairs, total, 6, plus=shift)
    found = [last, *softmax(scores, guess, "Softmax of the shown digit")]
    if right is not None:
        lead = "Loss of the last training step, batch of 48 (cross-entropy)"
        found.append(cross_entropy(right, lead))
    return [*found, share(round(good * many), many, "Test accuracy")]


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
                [f"test digit, true class {new_y[one]}", sees, does, "class probabilities"],
                color="soft",
            )
        )
        right = None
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
                    f"Predicted: {guess}"
                    + (
                        ", correct."
                        if guess == new_y[one]
                        else f", but the true class is {new_y[one]}."
                    ),
                    [*paper, *first, *second, bars, names],
                    [
                        (percent(good), "test accuracy"),
                        (percent(learned), "training accuracy"),
                    ],
                    {"accuracy, in %": {"test": 100 * good, "training": 100 * learned}},
                    {
                        "Weights": str(sum(w.data.size for w in net.weights)),
                        "Probability of the prediction": percent(float(mine[guess])),
                        "Test digits": str(len(new_y)),
                    },
                    BOX,
                    _read(net, picture, said[one], guess, right, good, len(new_y)),
                )
            if step < s.steps:
                some = rng.integers(0, len(x), 48)
                told = net(x[some]).log_chances()
                right = np.exp(told.data[np.arange(48), y[some]])
                adam.step(-told[np.arange(48), y[some]].mean(), longest=5.0)

    return run


RATE = Dial("rate", "Learning rate", 0.01, 0.0005, 0.1, fine=True, most=10)
STEPS = Dial("steps", "Training steps", 250, 10, 500, whole=True)
SEED = Dial("seed", "Seed of the weights", 0, 0, 99, whole=True)

DIGITS = Lab(
    "Digit recognition (CNN)",
    "Handwritten digits, 8 × 8 pixels. Top: the learned filters. Middle: their response to this digit. Bottom: the class probabilities.",
    {
        "convolution": Method(
            "Convolutional network (CNN)",
            "Small filters slide over the image, and each one detects the same pattern everywhere. Max pooling keeps the strongest response of each 2 × 2 block.",
            _learn(
                Convolution,
                "learned filters",
                "feature maps",
            ),
            (
                Dial("windows", "Filters", 8, 1, 12, whole=True),
                Dial("wide", "Filter size", 3, 2, 5, whole=True),
                RATE,
                STEPS,
                SEED,
            ),
        ),
        "full": Method(
            "Fully connected network",
            "Every neuron is connected to the whole image and has to learn a pattern separately for each position.",
            _learn(Full, "input weights of the neurons", "activations"),
            (Dial("windows", "Neurons", 10, 1, 12, whole=True), RATE, STEPS, SEED),
        ),
        "straight": Method(
            "Softmax regression",
            "No hidden layer: one weighted sum per class. Blue pixels increase the score, orange ones decrease it.",
            _learn(
                Straight,
                "weights of the classes 0 to 9",
                "contribution of each pixel here",
            ),
            (RATE, STEPS, SEED),
        ),
    },
    (
        Dial("digit", "Test digit shown", 0, 0, 496, whole=True),
        Dial("rows", "Training digits", 600, 10, 1300, whole=True),
        Dial("push", "Shift of the test digits, in pixels", 0, 0, 2, whole=True),
    ),
    (
        Example(
            "Training the CNN",
            "The filters start as noise. After some training several of them respond to edges, and the feature maps below show where.",
            "convolution",
        ),
        Example(
            "Softmax regression",
            "Without a hidden layer the weights can be read directly: the 0 has negative weights in the centre.",
            "straight",
        ),
        Example(
            "Digits shifted by one pixel",
            "The training digits are all centred. Shifted by one pixel, many are misclassified. Compare the methods.",
            "full",
            {"push": 1},
        ),
        Example(
            "Overfitting with 30 digits",
            "All thirty training digits are classified correctly, the test digits much worse.",
            "convolution",
            {"rows": 30},
        ),
        Example(
            "Learning rate a hundred times larger",
            "Adam moves every weight by about the learning rate. With steps of 1 the accuracy falls back to about 10 %, which is guessing. Softmax regression still learns with the same rate.",
            "full",
            {"rate": 1},
        ),
    ),
    rules=False,
)
