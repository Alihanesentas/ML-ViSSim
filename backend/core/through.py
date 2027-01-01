"""One row on its way through full layers, told from any output down to what goes in."""

import numpy as np

from core.told import equation, inside, largest, line

BENDS = {
    "tanh": ("tanh({})", np.tanh),
    "relu": ("max({}, 0)", lambda z: np.maximum(z, 0)),
    "sigmoid": ("sigmoid({})", lambda z: 1 / (1 + np.exp(-z))),
}
OPEN = 6  # so many neurons before another one can be opened as well


class Through:
    """`layers` holds (weights, shift) of every layer, and `bends` the function behind each, or "".

    `tag` keeps the letters of two networks in one step apart, and `into` names what goes in."""

    def __init__(self, layers, x, bends, tag="", into=None):
        self.layers = [(np.asarray(w), np.asarray(b)) for w, b in layers]
        self.bends, self.tag = bends, tag
        self.into = into or (lambda i: f"x{tag}_{i + 1}")
        self.seen = [np.asarray(x, float)]
        for (w, b), bend in zip(self.layers, bends, strict=True):
            z = self.seen[-1] @ w + b
            self.seen.append(BENDS[bend][1](z) if bend else z)

    @property
    def out(self) -> np.ndarray:
        return self.seen[-1]

    def told(self, j: int, name: str, lead: str, k: int | None = None) -> list[dict]:
        """The equations of neuron `j` behind layer `k`, the last one if nothing is said."""
        k = len(self.layers) - 1 if k is None else k
        (w, b), before, bend, tag = self.layers[k], self.seen[k], self.bends[k], self.tag
        total = float(before @ w[:, j] + b[j])
        rows = []
        for i, v in enumerate(before):
            sign, weight = (
                f"h{tag}{k}_{i + 1}" if k else self.into(i),
                f"w{tag}{k + 1}_{i + 1}_{j + 1}",
            )
            rows.append(line(f"{weight}*{sign}", w[i, j] * v, **{weight: w[i, j], sign: v}))
        if k:
            strong = sorted(range(len(rows)), key=lambda i: -abs(rows[i]["value"]))[:OPEN]
            for i in strong:
                sign = f"h{tag}{k}_{i + 1}"
                rows[i] = inside(
                    rows[i], *self.told(i, sign, f"Neuron {i + 1} of layer {k}", k - 1)
                )
        whole = f"z{tag}{k + 1}_{j + 1}" if bend else name
        products = total - float(b[j])
        shift = line(f"b{tag}{k + 1}_{j + 1}", b[j])
        found = [equation(lead, largest(rows, 400, products), shift, total=(whole, total))]
        if bend:
            text, turn = BENDS[bend]
            row = line(f"{name} = {text.format(whole)}", turn(total), **{whole: total})
            found.append(equation("", row))
        return found


def pairs(weights) -> list[tuple]:
    """(weights, shift) of every layer from a row of tables, as labs/slopes.py keeps them."""
    plain = [getattr(one, "data", one) for one in weights]
    return list(zip(plain[::2], plain[1::2], strict=True))
