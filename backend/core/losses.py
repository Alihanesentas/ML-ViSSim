"""The equations of a softmax and of the usual losses, for all that train a network."""

import numpy as np

from core.told import equation, largest, line


def softmax(scores, kind, lead, names=None, most=10):
    """From the outputs of a network to the probability of one class, which is `kind`."""
    names = [str(k) for k in range(len(scores))] if names is None else names
    parts = np.exp(np.asarray(scores, dtype=float))
    rows = [
        line(f"exp(z_{n})", part, **{f"z_{n}": z})
        for n, z, part in zip(names, scores, parts, strict=True)
    ]
    whole, name = parts.sum(), names[kind]
    chance = line(
        f"P_{name} = exp(z_{name})/S", parts[kind] / whole, S=whole, **{f"z_{name}": scores[kind]}
    )
    return [
        equation(lead, largest(rows, most, whole), total=("S", whole)),
        equation(f"Predicted probability of class {name}", chance),
    ]


def cross_entropy(right, lead, name="L", most=5, letter="p", count="n"):
    """The mean loss of a batch. `right` is the probability that each example gave its true class.
    With two losses in one step the letters have to differ."""
    right = np.maximum(np.asarray(right, dtype=float), 1e-300)
    losses = -np.log(right) / len(right)
    rows = [
        line(f"-log({letter}_{i})/{count}", one, **{f"{letter}_{i}": p, count: len(right)})
        for i, (p, one) in enumerate(zip(right, losses, strict=True), 1)
    ]
    return equation(lead, largest(rows, most, losses.sum()), total=(name, losses.sum()))


def mean_square(said, wanted, lead, name="L", most=5, letters="fy", count="n"):
    """The mean squared error of some answers."""
    said, wanted, (a, b) = np.ravel(said), np.ravel(wanted), letters
    parts = (said - wanted) ** 2 / len(said)
    rows = [
        line(
            f"({a}_{i} - {b}_{i})^2/{count}",
            one,
            **{f"{a}_{i}": f, f"{b}_{i}": y, count: len(said)},
        )
        for i, (f, y, one) in enumerate(zip(said, wanted, parts, strict=True), 1)
    ]
    return equation(lead, largest(rows, most, parts.sum()), total=(name, parts.sum()))


def share(right, many, lead):
    """An accuracy: how many of them are right."""
    return equation(lead, line("A = c/M", right / many, c=right, M=many))
