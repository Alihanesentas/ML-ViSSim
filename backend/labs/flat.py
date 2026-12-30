"""A network with all its weights in one row, for the labs that count, cut, hold or compare them."""

import numpy as np


class Flat:
    """Full layers with tanh between them. `sizes` says how many values go in, through and out."""

    def __init__(self, sizes, rng, steep=1.0, last=0.3):
        self.shapes = tuple(zip(sizes, sizes[1:], strict=False))
        parts = []
        for k, (a, b) in enumerate(self.shapes):
            scale = last if k == len(self.shapes) - 1 else steep
            parts.append(rng.normal(size=a * b) * scale / np.sqrt(a))
            # A network that begins with one number needs neurons that turn at different places.
            spread = steep if sizes[0] <= 2 and k < len(self.shapes) - 1 else 0
            parts.append(rng.uniform(-spread, spread, b))
        self.w = np.concatenate(parts)

    def parts(self, w=None):
        """The row again as a table and a shift for every layer."""
        w, out, at = self.w if w is None else w, [], 0
        for a, b in self.shapes:
            out.append((w[at : at + a * b].reshape(a, b), w[at + a * b : at + a * b + b]))
            at += a * b + b
        return out

    @property
    def shifts(self):
        """Which numbers of the row are shifts and not connections."""
        return np.concatenate([np.arange(a * b + b) >= a * b for a, b in self.shapes])

    def through(self, x, w=None):
        """What goes into every layer, and at the end what comes out."""
        seen = [x]
        for k, (table, shift) in enumerate(self.parts(w)):
            x = x @ table + shift
            if k < len(self.shapes) - 1:
                x = np.tanh(x)
            seen.append(x)
        return seen

    def __call__(self, x, w=None):
        return self.through(x, w)[-1]

    def slopes(self, seen, pull, way="sum"):
        """How a cost changes with every weight, if `pull` says how it changes with every answer.

        `way` is the sum over all rows, the squares of the rows added up, every row by itself,
        or the slope for what went in.
        """
        out, tables = [], self.parts()
        for k in range(len(tables) - 1, -1, -1):
            x = seen[k]
            if way == "rows":
                one = (x[:, :, None] * pull[:, None, :]).reshape(len(x), -1)
                out.append(np.concatenate([one, pull], axis=1))
            elif way == "squares":
                out.append(np.concatenate([((x**2).T @ pull**2).ravel(), (pull**2).sum(axis=0)]))
            elif way == "sum":
                out.append(np.concatenate([(x.T @ pull).ravel(), pull.sum(axis=0)]))
            pull = pull @ tables[k][0].T
            if k:
                pull = pull * (1 - x * x)
        return pull if way == "input" else np.concatenate(out[::-1], axis=-1)


class Steps:
    """Adam for one row of weights. `step` says how far they move."""

    def __init__(self, count, rate):
        self.first, self.second, self.count, self.rate = np.zeros(count), np.zeros(count), 0, rate

    def step(self, slope):
        self.count += 1
        self.first += 0.1 * (slope - self.first)
        self.second += 0.001 * (slope * slope - self.second)
        size = np.sqrt(self.second / (1 - 0.999**self.count)) + 1e-8
        return -self.rate * self.first / (1 - 0.9**self.count) / size


def chances(values):
    """Softmax: how sure it is of each answer."""
    out = np.exp(values - values.max(axis=1, keepdims=True))
    return out / out.sum(axis=1, keepdims=True)
