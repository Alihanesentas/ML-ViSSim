"""Slopes of any calculation: every value remembers what it was made of, and passes its slope back."""

import numpy as np


def _fit(slope, shape):
    """Adds up the places where a smaller table was used several times."""
    while slope.ndim > len(shape):
        slope = slope.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and slope.shape[axis] != 1:
            slope = slope.sum(axis=axis, keepdims=True)
    return slope


class Value:
    __slots__ = ("data", "slope", "made_of")

    def __init__(self, data, made_of=()):
        self.data, self.slope = np.asarray(data, dtype=float), None
        # Pairs of a value and how a slope goes back to it. None: a fixed number, whose slope nobody asks for.
        self.made_of = made_of

    def __add__(self, other):
        other = _part(other)
        return Value(self.data + other.data, ((self, _same), (other, _same)))

    def __mul__(self, other):
        other = _part(other)
        a, b = self.data, other.data
        return Value(a * b, ((self, lambda g: g * b), (other, lambda g: g * a)))

    def __truediv__(self, other):
        return self * _part(other) ** -1

    def __pow__(self, power: float):
        a = self.data
        return Value(a**power, ((self, lambda g: g * power * a ** (power - 1)),))

    def __matmul__(self, other):
        other = _part(other)
        a, b = self.data, other.data
        return Value(a @ b, ((self, lambda g: g @ b.T), (other, lambda g: a.T @ g)))

    def __getitem__(self, part):
        shape = self.data.shape

        def back(g):
            whole = np.zeros(shape)
            np.add.at(whole, part, g)
            return whole

        return Value(self.data[part], ((self, back),))

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + _part(other) * -1

    def __rsub__(self, other):
        return _part(other) - self

    __radd__, __rmul__ = __add__, __mul__

    def sum(self, axis=None):
        shape = self.data.shape

        def back(g):
            return np.broadcast_to(g if axis is None else np.expand_dims(g, axis), shape)

        return Value(self.data.sum(axis=axis), ((self, back),))

    def mean(self):
        return self.sum() * (1 / self.data.size)

    def reshape(self, *shape):
        before = self.data.shape
        return Value(self.data.reshape(shape), ((self, lambda g: g.reshape(before)),))

    def tanh(self):
        out = np.tanh(self.data)
        return Value(out, ((self, lambda g: g * (1 - out**2)),))

    def sigmoid(self):
        out = 1 / (1 + np.exp(-np.clip(self.data, -500, 500)))
        return Value(out, ((self, lambda g: g * out * (1 - out)),))

    def relu(self):
        on = self.data > 0
        return Value(self.data * on, ((self, lambda g: g * on),))

    def exp(self):
        out = np.exp(self.data)
        return Value(out, ((self, lambda g: g * out),))

    def sin(self):
        a = self.data
        return Value(np.sin(a), ((self, lambda g: g * np.cos(a)),))

    def cos(self):
        a = self.data
        return Value(np.cos(a), ((self, lambda g: g * -np.sin(a)),))

    def log(self):
        a = self.data
        return Value(np.log(a), ((self, lambda g: g / a),))

    def log_chances(self):
        """The logarithm of a softmax over the last axis."""
        z = self.data - self.data.max(axis=-1, keepdims=True)
        out = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
        chances = np.exp(out)
        return Value(out, ((self, lambda g: g - chances * g.sum(axis=-1, keepdims=True)),))

    def back(self):
        """Fills in the slope of every value that this one was made of."""
        order, seen, waiting = [], set(), [(self, False)]
        while waiting:
            one, ready = waiting.pop()
            if ready:
                order.append(one)
            elif id(one) not in seen:
                seen.add(id(one))
                waiting.append((one, True))
                for part, _way in one.made_of:
                    if part.made_of is not None and id(part) not in seen:
                        waiting.append((part, False))
        for one in order:
            one.slope = None
        self.slope = np.ones_like(self.data)
        for one in reversed(order):
            for part, way in one.made_of:
                if part.made_of is None:
                    continue
                slope, shape = way(one.slope), part.data.shape
                if slope.shape != shape:
                    slope = _fit(slope, shape)
                part.slope = slope if part.slope is None else part.slope + slope


def _same(g):
    return g


def value(x) -> Value:
    return x if isinstance(x, Value) else Value(x)


def _part(x) -> Value:
    """A part of a calculation. A plain number in it is fixed."""
    return x if isinstance(x, Value) else Value(x, None)


def joined(parts) -> Value:
    """Tables next to each other, along the last axis."""
    ends = np.cumsum([one.data.shape[-1] for one in parts])
    ways = []
    for one, end in zip(parts, ends, strict=True):
        begin = end - one.data.shape[-1]
        ways.append((one, lambda g, a=begin, b=end: g[..., a:b]))
    return Value(np.concatenate([one.data for one in parts], axis=-1), tuple(ways))


class Adam:
    def __init__(self, weights: list[Value], rate: float):
        self.weights, self.rate, self.count = weights, rate, 0
        self.first = [np.zeros_like(w.data) for w in weights]
        self.second = [np.zeros_like(w.data) for w in weights]

    def step(self, loss: Value, longest: float | None = None):
        """One step down. A slope that is longer than `longest` is cut to that length."""
        for one in self.weights:
            one.slope = None
        loss.back()
        self.count += 1
        slopes = [np.zeros_like(w.data) if w.slope is None else w.slope for w in self.weights]
        size = np.sqrt(sum((g**2).sum() for g in slopes))
        share = 1.0 if longest is None or size <= longest else longest / size
        for w, g, m, v in zip(self.weights, slopes, self.first, self.second, strict=True):
            g = g * share
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            size_now = np.sqrt(v / (1 - 0.999**self.count)) + 1e-8
            w.data = w.data - self.rate * m / (1 - 0.9**self.count) / size_now


class Layers:
    """Full layers with tanh between them, straight at the end."""

    def __init__(self, sizes, rng, last=1.0):
        self.weights = []
        for k, (a, b) in enumerate(zip(sizes, sizes[1:], strict=False)):
            scale = last if k == len(sizes) - 2 else 1.0
            self.weights += [
                Value(rng.normal(size=(a, b)) * scale / np.sqrt(a)),
                Value(np.zeros(b)),
            ]

    def __call__(self, x):
        x = value(x)
        for k in range(0, len(self.weights), 2):
            x = x @ self.weights[k] + self.weights[k + 1]
            if k + 2 < len(self.weights):
                x = x.tanh()
        return x
