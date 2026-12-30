"""Layers of neurons in one long list of numbers, their slopes, and Adam."""

import sys

import numpy as np

IN_BROWSER = sys.platform == "emscripten"


def times(a: np.ndarray, b: np.ndarray, turned: bool = False) -> np.ndarray:
    """The matrix product a @ b, or a.T @ b with `turned`."""
    return a.T @ b if turned else a @ b


def opened(z: np.ndarray) -> np.ndarray:
    """The sigmoid. Far below 0 the answer is 0 anyway, and exp would leave the range of its numbers."""
    gate = np.maximum(z, -80)
    np.exp(np.negative(gate, out=gate), out=gate)
    gate += 1
    return np.divide(1, gate, out=gate)


class Layers:
    """All weights and shifts lie in one long list. Between the layers: SiLU, z * sigmoid(z)."""

    def __init__(self, sizes: tuple[int, ...]):
        self.sizes = tuple(sizes)
        self._cuts, at = [], 0
        for into, out in zip(self.sizes, self.sizes[1:], strict=False):
            middle, end = at + into * out, at + into * out + out
            self._cuts.append((slice(at, middle), slice(middle, end)))
            at = end
        self.count = at

    def parts(self, numbers: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """The weights (into, out) and shifts of every layer, as views into the list."""
        shapes = zip(self._cuts, self.sizes, self.sizes[1:], strict=False)
        return [(numbers[w].reshape(into, out), numbers[b]) for (w, b), into, out in shapes]

    def begin(self, rng, kind: type = np.float32) -> np.ndarray:
        """First weights after He, and small ones at the end: a new network answers almost 0."""
        numbers = np.zeros(self.count, kind)
        layers = self.parts(numbers)
        for k, (weights, _shifts) in enumerate(layers):
            strength = 0.1 if k == len(layers) - 1 else 2.0
            weights[:] = rng.normal(size=weights.shape) * np.sqrt(strength / weights.shape[0])
        return numbers

    def run(self, numbers: np.ndarray, given: np.ndarray) -> list[tuple]:
        """What every layer gives, how fast that changes with its input, and how open it is."""
        layers, out = self.parts(numbers), [(given,)]
        for k, (weights, shifts) in enumerate(layers):
            z = times(out[-1][0], weights)
            z += shifts
            if k == len(layers) - 1:
                out.append((z,))
                break
            gate = opened(z)
            fast = 1 - gate  # gate * (1 + z * (1 - gate)), without a new table for every sign
            fast *= z
            fast += 1
            fast *= gate
            z *= gate
            out.append((z, fast, gate))
        return out

    def ends(self, numbers: np.ndarray, given: np.ndarray) -> np.ndarray:
        """Only what the last layer gives, for a network that is asked and does not learn."""
        *before, (weights, shifts) = self.parts(numbers)
        for table, shift in before:
            given = times(given, table)
            given += shift
            given *= opened(given)
        return times(given, weights) + shifts

    def back(self, numbers: np.ndarray, out: list, pull: np.ndarray) -> np.ndarray:
        """Backpropagation: the slope of a loss in every number, from its slope in the answers."""
        layers, slope = self.parts(numbers), np.empty_like(numbers)
        for k in reversed(range(len(layers))):
            into_weights, into_shifts = self._cuts[k]
            slope[into_weights] = times(out[k][0], pull, turned=True).ravel()
            slope[into_shifts] = pull.sum(axis=0)
            if k:
                pull = times(pull, layers[k][0].T) * out[k][1]
        return slope

    def pushed(self, numbers: np.ndarray, out: list, pull: np.ndarray) -> np.ndarray:
        """The same way back, but on to the slope in what the first layer was given."""
        layers = self.parts(numbers)
        for k in reversed(range(len(layers))):
            pull = times(pull, layers[k][0].T)
            if k:
                pull = pull * out[k][1]
        return pull

    def back_twice(
        self, numbers: np.ndarray, out: list, ways: np.ndarray, shares: np.ndarray
    ) -> np.ndarray:
        """The slope in every number of a loss that is itself made of slopes.

        The loss is the sum over all rows of shares * (how fast the answer grows along `ways`).
        That speed is carried forward through the layers, and then the slope back through both.
        """
        layers, slope, speeds = self.parts(numbers), np.empty_like(numbers), [(ways, ways)]
        for k, (weights, _shifts) in enumerate(layers):
            z = times(speeds[-1][0], weights)
            speeds.append((z * out[k + 1][1] if k < len(layers) - 1 else z, z))
        fast = np.broadcast_to(shares[:, None], speeds[-1][0].shape)  # the slope in the speeds
        pull = np.zeros_like(fast)
        for k in reversed(range(len(layers))):
            into_weights, into_shifts = self._cuts[k]
            both = times(speeds[k][0], fast, turned=True) + times(out[k][0], pull, turned=True)
            slope[into_weights] = both.ravel()
            slope[into_shifts] = pull.sum(axis=0)
            if k:
                level, first, gate = out[k]
                second = gate * (1 - gate) * (2 + level / gate * (1 - 2 * gate))
                turned = layers[k][0].T
                fast = times(fast, turned)
                pull = times(pull, turned) * first + fast * second * speeds[k][1]
                fast = fast * first
        return slope


class Adam:
    """Steps after Adam, and the running mean of all numbers on the way."""

    def __init__(self, numbers: np.ndarray, momentum: float = 0.9, memory: float = 0.999):
        self.numbers, self.mean = numbers, numbers.copy()
        self.momentum, self.memory = momentum, memory
        self._speed, self._size = np.zeros_like(numbers), np.zeros_like(numbers)
        self.steps = 0

    def step(self, slope: np.ndarray, rate: float) -> None:
        self.steps += 1
        self._speed += (1 - self.momentum) * (slope - self._speed)
        self._size += (1 - self.memory) * (slope * slope - self._size)
        even = np.sqrt(self._size / (1 - self.memory**self.steps)) + 1e-8
        self.numbers -= rate / (1 - self.momentum**self.steps) * self._speed / even
        # The mean looks back over a tenth of the way at first, over 200 steps later on.
        self.mean += max(9 / (10 + self.steps), 0.005) * (self.numbers - self.mean)
