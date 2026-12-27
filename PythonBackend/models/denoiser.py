"""A small network that is shown noisy points and says which noise is in them."""

import sys

import numpy as np

# Inside a browser numpy has no fast matrix product. This way takes about a quarter less time there.
IN_BROWSER = sys.platform == "emscripten"
TIMES = np.pi / 2 * 2.0 ** np.arange(6)  # how fast the waves of the time are


def times(a: np.ndarray, b: np.ndarray, turned: bool = False) -> np.ndarray:
    """The matrix product a @ b, or a.T @ b with `turned`."""
    if not IN_BROWSER:
        return a.T @ b if turned else a @ b
    if turned:
        return np.einsum("ij,kj->ik", np.ascontiguousarray(a.T), np.ascontiguousarray(b.T))
    return np.einsum("ij,jk->ik", a, b)


class Denoiser:
    """All weights and shifts lie in one long list. Between the layers stands SiLU, z * sigmoid(z).

    The input is a point, waves of the time (the embedding of the step) and waves of the position,
    which let a small network draw fine lines.
    """

    def __init__(self, layers: tuple[int, ...], waves: int):
        self.waves = 1.5 * 2.0 ** np.arange(waves)
        self.sizes = (2 + 2 * TIMES.size + 4 * waves, *layers, 2)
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

    def look(self, x: np.ndarray, time: np.ndarray) -> np.ndarray:
        """What the first layer is given: `x` is (rows, 2), `time` runs from 0 (clean) to 1."""
        turns = time[:, None].astype(x.dtype) * TIMES.astype(x.dtype)
        parts = [x, np.sin(turns), np.cos(turns)]
        if self.waves.size:
            waves = (x[:, :, None] * self.waves.astype(x.dtype)).reshape(len(x), -1)
            parts += [np.sin(waves), np.cos(waves)]
        return np.concatenate(parts, axis=1)

    def noise(self, numbers: np.ndarray, x: np.ndarray, time: np.ndarray) -> np.ndarray:
        """The noise the network sees in every point."""
        return self._run(numbers, self.look(x, time))[-1][0]

    def _run(self, numbers: np.ndarray, given: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """What every layer gives, and how fast that changes with its input."""
        layers, out = self.parts(numbers), [(given, given)]
        for k, (weights, shifts) in enumerate(layers):
            z = times(out[-1][0], weights) + shifts
            if k == len(layers) - 1:
                out.append((z, z))
                break
            # Far below 0 the answer is 0 anyway, and exp would leave the range of its numbers.
            gate = 1 / (1 + np.exp(-np.maximum(z, -80)))
            out.append((z * gate, gate * (1 + z * (1 - gate))))
        return out

    def slope(
        self, numbers: np.ndarray, x: np.ndarray, time: np.ndarray, noise: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """The mean squared error, and its slope in every number by backpropagation."""
        layers = self.parts(numbers)
        out = self._run(numbers, self.look(x, time))
        wrong = out[-1][0] - noise
        slope = np.empty_like(numbers)
        back = wrong * (2 / wrong.size)
        for k in reversed(range(len(layers))):
            into_weights, into_shifts = self._cuts[k]
            slope[into_weights] = times(out[k][0], back, turned=True).ravel()
            slope[into_shifts] = back.sum(axis=0)
            if k:
                back = times(back, layers[k][0].T) * out[k][1]
        return float((wrong * wrong).mean()), slope


class Adam:
    """Steps after Adam, and the running mean of all numbers on the way."""

    def __init__(self, numbers: np.ndarray):
        self.numbers, self.mean = numbers, numbers.copy()
        self._speed, self._size = np.zeros_like(numbers), np.zeros_like(numbers)
        self.steps = 0

    def step(self, slope: np.ndarray, rate: float) -> None:
        self.steps += 1
        self._speed += 0.1 * (slope - self._speed)
        self._size += 0.001 * (slope * slope - self._size)
        even = np.sqrt(self._size / (1 - 0.999**self.steps)) + 1e-8
        self.numbers -= rate / (1 - 0.9**self.steps) * self._speed / even
        # The mean looks back over a tenth of the way at first, over 200 steps later on.
        self.mean += max(9 / (10 + self.steps), 0.005) * (self.numbers - self.mean)
