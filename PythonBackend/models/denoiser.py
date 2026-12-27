"""A small network that is shown noisy points and says which noise is in them."""

import numpy as np

from models.layers import Layers

TIMES = np.pi / 2 * 2.0 ** np.arange(6)  # how fast the waves of the time are


class Denoiser(Layers):
    """Its input is a point, waves of the time (the embedding of the step) and waves of the place.

    The waves of the place let a small network draw fine lines.
    """

    def __init__(self, layers: tuple[int, ...], waves: int):
        self.waves = 1.5 * 2.0 ** np.arange(waves)
        super().__init__((2 + 2 * TIMES.size + 4 * waves, *layers, 2))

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
        return self.run(numbers, self.look(x, time))[-1][0]

    def slope(
        self, numbers: np.ndarray, x: np.ndarray, time: np.ndarray, noise: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """The mean squared error, and its slope in every number by backpropagation."""
        out = self.run(numbers, self.look(x, time))
        wrong = out[-1][0] - noise
        return float((wrong * wrong).mean()), self.back(numbers, out, wrong * (2 / wrong.size))
