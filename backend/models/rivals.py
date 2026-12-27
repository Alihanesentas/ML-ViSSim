"""Two networks that play against each other: one makes points, one tells them from real ones."""

import numpy as np

from models.layers import Layers


class Generator(Layers):
    """Turns a few random numbers between -1 and 1 into a point of the plane."""

    def __init__(self, noise: int, layers: tuple[int, ...]):
        super().__init__((noise, *layers, 2))


class Discriminator(Layers):
    """One number for every point, the larger the more it takes it for real.

    It may be given waves of the position, which let a small network draw fine lines.
    """

    def __init__(self, layers: tuple[int, ...], waves: int):
        self.waves = 1.5 * 2.0 ** np.arange(waves)
        super().__init__((2 + 4 * waves, *layers, 1))

    def look(self, x: np.ndarray) -> np.ndarray:
        """What the first layer is given of points of shape (rows, 2)."""
        turns = self._turns(x)
        return np.concatenate([x, np.sin(turns), np.cos(turns)], axis=1)

    def _turns(self, x: np.ndarray) -> np.ndarray:
        return (x[:, :, None] * self.waves.astype(x.dtype)).reshape(len(x), -1)

    def answers(self, numbers: np.ndarray, x: np.ndarray) -> np.ndarray:
        return self.run(numbers, self.look(x))[-1][0][:, 0]

    def way_back(
        self, numbers: np.ndarray, x: np.ndarray, out: list, pull: np.ndarray
    ) -> np.ndarray:
        """The slope in every point of a loss with the slope `pull` in the answers."""
        slope = self.pushed(numbers, out, pull)
        if not self.waves.size:
            return slope
        turns, (sines, cosines) = self._turns(x), np.split(slope[:, 2:], 2, axis=1)
        along = self._speeds(x) * (np.cos(turns) * sines - np.sin(turns) * cosines)
        return slope[:, :2] + along.reshape(len(x), 2, -1).sum(axis=2)

    def _speeds(self, x: np.ndarray) -> np.ndarray:
        """How fast every turn grows with its coordinate."""
        return np.tile(self.waves.astype(x.dtype), 2)

    def penalty(self, numbers: np.ndarray, x: np.ndarray) -> tuple[float, np.ndarray]:
        """The mean of (steepness - 1)^2 in points `x`, and its exact slope in every number."""
        out = self.run(numbers, self.look(x))
        slope = self.way_back(numbers, x, out, np.ones_like(out[-1][0]))
        steep = np.sqrt((slope * slope).sum(axis=1) + 1e-12)
        ways = slope / steep[:, None]
        if self.waves.size:
            turns = self._turns(x)
            each = np.repeat(ways, self.waves.size, axis=1) * self._speeds(x)
            ways = np.concatenate([ways, each * np.cos(turns), -each * np.sin(turns)], axis=1)
        shares = 2 * (steep - 1) / len(x)
        return float(((steep - 1) ** 2).mean()), self.back_twice(numbers, out, ways, shares)
