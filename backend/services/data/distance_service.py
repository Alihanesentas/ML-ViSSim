"""How far a cloud of points is from a shape, and how far real points of the shape are from it."""

import numpy as np

from models.layers import IN_BROWSER
from services.data.shapes import Shape

# Inside a browser numpy sorts these numbers seven times faster this way. The result is the same.
SORT = "stable" if IN_BROWSER else None
CLOUDS = 20
SIDES = 32


class Judge:
    """Compares clouds with fresh real points that nobody has learned from.

    The distance is the sliced Wasserstein distance: seen from one side, the points of both clouds
    are paired in their order, and the distance is how far a point must move on average. That is
    done from 32 sides and against 20 real clouds. Two real clouds are not the same either, so
    every real cloud is compared with the other 19 in the same way. That is the floor.
    """

    def __init__(self, shape: Shape, count: int, seed: int):
        rng = np.random.default_rng([seed, 5])
        angle = np.arange(SIDES) * np.pi / SIDES
        self._sides = np.stack([np.cos(angle), np.sin(angle)]).astype(np.float32)
        clouds = [shape.points(count, rng) for _ in range(CLOUDS)]
        self._real = np.array([self._shadows(cloud) for cloud in clouds])
        apart = np.array([[np.abs(a - b).mean() for b in self._real] for a in self._real])
        self.floor = apart.sum(axis=1) / (CLOUDS - 1)
        self.shape = shape
        # How far real points are from the lines of the shape: they are as thick as `noise`.
        self.floor_off = self.off(clouds[0])

    def _shadows(self, cloud: np.ndarray) -> np.ndarray:
        return np.sort((cloud.astype(np.float32) @ self._sides).T, axis=1, kind=SORT)

    def distance(self, cloud: np.ndarray) -> float:
        return float(np.abs(self._real - self._shadows(cloud)).mean())

    def off(self, cloud: np.ndarray) -> float:
        """The mean distance from a point to the nearest line of the shape."""
        return float(self.shape.away(cloud).mean())
