"""How far a cloud of points is from a shape, and how far real points of the shape are from it."""

import numpy as np

from services.shapes import Shape

CLOUDS = 20
SIDES = 32
CROWD = 20_000


class Judge:
    """Compares clouds with fresh real points that nobody has learned from.

    The distance is the sliced Wasserstein distance: seen from one side, the points of both clouds
    are paired in their order, and the distance is how far a point must move on average. That is
    done from 32 sides and against 20 real clouds. Two real clouds are not the same either, so
    every real cloud is compared with the other 19 in the same way. That is the floor.
    """

    def __init__(self, shape: Shape, count: int, seed: int):
        from scipy.spatial import cKDTree  # a large download when the page runs without a server

        rng = np.random.default_rng([seed, 5])
        angle = np.arange(SIDES) * np.pi / SIDES
        self._sides = np.stack([np.cos(angle), np.sin(angle)]).astype(np.float32)
        clouds = [shape.points(count, rng) for _ in range(CLOUDS)]
        self._real = np.array([self._shadows(cloud) for cloud in clouds])
        self._tree = cKDTree(shape.points(CROWD, rng))
        apart = [
            [np.abs(a - b).mean() for j, b in enumerate(self._real) if j != i]
            for i, a in enumerate(self._real)
        ]
        self.floor = np.mean(apart, axis=1)
        self.floor_off = np.array([self.off(cloud) for cloud in clouds])

    def _shadows(self, cloud: np.ndarray) -> np.ndarray:
        return np.sort((cloud.astype(np.float32) @ self._sides).T, axis=1)

    def distance(self, cloud: np.ndarray) -> float:
        return float(np.abs(self._real - self._shadows(cloud)).mean())

    def off(self, cloud: np.ndarray) -> float:
        """The mean distance from a point to the nearest of many real ones."""
        return float(self._tree.query(cloud)[0].mean())
