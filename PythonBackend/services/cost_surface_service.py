"""The "heavy load": the whole cost surface as one mesh."""

import numpy as np

from models import BaseModel
from services.dataset import Dataset


class CostSurfaceService:
    def __init__(self, resolution: int = 20, bound: float = 10.0):
        self.resolution = resolution
        self.bound = bound

    def get_surface(self, model: BaseModel, data: Dataset) -> dict:
        """Vertices (x = w0, y = cost, z = w1) row by row, and the triangles between them."""
        axis = np.linspace(-self.bound, self.bound, self.resolution)
        w0, w1 = np.meshgrid(axis, axis)
        cost = model.cost_grid(data, w0, w1)
        vertices = [
            {"x": x, "y": y, "z": z}
            for x, y, z in zip(
                w0.ravel().tolist(), cost.ravel().tolist(), w1.ravel().tolist(), strict=True
            )
        ]
        return {"vertices": vertices, "triangles": self._triangles().tolist()}

    def _triangles(self) -> np.ndarray:
        """Two triangles for every cell of the grid, as one flat list of vertex numbers."""
        n = self.resolution
        corner = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
        cells = [corner, corner + n, corner + 1, corner + 1, corner + n, corner + n + 1]
        return np.stack(cells, axis=1).ravel()
