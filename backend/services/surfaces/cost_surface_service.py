"""The "heavy load": the whole cost surface as one mesh."""

import numpy as np

from core.errors import InvalidInput
from models import BaseModel
from services.data.dataset import Dataset


class CostSurfaceService:
    def get_surface(
        self, model: BaseModel, data: Dataset, resolution: int = 20, bound: float = 10.0
    ) -> dict:
        """Vertices (x = w0, y = cost, z = w1) row by row, and the triangles between them."""
        axis = np.linspace(-bound, bound, resolution)
        w0, w1 = np.meshgrid(axis, axis)
        cost = model.cost_map(data, w0, w1)
        vertices = [
            {"x": x, "y": y, "z": z}
            for x, y, z in zip(
                w0.ravel().tolist(), cost.ravel().tolist(), w1.ravel().tolist(), strict=True
            )
        ]
        return {
            "vertices": vertices,
            "triangles": self._triangles(resolution).tolist(),
            "accuracy": self._accuracy(model, data, axis, axis, cost),
        }

    def get_grid(self, model: BaseModel, data: Dataset, resolution: int) -> dict:
        """The part of the surface worth looking at, as lists: cost[row of w1][column of w0]"""
        view = model.view(data)
        resolution = min(resolution, model.finest_grid(data))
        w0, w1 = (
            np.linspace(center - half, center + half, resolution)
            for center, half in zip(view.center, view.half, strict=True)
        )
        cost = model.cost_map(data, *np.meshgrid(w0, w1))
        if not np.isfinite(cost).all():
            raise InvalidInput(
                "The cost is not a number in a part of this range. Choose another one."
            )
        return {
            "w0": w0.tolist(),
            "w1": w1.tolist(),
            "cost": cost.tolist(),
            "start": list(view.start),
            "accuracy": self._accuracy(model, data, w0, w1, cost),
        }

    @staticmethod
    def _accuracy(
        model: BaseModel, data: Dataset, w0: np.ndarray, w1: np.ndarray, cost: np.ndarray
    ) -> dict:
        """How far the flat triangles lie from the true surface.

        A client that lets a ball roll over the mesh shows heights with this error. It is measured
        in the middle of every edge, where a flat triangle is furthest from a parabola.
        """
        between0, between1 = ((axis[1:] + axis[:-1]) / 2 for axis in (w0, w1))
        edges = [
            (w0, between1, (cost[1:] + cost[:-1]) / 2),
            (between0, w1, (cost[:, 1:] + cost[:, :-1]) / 2),
            (between0, between1, (cost[:-1, 1:] + cost[1:, :-1]) / 2),
        ]
        measured = np.concatenate(
            [
                np.abs(mesh - model.cost_map(data, *np.meshgrid(u, v))).ravel()
                for u, v, mesh in edges
            ]
        )
        # Next to a pole the surface can have no height between two points that do.
        errors = measured[np.isfinite(measured)]
        if errors.size < measured.size:
            return {"max_error": None, "mean_error": None}
        return {"max_error": float(errors.max()), "mean_error": float(errors.mean())}

    @staticmethod
    def _triangles(n: int) -> np.ndarray:
        """Two triangles for every cell of an n x n grid, as one flat list of vertex numbers."""
        corner = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
        cells = [corner, corner + n, corner + 1, corner + 1, corner + n, corner + n + 1]
        return np.stack(cells, axis=1).ravel()
