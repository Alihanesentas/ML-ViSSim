"""A curve through the origin. Its two terms overlap, which makes the valley long and narrow."""

from functools import lru_cache

import numpy as np

from models.base_model import BaseModel, bowl
from services.dataset import Dataset


class CurveRegression(BaseModel):
    """prediction = w0 * x + w1 * x^3, cost = sum((prediction - y)^2) / (2 n)"""

    name = "curve_regression"
    label = "Curve regression"
    formula = "y = w0 x + w1 x³"

    @staticmethod
    @lru_cache(maxsize=8)
    def _terms(data: Dataset) -> np.ndarray:
        return np.stack([data.x, data.x**3], axis=1)

    def predict(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return w[0] * x + w[1] * x**3

    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        errors = w0[..., None] * data.x + w1[..., None] * data.x**3 - data.y
        return np.einsum("...i,...i->...", errors, errors) / (2 * data.size)

    def cost_map(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        return bowl(self, data, w0, w1)

    def calculate_gradient_at_point(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        terms = self._terms(data)
        return terms.T @ (terms @ w - data.y) / data.size

    def row_slopes(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        errors = self.predict(data.x, w) - data.y
        return errors[:, None] * self._terms(data)

    def calculate_hessian(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        terms = self._terms(data)
        return terms.T @ terms / data.size

    def find_minimum(self, data: Dataset) -> np.ndarray:
        return np.linalg.lstsq(self._terms(data), data.y, rcond=None)[0]

    def excess_cost(self, data: Dataset, w: np.ndarray) -> float:
        moved = self._terms(data) @ (np.asarray(w) - self.minimum(data))
        return float(moved @ moved) / (2 * data.size)
