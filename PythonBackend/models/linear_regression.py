"""Straight line through one feature, with half the mean squared error as cost."""

import numpy as np

from models.base_model import BaseModel, bowl
from services.dataset import Dataset


class LinearRegression(BaseModel):
    """prediction = w0 + w1 * x, cost = sum((prediction - y)^2) / (2 n)"""

    name = "linear_regression"
    label = "Linear regression"
    formula = "y = w0 + w1 x"

    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        errors = w0[..., None] + w1[..., None] * data.x - data.y
        return np.einsum("...i,...i->...", errors, errors) / (2 * data.size)

    def cost_map(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        return bowl(self, data, w0, w1)

    def calculate_gradient_at_point(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        errors = w[0] + w[1] * data.x - data.y
        return np.array([errors.sum(), data.x @ errors]) / data.size

    def predict(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return w[0] + w[1] * x

    def row_slopes(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        errors = self.predict(data.x, w) - data.y
        return np.stack([errors, errors * data.x], axis=1)

    def calculate_hessian(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        mean = data.x.mean()
        return np.array([[1.0, mean], [mean, data.x @ data.x / data.size]])

    def find_minimum(self, data: Dataset) -> np.ndarray:
        features = np.stack([np.ones(data.size), data.x], axis=1)
        return np.linalg.lstsq(features, data.y, rcond=None)[0]

    def excess_cost(self, data: Dataset, w: np.ndarray) -> float:
        # The surface is a parabola, so the height above its lowest point follows from the distance.
        away = np.asarray(w) - self.minimum(data)
        moved = away[0] + away[1] * data.x
        return float(moved @ moved) / (2 * data.size)
