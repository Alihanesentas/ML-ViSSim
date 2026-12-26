"""Straight line through one feature, with half the mean squared error as cost."""

import numpy as np

from models.base_model import BaseModel
from services.dataset import Dataset


class LinearRegression(BaseModel):
    """prediction = w0 + w1 * x, cost = sum((prediction - y)^2) / (2 n)"""

    name = "linear_regression"
    label = "Linear regression"

    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        errors = w0[..., None] + w1[..., None] * data.x - data.y
        return np.einsum("...i,...i->...", errors, errors) / (2 * data.size)

    def calculate_gradient_at_point(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        errors = w[0] + w[1] * data.x - data.y
        return np.array([errors.sum(), data.x @ errors]) / data.size
