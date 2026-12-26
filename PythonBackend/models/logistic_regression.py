"""The chance of belonging to one of two classes."""

import numpy as np

from models.base_model import BaseModel, View, make_view
from services.dataset import CLASSIFICATION, Dataset


def sigmoid(z: np.ndarray) -> np.ndarray:
    # exp only ever sees numbers below 0, so it cannot overflow.
    small = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + small), small / (1 + small))


class LogisticRegression(BaseModel):
    """chance = sigmoid(w0 + w1 * x), cost = mean cross-entropy + 0.0005 * (w0^2 + w1^2)

    Without the small second term, two classes that do not overlap have no lowest point: the cost
    goes on falling for ever.
    """

    name = "logistic_regression"
    label = "Logistic regression"
    formula = "p = 1 / (1 + exp(−w0 − w1 x))"
    task = CLASSIFICATION
    penalty = 1e-3
    learning_rate = 1.0

    def predict(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return sigmoid(w[0] + w[1] * x)

    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        z = w0[..., None] + w1[..., None] * data.x
        entropy = np.logaddexp(0, np.where(data.y == 1, -z, z)).mean(axis=-1)
        return entropy + self.penalty / 2 * (w0**2 + w1**2)

    def calculate_gradient_at_point(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        errors = self.predict(data.x, w) - data.y
        return np.array([errors.sum(), data.x @ errors]) / data.size + self.penalty * w

    def row_slopes(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        errors = self.predict(data.x, w) - data.y
        return np.stack([errors, errors * data.x], axis=1)

    def calculate_hessian(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        z = w[0] + w[1] * data.x
        weight = sigmoid(z) * sigmoid(-z)
        cross = weight @ data.x
        hessian = np.array([[weight.sum(), cross], [cross, weight @ data.x**2]]) / data.size
        return hessian + self.penalty * np.eye(2)

    def view(self, data: Dataset) -> View:
        lowest = np.abs(self.minimum(data))
        spread = max(float(data.x.std()), 1e-300)
        return make_view((0, 0), np.maximum([6, 6 / spread], 1.4 * lowest), (0.7, -0.6))

    def cost_scale(self, data: Dataset) -> float:
        return float(np.log(2))
