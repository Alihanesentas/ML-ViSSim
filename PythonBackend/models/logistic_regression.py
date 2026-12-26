"""The chance of belonging to one of two classes."""

from functools import lru_cache

import numpy as np

from models.base_model import BaseModel, View, make_view
from services.dataset import CLASSIFICATION, Dataset


def sigmoid(z: np.ndarray) -> np.ndarray:
    # exp only ever sees numbers below 0, so it cannot overflow.
    small = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + small), small / (1 + small))


@lru_cache(maxsize=8)
def _condensed(data: Dataset, pieces: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Few values of the feature that stand for all of them, and the share of the rows each has.

    Neighbouring rows are replaced by two points with the same mean and the same spread. For a
    smooth function the average over the rows then stays the same to about seven digits.
    """
    x = np.sort(data.x)
    if x.size <= 4 * pieces:
        return x, np.full(x.size, 1 / x.size)
    # Pieces of equal width keep the tails apart, pieces of equal size the crowded middle.
    edges = np.union1d(
        np.searchsorted(x, np.linspace(x[0], x[-1], pieces + 1)[:-1]),
        np.linspace(0, x.size, pieces, endpoint=False).astype(int),
    )
    count = np.diff(np.append(edges, x.size))
    mean = np.add.reduceat(x, edges) / count
    spread = np.sqrt(np.add.reduceat((x - np.repeat(mean, count)) ** 2, edges) / count)
    return np.concatenate([mean - spread, mean + spread]), np.tile(count / (2 * x.size), 2)


class LogisticRegression(BaseModel):
    """chance = sigmoid(w0 + w1 * x), cost = mean cross-entropy + 0.0005 * (w0^2 + w1^2)

    Without the small second term, two classes that do not overlap have no lowest point: the cost
    goes on falling for ever.
    """

    name = "logistic_regression"
    label = "Logistic regression"
    formula = "p = 1 / (1 + exp(−w0 − w1 x))"
    cost_formula = "cost = mean of −log(chance of the right class) + 0.0005 (w0² + w1²)"
    task = CLASSIFICATION
    penalty = 1e-3
    learning_rate = 1.0

    def predict(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return sigmoid(w[0] + w[1] * x)

    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        z = w0[..., None] + w1[..., None] * data.x
        entropy = np.logaddexp(0, np.where(data.y == 1, -z, z)).mean(axis=-1)
        return entropy + self.penalty / 2 * (w0**2 + w1**2)

    def cost_map(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        # log(1 + exp(-z)) = log(1 + exp(z)) - z, so the classes only appear in two sums.
        x, share = _condensed(data)
        flat0, flat1 = w0.ravel(), w1.ravel()
        entropy = np.empty(flat0.size)
        size = max(1, 1_000_000 // x.size)
        for i in range(0, flat0.size, size):
            z = flat0[i : i + size, None] + flat1[i : i + size, None] * x
            entropy[i : i + size] = np.logaddexp(0, z) @ share
        entropy = entropy.reshape(w0.shape)
        entropy -= (w0 * data.y.sum() + w1 * (data.y @ data.x)) / data.size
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
