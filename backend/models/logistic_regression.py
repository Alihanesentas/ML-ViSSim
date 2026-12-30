"""The chance of belonging to one of two classes."""

from functools import lru_cache

import numpy as np

from core.hyperparameters import Hyperparameter
from models.activations import sigmoid
from models.base_model import CHANCE, BaseModel, View, make_view, one_digit
from models.neuron import PENALTY
from services.data.dataset import CLASSIFICATION, Dataset


@lru_cache(maxsize=8)
def _condensed(
    data: Dataset, group: int | None = None, pieces: int = 400
) -> tuple[np.ndarray, np.ndarray]:
    """Few values of the feature that stand for all of them, and the share of the rows each has.

    With a `group`, only its rows count. The shares still refer to all rows.
    Neighbouring rows are replaced by two points with the same mean and the same spread. For a
    smooth function the average over the rows then stays the same to about seven digits.
    """
    x = np.sort(data.x if group is None else data.x[data.y == group])
    if x.size <= 4 * pieces:
        return x, np.full(x.size, 1 / data.size)
    # Pieces of equal width keep the tails apart, pieces of equal size the crowded middle.
    edges = np.union1d(
        np.searchsorted(x, np.linspace(x[0], x[-1], pieces + 1)[:-1]),
        np.linspace(0, x.size, pieces, endpoint=False).astype(int),
    )
    count = np.diff(np.append(edges, x.size))
    mean = np.add.reduceat(x, edges) / count
    spread = np.sqrt(np.add.reduceat((x - np.repeat(mean, count)) ** 2, edges) / count)
    return np.concatenate([mean - spread, mean + spread]), np.tile(count / (2 * data.size), 2)


class LogisticRegression(BaseModel):
    """chance = sigmoid(w0 + w1 * x), cost = mean cross-entropy + 0.0005 * (w0^2 + w1^2)

    Without the small second term, two classes that do not overlap have no lowest point: the cost
    goes on falling for ever.
    """

    name = "logistic_regression"
    label = "Logistic regression"
    formula = "p = 1 / (1 + exp(−w0 − w1 x))"
    task = CLASSIFICATION
    learning_rate = 1.0
    hyperparameters = (
        Hyperparameter("weight", "Weight of class 1", 1.0, 0.05, 20, fine=True),
        PENALTY,
    )

    def describe(self) -> None:
        self.penalty, self.weight = self.settings["penalty"], self.settings["weight"]
        weighted = "" if self.weight == 1 else f", class 1 counts {self.weight:g} times"
        self.cost_formula = (
            f"cost = mean of −log(probability of the correct class){weighted} + "
            f"{self.penalty / 2:g} (w0² + w1²)"
        )

    def _weights(self, data: Dataset) -> np.ndarray | float:
        return 1.0 if self.weight == 1 else np.where(data.y == 1, self.weight, 1.0)

    def suggested_rate(self, data: Dataset) -> float:
        if not self.changed:
            return self.learning_rate
        most = max(self.weight, 1.0) * (1 + float(data.x @ data.x) / data.size) / 4
        return min(self.learning_rate, one_digit(1 / (most + self.penalty)))

    def predict(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return sigmoid(w[0] + w[1] * x)

    loss_axis = CHANCE

    def row_losses(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        z = (w[0] + w[1] * data.x) * np.where(data.y == 1, 1, -1)
        return np.stack([sigmoid(z), np.logaddexp(0, -z) * self._weights(data)])

    def loss_curves(self, values: np.ndarray) -> list[np.ndarray]:
        plain = -np.log(values)
        return [plain] if self.weight == 1 else [plain, self.weight * plain]

    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        z = w0[..., None] + w1[..., None] * data.x
        rows = np.logaddexp(0, np.where(data.y == 1, -z, z)) * self._weights(data)
        entropy = rows.mean(axis=-1)
        return entropy + self.penalty / 2 * (w0**2 + w1**2)

    def cost_map(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        # log(1 + exp(-z)) = log(1 + exp(z)) - z, so the classes only appear in two sums.
        if self.weight == 1:
            x, share = _condensed(data)
        else:
            (x, share), (x1, share1) = _condensed(data, 0), _condensed(data, 1)
            x, share = np.concatenate([x, x1]), np.concatenate([share, self.weight * share1])
        flat0, flat1 = w0.ravel(), w1.ravel()
        entropy = np.empty(flat0.size)
        size = max(1, 1_000_000 // x.size)
        for i in range(0, flat0.size, size):
            z = flat0[i : i + size, None] + flat1[i : i + size, None] * x
            entropy[i : i + size] = np.logaddexp(0, z) @ share
        entropy = entropy.reshape(w0.shape)
        entropy -= self.weight * (w0 * data.y.sum() + w1 * (data.y @ data.x)) / data.size
        return entropy + self.penalty / 2 * (w0**2 + w1**2)

    def calculate_gradient_at_point(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        errors = (self.predict(data.x, w) - data.y) * self._weights(data)
        return np.array([errors.sum(), data.x @ errors]) / data.size + self.penalty * w

    def slopes(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        errors = (sigmoid(w[0][:, None] + np.outer(w[1], data.x)) - data.y) * self._weights(data)
        return np.stack([errors.sum(axis=1), errors @ data.x]) / data.size + self.penalty * w

    def row_slopes(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        errors = (self.predict(data.x, w) - data.y) * self._weights(data)
        return np.stack([errors, errors * data.x], axis=1)

    def calculate_hessian(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        z = w[0] + w[1] * data.x
        weight = sigmoid(z) * sigmoid(-z) * self._weights(data)
        cross = weight @ data.x
        hessian = np.array([[weight.sum(), cross], [cross, weight @ data.x**2]]) / data.size
        return hessian + self.penalty * np.eye(2)

    def view(self, data: Dataset) -> View:
        # The range stays while the penalty changes, so that one sees the surface move.
        usual = self.variant(penalty=PENALTY.default)
        lowest = np.maximum(np.abs(usual.minimum(data)), np.abs(self.minimum(data)))
        spread = max(float(data.x.std()), 1e-300)
        return make_view((0, 0), np.maximum([6, 6 / spread], 1.4 * lowest), (0.7, -0.6))

    def cost_scale(self, data: Dataset) -> float:
        return float(np.log(2))
