"""The smallest neural network: one hidden neuron. Its surface has two valleys and a saddle."""

import numpy as np

from models.base_model import BaseModel, View, make_view
from services.dataset import Dataset


class Neuron(BaseModel):
    """prediction = w1 * tanh(w0 * x), cost = sum((prediction - y)^2) / (2 n) + 0.0005 (w0^2 + w1^2)

    Without the small last term, data on a straight line has no lowest point: the fit goes on
    improving while w1 grows for ever.
    Changing the sign of both variables changes nothing, so every valley has a twin.
    """

    name = "neuron"
    label = "One neuron"
    formula = "y = w1 tanh(w0 x)"
    cost_formula = "cost = mean of ½ (prediction − y)² + 0.0005 (w0² + w1²)"
    penalty = 1e-3
    starts = ((0.5, 1.0), (0.5, -1.0), (3.0, 1.0), (3.0, -1.0))

    def predict(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return w[1] * np.tanh(w[0] * x)

    def view(self, data: Dataset) -> View:
        lowest = np.abs(self.minimum(data))
        spread = max(float(data.x.std()), 1e-300)
        return make_view((0, 0), np.maximum([3 / spread, 2], 1.6 * lowest), (-0.15, 0.85))

    def lowest_places(self, data: Dataset) -> list[np.ndarray]:
        lowest = self.minimum(data)
        return [lowest, -lowest]

    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        errors = w1[..., None] * np.tanh(w0[..., None] * data.x) - data.y
        fit = np.einsum("...i,...i->...", errors, errors) / (2 * data.size)
        return fit + self.penalty / 2 * (w0**2 + w1**2)

    def cost_map(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        # w1 only stretches the curve, so the rows are read once for every different w0.
        different, which = np.unique(w0, return_inverse=True)
        squares, products = np.empty((2, different.size))
        for i, w in enumerate(different):
            bent = np.tanh(w * data.x)
            squares[i], products[i] = bent @ bent, bent @ data.y
        squares, products = squares[which].reshape(w0.shape), products[which].reshape(w0.shape)
        fit = (w1**2 * squares - 2 * w1 * products + data.y @ data.y) / (2 * data.size)
        return fit + self.penalty / 2 * (w0**2 + w1**2)

    def calculate_gradient_at_point(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        bent = np.tanh(w[0] * data.x)
        errors = w[1] * bent - data.y
        slope = np.array([errors @ (w[1] * (1 - bent**2) * data.x), errors @ bent])
        return slope / data.size + self.penalty * w

    def row_slopes(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        bent = np.tanh(w[0] * data.x)
        errors = w[1] * bent - data.y
        return np.stack([errors * w[1] * (1 - bent**2) * data.x, errors * bent], axis=1)
