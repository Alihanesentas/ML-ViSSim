"""A small neural network. Its cost depends on 19 numbers, so only a cut through it can be drawn."""

from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from models.base_model import BaseModel, View, descend, make_view
from services.dataset import Dataset

NEURONS = 6
NUMBERS = 3 * NEURONS + 1
PENALTY = 1e-3
# Training looks at no more rows than this. The surface and the walks still use all of them.
TRAINING_ROWS = 2000
CHUNK = 400_000


def _parts(numbers: np.ndarray):
    """The numbers of the network: steepness, shift and weight of every neuron, a constant."""
    a, b, v = (numbers[..., i * NEURONS : (i + 1) * NEURONS] for i in range(3))
    return a, b, v, numbers[..., -1]


def _predict(numbers: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Predictions for one or many networks: shape (..., number of rows)."""
    a, b, v, c = _parts(numbers)
    total = np.repeat(c[..., None], x.size, axis=-1)
    for i in range(NEURONS):
        total += v[..., i, None] * np.tanh(a[..., i, None] * x + b[..., i, None])
    return total


def _cost(numbers: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    errors = _predict(numbers, x) - y
    fit = np.einsum("...i,...i->...", errors, errors) / (2 * x.size)
    return fit + PENALTY / 2 * np.einsum("...i,...i->...", numbers, numbers)


def _slope(numbers: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The slope in all 19 directions, by backpropagation."""
    a, b, v, c = _parts(numbers)
    bent = np.tanh(np.outer(a, x) + b[:, None])
    errors = v @ bent + c - y
    back = v[:, None] * (1 - bent**2) * errors
    slope = np.concatenate([back @ x, back.sum(axis=1), bent @ errors, [errors.sum()]])
    return slope / x.size + PENALTY * numbers


@lru_cache(maxsize=16)
def _plane(data: Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three trained networks: one of them, two directions of length 1, and where all three lie."""
    x, y = data.x, data.y
    if data.size > TRAINING_ROWS:
        rows = np.random.default_rng(0).permutation(data.size)[:TRAINING_ROWS]
        x, y = x[rows], y[rows]
    trained = []
    for seed in range(3):
        begin = np.random.default_rng(seed).normal(size=NUMBERS)
        settings = {"maxiter": 3000, "maxfun": 6000, "ftol": 1e-15, "gtol": 1e-9}
        found = minimize(_cost, begin, (x, y), "L-BFGS-B", _slope, options=settings)
        trained.append(found.x if np.isfinite(found.x).all() else begin)
    origin = trained[0]
    directions, _ = np.linalg.qr(np.stack([trained[1] - origin, trained[2] - origin], axis=1))
    places = np.array([(numbers - origin) @ directions for numbers in trained])
    return origin, directions.T, places


class Network(BaseModel):
    """All 19 numbers move together: numbers = first result + w0 * direction 1 + w1 * direction 2.

    The plane goes through the results of three trainings that began at different random numbers.
    So its valleys are real results, and the ridges between them are what separates them on the
    straight way. A walk stays in this plane, while a real training may go around a ridge.
    """

    name = "network"
    label = "Small network, 19 numbers"
    formula = (
        "y = c + Σ vᵢ tanh(aᵢ x + bᵢ), 6 neurons\n"
        "The surface is a cut through the results of three trainings. w0 and w1 move all 19 "
        "numbers at once."
    )
    cost_formula = "cost = mean of ½ (prediction − y)² + 0.0005 Σ numbers²"

    def _numbers(self, data: Dataset, w0, w1) -> np.ndarray:
        origin, directions, _ = _plane(data.whole)
        w = np.stack([np.asarray(w0, dtype=float), np.asarray(w1, dtype=float)], axis=-1)
        return origin + w @ directions

    def predict_with(self, data: Dataset, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return _predict(self._numbers(data, *w), x)

    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        flat = self._numbers(data, w0.ravel(), w1.ravel())
        size = max(1, CHUNK // data.size)
        parts = [_cost(flat[i : i + size], data.x, data.y) for i in range(0, len(flat), size)]
        return np.concatenate(parts).reshape(w0.shape)

    def calculate_gradient_at_point(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        return _plane(data.whole)[1] @ _slope(self._numbers(data, *w), data.x, data.y)

    def finest_grid(self, data: Dataset) -> int:
        return max(24, int(np.sqrt(6e6 / data.size)))

    def find_minimum(self, data: Dataset) -> np.ndarray:
        found = [descend(self, data, place) for place in _plane(data.whole)[2]]
        return min(found, key=lambda w: self.calculate_cost(data, w))

    def view(self, data: Dataset) -> View:
        places = _plane(data.whole)[2]
        low, high = places.min(axis=0), places.max(axis=0)
        # Simple data can lead all three trainings to nearly the same place.
        half = np.maximum(0.75 * (high - low), 0.2 * (high - low).max() + 0.5)
        return make_view((low + high) / 2, half, (0.8, 0.8))
