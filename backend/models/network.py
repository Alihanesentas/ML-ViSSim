"""A small neural network. Its cost has many variables, so only a cut through it can be drawn."""

from functools import lru_cache

import numpy as np

from core.hyperparameters import Hyperparameter
from models.activations import ACTIVATION, ACTIVATIONS, Activation
from models.base_model import BaseModel, View, bottom, make_view, wide_enough
from models.neuron import PENALTY
from services.data.dataset import Dataset

# Training looks at no more rows than this. The surface and the walks still use all of them.
TRAINING_ROWS = 2000
CHUNK = 400_000


def _parts(numbers: np.ndarray):
    """The numbers of the network: steepness, shift and weight of every neuron, a constant."""
    neurons = numbers.shape[-1] // 3
    a, b, v = (numbers[..., i * neurons : (i + 1) * neurons] for i in range(3))
    return a, b, v, numbers[..., -1]


def _predict(numbers: np.ndarray, x: np.ndarray, activation: Activation) -> np.ndarray:
    """Predictions for one or many networks: shape (..., number of rows)."""
    a, b, v, c = _parts(numbers)
    total = np.repeat(c[..., None], x.size, axis=-1)
    for i in range(a.shape[-1]):
        total += v[..., i, None] * activation.bend(a[..., i, None] * x + b[..., i, None])
    return total


def _cost(numbers, x, y, activation: Activation, penalty: float) -> np.ndarray:
    errors = _predict(numbers, x, activation) - y
    fit = np.einsum("...i,...i->...", errors, errors) / (2 * x.size)
    return fit + penalty / 2 * np.einsum("...i,...i->...", numbers, numbers)


def _slope(numbers, x, y, activation: Activation, penalty: float) -> np.ndarray:
    """The slope in all directions, by backpropagation."""
    a, b, v, c = _parts(numbers)
    z = np.outer(a, x) + b[:, None]
    bent = activation.bend(z)
    errors = v @ bent + c - y
    back = v[:, None] * activation.slope(z, bent) * errors
    slope = np.concatenate([back @ x, back.sum(axis=1), bent @ errors, [errors.sum()]])
    return slope / x.size + penalty * numbers


@lru_cache(maxsize=16)
def _plane(model: "Network", data: Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three trained networks: one of them, two directions of length 1, and where all three lie."""
    # Not at the top of the file: a visitor's browser loads SciPy only when it is needed.
    from scipy.optimize import minimize

    x, y = data.x, data.y
    if data.size > TRAINING_ROWS:
        rows = np.random.default_rng(0).permutation(data.size)[:TRAINING_ROWS]
        x, y = x[rows], y[rows]
    trained = []
    for seed in range(3 * model.seed, 3 * model.seed + 3):
        begin = np.random.default_rng(seed).normal(size=model.numbers)
        settings = {"maxiter": 3000, "maxfun": 6000, "ftol": 1e-15, "gtol": 1e-9}
        given = (x, y, model.activation, model.penalty)
        found = minimize(_cost, begin, given, "L-BFGS-B", _slope, options=settings)
        trained.append(found.x if np.isfinite(found.x).all() else begin)
    origin = trained[0]
    directions, _ = np.linalg.qr(np.stack([trained[1] - origin, trained[2] - origin], axis=1))
    places = np.array([(numbers - origin) @ directions for numbers in trained])
    return origin, directions.T, places


class Network(BaseModel):
    """All numbers move together: numbers = first result + w0 * direction 1 + w1 * direction 2.

    The plane goes through the results of three trainings that began at different random numbers.
    So its valleys are real results, and the ridges between them are what separates them on the
    straight way. A walk stays in this plane, while a real training may go around a ridge.
    """

    name = "network"
    label = "Small network"
    hyperparameters = (
        Hyperparameter("neurons", "Neurons", 6, 1, 12, whole=True),
        ACTIVATION,
        PENALTY,
        Hyperparameter("seed", "Seed of the trainings", 0, 0, 10_000, whole=True),
    )

    def describe(self) -> None:
        s = self.settings
        self.penalty, self.seed, neurons = s["penalty"], s["seed"], s["neurons"]
        self.numbers = 3 * neurons + 1
        self.activation = ACTIVATIONS[s["activation"]]
        self.formula = (
            f"y = c + Σ vᵢ {self.activation.text}(aᵢ x + bᵢ), {neurons} "
            f"neuron{'s' if neurons > 1 else ''}\nThe surface is a slice through the results "
            f"of three trainings. w0 and w1 move all {self.numbers} parameters at once."
        )
        self.cost_formula = (
            f"cost = mean of ½ (prediction − y)² + {self.penalty / 2:g} Σ parameters²"
        )

    def _numbers(self, data: Dataset, w0, w1) -> np.ndarray:
        origin, directions, _ = _plane(self, data.whole)
        w = np.stack([np.asarray(w0, dtype=float), np.asarray(w1, dtype=float)], axis=-1)
        return origin + w @ directions

    def predict_with(self, data: Dataset, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return _predict(self._numbers(data, *w), x, self.activation)

    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        flat = self._numbers(data, w0.ravel(), w1.ravel())
        size = max(1, CHUNK // data.size)
        given = (data.x, data.y, self.activation, self.penalty)
        parts = [_cost(flat[i : i + size], *given) for i in range(0, len(flat), size)]
        return np.concatenate(parts).reshape(w0.shape)

    def calculate_gradient_at_point(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        given = (data.x, data.y, self.activation, self.penalty)
        return _plane(self, data.whole)[1] @ _slope(self._numbers(data, *w), *given)

    def finest_grid(self, data: Dataset) -> int:
        return max(24, int(np.sqrt(3.6e7 / data.size / self.settings["neurons"])))

    def find_minimum(self, data: Dataset) -> np.ndarray:
        view = self._around(data)
        center, half = np.array(view.center), np.array(view.half)
        low, high = center - 3 * half, center + 3 * half
        places = _plane(self, data.whole)[2]
        found = [bottom(self, data, place, low, high, half / 25) for place in places]
        return min(found, key=lambda w: self.calculate_cost(data, w))

    def _around(self, data: Dataset) -> View:
        places = _plane(self, data.whole)[2]
        low, high = places.min(axis=0), places.max(axis=0)
        # Simple data can lead all three trainings to nearly the same place.
        half = np.maximum(0.75 * (high - low), 0.2 * (high - low).max() + 0.5)
        return make_view((low + high) / 2, half, (0.8, 0.8))

    def view(self, data: Dataset) -> View:
        return wide_enough(self._around(data), [self.minimum(data)])
