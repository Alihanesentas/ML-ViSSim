"""Keeps the datasets of the session in memory."""

import numpy as np
from sklearn.datasets import make_regression

from errors import NotFound
from services.dataset import Dataset


def standardized(values: np.ndarray) -> np.ndarray:
    """Shift and scale to mean 0 and standard deviation 1. A constant is only shifted."""
    spread = values.std()
    return (values - values.mean()) / (spread if spread > 0 else 1.0)


class DataService:
    def __init__(self):
        self._store: dict[str, Dataset] = {}
        self.add(self._default_data())

    @staticmethod
    def _default_data() -> Dataset:
        x, y = make_regression(n_samples=3000, n_features=1, noise=40, bias=1, random_state=42)
        return Dataset(
            "default_data", "Noisy straight line", standardized(x[:, 0]), standardized(y)
        )

    def add(self, data: Dataset) -> None:
        self._store[data.id] = data

    def get_data(self, data_id: str) -> Dataset:
        try:
            return self._store[data_id]
        except (KeyError, TypeError):
            raise NotFound(f"Unknown dataset {data_id!r}") from None
