"""The contract every algorithm follows (Strategy pattern)."""

from abc import ABC, abstractmethod

import numpy as np

from errors import InvalidInput
from models import BaseModel
from services.dataset import Dataset


class BaseAlgorithm(ABC):
    """One way to walk over the cost surface.

    Requests are independent of each other, so an algorithm object lives for one request only.
    The number of steps already taken comes in as `iteration`.
    """

    name: str

    def __init__(self, hyperparameters: dict):
        self.hyperparameters = hyperparameters

    @abstractmethod
    def step(
        self, model: BaseModel, data: Dataset, current_w: np.ndarray, iteration: int
    ) -> np.ndarray:
        """The position after one step from `current_w`."""

    def number(self, key: str, default: float, low: float, high: float) -> float:
        """A hyperparameter as a number between `low` and `high`."""
        value = self.hyperparameters.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise InvalidInput(f"{key} must be a number, not {value!r}")
        if not low <= value <= high:
            raise InvalidInput(f"{key} must be between {low:g} and {high:g}, not {value!r}")
        return value
