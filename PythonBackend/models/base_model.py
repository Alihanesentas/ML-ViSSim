"""The contract every model follows."""

from abc import ABC, abstractmethod

import numpy as np

from services.dataset import Dataset


class BaseModel(ABC):
    """A cost function over two variables, w = (w0, w1). It keeps no state between calls."""

    name: str
    label: str

    @abstractmethod
    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        """The cost for every pair in two arrays of the same shape. Returns that shape."""

    @abstractmethod
    def calculate_gradient_at_point(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        """The slope at `w`: the two partial derivatives, without any learning rate."""

    def calculate_cost(self, data: Dataset, w: np.ndarray) -> float:
        """The cost at one point."""
        return float(self.cost_grid(data, np.asarray([w[0]]), np.asarray([w[1]]))[0])
