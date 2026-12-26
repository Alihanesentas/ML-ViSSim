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

    def calculate_hessian(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        """The curvature at `w`, a symmetric 2x2 matrix. Taken from the slope unless overridden."""
        columns = []
        for i in range(2):
            h = np.zeros(2)
            h[i] = np.cbrt(np.finfo(float).eps) * max(1.0, abs(w[i]))
            up, down = w + h, w - h
            rise = self.calculate_gradient_at_point(data, up)
            rise = rise - self.calculate_gradient_at_point(data, down)
            columns.append(rise / (up[i] - down[i]))
        hessian = np.array(columns)
        return (hessian + hessian.T) / 2

    @abstractmethod
    def minimum(self, data: Dataset) -> np.ndarray:
        """The point with the lowest cost, as exactly as double precision allows."""

    def excess_cost(self, data: Dataset, w: np.ndarray) -> float:
        """How far the cost at `w` lies above the lowest possible cost.

        The plain difference is noise once both costs agree in all 16 digits. Models that know a
        formula without this subtraction override it.
        """
        difference = self.calculate_cost(data, w) - self.calculate_cost(data, self.minimum(data))
        return max(difference, 0.0)

    def calculate_cost(self, data: Dataset, w: np.ndarray) -> float:
        """The cost at one point."""
        return float(self.cost_grid(data, np.asarray([w[0]]), np.asarray([w[1]]))[0])
