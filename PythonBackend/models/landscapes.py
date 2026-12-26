"""Well-known test surfaces. They need no data and show what makes a walk hard."""

import numpy as np

from models.base_model import BaseModel, View, descend, make_view
from services.dataset import Dataset


class Landscape(BaseModel):
    task = None
    cost_formula = ""
    window: tuple[tuple[float, float], ...]

    def view(self, data: Dataset) -> View:
        return make_view(*self.window)

    def cost_scale(self, data: Dataset) -> float:
        return 1.0


class Rosenbrock(Landscape):
    """A bent, narrow valley: easy to find, slow to follow."""

    name = "rosenbrock"
    label = "Curved valley (Rosenbrock)"
    formula = "(1 − w0)² + 20 (w1 − w0²)²"
    learning_rate = 0.005
    window = ((0, 1), (2, 2), (-0.75, 0.5))

    def cost_grid(self, data, w0, w1):
        return (1 - w0) ** 2 + 20 * (w1 - w0**2) ** 2

    def calculate_gradient_at_point(self, data, w):
        across = w[1] - w[0] ** 2
        return np.array([-2 * (1 - w[0]) - 80 * w[0] * across, 40 * across])

    def find_minimum(self, data):
        return np.array([1.0, 1.0])


class Himmelblau(Landscape):
    """Four valleys of the same depth. The start decides which one is reached."""

    name = "himmelblau"
    label = "Four valleys (Himmelblau)"
    formula = "(w0² + w1 − 11)² + (w0 + w1² − 7)²"
    learning_rate = 0.01
    window = ((0, 0), (5, 5), (-0.1, -0.1))

    def cost_grid(self, data, w0, w1):
        return (w0**2 + w1 - 11) ** 2 + (w0 + w1**2 - 7) ** 2

    def calculate_gradient_at_point(self, data, w):
        a, b = w[0] ** 2 + w[1] - 11, w[0] + w[1] ** 2 - 7
        return np.array([4 * w[0] * a + 2 * b, 2 * a + 4 * w[1] * b])

    def find_minimum(self, data):
        return np.array([3.0, 2.0])

    def lowest_places(self, data):
        near = [(-2.8, 3.1), (-3.8, -3.3), (3.6, -1.8)]
        return [self.minimum(data), *(descend(self, data, np.array(w)) for w in near)]


class StyblinskiTang(Landscape):
    """Four valleys of different depth. Only one is the lowest."""

    name = "styblinski_tang"
    label = "Local minima (Styblinski–Tang)"
    formula = "½ Σ (w⁴ − 16 w² + 5 w)"
    learning_rate = 0.02
    window = ((0, 0), (4.5, 4.5), (0.15, 0.95))
    starts = ((-3.0, -3.0),)

    def cost_grid(self, data, w0, w1):
        return sum(w**4 - 16 * w**2 + 5 * w for w in (w0, w1)) / 2

    def calculate_gradient_at_point(self, data, w):
        return 2 * w**3 - 16 * w + 2.5
