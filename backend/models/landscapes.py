"""Well-known test surfaces. They need no data and show what makes a walk hard."""

import numpy as np

from core.hyperparameters import Hyperparameter
from models.base_model import BaseModel, make_view, one_digit, valleys
from services.data.dataset import Dataset


class Landscape(BaseModel):
    task = None
    cost_formula = ""

    def cost_scale(self, data: Dataset) -> float:
        return 1.0

    def slopes(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        # The formulas hold for whole lists of w0 and w1 as well.
        return self.calculate_gradient_at_point(data, w)


class Rosenbrock(Landscape):
    """A bent, narrow valley: easy to find, slow to follow."""

    name = "rosenbrock"
    label = "Rosenbrock (curved valley)"
    hyperparameters = (
        Hyperparameter("a", "Minimum at w0 = a", 1.0, -3, 3),
        Hyperparameter("b", "Steepness of the walls b", 20.0, 0.5, 200, fine=True),
    )

    def describe(self) -> None:
        self.a, self.b = self.settings["a"], self.settings["b"]
        self.formula = f"({self.a:g} − w0)² + {self.b:g} (w1 − w0²)²"

    def suggested_rate(self, data):
        return one_digit(0.1 / (max(self.b, 1.0) * max(1.0, self.a**2)))

    def view(self, data):
        # The valley is a parabola, so twice as wide needs four times the height.
        size = max(1.0, abs(self.a))
        side = -0.75 if self.a >= 0 else 0.75
        return make_view((0, size**2), (2 * size, 2 * size**2), (side, 0.5))

    def cost_grid(self, data, w0, w1):
        return (self.a - w0) ** 2 + self.b * (w1 - w0**2) ** 2

    def calculate_gradient_at_point(self, data, w):
        across = 2 * self.b * (w[1] - w[0] ** 2)
        return np.array([-2 * (self.a - w[0]) - 2 * w[0] * across, across])

    def find_minimum(self, data):
        return np.array([self.a, self.a**2])


class Himmelblau(Landscape):
    """Four valleys of the same depth. The start decides which one is reached."""

    name = "himmelblau"
    label = "Himmelblau (four minima)"
    hyperparameters = (
        Hyperparameter("a", "Parameter a", 11.0, 1, 25),
        Hyperparameter("b", "Parameter b", 7.0, 1, 25),
    )

    def describe(self) -> None:
        self.a, self.b = self.settings["a"], self.settings["b"]
        self.formula = f"(w0² + w1 − {self.a:g})² + (w0 + w1² − {self.b:g})²"

    def suggested_rate(self, data):
        return one_digit(0.11 / max(self.a, self.b, 11.0))

    def view(self, data):
        # Every valley lies about as far out as the root of the larger number.
        half = 5.0 * max(1.0, np.sqrt(max(self.a, self.b) / 11))
        return make_view((0, 0), (half, half), (-0.1, -0.1))

    def cost_grid(self, data, w0, w1):
        return (w0**2 + w1 - self.a) ** 2 + (w0 + w1**2 - self.b) ** 2

    def calculate_gradient_at_point(self, data, w):
        a, b = w[0] ** 2 + w[1] - self.a, w[0] + w[1] ** 2 - self.b
        return np.array([4 * w[0] * a + 2 * b, 2 * a + 4 * w[1] * b])

    def calculate_hessian(self, data, w):
        cross = 4 * (w[0] + w[1])
        first = 12 * w[0] ** 2 + 4 * w[1] - 4 * self.a + 2
        return np.array([[first, cross], [cross, 12 * w[1] ** 2 + 4 * w[0] - 4 * self.b + 2]])

    def find_minimum(self, data):
        if not self.changed:
            return np.array([3.0, 2.0])
        return self.lowest_places(data)[0].copy()

    def lowest_places(self, data):
        side = float(np.sqrt(max(self.a, self.b)))
        line = [side * part for part in (-1.2, -0.8, -0.3, 0.3, 0.8, 1.2)]
        places = valleys(self, data, tuple((u, v) for u in line for v in line), (3 * side,) * 2)
        if self.changed:
            return places
        others = [w for w in places if np.abs(w - self.minimum(data)).max() > 0.1]
        return [self.minimum(data), *others]


class StyblinskiTang(Landscape):
    """Four valleys of different depth. Only one is the lowest."""

    name = "styblinski_tang"
    label = "Styblinski–Tang (local minima)"
    hyperparameters = (
        Hyperparameter("depth", "Depth of the minima", 16.0, 4, 40),
        Hyperparameter("tilt", "Difference between them", 5.0, 0, 20),
    )

    def describe(self) -> None:
        self.depth, self.tilt = self.settings["depth"], self.settings["tilt"]
        self.formula = f"½ Σ (w⁴ − {self.depth:g} w² + {self.tilt:g} w)"

    def suggested_rate(self, data):
        return one_digit(0.32 / max(self.depth, 16.0))

    def view(self, data):
        half = 4.5 * max(1.0, np.sqrt(self.depth / 16))
        return make_view((0, 0), (half, half), (0.15, 0.95))

    def cost_grid(self, data, w0, w1):
        return sum(w**4 - self.depth * w**2 + self.tilt * w for w in (w0, w1)) / 2

    def calculate_gradient_at_point(self, data, w):
        w = np.asarray(w)
        return 2 * w**3 - self.depth * w + self.tilt / 2

    def calculate_hessian(self, data, w):
        return np.diag(6 * np.asarray(w) ** 2 - self.depth)

    def lowest_places(self, data):
        # Both variables have the same two valleys. Without a tilt they are equally deep.
        side = float(np.sqrt(self.depth / 2))
        signs = (-1, 1) if self.tilt == 0 else (-1,)
        starts = tuple((a * side, b * side) for a in signs for b in signs)
        return valleys(self, data, starts, (3 * side,) * 2)

    def find_minimum(self, data):
        return self.lowest_places(data)[0].copy()
