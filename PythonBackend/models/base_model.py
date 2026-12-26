"""The contract every model follows."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from services.dataset import REGRESSION, Dataset


@dataclass(frozen=True)
class View:
    """The part of the surface worth looking at, and a place to start walking from."""

    center: tuple[float, float]
    half: tuple[float, float]
    start: tuple[float, float]


class BaseModel(ABC):
    """A cost function over two variables, w = (w0, w1). It keeps no state between calls."""

    name: str
    label: str
    formula: str
    # What the cost of a prediction is, or empty if the formula is the cost itself.
    cost_formula: str = "cost = mean of ½ (prediction − y)²"
    # The kind of dataset this model can learn from, or None if it needs no data.
    task: str | None = REGRESSION
    learning_rate: float | None = None
    # Where to look for the lowest point. More than one when there can be several valleys.
    starts: tuple[tuple[float, float], ...] = ((0.0, 0.0),)

    def fits(self, data: Dataset) -> bool:
        """Whether this model can learn from the data."""
        return self.task in (None, data.task)

    def suggested_rate(self, data: Dataset) -> float | None:
        """A learning rate that suits gradient descent, or None to derive it from the valley."""
        return self.learning_rate

    @abstractmethod
    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        """The cost for every pair in two arrays of the same shape. Returns that shape."""

    def cost_map(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        """The same as `cost_grid`, for thousands of pairs at once.

        Asking every row for every pair would take minutes and gigabytes with a large table, so
        models that need data override this with a shorter way to the same numbers.
        """
        return self.cost_grid(data, w0, w1)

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

    def calculate_cost(self, data: Dataset, w: np.ndarray) -> float:
        """The cost at one point."""
        return float(self.cost_grid(data, np.asarray([w[0]]), np.asarray([w[1]]))[0])

    def predict(self, x: np.ndarray, w: np.ndarray) -> np.ndarray | None:
        """What the model says for the feature values `x`, or None if it needs no data."""
        return None

    def predict_with(self, data: Dataset, x: np.ndarray, w: np.ndarray) -> np.ndarray | None:
        """The same for models whose variables mean something else for every dataset."""
        return self.predict(x, w)

    def minimum(self, data: Dataset) -> np.ndarray:
        """The point with the lowest cost, as exactly as double precision allows."""
        return _minimum(self, data)

    def find_minimum(self, data: Dataset) -> np.ndarray:
        found = [descend(self, data, np.array(start)) for start in self.starts]
        return min(found, key=lambda w: self.calculate_cost(data, w))

    def lowest_places(self, data: Dataset) -> list[np.ndarray]:
        """Every point with the lowest cost. Most surfaces have one."""
        return [self.minimum(data)]

    def row_slopes(self, data: Dataset, w: np.ndarray) -> np.ndarray | None:
        """The slope that every row alone would give, shape (n, 2), or None if it needs no data.

        Their mean is the whole slope, apart from a penalty that does not depend on the data.
        """
        return None

    def has_lowest_point(self, data: Dataset) -> bool:
        """Whether `minimum` is the bottom of a valley. A typed-in function may have none."""
        return True

    def finest_grid(self, data: Dataset) -> int:
        """The most points per side that a picture of the surface can have in reasonable time."""
        return 1000

    def excess_cost(self, data: Dataset, w: np.ndarray) -> float:
        """How far the cost at `w` lies above the lowest possible cost.

        The plain difference is noise once both costs agree in all 16 digits. Close to a lowest
        point the surface is a parabola, and its height follows from the distance instead. Models
        that are a parabola everywhere override this.
        """
        difference = self.calculate_cost(data, w) - self.calculate_cost(data, self.minimum(data))
        scale = self.cost_scale(data)
        if difference < 1e-9 * scale:
            for lowest in self.lowest_places(data):
                away = np.asarray(w) - lowest
                height = float(away @ self.calculate_hessian(data, lowest) @ away) / 2
                # At a kink or in another valley the parabola is wrong, and the two disagree.
                if 0 <= height and abs(height - difference) < 1e-12 * scale:
                    return height
        return max(difference, 0.0)

    def view(self, data: Dataset) -> View:
        """Around the lowest point, as far as the cost rises to 25 times its typical size.

        This keeps the valley in sight for data of any unit.
        """
        lowest = self.minimum(data)
        curvature = np.diag(self.calculate_hessian(data, lowest))
        half = np.sqrt(50 * self.cost_scale(data) / np.maximum(curvature, 1e-300))
        return make_view(lowest, half, (-0.7, -0.6))

    def where_to_check(self, data: Dataset, bound: float) -> tuple[np.ndarray, np.ndarray]:
        """Center and half size of the area in which the slope formula is checked."""
        return np.zeros(2), np.full(2, bound)

    def cost_scale(self, data: Dataset) -> float:
        """The size of a typical cost, to judge whether a change of the cost is a small one."""
        spread = float(data.y.var())
        return spread / 2 if spread > 0 else 1.0


def make_view(center, half, start) -> View:
    """`start` is given as a part of the way from the center to the edge."""
    place = [c + s * h for c, h, s in zip(center, half, start, strict=True)]
    return View(*(tuple(map(float, pair)) for pair in (center, half, place)))


@lru_cache(maxsize=64)
def _minimum(model: BaseModel, data: Dataset) -> np.ndarray:
    lowest = model.find_minimum(data)
    lowest.setflags(write=False)
    return lowest


def bowl(model: BaseModel, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
    """The cost map of a model whose surface is a parabola: known from its lowest point alone."""
    lowest = model.minimum(data)
    a, b = w0 - lowest[0], w1 - lowest[1]
    (aa, ab), (_, bb) = model.calculate_hessian(data, lowest)
    return model.calculate_cost(data, lowest) + (aa * a**2 + 2 * ab * a * b + bb * b**2) / 2


def newton_step(gradient: np.ndarray, hessian: np.ndarray) -> tuple[np.ndarray, float]:
    """The step to the bottom of the parabola that fits the ground here, and the smallest curvature.

    Where the ground bends down, the step goes downhill all the same instead of up to a saddle.
    A direction without curvature is left alone.
    """
    if not (np.isfinite(hessian).all() and np.isfinite(gradient).all()):
        return np.zeros(2), 0.0
    curvature, directions = np.linalg.eigh(hessian)
    size = np.abs(curvature)
    usable = size > size.max() * 1e-14
    along = directions.T @ gradient
    along = np.divide(along, size, out=np.zeros(2), where=usable)
    return -(directions @ along), float(curvature[0])


def descend(model: BaseModel, data: Dataset, w: np.ndarray, steps: int = 200) -> np.ndarray:
    """Newton's method, with shorter steps wherever a full one would not lower the cost."""
    cost = model.calculate_cost(data, w)
    for _ in range(steps):
        gradient = model.calculate_gradient_at_point(data, w)
        step, _curvature = newton_step(gradient, model.calculate_hessian(data, w))
        for shorter in 0.5 ** np.arange(30):
            new_w = w + shorter * step
            new_cost = model.calculate_cost(data, new_w)
            if new_cost < cost:
                break
        else:
            # The cost cannot show anything smaller any more, but the slope still can.
            last = w + step
            slope = np.linalg.norm(model.calculate_gradient_at_point(data, last))
            return last if slope < np.linalg.norm(gradient) else w
        w, cost = new_w, new_cost
    return w
