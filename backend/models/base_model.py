"""The contract every model follows."""

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from core.hyperparameters import Choice, Hyperparameter
from services.data.dataset import REGRESSION, Dataset


@dataclass(frozen=True)
class View:
    """The part of the surface worth looking at, and a place to start walking from."""

    center: tuple[float, float]
    half: tuple[float, float]
    start: tuple[float, float]


ERROR = "Prediction − y"
CHANCE = "Probability of the correct class"


class BaseModel(ABC):
    """A cost function over two variables, w = (w0, w1). It keeps no state between calls.

    Its settings belong to it for ever: `configure` gives another model for other settings.
    """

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
    # What a person can choose about this model. The surface depends on it.
    hyperparameters: tuple[Hyperparameter | Choice, ...] = ()
    settings: dict[str, float | str] = {}

    def __init__(self, **given):
        self.settings = {h.name: h.read(given) for h in self.hyperparameters}
        self.changed = {h.name for h in self.hyperparameters if self.settings[h.name] != h.default}
        if self.changed:
            content = json.dumps(self.settings, sort_keys=True).encode()
            self.name += CHANGED + hashlib.sha256(content).hexdigest()[:16]
        self.describe()

    def describe(self) -> None:  # noqa: B027
        """Write the settings into `formula` and `cost_formula`."""

    def variant(self, **changes) -> "BaseModel":
        """The same model with some other settings. The same settings give the same object."""
        return configure(type(self), {**self.settings, **changes})

    def fits(self, data: Dataset) -> bool:
        """Whether this model can learn from the data."""
        return self.task in (None, data.task)

    def suggested_rate(self, data: Dataset) -> float | None:
        """A learning rate that suits gradient descent, or None to derive it from the valley."""
        return self.learning_rate

    @abstractmethod
    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        """The cost for every pair in two arrays of the same shape. Returns that shape."""

    def costs_at(self, data: Dataset, places: np.ndarray) -> np.ndarray:
        """The costs of several places, shape (places, 2)."""
        return self.cost_grid(data, places[:, 0], places[:, 1])

    def cost_map(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        """The same as `cost_grid`, for thousands of pairs at once.

        Asking every row for every pair would take minutes and gigabytes with a large table, so
        models that need data override this with a shorter way to the same numbers.
        """
        return self.cost_grid(data, w0, w1)

    @abstractmethod
    def calculate_gradient_at_point(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        """The slope at `w`: the two partial derivatives, without any learning rate."""

    def slopes(self, data: Dataset, w: np.ndarray) -> np.ndarray | None:
        """The slopes at many places at once: `w` and the answer have the shape (2, places).

        None if the model can only be asked for one place after the other.
        """
        return None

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

    # What the loss of a row is drawn over, or None if there are no rows.
    loss_axis: str | None = None

    def row_losses(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        """Two lists: for every row what `loss_axis` says, and what the row costs."""
        raise NotImplementedError

    def loss_curves(self, values: np.ndarray) -> list[np.ndarray]:
        """The curves those rows lie on, or none if one row's loss is not a matter of its error."""
        return []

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


# Stands between the name of a model and the fingerprint of its settings.
CHANGED = "~"


def configure(kind: type[BaseModel], given: dict) -> BaseModel:
    """A model with these settings. Results are kept for every object, so it is always the same."""
    settings = {h.name: h.read(given) for h in kind.hyperparameters}
    return _configured(kind, tuple(settings.items()))


@lru_cache(maxsize=400)
def _configured(kind: type[BaseModel], settings: tuple) -> BaseModel:
    return kind(**dict(settings))


def make_view(center, half, start) -> View:
    """`start` is given as a part of the way from the center to the edge."""
    place = [c + s * h for c, h, s in zip(center, half, start, strict=True)]
    return View(*(tuple(map(float, pair)) for pair in (center, half, place)))


@lru_cache(maxsize=64)
def _minimum(model: BaseModel, data: Dataset) -> np.ndarray:
    lowest = model.find_minimum(data)
    lowest.setflags(write=False)
    return lowest


def wide_enough(view: View, places) -> View:
    """The same view, or a wider one if a lowest place would lie outside or close to the edge."""
    center, half = np.array(view.center), np.array(view.half)
    low = np.min([center - half, *(np.asarray(w) - 0.15 * half for w in places)], axis=0)
    high = np.max([center + half, *(np.asarray(w) + 0.15 * half for w in places)], axis=0)
    if (low == center - half).all() and (high == center + half).all():
        return view
    return View(tuple(((low + high) / 2).tolist()), tuple(((high - low) / 2).tolist()), view.start)


def one_digit(rate: float) -> float:
    """A learning rate rounded down to one digit."""
    digit = 10 ** np.floor(np.log10(rate))
    return float(f"{np.floor(rate / digit * (1 + 1e-12)) * digit:.0e}")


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
        return np.zeros_like(gradient), 0.0
    curvature, directions = np.linalg.eigh(hessian)
    size = np.abs(curvature)
    usable = size > size.max() * 1e-14
    along = directions.T @ gradient
    along = np.divide(along, size, out=np.zeros_like(along), where=usable)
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


MOST_TRIES = 500
DIRECTIONS = [
    (np.cos(angle), np.sin(angle)) for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False)
]


def bottom(model, data, start, low, high, tile) -> np.ndarray:
    """The lowest point of the valley around `start`, without leaving the window."""
    w = descend(model, data, start, steps=60)
    if np.isfinite(w).all() and ((w >= low) & (w <= high)).all():
        slope = model.calculate_gradient_at_point(data, w)
        hessian = model.calculate_hessian(data, w)
        if np.isfinite(slope).all() and np.isfinite(hessian).all():
            step, curvature = newton_step(slope, hessian)
            if curvature > 0 and (np.abs(step) <= 1e-9 * (high - low)).all():
                return w
    else:
        w = start
    # No smooth bottom: a kink, a flat floor, or the edge. Feel around with ever shorter steps.
    cost = model.calculate_cost(data, w)
    reach = tile.copy()
    directions = [np.array(d, dtype=float) for d in DIRECTIONS]
    for _ in range(MOST_TRIES):
        if (reach <= 1e-13 * (high - low)).all():
            break
        tried = [np.clip(w + d * reach, low, high) for d in directions]
        costs = model.cost_grid(data, *np.array(tried).T)
        best = int(np.nanargmin(costs)) if np.isfinite(costs).any() else 0
        if costs[best] < cost:
            w, cost = tried[best], costs[best]
            reach = np.minimum(2 * reach, tile)
        else:
            reach /= 2
    return w


@lru_cache(maxsize=64)
def valleys(model: BaseModel, data: Dataset, starts: tuple, reach: tuple) -> list[np.ndarray]:
    """The lowest places that can be reached from these starts, the lowest one first."""
    high = np.array(reach)
    few = data
    if model.task and data.size > FEW_ROWS:
        few = data.take(np.random.default_rng(0).permutation(data.size)[:FEW_ROWS])
    found = [bottom(model, few, np.array(w, dtype=float), -high, high, high / 50) for w in starts]
    found = _different(model, few, found, high, 1e-3 if few is not data else 1e-10)
    if few is not data:
        found = [bottom(model, data, w, -high, high, high / 50) for w in found]
        found = _different(model, data, found, high, 1e-10)
    return found


FEW_ROWS = 2000


def _different(model, data, found, high, tolerance) -> list[np.ndarray]:
    costs = [model.calculate_cost(data, w) for w in found]
    places: list[np.ndarray] = []
    for i in np.argsort(costs, kind="stable"):
        new = all((np.abs(found[i] - w) > 1e-3 * high).any() for w in places)
        if new and costs[i] <= min(costs) + tolerance * model.cost_scale(data):
            places.append(found[i])
    return places
