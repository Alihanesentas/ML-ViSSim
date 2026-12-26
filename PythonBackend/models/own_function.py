"""A cost surface that somebody typed in, or that was made up at random."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from errors import InvalidInput
from expressions import Expression, Jet, variable
from models.base_model import BaseModel, View, descend, make_view, newton_step
from services.dataset import Dataset

VARIABLES = ("w0", "w1")
MOST_PARAMETERS = 8
# The grid on which valleys are looked for, and the rows used for that.
SCAN = 48
SCAN_ROWS = 1000
VALLEYS = 12
MOST_TRIES = 500
# More numbers than this are not held in memory at once.
CHUNK = 400_000


@dataclass(frozen=True)
class Window:
    """The part of the surface that is shown and searched: w0 and w1 from low to high."""

    low: tuple[float, float]
    high: tuple[float, float]


class OwnFunction(BaseModel):
    """`formula` with an x in it predicts y, and `loss` turns prediction p and y into a cost.

    Without an x the formula is the cost itself and needs no data.
    """

    label = "Own function"

    def __init__(self, name: str, formula: str, loss: str, parameters: dict, window: Window):
        self.name = name
        self.window = window
        self._formula = Expression(formula, "function")
        self.formula = self._formula.text
        names = set(self._formula.names)
        if "y" in names or "p" in names:
            raise InvalidInput("The function cannot use y or p. They belong into the loss.")
        if not names & set(VARIABLES):
            raise InvalidInput("The function needs w0 or w1, the numbers that are learned")
        self.task = "any" if "x" in names else None
        self._loss = Expression(loss, "loss") if self.task else None
        self.loss = self._loss.text if self._loss else ""
        self.cost_formula = f"cost = mean of {self.loss}" if self._loss else ""
        if self._loss:
            if "p" not in self._loss.names:
                raise InvalidInput("The loss needs p, the prediction")
            if set(self._loss.names) & {*VARIABLES, "x"}:
                raise InvalidInput("The loss can use p, y and parameters, but not w0, w1 or x")
        used = dict.fromkeys(self._formula.names + (self._loss.names if self._loss else ()))
        wanted = [n for n in used if n not in {*VARIABLES, "x", "p", "y"}]
        if len(wanted) > MOST_PARAMETERS:
            raise InvalidInput(f"More than {MOST_PARAMETERS} parameters: {', '.join(wanted)}")
        # A parameter that has just been typed has no value yet.
        self.parameters = {n: float(parameters.get(n, 1.0)) for n in wanted}

    def fits(self, data: Dataset) -> bool:
        return True

    def predict(self, x: np.ndarray, w: np.ndarray) -> np.ndarray | None:
        if not self.task:
            return None
        with np.errstate(all="ignore"):
            values = self._formula({**self.parameters, "x": x, "w0": w[0], "w1": w[1]})
        return np.broadcast_to(np.asarray(values, dtype=float), np.shape(x))

    # ---- The cost, with or without its slopes

    def _rows(self, data: Dataset, w0, w1):
        """The cost of every row, or of the only one when there is no data."""
        values = {**self.parameters, "w0": w0, "w1": w1}
        if not self.task:
            return self._formula(values)
        prediction = self._formula({**values, "x": data.x})
        return self._loss({**self.parameters, "p": prediction, "y": data.y})

    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        w0, w1 = np.asarray(w0, dtype=float), np.asarray(w1, dtype=float)
        with np.errstate(all="ignore"):
            if not self.task:
                return np.broadcast_to(self._rows(data, w0, w1), w0.shape).astype(float)
            flat0, flat1 = w0.reshape(-1, 1), w1.reshape(-1, 1)
            cost = np.empty(flat0.size)
            size = max(1, CHUNK // data.size)
            for i in range(0, cost.size, size):
                rows = self._rows(data, flat0[i : i + size], flat1[i : i + size])
                cost[i : i + size] = np.broadcast_to(rows, (*rows.shape[:-1], data.size)).mean(-1)
            return cost.reshape(w0.shape)

    def _jet(self, data: Dataset, w: np.ndarray) -> Jet:
        with np.errstate(all="ignore"):
            rows = self._rows(data, variable(float(w[0]), 0), variable(float(w[1]), 1))
        return rows

    def calculate_gradient_at_point(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        return np.array([np.mean(part) for part in self._jet(data, w).slope], dtype=float)

    def calculate_hessian(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        a, b, c = (float(np.mean(part)) for part in self._jet(data, w).bend)
        return np.array([[a, b], [b, c]])

    def row_slopes(self, data: Dataset, w: np.ndarray) -> np.ndarray | None:
        # On the edge of the window the valley goes on, so its bottom cannot be judged.
        if not self.task or not self.has_lowest_point(data):
            return None
        parts = [np.broadcast_to(part, data.size) for part in self._jet(data, w).slope]
        return np.stack(parts, axis=1)

    # ---- What the window shows

    @property
    def _corners(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array(self.window.low), np.array(self.window.high)

    def view(self, data: Dataset) -> View:
        low, high = self._corners
        return make_view((low + high) / 2, (high - low) / 2, (-0.7, 0.75))

    def where_to_check(self, data: Dataset, bound: float) -> tuple[np.ndarray, np.ndarray]:
        low, high = self._corners
        return (low + high) / 2, (high - low) / 2

    def lowest_places(self, data: Dataset) -> list[np.ndarray]:
        return _valleys(self, data)[0]

    def find_minimum(self, data: Dataset) -> np.ndarray:
        return self.lowest_places(data)[0].copy()

    def has_lowest_point(self, data: Dataset) -> bool:
        """Whether the lowest point lies inside the window. On its edge the valley goes on."""
        low, high = self._corners
        away = 1e-6 * (high - low)
        lowest = self.minimum(data)
        return bool(((lowest > low + away) & (lowest < high - away)).all())

    def excess_cost(self, data: Dataset, w: np.ndarray) -> float:
        # Outside of the window it can be lower than anywhere inside.
        difference = self.calculate_cost(data, w) - self.calculate_cost(data, self.minimum(data))
        if difference < -1e-9 * self.cost_scale(data):
            return difference
        return super().excess_cost(data, w)

    def cost_scale(self, data: Dataset) -> float:
        return _valleys(self, data)[1]

    def finest_grid(self, data: Dataset) -> int:
        # Every point asks every row. This many questions take about a second.
        return 1000 if not self.task else max(24, int(np.sqrt(3e7 / data.size)))

    def suggested_rate(self, data: Dataset) -> float | None:
        """Half of what the steep parts of the window allow, not only the valley."""
        low, high = self._corners
        places = low + (high - low) * np.random.default_rng(0).uniform(size=(40, 2))
        bends = [np.abs(self.calculate_hessian(data, w)).sum(axis=1).max() for w in places]
        steep = np.quantile([b for b in bends if np.isfinite(b)] or [0], 0.9)
        if steep <= 0:
            return None
        rate = min(1 / steep, 0.1)
        digit = 10 ** np.floor(np.log10(rate))
        return float(f"{np.floor(rate / digit) * digit:.0e}")


@lru_cache(maxsize=64)
def _valleys(model: OwnFunction, data: Dataset) -> tuple[list[np.ndarray], float]:
    """All lowest places in the window, and the size of a typical cost there."""
    low, high = model._corners
    sample = data
    if model.task and data.size > SCAN_ROWS:
        sample = data.take(np.random.default_rng(0).permutation(data.size)[:SCAN_ROWS])
    # Tile centers, so that the scan does not depend on what happens exactly on the edge.
    parts = (np.arange(SCAN) + 0.5) / SCAN
    axes = [a + (b - a) * parts for a, b in zip(low, high, strict=True)]
    cost = model.cost_grid(sample, *np.meshgrid(*axes))
    finite = np.isfinite(cost)
    if not finite.all():
        i, j = np.argwhere(~finite)[0]
        raise InvalidInput(
            f"The cost is no number at w0 = {axes[0][j]:.3g}, w1 = {axes[1][i]:.3g}. "
            "Choose another range or change the function."
        )
    padded = np.pad(cost, 1, constant_values=np.inf)
    around = np.stack(
        [
            np.roll(padded, (a, b), (0, 1))[1:-1, 1:-1]
            for a in (-1, 0, 1)
            for b in (-1, 0, 1)
            if a or b
        ]
    )
    rows, columns = np.nonzero(cost <= around.min(axis=0))
    best = np.argsort(cost[rows, columns], kind="stable")[:VALLEYS]
    starts = [np.array([axes[0][columns[i]], axes[1][rows[i]]]) for i in best]
    tile = (high - low) / SCAN
    found = [_bottom(model, data, start, low, high, tile) for start in starts]
    costs = [model.calculate_cost(data, w) for w in found]
    if not np.isfinite(costs).all():
        raise InvalidInput("The cost is no number in a part of this range. Choose another one.")
    lowest = min(costs)
    scale = float(np.median(cost) - lowest) / 25
    scale = scale if scale > 0 else 1.0
    places: list[np.ndarray] = []
    for i in np.argsort(costs, kind="stable"):
        new = all((np.abs(found[i] - w) > tile / 2).any() for w in places)
        if costs[i] <= lowest + 1e-10 * scale and new:
            places.append(found[i])
    return places, scale


def _bottom(model, data, start, low, high, tile) -> np.ndarray:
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


DIRECTIONS = [
    (np.cos(angle), np.sin(angle)) for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False)
]
