"""The smallest neural network: one hidden neuron. Its surface has two valleys and a saddle."""

import numpy as np

from core.hyperparameters import Hyperparameter
from models.activations import ACTIVATION, ACTIVATIONS
from models.base_model import ERROR, BaseModel, View, make_view, valleys
from services.data.dataset import Dataset

SCAN_ROWS = 2000
MOST_TURNS, CHUNK = 6000, 400_000
PENALTY = Hyperparameter("penalty", "Penalty λ (L2)", 1e-3, 1e-5, 1, fine=True)


class Neuron(BaseModel):
    """prediction = c + w1 * tanh(w0 * x + b), cost = sum((prediction - y)^2) / (2 n) + penalty

    Without the penalty of 0.0005 (w0^2 + w1^2), data on a straight line has no lowest point: the
    fit goes on improving while w1 grows for ever.
    With b = 0 and an activation like tanh, changing the sign of both variables changes nothing, so
    every valley has a twin.
    """

    name = "neuron"
    label = "Single neuron"
    starts = ((0.5, 1.0), (0.5, -1.0), (3.0, 1.0), (3.0, -1.0))
    hyperparameters = (
        ACTIVATION,
        Hyperparameter("shift", "Bias b", 0.0, -5, 5),
        Hyperparameter("offset", "Output offset c", 0.0, -5, 5),
        PENALTY,
    )

    def describe(self) -> None:
        s = self.settings
        self.penalty, self.shift, self.offset = s["penalty"], s["shift"], s["offset"]
        self.activation = ACTIVATIONS[s["activation"]]
        inside = "w0 x" + (f" {_signed(self.shift)}" if self.shift else "")
        after = f" {_signed(self.offset)}" if self.offset else ""
        self.formula = f"y = w1 {self.activation.text}({inside}){after}"
        self.cost_formula = f"cost = mean of ½ (prediction − y)² + {self.penalty / 2:g} (w0² + w1²)"

    @property
    def _twins(self) -> bool:
        return self.activation.odd and self.shift == 0

    def _bent(self, w0: float, x: np.ndarray) -> np.ndarray:
        return self.activation.bend(w0 * x + self.shift)

    def predict(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return w[1] * self._bent(w[0], x) + self.offset

    loss_axis = ERROR

    def row_losses(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        errors = self.predict(data.x, w) - data.y
        return np.stack([errors, errors**2 / 2])

    def loss_curves(self, values: np.ndarray) -> list[np.ndarray]:
        return [values**2 / 2]

    def view(self, data: Dataset) -> View:
        # The range stays while the penalty changes, so that one sees the surface move.
        usual = self.variant(penalty=PENALTY.default)
        lowest = np.maximum(np.abs(usual.minimum(data)), np.abs(self.minimum(data)) / 1.3)
        spread = max(float(data.x.std()), 1e-300)
        return make_view((0, 0), np.maximum([3 / spread, 2], 1.6 * lowest), (-0.15, 0.85))

    def _places(self, data: Dataset) -> list[np.ndarray]:
        """For every w0 the best w1 is known, so the valleys show along a single line."""
        spread = max(float(data.x.std()), 1e-300)
        few = data
        if data.size > SCAN_ROWS:
            few = data.take(np.random.default_rng(0).permutation(data.size)[:SCAN_ROWS])
        y = few.y - self.offset
        # The penalty alone costs more than w0 = 0 beyond this, so the lowest point is not there.
        end = max(float(np.sqrt((y @ y) / few.size / self.penalty)), 1 / spread)
        if self.settings["activation"] == "sine":
            # Its valleys are all equally wide, so the steps are too. Waves that turn thousands of
            # times within the data are left out.
            turn = 0.5 / float(np.abs(few.x).max())
            near = turn * np.arange(1, min(int(end / turn) + 2, MOST_TURNS))
        else:
            begin = min(1e-3 / spread, end / 2)
            near = np.geomspace(begin, end, int(np.log(end / begin) / np.log(1.01)) + 2)
        line = np.concatenate([-near[::-1], [0.0], near])
        products, squares = np.empty((2, line.size))
        size = max(1, CHUNK // few.size)
        for i in range(0, line.size, size):
            bent = self._bent(line[i : i + size, None], few.x)
            products[i : i + size] = bent @ y / few.size
            squares[i : i + size] = np.einsum("ij,ij->i", bent, bent) / few.size + self.penalty
        cost = self.penalty / 2 * line**2 - products**2 / squares / 2
        around = np.pad(cost, 1, constant_values=np.inf)
        low = np.nonzero((cost <= around[:-2]) & (cost <= around[2:]))[0]
        best = low[np.argsort(cost[low], kind="stable")[:12]]
        starts = tuple((float(line[i]), float(products[i] / squares[i])) for i in best)
        far = 30 * max(1.0, float(np.abs(y).max()), max(abs(b) for _a, b in starts))
        return valleys(self, data, starts, (1.4 * end, far))

    def find_minimum(self, data: Dataset) -> np.ndarray:
        if self._twins and self.settings["activation"] == "tanh":
            # Nearly always one of the usual starts leads there, to the same digits as ever.
            usual, other = super().find_minimum(data), self._places(data)[0]
            gain = self.calculate_cost(data, usual) - self.calculate_cost(data, other)
            return other.copy() if gain > 1e-9 * self.cost_scale(data) else usual
        return self._places(data)[0].copy()

    def lowest_places(self, data: Dataset) -> list[np.ndarray]:
        if not self._twins:
            return self._places(data)
        lowest = self.minimum(data)
        return [lowest, -lowest] if lowest.any() else [lowest]

    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        errors = w1[..., None] * self._bent(w0[..., None], data.x) + self.offset - data.y
        fit = np.einsum("...i,...i->...", errors, errors) / (2 * data.size)
        return fit + self.penalty / 2 * (w0**2 + w1**2)

    def cost_map(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        # w1 only stretches the curve, so the rows are read once for every different w0.
        different, which = np.unique(w0, return_inverse=True)
        squares, products = np.empty((2, different.size))
        y = data.y - self.offset
        for i, w in enumerate(different):
            bent = self._bent(w, data.x)
            squares[i], products[i] = bent @ bent, bent @ y
        squares, products = squares[which].reshape(w0.shape), products[which].reshape(w0.shape)
        fit = (w1**2 * squares - 2 * w1 * products + y @ y) / (2 * data.size)
        return fit + self.penalty / 2 * (w0**2 + w1**2)

    def row_slopes(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        z = w[0] * data.x + self.shift
        bent = self.activation.bend(z)
        errors = w[1] * bent + self.offset - data.y
        slope = self.activation.slope(z, bent)
        return np.stack([errors * w[1] * slope * data.x, errors * bent], axis=1)

    def calculate_gradient_at_point(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        z = w[0] * data.x + self.shift
        bent = self.activation.bend(z)
        errors = w[1] * bent + self.offset - data.y
        slope = self.activation.slope(z, bent)
        total = np.array([errors @ (w[1] * slope * data.x), errors @ bent])
        return total / data.size + self.penalty * np.asarray(w)

    def slopes(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        z = np.outer(w[0], data.x) + self.shift
        bent = self.activation.bend(z)
        errors = w[1][:, None] * bent + self.offset - data.y
        first = w[1] * ((errors * self.activation.slope(z, bent)) @ data.x)
        return np.stack([first, (errors * bent).sum(axis=1)]) / data.size + self.penalty * w


def _signed(value: float) -> str:
    return f"{'+' if value > 0 else '−'} {abs(value):g}"
