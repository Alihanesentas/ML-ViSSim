"""Models that add up two terms of the feature: prediction = w0 * a(x) + w1 * b(x)."""

from functools import lru_cache

import numpy as np

from core.hyperparameters import Choice, Hyperparameter
from models.base_model import ERROR, BaseModel, View, bowl, newton_step, wide_enough
from services.data.dataset import Dataset

SETTINGS = (
    Choice(
        "loss",
        "Loss",
        "squared",
        (("squared", "Squared error"), ("robust", "Pseudo-Huber (robust)")),
    ),
    Hyperparameter("delta", "Threshold δ", 1.0, 0.05, 10, fine=True, only=("loss", "robust")),
    Hyperparameter("penalty", "Penalty λ (L2)", 0.0, 0, 10, fine=True),
    Hyperparameter("penalty_l1", "Penalty λ (L1)", 0.0, 0, 10, fine=True),
)
# More numbers than this are not held in memory at once.
CHUNK = 400_000


class TwoTerms(BaseModel):
    """With squared error the surface is a parabola, also with an L2 penalty.

    Robust error is δ² (sqrt(1 + (error / δ)²) - 1): a parabola for small errors and a straight
    line for large ones. An L1 penalty adds a fold along both axes.
    """

    hyperparameters = SETTINGS

    def columns(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def describe(self) -> None:
        s = self.settings
        text = "mean of ½ (prediction − y)²"
        if s["loss"] == "robust":
            d = s["delta"]
            text = f"mean of {d * d:g} (√(1 + ((prediction − y) / {d:g})²) − 1)"
        if s["penalty"]:
            text += f" + {s['penalty'] / 2:g} (w0² + w1²)"
        if s["penalty_l1"]:
            text += f" + {s['penalty_l1']:g} (|w0| + |w1|)"
        self.cost_formula = f"cost = {text}"

    @property
    def penalty(self) -> float:
        return self.settings["penalty"]

    @property
    def fold(self) -> float:
        return self.settings["penalty_l1"]

    @property
    def robust(self) -> bool:
        return self.settings["loss"] == "robust"

    def predict(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        a, b = self.columns(x)
        return w[0] * a + w[1] * b

    # ---- The loss of an error, its slope and its curvature

    def _loss(self, error: np.ndarray) -> np.ndarray:
        if not self.robust:
            return error**2 / 2
        # The same as the formula above, without the difference of two nearly equal numbers.
        return error**2 / (1 + np.sqrt(1 + (error / self.settings["delta"]) ** 2))

    def _loss_slope(self, error: np.ndarray) -> np.ndarray:
        return error / np.sqrt(1 + (error / self.settings["delta"]) ** 2) if self.robust else error

    def _loss_bend(self, error: np.ndarray) -> np.ndarray:
        return (1 + (error / self.settings["delta"]) ** 2) ** -1.5

    loss_axis = ERROR

    def row_losses(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        errors = _terms(self, data) @ w - data.y
        return np.stack([errors, self._loss(errors)])

    def loss_curves(self, values: np.ndarray) -> list[np.ndarray]:
        return [self._loss(values)]

    # ---- The cost and its slopes

    def _penalties(self, w0, w1):
        return self.penalty / 2 * (w0**2 + w1**2) + self.fold * (np.abs(w0) + np.abs(w1))

    def cost_grid(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        a, b = _terms(self, data).T
        errors = w0[..., None] * a + w1[..., None] * b - data.y
        if self.robust:
            fit = self._loss(errors).mean(axis=-1)
        else:
            fit = np.einsum("...i,...i->...", errors, errors) / (2 * data.size)
        return fit + self._penalties(w0, w1)

    def cost_map(self, data: Dataset, w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
        if not self.robust:
            smooth = self.variant(penalty_l1=0.0)
            return bowl(smooth, data, w0, w1) + self.fold * (np.abs(w0) + np.abs(w1))
        flat0, flat1 = w0.ravel(), w1.ravel()
        size = max(1, CHUNK // data.size)
        parts = [
            self.cost_grid(data, flat0[i : i + size], flat1[i : i + size])
            for i in range(0, flat0.size, size)
        ]
        return np.concatenate(parts).reshape(w0.shape)

    def finest_grid(self, data: Dataset) -> int:
        return max(24, int(np.sqrt(3e7 / data.size))) if self.robust else 1000

    def _smooth_slope(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        """The slope without the folds of the L1 penalty."""
        terms = _terms(self, data)
        return terms.T @ self._loss_slope(terms @ w - data.y) / data.size + self.penalty * w

    def calculate_gradient_at_point(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        return self._smooth_slope(data, np.asarray(w)) + self.fold * np.sign(w)

    def slopes(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        terms = _terms(self, data)
        fit = terms.T @ self._loss_slope(terms @ w - data.y[:, None]) / data.size
        return fit + self.penalty * w + self.fold * np.sign(w)

    def row_slopes(self, data: Dataset, w: np.ndarray) -> np.ndarray | None:
        # An L1 penalty can hold the lowest point on a fold, where slopes say nothing about it.
        if self.fold:
            return None
        terms = _terms(self, data)
        return self._loss_slope(terms @ w - data.y)[:, None] * terms

    def calculate_hessian(self, data: Dataset, w: np.ndarray) -> np.ndarray:
        terms = _terms(self, data)
        bent = terms
        if self.robust:
            bent = self._loss_bend(terms @ w - data.y)[:, None] * terms
        return terms.T @ bent / data.size + self.penalty * np.eye(2)

    # ---- The lowest point

    def find_minimum(self, data: Dataset) -> np.ndarray:
        if self.robust or self.fold:
            return self._lowest_of_folds(data)
        terms, y = _terms(self, data), data.y
        if self.penalty:
            # A penalty acts like two more rows that say "both numbers are 0".
            terms = np.vstack([terms, np.sqrt(self.penalty * data.size) * np.eye(2)])
            y = np.append(y, [0.0, 0.0])
        return np.linalg.lstsq(terms, y, rcond=None)[0]

    def _lowest_of_folds(self, data: Dataset) -> np.ndarray:
        """Between two folds the surface is smooth, so every part is searched on its own."""
        signs = [np.zeros(2)]
        if self.fold:
            signs = [np.array([a, b], dtype=float) for a in (-1, 0, 1) for b in (-1, 0, 1)]
        found = [(sign, self._lowest_with(data, sign)) for sign in signs]
        # One that ends on the wrong side of a fold was never on the surface.
        right = [w for sign, w in found if (sign * w >= 0).all()]
        return min(right, key=lambda w: self.calculate_cost(data, w))

    def _lowest_with(self, data: Dataset, sign: np.ndarray) -> np.ndarray:
        """The lowest point if |w| were sign * w. With an L1 penalty, a sign of 0 means w = 0."""
        free = np.diag((sign != 0) | (self.fold == 0)).astype(float)
        smooth = self.variant(penalty_l1=0.0)
        begin = smooth.variant(loss="squared").minimum(data) if self.robust else np.zeros(2)
        w = free @ begin

        def cost(w):
            return smooth.calculate_cost(data, w) + self.fold * float(sign @ w)

        now = cost(w)
        for _ in range(100):
            slope = free @ (self._smooth_slope(data, w) + self.fold * sign)
            # In units in which both directions bend alike, or the flatter one would be lost in
            # the rounding of the other: x and x⁶ of large values differ by many powers of ten.
            hessian = free @ self.calculate_hessian(data, w) @ free
            unit = 1 / np.sqrt(np.where(np.diag(hessian) > 0, np.diag(hessian), 1.0))
            step = unit * newton_step(unit * slope, unit * hessian * unit[:, None])[0]
            for shorter in 0.5 ** np.arange(30):
                lower = cost(w + shorter * step)
                if lower < now:
                    break
            else:
                return w + step if np.linalg.norm(step) < 1e-6 * (1 + np.linalg.norm(w)) else w
            w, now = w + shorter * step, lower
            # With the wrong signs a strong penalty pulls downhill for ever. Such a w never wins.
            if np.abs(w).max() > 1e6 * (1 + np.abs(begin).max()):
                break
        return w

    def excess_cost(self, data: Dataset, w: np.ndarray) -> float:
        if self.robust:
            return super().excess_cost(data, w)
        # The surface is a parabola, so the height above its lowest point follows from the distance.
        lowest = self.minimum(data)
        away = np.asarray(w) - lowest
        moved = _terms(self, data) @ away
        height = float(moved @ moved) / (2 * data.size) + self.penalty / 2 * float(away @ away)
        if self.fold:
            slope = self._smooth_slope(data, lowest)
            for place, bottom, tilt in zip(np.asarray(w), lowest, slope, strict=True):
                if bottom == 0:
                    height += tilt * place + self.fold * abs(place)
                elif place * bottom < 0:
                    height += 2 * self.fold * abs(place)
        return float(max(height, 0.0))

    def view(self, data: Dataset) -> View:
        # The range stays while loss and penalties change, so that one sees the surface move.
        plain = self.variant(loss="squared", delta=1.0, penalty=0.0, penalty_l1=0.0)
        return wide_enough(BaseModel.view(plain, data), [self.minimum(data)])


@lru_cache(maxsize=16)
def _terms(model: TwoTerms, data: Dataset) -> np.ndarray:
    return np.stack(model.columns(data.x), axis=1)
