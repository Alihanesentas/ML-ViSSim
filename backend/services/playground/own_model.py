"""A model that somebody typed in, with any number of weights."""

import re

import numpy as np

from core.backward import value_and_slopes
from core.errors import InvalidInput
from core.expressions import Expression, near_miss, variable
from models.own_function import LOSS_WORDS

LONGEST = 1000
MOST_WEIGHTS = 30
CHUNK = 400_000
FEATURE = re.compile(r"x\d*")


class Formulas:
    """What was typed in: the model, and the cost of one row. `columns` are the names of the data.

    Every name that is no column is a weight. A model without any column is the cost itself.
    """

    def __init__(self, formula: str, loss: str, columns: tuple[str, ...]):
        self.formula = Expression(formula, "model", longest=LONGEST)
        names = self.formula.names
        if "p" in names or ("y" in names and "y" not in columns):
            raise InvalidInput("The model cannot use y or p. They belong into the loss.")
        self.columns = tuple(name for name in columns if name in names)
        missing = [n for n in names if FEATURE.fullmatch(n) and n not in columns]
        if missing:
            there = ", ".join(columns) or "none"
            raise InvalidInput(f"There is no column {missing[0]} in the data. There is: {there}")
        self.loss = Expression(loss, "loss", LOSS_WORDS, LONGEST) if self.columns else None
        if self.loss:
            if "p" not in self.loss.names:
                raise InvalidInput("The loss needs p, the prediction")
            if used := [name for name in self.loss.names if name in columns and name != "y"]:
                raise InvalidInput(f"The loss can use p, y and weights, but not {used[0]}")
        every = dict.fromkeys(names + (self.loss.names if self.loss else ()))
        self.weights = tuple(n for n in every if n not in {*self.columns, "p", "y"})
        if not self.weights:
            raise InvalidInput("The model has no weight to learn. Use a name such as w0 or a.")
        if len(self.weights) > MOST_WEIGHTS:
            raise InvalidInput(f"More than {MOST_WEIGHTS} weights: {len(self.weights)}")

    def explain(self) -> dict:
        lines, doubts = [f"cost = {self.formula.written()}"], []
        if self.loss:
            lines = [f"p = {self.formula.written()}", f"cost = mean of {self.loss.written()}"]
            if "y" not in self.loss.names:
                doubts.append("The loss does not use y, so it does not compare with the data.")
        doubts += [text for name in self.weights if (text := near_miss(name))]
        return {
            "lines": lines,
            "weights": list(self.weights),
            "columns": list(self.columns),
            "needs_data": self.loss is not None,
            "tree": self.formula.tree,
            "doubts": doubts,
        }


class OwnModel:
    """The cost over the learned weights, as the algorithms ask for it. `fixed` stay as they are."""

    label = "Own model"

    def __init__(self, formulas: Formulas, learned: tuple[str, ...], fixed: dict[str, float]):
        self.formulas, self.learned, self.fixed = formulas, learned, fixed
        self.task = "any" if formulas.loss else None

    def _values(self, w) -> dict:
        return {**self.fixed, **dict(zip(self.learned, w, strict=True))}

    def predict(self, data, w) -> np.ndarray:
        with np.errstate(all="ignore"):
            values = self.formulas.formula({**self._values(w), **data.columns})
        return np.broadcast_to(np.asarray(values, dtype=float), data.size)

    def _rows(self, data, values: dict):
        """The cost of every row, or of the only one when there is no data."""
        prediction = self.formulas.formula({**values, **data.columns})
        if not self.formulas.loss:
            return prediction
        return self.formulas.loss({**values, "p": prediction, "y": data.y})

    def costs_at(self, data, places: np.ndarray) -> np.ndarray:
        """The costs of several places, shape (places, weights)."""
        size, found = max(1, CHUNK // data.size), []
        with np.errstate(all="ignore"):
            for i in range(0, len(places), size):
                some = places[i : i + size]
                rows = np.asarray(self._rows(data, self._values(some.T[..., None])), dtype=float)
                found.append(np.broadcast_to(rows, (len(some), data.size)).mean(axis=1))
        return np.concatenate(found)

    def calculate_cost(self, data, w) -> float:
        return float(self.costs_at(data, np.asarray(w)[None])[0])

    def calculate_gradient_at_point(self, data, w) -> np.ndarray:
        values, formulas = self._values(w), self.formulas
        given = {**values, **data.columns}
        with np.errstate(all="ignore"):
            if formulas.loss is None:
                _cost, slopes = value_and_slopes(formulas.formula, given, self.learned)
            else:
                prediction = formulas.formula(given)
                seen = {**values, "p": prediction, "y": data.y}
                _cost, slopes = value_and_slopes(formulas.loss, seen, (*self.learned, "p"))
                push = slopes.pop("p", 0.0)
                _p, through = value_and_slopes(formulas.formula, given, self.learned, push)
                for name, slope in through.items():
                    slopes[name] = slopes.get(name, 0.0) + slope
            return np.array([float(np.mean(slopes.get(n, 0.0))) for n in self.learned])

    def calculate_hessian(self, data, w) -> np.ndarray:
        """The exact curvature, for one pair of weights after the other."""
        count = len(self.learned)
        hessian, values = np.zeros((count, count)), self._values(w)
        with np.errstate(all="ignore"):
            for i in range(count):
                for j in range(i + 1, count) if count > i + 1 else [i]:
                    pair = {self.learned[i]: variable(float(w[i]), 0)}
                    if j != i:
                        pair[self.learned[j]] = variable(float(w[j]), 1)
                    cost = self._rows(data, values | pair)
                    a, b, c = (float(np.mean(part)) for part in cost.bend)
                    hessian[i, i] = a
                    if j != i:
                        hessian[i, j] = hessian[j, i] = b
                        hessian[j, j] = c
        return hessian
