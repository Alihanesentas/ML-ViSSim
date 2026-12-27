"""Counts the work of an algorithm, because its steps say little about that."""

import numpy as np

from models import BaseModel
from services.data.dataset import Dataset


class Counted:
    """A model that counts how often it is asked, measured in looks at the whole dataset.

    A step is not a fair unit: one of Newton's needs the curvature too, and one of stochastic
    gradient descent reads only a few rows.
    """

    def __init__(self, model: BaseModel, rows: int):
        self._model = model
        self._rows = rows
        self.looks = 0.0

    def _look(self, question, data: Dataset, w: np.ndarray):
        self.looks += data.size / self._rows
        return question(data, w)

    def calculate_cost(self, data, w):
        return self._look(self._model.calculate_cost, data, w)

    def calculate_gradient_at_point(self, data, w):
        return self._look(self._model.calculate_gradient_at_point, data, w)

    def cost_grid(self, data, w0, w1):
        self.looks += np.size(w0) * data.size / self._rows
        return self._model.cost_grid(data, w0, w1)

    def costs_at(self, data, places):
        self.looks += len(places) * data.size / self._rows
        return self._model.costs_at(data, places)

    def calculate_hessian(self, data, w):
        return self._look(self._model.calculate_hessian, data, w)

    def __getattr__(self, name):
        return getattr(self._model, name)
