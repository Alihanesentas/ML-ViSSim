"""The "light load": one step of an algorithm."""

import numpy as np

from algorithms import BaseAlgorithm
from errors import InvalidInput
from models import BaseModel
from services.dataset import Dataset


class SimulationService:
    def get_next_step(
        self,
        model: BaseModel,
        algorithm: BaseAlgorithm,
        data: Dataset,
        current_w: np.ndarray,
        iteration: int = 0,
    ) -> dict:
        # Too large a learning rate makes the numbers overflow. That is an answer, not a warning.
        with np.errstate(over="ignore", invalid="ignore"):
            w = algorithm.step(model, data, current_w, iteration)
            cost = model.calculate_cost(data, w)
        if not np.isfinite([*w, cost]).all():
            raise InvalidInput("The simulation diverged: try a smaller learning rate")
        return {"w": w.tolist(), "cost": cost, "iteration": iteration + 1}
