"""The "light load": one step of an algorithm."""

import numpy as np

from algorithms import BaseAlgorithm
from errors import InvalidInput
from models import BaseModel
from services.dataset import Dataset

# A walk has arrived when the ground is flat, not when the cost changes little: with a small
# learning rate the cost changes little everywhere.
SLOPE_TOLERANCE = 1e-6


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
        slope = float(np.linalg.norm(model.calculate_gradient_at_point(data, w)))
        return {
            "w": w.tolist(),
            "cost": cost,
            "iteration": iteration + 1,
            "excess_cost": model.excess_cost(data, w),
            "gradient_norm": slope,
            "converged": slope <= SLOPE_TOLERANCE,
        }
