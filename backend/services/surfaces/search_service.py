"""Tries one algorithm with many learning rates."""

import numpy as np

from algorithms import BaseAlgorithm
from core.errors import InvalidInput
from models import BaseModel
from services.data.dataset import Dataset
from services.surfaces.analysis_service import analyze
from services.surfaces.simulation_service import SimulationService


def search_learning_rate(
    simulation: SimulationService,
    model: BaseModel,
    algorithm: type[BaseAlgorithm],
    settings: dict,
    data: Dataset,
    start: np.ndarray,
    max_steps: int,
    count: int,
) -> dict:
    """How many steps each learning rate needs, from far too small to too large."""
    if not any(h.name == "learning_rate" for h in algorithm.hyperparameters):
        raise InvalidInput(f"{algorithm.label} has no learning rate")
    limit = analyze(model, data)["learning_rate"]["largest_stable"] or 1.0
    rates = np.geomspace(limit / 1000, limit * 2, count).tolist()
    tried = []
    for rate in rates:
        chosen = algorithm({**settings, "learning_rate": rate})
        run = simulation.run(model, chosen, data, start, max_steps)
        tried.append(
            {
                "learning_rate": rate,
                "steps": run["steps"],
                "stopped": run["stopped"],
                "excess_cost": run["excess_cost"][-1],
            }
        )
    return {"largest_stable": limit, "max_steps": max_steps, "runs": tried}
