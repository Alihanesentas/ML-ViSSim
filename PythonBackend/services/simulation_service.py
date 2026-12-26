"""The "light load": one step of an algorithm, or a whole run of them."""

import json

import numpy as np

from algorithms import BaseAlgorithm
from errors import InvalidInput
from models import BaseModel
from models.base_model import newton_step
from services.dataset import Dataset

# A walk has arrived when going on could lower the cost by no more than this part of a typical
# cost. Watching the cost itself is not enough: with a small learning rate it changes little
# everywhere.
TOLERANCE = 1e-12

MINIMUM = "minimum"
LOCAL_MINIMUM = "local_minimum"
SADDLE = "saddle"
DIVERGED = "diverged"
STEP_LIMIT = "step_limit"
FINISHED = "finished"


class SimulationService:
    def get_next_step(
        self,
        model: BaseModel,
        algorithm: BaseAlgorithm,
        data: Dataset,
        current_w: np.ndarray,
        iteration: int = 0,
        state: str = "",
    ) -> dict:
        """One step. `state` is the text the last step returned, or empty for the first one."""
        current_w, memory = _unpack(state, current_w)
        w, cost = _advance(model, algorithm, data, current_w, iteration, memory)
        if cost is None:
            raise InvalidInput("The simulation diverged: try a smaller learning rate")
        place = _arrived(model, data, w)
        with np.errstate(over="ignore", invalid="ignore"):
            excess = model.excess_cost(data, w)
            slope = np.linalg.norm(model.calculate_gradient_at_point(data, w))
        excess, slope = _finite([excess, slope])
        return {
            "w": w.tolist(),
            "cost": cost,
            "iteration": iteration + 1,
            "excess_cost": excess,
            "gradient_norm": slope,
            "converged": place in (MINIMUM, LOCAL_MINIMUM),
            "state": _pack(w, memory),
        }

    def run(
        self,
        model: BaseModel,
        algorithm: BaseAlgorithm,
        data: Dataset,
        start: np.ndarray,
        max_steps: int,
    ) -> dict:
        """Walk until the ground is flat, the numbers overflow or `max_steps` are taken.

        The lists in the answer hold one value per step. The first one belongs to the start.
        """
        w, memory = start, {}
        with np.errstate(over="ignore", invalid="ignore"):
            cost = model.calculate_cost(data, w)
        if not np.isfinite(cost):
            raise InvalidInput("The cost at the start is too large to calculate")
        path, costs, stopped = [w], [cost], _arrived(model, data, w)
        while not stopped and len(path) <= max_steps:
            if algorithm.finished(len(path) - 1):
                stopped = FINISHED
                break
            w, cost = _advance(model, algorithm, data, w, len(path) - 1, memory)
            if cost is None:
                stopped = DIVERGED
                break
            path.append(w)
            costs.append(cost)
            stopped = _arrived(model, data, w)
        with np.errstate(over="ignore", invalid="ignore"):
            excess = [model.excess_cost(data, w) for w in path]
            slopes = [np.linalg.norm(model.calculate_gradient_at_point(data, w)) for w in path]
        return {
            "w0": [float(w[0]) for w in path],
            "w1": [float(w[1]) for w in path],
            "cost": costs,
            "excess_cost": _finite(excess),
            "gradient_norm": _finite(slopes),
            "stopped": stopped or STEP_LIMIT,
            "steps": len(path) - 1,
            # Only a search without slopes can end higher than it once was.
            "best_step": int(np.argmin(costs)),
        }


def _advance(model, algorithm, data, w, iteration, memory) -> tuple[np.ndarray, float | None]:
    """One step and the cost there, or None for the cost if a number became too large."""
    with np.errstate(over="ignore", invalid="ignore"):
        w = algorithm.step(model, data, w, iteration, memory)
        cost = model.calculate_cost(data, w) if np.isfinite(w).all() else np.inf
    return w, cost if np.isfinite(cost) else None


def _arrived(model: BaseModel, data: Dataset, w: np.ndarray) -> str | None:
    """The kind of flat ground the walk stands on, or None if it slopes."""
    with np.errstate(over="ignore", invalid="ignore"):
        slope = model.calculate_gradient_at_point(data, w)
        hessian = model.calculate_hessian(data, w)
        if not np.isfinite(slope).all() or not np.isfinite(hessian).all():
            return None
        step, curvature = newton_step(slope, hessian)
        gain = abs(slope @ step) / 2
    scale = model.cost_scale(data)
    if not gain <= TOLERANCE * scale:
        return None
    if curvature < -1e-9 * np.abs(hessian).max():
        return SADDLE
    return MINIMUM if model.excess_cost(data, w) <= 1e-6 * scale else LOCAL_MINIMUM


def _finite(values: list[float]) -> list[float | None]:
    """JSON has no word for infinity, so a number that is too large becomes null."""
    return [float(value) if np.isfinite(value) else None for value in values]


def _pack(w: np.ndarray, memory: dict[str, np.ndarray]) -> str:
    return json.dumps({"w": w.tolist(), "memory": {k: v.tolist() for k, v in memory.items()}})


def _unpack(state: str, current_w: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The exact position and memory of the last step.

    A client that stores numbers in single precision, as Unity does, sends back a rounded
    position. If it is the rounded form of the one in `state`, the walk goes on from the exact
    one. If not, the client has moved the point, and what was remembered is about another place.
    """
    if not state:
        return current_w, {}
    try:
        content = json.loads(state)
        exact = np.array(content["w"], dtype=np.float64)
        memory = {str(k): np.array(v, np.float64) for k, v in content["memory"].items()}
        good = exact.shape == (2,) and all(v.shape in ((1,), (2,)) for v in memory.values())
        good = good and all(np.isfinite(v).all() for v in (exact, *memory.values()))
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError):
        good = False
    if not good:
        raise InvalidInput("state must be the text the last step returned")
    with np.errstate(over="ignore"):
        unmoved = (current_w.astype(np.float32) == exact.astype(np.float32)).all()
    return (exact, memory) if unmoved else (current_w, {})
