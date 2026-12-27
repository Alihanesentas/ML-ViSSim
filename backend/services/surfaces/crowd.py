"""Many walks of one algorithm, step by step together.

The places and the ends are those of single walks, apart from the last digits.
"""

import numpy as np

from algorithms import BaseAlgorithm
from core.errors import InvalidInput
from models import BaseModel
from services.data.dataset import Dataset
from services.surfaces.simulation_service import DIVERGED, MINIMUM, STEP_LIMIT, TOLERANCE, arrived


def can_walk_together(model: BaseModel, algorithm: BaseAlgorithm, data: Dataset) -> bool:
    return algorithm.side_by_side and model.slopes(data, np.zeros((2, 1))) is not None


class _Together:
    """The model as the algorithm sees it: one question gives the slope of every walk."""

    def __init__(self, model: BaseModel):
        self._model = model
        self.known = None  # places whose slopes have just been calculated, and those slopes

    def calculate_gradient_at_point(self, data, w):
        if self.known and w is self.known[0]:
            return self.known[1]
        return self._model.slopes(data, w)


def walk_together(
    model: BaseModel,
    algorithm: BaseAlgorithm,
    data: Dataset,
    starts: np.ndarray,
    max_steps: int,
    close_enough: float,
) -> list[tuple[np.ndarray, str]]:
    """All places and the reason for the end of every walk. `starts` has the shape (walks, 2)."""
    count, together = len(starts), _Together(model)
    scale, lowest = model.cost_scale(data), model.calculate_cost(data, model.minimum(data))
    flat = 2.001 * TOLERANCE * scale * _strongest_bend(model, data)
    ends, lengths = [STEP_LIMIT] * count, np.full(count, max_steps + 1)
    walking, w, memory, taken = np.arange(count), starts.T.copy(), {}, []

    for step in range(max_steps + 1):
        with np.errstate(all="ignore"):
            if step:
                w = algorithm.step(together, data, w, step - 1, memory)
            cost, slopes = model.cost_grid(data, *w), model.slopes(data, w)
            away = cost - lowest
            unsure = 1e-9 * scale + 1e-12 * np.abs(cost)
            finite = np.isfinite(cost) & np.isfinite(w).all(axis=0)
            near = finite & (away <= close_enough + unsure)
            # Far from flat ground nobody has to look closely whether the walk has arrived.
            maybe = finite & ((slopes**2).sum(axis=0) <= flat)
        if not step and not finite.all():
            raise InvalidInput("The cost at the start is too large to calculate")
        taken.append((walking, w))
        done = ~finite
        for k in np.flatnonzero(done | near | maybe):
            end = _end(model, data, w[:, k], finite[k], close_enough)
            if end:
                done[k] = True
                ends[walking[k]] = end
                lengths[walking[k]] = step + (end != DIVERGED)
        if done.any():
            walking, w, slopes = walking[~done], w[:, ~done], slopes[:, ~done]
            # Lists with one column for every walk get shorter. Others count something for all.
            for name, kept in memory.items():
                if kept.ndim == 2:
                    memory[name] = kept[:, ~done]
        if not walking.size:
            break
        together.known = (w, slopes)
    paths = np.full((len(taken), count, 2), np.nan)
    for step, (who, places) in enumerate(taken):
        paths[step, who] = places.T
    return [(paths[: lengths[k], k], ends[k]) for k in range(count)]


def _end(model, data, w, finite, close_enough) -> str | None:
    if not finite:
        return DIVERGED
    if model.excess_cost(data, w) <= close_enough:
        return MINIMUM
    return arrived(model, data, w)


def _strongest_bend(model: BaseModel, data: Dataset) -> float:
    """More than the ground bends anywhere near the view."""
    view = model.view(data)
    parts = np.linspace(-1.5, 1.5, 7)
    places = [
        np.array([view.center[0] + a * view.half[0], view.center[1] + b * view.half[1]])
        for a in parts
        for b in parts
    ]
    bends = [np.linalg.norm(model.calculate_hessian(data, w)) for w in places]
    return 100 * float(np.nanmax(bends))
