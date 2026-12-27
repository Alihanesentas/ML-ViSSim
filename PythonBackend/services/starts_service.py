"""Lets one algorithm walk from many places, because a single start proves little."""

from base64 import b64encode

import numpy as np

from algorithms import BaseAlgorithm
from errors import InvalidInput
from models import BaseModel
from services.crowd import can_walk_together, walk_together
from services.dataset import Dataset
from services.simulation_service import LOCAL_MINIMUM, MINIMUM, walk

# A walk is close enough when it is no higher above the lowest cost than this part of a typical
# cost. To demand the last digit would be wrong here: random steps never get there.
CLOSE_ENOUGH = 1e-3
# Hundreds of walks over more rows than this would take minutes. A random part of the data has
# nearly the same surface.
MOST_ROWS = 3000
# Two walks that end closer together than this part of the visible range stand in the same valley.
SAME_VALLEY = 0.02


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

    def calculate_hessian(self, data, w):
        return self._look(self._model.calculate_hessian, data, w)

    def __getattr__(self, name):
        return getattr(self._model, name)


def try_starts(
    model: BaseModel,
    algorithm: BaseAlgorithm,
    data: Dataset,
    max_steps: int,
    side: int,
    with_paths: bool = False,
) -> dict:
    """Walk from `side` x `side` places spread evenly over the visible part of the surface.

    A walk ends when it is close enough to the lowest cost. With an odd `side` one start would lie
    exactly on the lowest point of most surfaces, so `side` must be even.

    The lists hold one value per start: row by row, w0 changing first. With `with_paths` the answer
    also holds every place of every walk, and the valleys in which the walks came to rest.
    """
    if side % 2:
        raise InvalidInput(f"side must be even, not {side}")
    view = model.view(data)
    # The middle of every tile, so that the tiles together cover the view.
    parts = (2 * np.arange(side) + 1) / side - 1
    w0, w1 = (c + h * parts for c, h in zip(view.center, view.half, strict=True))
    if data.size > MOST_ROWS:
        data = data.take(np.random.default_rng(0).permutation(data.size)[:MOST_ROWS])
    lowest = model.lowest_places(data)
    half = np.array(view.half)
    close_enough = CLOSE_ENOUGH * model.cost_scale(data)
    starts = np.array([[a, b] for b in w1 for a in w0])
    if can_walk_together(model, algorithm, data):
        walks = [
            # Every step asked for one slope.
            (path, end, len(path) - 1)
            for path, end in walk_together(model, algorithm, data, starts, max_steps, close_enough)
        ]
    else:
        walks = []
        for start in starts:
            counted = Counted(model, data.size)
            path, _costs, end = walk(
                model, algorithm, data, start, max_steps, counted, close_enough
            )
            walks.append((path, end, round(counted.looks, 6)))
    stopped, steps, looks, places, paths = [], [], [], [], []
    for path, end, asked in walks:
        stopped.append(end)
        paths.append(path)
        steps.append(len(path) - 1)
        looks.append(asked)
        far = [np.abs((path[-1] - w) / half).max() for w in lowest]
        places.append(int(np.argmin(far)) if end == MINIMUM else None)
    arrived = [i for i, end in enumerate(stopped) if end == MINIMUM]
    answer = {
        "w0": w0.tolist(),
        "w1": w1.tolist(),
        "stopped": stopped,
        "steps": steps,
        "place": places,
        "arrived": len(arrived) / len(stopped),
        # Only over the starts that arrived. The others have no number of steps they need.
        "median_steps": float(np.median([steps[i] for i in arrived])) if arrived else None,
        "median_looks": float(np.median([looks[i] for i in arrived])) if arrived else None,
        "rows": data.size,
        "close_enough": close_enough,
        "max_steps": max_steps,
    }
    if with_paths:
        ends = [path[-1] for path in paths]
        answer |= _valleys(ends, stopped, places, lowest, half * SAME_VALLEY)
        # One walk after the other, w0 and w1 of every place, as 32-bit numbers.
        answer["paths"] = b64encode(np.concatenate(paths).astype("<f4").tobytes()).decode()
    return answer


def _valleys(ends, stopped, places, lowest, near) -> dict:
    """The valleys the walks found, the lowest ones first, and for every walk the one it is in."""
    valleys = [np.asarray(place, dtype=float) for place in lowest]
    inside = []
    for place, end, stop in zip(places, ends, stopped, strict=True):
        if stop == LOCAL_MINIMUM:
            known = (k for k, w in enumerate(valleys) if (np.abs(end - w) <= near).all())
            place = next(known, None)
            if place is None:
                place = len(valleys)
                valleys.append(end)
        inside.append(place)
    return {
        "valleys": [{"w": w.tolist(), "lowest": k < len(lowest)} for k, w in enumerate(valleys)],
        "valley": inside,
    }
