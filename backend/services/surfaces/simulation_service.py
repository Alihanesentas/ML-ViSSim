"""The "light load": one step of an algorithm, or a whole run of them."""

import json
from base64 import b64encode
from collections.abc import Callable

import numpy as np

from algorithms import BaseAlgorithm
from algorithms.schedules import CONSTANT
from algorithms.search import BruteForce, RandomSearch
from core.errors import InvalidInput
from models import BaseModel
from models.base_model import newton_step
from services.data.dataset import Dataset
from services.surfaces.counted import Counted

# A walk has arrived when going on could lower the cost by no more than this part of a typical
# cost. Watching the cost itself is not enough: with a small learning rate it changes little
# everywhere.
TOLERANCE = 1e-12

MINIMUM = "minimum"
LOCAL_MINIMUM = "local_minimum"
SADDLE = "saddle"
# Only an own function has valleys that nobody looked for: those outside of its range.
OUTSIDE = "outside"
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
        w = _move(model, algorithm, data, current_w, iteration, memory)
        cost = _cost(model, data, w)
        if cost is None:
            raise InvalidInput("The simulation diverged: try a lower learning rate")
        place = _stopping_point(model, algorithm, data, w)
        with np.errstate(over="ignore", invalid="ignore"):
            excess = model.excess_cost(data, w)
            slope = np.linalg.norm(model.calculate_gradient_at_point(data, w))
        excess, slope = finite([excess, slope])
        return {
            "w": w.tolist(),
            "cost": cost,
            "iteration": iteration + 1,
            "epoch": algorithm.epochs(iteration + 1, data) if model.task else None,
            "excess_cost": excess,
            "gradient_norm": slope,
            "converged": place in (MINIMUM, LOCAL_MINIMUM, OUTSIDE),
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
        company, counted, looks = [algorithm.company({})], Counted(model, data.size), [0.0]

        def watch(memory):
            company.append(algorithm.company(memory))
            looks.append(round(counted.looks, 6))

        path, costs, stopped = walk(
            model,
            algorithm,
            data,
            start,
            max_steps,
            seen_by_algorithm=counted,
            watch=watch,
        )
        with np.errstate(over="ignore", invalid="ignore"):
            excess = [model.excess_cost(data, w) for w in path]
            slopes = [model.calculate_gradient_at_point(data, w) for w in path]
            lengths = [np.linalg.norm(slope) for slope in slopes]
        return {
            "w0": [float(w[0]) for w in path],
            "w1": [float(w[1]) for w in path],
            "cost": costs,
            # Surfaces without data have steps, but no rounds through any data.
            "epoch": [algorithm.epochs(k, data) if model.task else None for k in range(len(path))],
            "excess_cost": finite(excess),
            "gradient_norm": finite(lengths),
            "slope0": finite([slope[0] for slope in slopes]),
            "slope1": finite([slope[1] for slope in slopes]),
            "turn": _turns(path, slopes),
            "bowl": _bowls(model, algorithm, data, path, slopes),
            "company": _company(company[: len(path)], algorithm.company_shape),
            "rate": _rates(algorithm, len(path)),
            # How often it has asked for a cost or a slope until then, in looks at all data.
            "looks": looks[: len(path)],
            "stopped": stopped,
            "steps": len(path) - 1,
            # Only a search without slopes can end higher than it once was.
            "best_step": int(np.argmin(costs)),
        }


def walk(
    model: BaseModel,
    algorithm: BaseAlgorithm,
    data: Dataset,
    start: np.ndarray,
    max_steps: int,
    seen_by_algorithm: BaseModel | None = None,
    close_enough: float | None = None,
    watch: Callable[[dict], None] | None = None,
) -> tuple[list[np.ndarray], list[float], str]:
    """Every place, the cost there, and why the walk ended.

    `seen_by_algorithm` stands in for the model inside the steps, to watch what they ask.
    With `close_enough` the walk ends as soon as it is no higher than that above the lowest cost.
    `watch` gets what the algorithm remembers after every step.
    """

    def ending(w: np.ndarray) -> str | None:
        if close_enough is not None and model.excess_cost(data, w) <= close_enough:
            return MINIMUM
        return _stopping_point(model, algorithm, data, w)

    w, memory = start, {}
    with np.errstate(over="ignore", invalid="ignore"):
        cost = model.calculate_cost(data, w)
    if not np.isfinite(cost):
        raise InvalidInput("The cost at the start is too large to calculate")
    path, costs, stopped = [w], [cost], ending(w)
    seen = seen_by_algorithm or model
    # Grid search only proposes a point. Its one evaluation happens here.
    scoring = seen if isinstance(algorithm, BruteForce) else model
    while not stopped:
        if algorithm.finished(len(path) - 1):
            stopped = FINISHED
            break
        if len(path) > max_steps:
            break
        w = _move(seen, algorithm, data, w, len(path) - 1, memory)
        cost = _cost(scoring, data, w)
        if watch:
            watch(memory)
        if cost is None:
            stopped = DIVERGED
            break
        path.append(w)
        costs.append(cost)
        stopped = ending(w)
    return path, costs, stopped or STEP_LIMIT


def _move(model, algorithm, data, w, iteration, memory) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        return algorithm.step(model, data, w, iteration, memory)


def _cost(model: BaseModel, data: Dataset, w: np.ndarray) -> float | None:
    """The cost at `w`, or None if a number became too large."""
    with np.errstate(over="ignore", invalid="ignore"):
        cost = model.calculate_cost(data, w) if np.isfinite(w).all() else np.inf
    return cost if np.isfinite(cost) else None


def _stopping_point(model, algorithm, data, w):
    place = arrived(model, data, w)
    # These searches can still propose a better point when the slope is zero.
    if isinstance(algorithm, (BruteForce, RandomSearch)) and place in (SADDLE, LOCAL_MINIMUM):
        return None
    return place


def arrived(model: BaseModel, data: Dataset, w: np.ndarray) -> str | None:
    """The kind of flat ground the walk stands on, or None if it slopes."""
    with np.errstate(over="ignore", invalid="ignore"):
        slope = model.calculate_gradient_at_point(data, w)
        hessian = model.calculate_hessian(data, w)
        if not np.isfinite(slope).all() or not np.isfinite(hessian).all():
            return None
        scale = model.cost_scale(data)
        # Most steps are far from any flat ground, and that is known without the exact curvatures:
        # none is larger than `size`, and with this determinant none is left out as too small.
        (aa, ab), (_, bb) = hessian
        square = aa * aa + 2 * ab * ab + bb * bb
        if abs(aa * bb - ab * ab) > 1e-12 * square:
            size = np.sqrt(square)
            if slope @ slope > 2.001 * TOLERANCE * scale * size:
                return None
        step, curvature = newton_step(slope, hessian)
        gain = abs(slope @ step) / 2
    if not gain <= TOLERANCE * scale:
        return None
    if curvature < -1e-9 * np.abs(hessian).max():
        return SADDLE
    excess = model.excess_cost(data, w)
    if excess < -1e-6 * scale:
        return OUTSIDE
    return MINIMUM if excess <= 1e-6 * scale else LOCAL_MINIMUM


def _turns(path: list[np.ndarray], slopes: list[np.ndarray]) -> list[float | None]:
    """How many degrees every next step turns away from the steepest way down.

    None where there is no next step, where it does not move, and on flat ground.
    """
    turns = []
    for here, there, slope in zip(path, path[1:], slopes, strict=False):
        # Scaled first, so that neither tiny nor huge numbers are lost in the products.
        step, down = there - here, -slope
        sizes = np.abs(step).max(), np.abs(down).max()
        if not all(np.isfinite(size) and size > 0 for size in sizes):
            turns.append(None)
            continue
        step, down = step / sizes[0], down / sizes[1]
        across, along = step[0] * down[1] - step[1] * down[0], step @ down
        turns.append(float(np.degrees(np.arctan2(abs(across), along))))
    return [*turns, None]


def _bowls(model, algorithm, data, path, slopes) -> list[list[float] | None]:
    """For every step the bowl it goes to the bottom of: how it bends along w0, across and along w1.

    None where there is no next step, and for algorithms that do not think in bowls.
    """
    bowls = []
    for k, (here, there, slope) in enumerate(zip(path, path[1:], slopes, strict=False)):
        with np.errstate(all="ignore"):
            bend = algorithm.bowl(model, data, here, slope, there, k)
        good = bend is not None and np.isfinite(bend).all()
        bowls.append([float(bend[0, 0]), float(bend[0, 1]), float(bend[1, 1])] if good else None)
    return [*bowls, None]


def _company(places: list[np.ndarray | None], shape: str | None) -> dict | None:
    """The other places an algorithm had in mind after every step, as 32-bit numbers.

    Before the first step it has none, and those are no numbers.
    """
    count = max((len(some) for some in places if some is not None), default=0)
    if not shape or not count:
        return None
    none = np.full((count, 2), np.nan)
    with np.errstate(over="ignore"):
        content = np.array([none if some is None else some for some in places], "<f4")
    return {"shape": shape, "count": count, "places": b64encode(content.tobytes()).decode()}


def _rates(algorithm: BaseAlgorithm, count: int) -> list[float] | None:
    """The learning rate of the next step after every step, if it changes."""
    if algorithm.settings.get("schedule", CONSTANT) == CONSTANT:
        return None
    return [algorithm.rate(k) for k in range(count)]


def finite(values: list[float]) -> list[float | None]:
    """JSON has no word for infinity, so a number that is too large becomes null."""
    return [float(value) if np.isfinite(value) else None for value in values]


def _pack(w: np.ndarray, memory: dict[str, np.ndarray]) -> str:
    return json.dumps({"w": w.tolist(), "memory": {k: v.tolist() for k, v in memory.items()}})


def _unpack(state: str, current_w: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The exact position and memory of the last step.

    A client that stores numbers in single precision, as many 3D engines do, sends back a rounded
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
