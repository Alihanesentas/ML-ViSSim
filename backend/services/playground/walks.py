"""Lets algorithms look for the weights of a typed-in model, and cuts a surface through them."""

from dataclasses import dataclass

import numpy as np

from algorithms import ALGORITHMS, BaseAlgorithm
from core import turns
from core.errors import InvalidInput
from core.packing import packed
from services.playground.own_data import NOTHING, Rows
from services.playground.own_model import OwnModel

SIDE = 61
MOST_WORK = 8e8
# What a step of a formula costs besides its rows, counted in rows.
EXTRA = 500
FAR = 1e12
LARGEST = 1e30
# So many particles of a swarm are drawn.
MOST_COMPANY = 60
# At how many steps the page learns which equation pulls how much.
PULLS = 40
# The slope at which the last digits of the cost no longer change.
FLAT = 1e-12


@dataclass(frozen=True)
class Growing:
    """The equations are asked near the beginning first, and piece by piece further away.

    A network can fall down to a wrong solution, such as 0 for ever, and one near the beginning
    is only a small part of a long range. While only the first piece is asked, it costs too much.
    """

    by: str
    low: float
    high: float
    pieces: int

    def ends(self, steps: int) -> list[tuple[int, float]]:
        """The step from which on the equations are asked up to an end.

        The pieces are added in the first half of the steps, and the second half has all of them.
        """
        size, before = (self.high - self.low) / self.pieces, self.pieces - 1
        found = [(round(steps / 2 * k / before), self.low + (k + 1) * size) for k in range(before)]
        return [*found, (round(steps / 2), self.high)]


class Clipped:
    """The model as an algorithm sees it if its gradient must not be longer than a limit.

    The gradient keeps its direction. What the page shows is always the one before that.
    """

    def __init__(self, model: OwnModel, limit: float):
        self._model, self._limit = model, limit

    def __getattr__(self, name):
        return getattr(self._model, name)

    def calculate_gradient_at_point(self, data, w) -> np.ndarray:
        slope = self._model.calculate_gradient_at_point(data, w)
        size = float(np.linalg.norm(slope))
        return slope * (self._limit / size) if size > self._limit else slope


@dataclass(frozen=True)
class Turn:
    """Somebody steps in before a step: some weights go elsewhere, or another algorithm goes on.

    Up to there everything is as it was. An algorithm of the same kind keeps what it remembers.
    """

    step: int
    weights: dict[int, float]
    algorithm: BaseAlgorithm
    batch: int


def usable(algorithm: type[BaseAlgorithm], model: OwnModel) -> bool:
    return algorithm.any_count and algorithm.works_with(model)


def usable_kind(name: str, model: OwnModel) -> type[BaseAlgorithm]:
    kind = ALGORITHMS.get(name)
    if not usable(kind, model):
        raise InvalidInput(f"{kind.label} does not work with this model")
    return kind


def walk(
    model: OwnModel,
    seen: Rows,
    new: Rows,
    algorithm,
    start: np.ndarray,
    steps: int,
    batch: int = 0,
    growing: Growing | None = None,
    turn: Turn | None = None,
    valid: Rows | None = None,
    patience: int = 0,
) -> dict:
    """All weights after every step, and what they cost on the rows and on new ones.

    `valid` are the validation rows. No step looks at them, and nothing here looks at `new`.
    With `batch` every step sees only that many rows, the same ones for every algorithm. The costs
    are always those of all rows, also while the range still grows. With `patience` the walk ends
    after so many steps without a lower cost on the validation rows.
    """
    best, since = np.inf, 0
    path, costs, checked, fresh, slopes, parts = [], [], [], [], [], []
    stopped, company = "steps", []
    for w, whole in moves(model, seen, algorithm, start, steps, batch, growing, turn, company):
        # The slope comes first, because the cost comes with it.
        slope = float(np.linalg.norm(model.calculate_gradient_at_point(seen, w)))
        if model.formulas.equations:
            cost, each = model.calculate_parts(seen, w)
        else:
            cost, each = model.calculate_cost(seen, w), []
        good = abs(cost) < LARGEST and slope < LARGEST and np.abs(w).max() < FAR
        if not good:
            if not path:
                raise InvalidInput(
                    "The cost or its gradient is not a number at the start. Change the "
                    "initial weights."
                )
            stopped = "diverged"
            break
        path.append(w)
        costs.append(cost)
        parts.append(each)
        if valid is not None and model.task:
            there = model.calculate_cost(valid, w)
            checked.append(there if np.isfinite(there) else None)
        fresh.append(model.calculate_cost(new, w) if model.task else None)
        slopes.append(slope)
        if slope <= FLAT * max(1.0, abs(cost)) and whole:
            stopped = "flat"
            break
        if patience and checked:
            lower = checked[-1] is not None and checked[-1] < best
            best, since = (checked[-1], 0) if lower else (best, since + 1)
            if since >= patience and len(path) <= steps:
                stopped = "early"
                break
    found = {"path": np.array(path), "cost": costs, "new": fresh, "slope": slopes, "stop": stopped}
    if checked:
        found["valid"] = checked
    shape = (turn.algorithm if turn else algorithm).company_shape
    if shape and any(others is not None for others in company):
        found["company"] = {"shape": shape, "places": company[: len(path)]}
    return found | _by_equation(model, seen, path, parts)


def moves(
    model,
    seen: Rows,
    algorithm,
    start,
    steps: int,
    batch: int,
    growing: Growing | None,
    turn: Turn | None = None,
    company: list | None = None,
):
    """The weights before every step and after the last one, and whether all rows are asked.

    `company` gets the other places an algorithm has in mind then, such as its particles.
    """
    w, memory, asked = start, {}, seen
    ends = dict(growing.ends(steps)) if growing else {}
    for step in range(steps + 1):
        turns.check()
        if step in ends:
            asked = _up_to(seen, growing.by, ends[step])
            # What an algorithm remembers belongs to the ground before.
            memory = {}
        if turn and step == turn.step:
            w = w.copy()
            w[list(turn.weights)] = list(turn.weights.values())
            if type(turn.algorithm) is not type(algorithm):
                memory = {}
            algorithm, batch = turn.algorithm, turn.batch
        seer = Clipped(model, model.clip) if model.clip and with_rate(type(algorithm)) else model
        if company is not None:
            others = algorithm.company(memory)
            company.append(None if others is None else np.array(others, float)[:MOST_COMPANY])
        yield w, asked is seen
        if step < steps:
            with np.errstate(all="ignore"):
                w = np.asarray(
                    algorithm.step(seer, _some(asked, batch, step), w, step, memory), dtype=float
                )


def arrive(model, seen: Rows, algorithm, start, steps: int, batch: int, growing: Growing | None):
    """The last weights of a walk alone, or None if it ran away."""
    for w, _whole in moves(model, seen, algorithm, start, steps, batch, growing):
        if not np.abs(w).max() < FAR:
            return None
    return w if np.isfinite(model.calculate_cost(seen, w)) else None


def _by_equation(model: OwnModel, seen: Rows, path: list, parts: list) -> dict:
    """What every equation costs after every step, and how hard it pulls at some of them."""
    if not model.formulas.equations:
        return {}
    steps = np.unique(np.linspace(0, len(path) - 1, PULLS).round().astype(int))
    pulls = [model.pulls(seen, path[k]) for k in steps]
    return {
        "parts": [list(one) for one in zip(*parts, strict=True)],
        "pulls": {
            "steps": steps.tolist(),
            "each": [
                [v if np.isfinite(v) else None for v in one] for one in zip(*pulls, strict=True)
            ],
        },
    }


def _up_to(rows: Rows, by: str, end: float) -> Rows:
    near = rows.columns[by] <= end
    # A short table can have no row that early.
    return rows if near.all() else rows.take(near) if near.any() else rows.take([0])


def _some(rows: Rows, batch: int, step: int) -> Rows:
    if not 0 < batch < rows.size:
        return rows
    return rows.take(np.random.default_rng([step, batch]).choice(rows.size, batch, replace=False))


def with_rate(algorithm: type[BaseAlgorithm]) -> bool:
    """Those that step along the gradient itself. A search along a line needs the true one."""
    return any(setting.name == "learning_rate" for setting in algorithm.hyperparameters)


def in_batches(algorithm: type[BaseAlgorithm]) -> bool:
    """Those with a learning rate can live with a slope that is only roughly right."""
    names = {setting.name for setting in algorithm.hyperparameters}
    return "learning_rate" in names and "batch_size" not in names


def run(
    model,
    seen: Rows,
    new: Rows,
    walkers: list,
    start: np.ndarray,
    steps: int,
    batch: int = 0,
    growing: Growing | None = None,
    later: list | None = None,
    step: int = 0,
    weights: dict[int, float] | None = None,
    valid: Rows | None = None,
    patience: int = 0,
):
    """`later` are the algorithms from `step` on, where `weights` are put to other values."""
    work = steps * len(walkers) * (seen.size + EXTRA) * model.formulas.work
    if work > MOST_WORK:
        raise InvalidInput("This is too much work: use fewer steps, rows or algorithms")
    walks = []
    for k, (name, settings) in enumerate(walkers):
        kind, turn = usable_kind(name, model), None
        if later:
            after, others = later[k]
            other = usable_kind(after, model)
            turn = Turn(step, weights or {}, other(others), batch * in_batches(other))
        rows = batch * in_batches(kind)
        walks.append(
            walk(
                model, seen, new, kind(settings), start, steps, rows, growing, turn, valid, patience
            )
        )
    return walks


def cut(model: OwnModel, data: Rows, through: np.ndarray, axes: tuple[int, int], paths) -> dict:
    """The cost over two of the weights. All others stay as they are in `through`."""
    ranges = [_range([path[:, axis] for path in paths], through[axis]) for axis in axes]
    lines = []
    for (low, high), axis in zip(ranges, axes, strict=True):
        # The place that everything goes through is one of the grid, so a ball there lies on it.
        step = (high - low) / (SIDE - 1)
        lines.append(
            through[axis] + step * (np.arange(SIDE) - np.round((through[axis] - low) / step))
        )
    first, second = np.meshgrid(*lines)
    places = np.tile(through, (SIDE**2, 1))
    places[:, axes[0]], places[:, axes[1]] = first.ravel(), second.ravel()
    cost = model.costs_at(data, places)
    good = np.isfinite(cost)
    if not good.any():
        raise InvalidInput("The cost is not a number anywhere around here")
    return {
        "w0": lines[0].tolist(),
        "w1": lines[1].tolist(),
        "cost": np.where(good, cost, cost[good].max()).reshape(SIDE, SIDE).tolist(),
        "without_value": int((~good).sum()),
    }


def _range(paths: list[np.ndarray], middle: float) -> tuple[float, float]:
    """Wide enough for the walks, but not for one that has run away."""
    start, near = paths[0][0], [middle]
    calm = min(np.abs(path - start).max() for path in paths)
    room = 4 * max(calm, abs(middle - start), 0.5)
    for path in paths:
        near += path[np.abs(path - start) <= room].tolist()
    low, high = min(near), max(near)
    more = max(0.3 * (high - low), 0.25 * abs(middle), 0.5)
    return low - more, high + more


def told(walks: list[dict], onto=None) -> list[dict]:
    """`onto` gives two numbers for weights: where they lie in the picture of the surface."""
    found = []
    for one in walks:
        one = one | {"path": packed(one["path"])}
        company = one.pop("company", None)
        if company and onto:
            one["company"] = _company(company, onto)
        found.append(one)
    return found


def _company(company: dict, onto) -> dict:
    """The places of every step as 32-bit numbers. Where there are fewer, the rest are none."""
    places = company["places"]
    count = max(len(some) for some in places if some is not None)
    flat = np.full((len(places), count, 2), np.nan)
    for k, some in enumerate(places):
        if some is not None:
            flat[k, : len(some)] = onto(some)
    with np.errstate(over="ignore"):
        content = np.asarray(flat, "<f4")
    return {"shape": company["shape"], "count": count, "places": packed(content)}


def goodness(model: OwnModel, data: Rows, w: np.ndarray) -> dict | None:
    """How good the predictions are: right answers for classes, and else the part explained.

    For equations it is how far off the known solution they are at most.
    """
    if not model.task or data is NOTHING:
        return None
    p, y = model.predict(data, w), data.y
    if not np.isfinite(p).all():
        return None
    if not model.formulas.fits and data.clean is not None:
        size = np.linalg.norm(data.clean)
        part = float(np.linalg.norm(p - data.clean) / size) if size else None
        return {"kind": "off", "value": float(np.abs(p - data.clean).max()), "part": part}
    if not model.formulas.uses_y:
        return None
    if np.isin(y, (0, 1)).all() and np.ptp(y) > 0:
        middle = 0.5 if p.min() >= 0 and p.max() <= 1 else 0.0
        return {"kind": "right", "value": float(((p > middle) == (y == 1)).mean())}
    spread = float(((y - y.mean()) ** 2).sum())
    if spread == 0:
        return None
    return {"kind": "explained", "value": 1 - float(((y - p) ** 2).sum()) / spread}
