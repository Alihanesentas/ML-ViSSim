"""Compares a typed-in model with ready ones on rows that none of them has learned from.

What makes it fair:

    splits     every model gets the same ones. All rows are cut into parts, each part is held back
               once, and the whole is repeated with other cuts
    scale      the mean and the spread of a column come from the rows to learn from alone
    settings   a ready model may try a few values on a part of the rows to learn from, because
               somebody has also tried a few formulas
    starts     from several first weights the lowest cost on the rows to learn from decides
    interval   the splits share rows, so their errors are alike. The usual interval would be far
               too narrow. The one here is that of Nadeau and Bengio (Machine Learning 52, 2003),
               and with several rivals each gets only its part of the 5 %
"""

import time
from dataclasses import dataclass

import numpy as np

from core.errors import InvalidInput
from services.playground import walks
from services.playground.own_data import Rows, read_table
from services.playground.own_model import OwnModel
from services.playground.ready_models import READY, predicted, stages

HOLDS = ("random", "last")
FEWEST_ROWS = 20
MOST_SPLITS = 100
# How sure the interval is. With 5 % one of twenty tests without a difference would claim one.
MISTAKES = 0.05
# A cost that fell by more than this part in the last tenth of the steps has not arrived.
STILL = 0.01
# How many places a picture of the learning has, and how many steps.
LINE, FRAMES = 161, 40


@dataclass(frozen=True)
class Test:
    folds: int = 5
    rounds: int = 4
    hold: str = "random"
    seed: int = 0
    starts: int = 1
    spread: float = 2
    tuned: bool = True
    scaled: bool = True


def whole_table(content: str, target: str) -> Rows:
    """All rows in the order of the table, without a scale: every split makes its own."""
    columns = {name: values for name, _label, values in read_table(content)}
    if target not in columns:
        raise InvalidInput(f"There is no column {target!r}. There is: {', '.join(columns)}")
    y = columns.pop(target)
    return Rows(columns, y)


def beside(rows: Rows, more: Rows) -> Rows:
    """Both in one, the first ones first."""
    return Rows(
        {name: np.concatenate([x, more.columns[name]]) for name, x in rows.columns.items()},
        np.concatenate([rows.y, more.y]),
    )


def two_classes(y: np.ndarray) -> bool:
    return bool(np.isin(y, (0, 1)).all() and np.ptp(y) > 0)


def twice(rows: Rows) -> int:
    """How many rows are the copy of another one. They can stand on both sides of a split."""
    whole = np.column_stack([*rows.columns.values(), rows.y])
    return len(whole) - len(np.unique(whole, axis=0))


def splits(y: np.ndarray, test: Test) -> list[tuple[np.ndarray, np.ndarray]]:
    """Which rows are learned from, and which are held back."""
    count = y.size
    if count < FEWEST_ROWS:
        raise InvalidInput(f"A test needs at least {FEWEST_ROWS} rows, and there are {count}")
    if test.hold == "last":
        # Always learned from the rows before, as with everything that goes on in time.
        ends = np.linspace(count / 2, count, test.folds + 1).round().astype(int)
        every = np.arange(count)
        return [(every[:a], every[a:b]) for a, b in zip(ends, ends[1:], strict=False)]
    if test.folds * test.rounds > MOST_SPLITS:
        raise InvalidInput(f"More than {MOST_SPLITS} splits: {test.folds * test.rounds}")
    found = []
    for k in range(test.rounds):
        order = np.random.default_rng([test.seed, k]).permutation(count)
        if two_classes(y):
            # Every part gets its share of both classes.
            order = order[np.argsort(y[order], kind="stable")]
        part = np.empty(count, dtype=int)
        part[order] = np.arange(count) % test.folds
        found += [(np.flatnonzero(part != f), np.flatnonzero(part == f)) for f in range(test.folds)]
    return found


def scaled(rows: Rows, seen: np.ndarray) -> Rows:
    """Every column with the mean 0 and the spread 1 over the rows to learn from."""
    return Rows(
        {name: (x - x[seen].mean()) / (x[seen].std() or 1) for name, x in rows.columns.items()},
        rows.y,
    )


def error_of(p: np.ndarray, y: np.ndarray, classes: bool) -> float:
    """The share of wrong answers, or how far off a prediction is: the root of the mean square."""
    return float(np.mean(p != y)) if classes else float(np.sqrt(np.mean((p - y) ** 2)))


def begin(first: np.ndarray, split: int, k: int, test: Test) -> np.ndarray:
    """The first weights as they were chosen, and then others by chance."""
    if k == 0:
        return first
    rng = np.random.default_rng([test.seed, split, k])
    return rng.uniform(-test.spread, test.spread, first.size)


def learned(model: OwnModel, algorithm, first, steps, batch, known: Rows) -> tuple:
    """The weights at the end and what they cost, and whether that was still falling.

    Without weights the model ran away.
    """
    w = early = first
    for step, (w, _whole) in enumerate(
        walks.moves(model, known, algorithm(), first, steps, batch, None)
    ):
        if not np.abs(w).max() < walks.FAR:
            return None, np.inf, False
        if step == round(0.9 * steps):
            early = w
    begun, before, cost = (model.calculate_cost(known, at) for at in (first, early, w))
    if not np.isfinite(cost):
        return None, np.inf, False
    # A cost that is already next to nothing falls on for ever.
    return w, cost, before - cost > max(STILL * abs(cost), 1e-6 * abs(begun))


def own(model: OwnModel, algorithm, first, steps, batch, rows: Rows, cut, split, test) -> dict:
    """The typed-in model on one split. An answer that is no number counts as none."""
    seen, new = cut
    ground = scaled(rows, seen) if test.scaled else rows
    known = ground.take(seen)
    ends = [
        learned(model, algorithm, begin(first, split, k, test), steps, batch, known)
        for k in range(test.starts)
    ]
    start = int(np.argmin([cost for _w, cost, _moving in ends]))
    best, least, moving = ends[start]
    if best is None:
        return {"error": None, "off": None}
    p, classes = model.predict(ground.take(new), best), two_classes(rows.y)
    if not np.isfinite(p).all():
        return {"error": None, "off": None}
    if classes:
        p = (p > border(model.predict(known, best), known.y)).astype(float)
    error, off = error_of(p, rows.y[new], classes), p - rows.y[new]
    # How many starts have ended as low as the best one. A cost of zero is only met by itself.
    near = least + 0.01 * abs(least)
    alike = sum(bool(cost <= near) for _w, cost, _moving in ends)
    told = {"error": error, "off": off.tolist(), "moving": bool(moving)}
    return told | {"begun": start, "alike": alike}


def border(p: np.ndarray, y: np.ndarray) -> float:
    """From where on a prediction says 1. A chance is cut at 0.5 and a score at 0.

    Which of them it is only the cost knows, so the rows to learn from decide.
    """
    return min((0.5, 0.0), key=lambda at: float(np.mean((p > at) != (y == 1))))


def ready(name: str, rows: Rows, cut, split: int, test: Test) -> dict:
    """A ready model on one split, with its best value on a quarter of the rows to learn from."""
    seen, new = cut
    classes, ground = two_classes(rows.y), scaled(rows, seen)
    x = np.column_stack(list(ground.columns.values()))
    # Some of these models only work well if y is neither tiny nor huge.
    shift, size = (0, 1) if classes else (rows.y[seen].mean(), rows.y[seen].std() or 1)
    y, values = (rows.y - shift) / size, READY[name].values_for(x.shape[1])
    given = values[0]
    try:
        if test.tuned and len(values) > 1 and len(seen) >= FEWEST_ROWS:
            inner = Test(folds=4, rounds=1, hold=test.hold, seed=test.seed + 1)
            some, rest = (seen[part] for part in splits(rows.y[seen], inner)[-1])
            tried = [
                error_of(
                    predicted(name, v, classes, split, x[some], y[some], x[rest]), y[rest], classes
                )
                for v in values
            ]
            given = values[int(np.argmin(tried))]
        p = predicted(name, given, classes, split, x[seen], y[seen], x[new]) * size + shift
    except ValueError:
        # Such as rows of one class alone in the first half of a table.
        return {"error": None, "off": None, "settings": given}
    off = p - rows.y[new]
    return {"error": error_of(p, rows.y[new], classes), "off": off.tolist(), "settings": given}


def across(rows: Rows, column: str) -> Rows:
    """Places over the whole range of one column, with all others in their middle."""
    low, high = rows.columns[column].min(), rows.columns[column].max()
    line = np.linspace(low, high, LINE)
    return Rows(
        {n: line if n == column else np.full(LINE, np.median(x)) for n, x in rows.columns.items()},
        np.zeros(LINE),
    )


def watched(rows: Rows, cut, column: str, scale: bool) -> tuple:
    """The rows of a split and the places of a picture, all with the scale of the learned rows."""
    seen, new = cut
    line, count = across(rows, column), rows.size
    both = Rows(
        {n: np.concatenate([x, line.columns[n]]) for n, x in rows.columns.items()},
        np.concatenate([rows.y, line.y]),
    )
    ground = scaled(both, seen) if scale else both
    return ground, seen, new, np.arange(count, count + LINE)


def frames(steps, of: int, rows: Rows, seen, new, places) -> list[dict]:
    """For some steps the curve, and the error on the learned and on the held-back rows.

    `steps` gives the number of a step and what the model says at all rows and places then.
    """
    classes, found = two_classes(rows.y), []
    for k in _shown(len(steps), of):
        at, p = steps[k]
        if np.isfinite(p).all():
            told = {"at": int(at), "line": p[places].tolist()}
            told |= {
                name: error_of(p[some], rows.y[some], classes)
                for name, some in (("seen", seen), ("new", new))
            }
            found.append(told)
    return found


def _shown(count: int, most: int) -> list[int]:
    """The first steps, where most happens, and then wider and wider apart, up to the last."""
    if count <= most:
        return list(range(count))
    every = np.unique(np.geomspace(1, count, 3 * most).round()).astype(int) - 1
    return every[np.linspace(0, every.size - 1, most).round().astype(int)].tolist()


def watch_own(model, algorithm, first, steps, batch, rows, cut, column, test, begun=0) -> dict:
    """The typed-in model on the first split, from the start with the number `begun`."""
    first = begin(first, 0, begun, test)
    ground, seen, new, places = watched(rows, cut, column, test.scaled)
    known, classes, found = ground.take(seen), two_classes(rows.y), []
    for step, (w, _whole) in enumerate(
        walks.moves(model, known, algorithm(), first, steps, batch, None)
    ):
        if not np.abs(w).max() < walks.FAR:
            break
        p = model.predict(ground, w)
        if classes:
            p = (p > border(p[seen], known.y)).astype(float)
        found.append((step, p))
    return {"word": "steps", "frames": frames(found, FRAMES, rows, seen, new, places)}


def watch_ready(name, given, rows, cut, column, seed) -> dict:
    """A ready model on a split, with the values it has used in the test."""
    ground, seen, new, places = watched(rows, cut, column, True)
    classes, x = two_classes(rows.y), np.column_stack(list(ground.columns.values()))
    shift, size = (0, 1) if classes else (rows.y[seen].mean(), rows.y[seen].std() or 1)
    word, steps = stages(name, given, classes, seed, x[seen], (rows.y[seen] - shift) / size, x)
    steps = [(at, p * size + shift) for at, p in steps]
    return {"word": word, "frames": frames(steps, FRAMES, rows, seen, new, places)}


def timed(work, *given) -> dict:
    began = time.perf_counter()
    return work(*given) | {"seconds": time.perf_counter() - began}


def judge(errors: list[list[float | None]], share: float) -> list[dict]:
    """The mean of every model, and how sure it is that it differs from the first one.

    `share` is the number of rows held back for one that is learned from.
    """
    from scipy.stats import t

    told, first, rivals = [], errors[0], max(1, len(errors) - 1)
    for k, one in enumerate(errors):
        good = np.array([e for e in one if e is not None])
        found = {
            "mean": float(good.mean()) if good.size else None,
            "spread": float(good.std(ddof=1)) if good.size > 1 else None,
            "failed": len(one) - good.size,
            "against": None,
        }
        told.append(found)
        pairs = [(a, b) for a, b in zip(one, first, strict=True) if None not in (a, b)]
        if not k or len(pairs) < max(3, len(one)):
            continue
        far = np.array([a - b for a, b in pairs])
        likely = t.ppf(1 - MISTAKES / rivals / 2, far.size - 1)
        wide = float(likely * np.sqrt(far.var(ddof=1) * (1 / far.size + share)))
        middle = float(far.mean())
        found["against"] = {
            "mean": middle,
            "low": middle - wide,
            "high": middle + wide,
            "wins": int((far > 0).sum()),
            "even": int((far == 0).sum()),
        }
    return told
