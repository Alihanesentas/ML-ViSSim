"""Models that have no cost surface to walk on, only one setting to try.

Every setting is judged by rows the model has not seen: the data is cut into parts, and each part
is predicted by a model that learned from the others.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from errors import InvalidInput, NotFound
from services.dataset import CLASSIFICATION, Dataset

PARTS = 5
FEWEST_ROWS = 20
# More rows make the search slow and change little about which setting is best.
MOST_ROWS = 2000
CURVE_POINTS = 200


@dataclass(frozen=True)
class Tunable:
    name: str
    label: str
    setting: str
    description: str
    values: tuple[int, ...]
    # Whether a larger value bends less to single points.
    larger_is_simpler: bool
    regressor: Callable
    classifier: Callable


TUNABLES = {
    tunable.name: tunable
    for tunable in (
        Tunable(
            "knn",
            "Nearest neighbours",
            "Neighbours",
            "Answers with the average of the nearest points.",
            (1, 2, 3, 4, 5, 7, 9, 12, 15, 20, 25, 30, 40, 50, 70, 100, 150),
            True,
            lambda k: KNeighborsRegressor(k),
            lambda k: KNeighborsClassifier(k),
        ),
        Tunable(
            "decision_tree",
            "Decision tree",
            "Depth",
            "Cuts the feature into pieces and gives every piece one answer.",
            tuple(range(1, 13)),
            False,
            lambda depth: DecisionTreeRegressor(max_depth=depth, random_state=0),
            lambda depth: DecisionTreeClassifier(max_depth=depth, random_state=0),
        ),
        Tunable(
            "random_forest",
            "Random forest",
            "Depth",
            "The average of 30 trees, each grown on a random part of the data.",
            tuple(range(1, 11)),
            False,
            lambda depth: RandomForestRegressor(30, max_depth=depth, random_state=0),
            lambda depth: RandomForestClassifier(30, max_depth=depth, random_state=0),
        ),
    )
}


def describe_tunable(tunable: Tunable) -> dict:
    return {
        "name": tunable.name,
        "label": tunable.label,
        "setting": tunable.setting,
        "description": tunable.description,
    }


def search_settings(name: str, data: Dataset) -> dict:
    """The error of every setting, on the rows it learned from and on rows it has not seen."""
    if name not in TUNABLES:
        raise NotFound(f"Unknown model {name!r}")
    if data.size < FEWEST_ROWS:
        raise InvalidInput(f"This search needs at least {FEWEST_ROWS} rows")
    tunable = TUNABLES[name]
    classes = data.task == CLASSIFICATION
    build = tunable.classifier if classes else tunable.regressor
    order = np.random.default_rng(0).permutation(data.size)[:MOST_ROWS]
    x, y = data.x[order, None], data.y[order]
    parts = np.arange(y.size) % PARTS
    smallest = y.size - np.bincount(parts).max()
    values = [v for v in tunable.values if name != "knn" or v <= smallest]
    axis = np.linspace(x.min(), x.max(), CURVE_POINTS)

    seen, unseen, spread, curves = [], [], [], []
    for value in values:
        wrong = np.empty(y.size)
        learned = []
        for part in range(PARTS):
            out = parts == part
            model = build(value).fit(x[~out], y[~out])
            wrong[out] = _errors(model.predict(x[out]), y[out], classes)
            learned.append(_errors(model.predict(x[~out]), y[~out], classes).mean())
        seen.append(float(np.mean(learned)))
        unseen.append(float(wrong.mean()))
        spread.append(float(wrong.std(ddof=1) / np.sqrt(y.size)))
        whole = build(value).fit(x, y)
        curves.append(_curve(whole, axis[:, None], classes).tolist())

    best = int(np.argmin(unseen))
    # Settings this close to the best one cannot be told apart by this data. The simplest is safest.
    near = [i for i, error in enumerate(unseen) if error <= unseen[best] + spread[best]]
    simplest = max(near) if tunable.larger_is_simpler else min(near)
    return {
        "values": values,
        "error_seen": seen,
        "error_unseen": unseen,
        "standard_error": spread,
        "best": best,
        "simplest": simplest,
        "rows": int(y.size),
        "x": axis.tolist(),
        "curves": curves,
    }


def _errors(answer: np.ndarray, y: np.ndarray, classes: bool) -> np.ndarray:
    return (answer != y).astype(float) if classes else (answer - y) ** 2


def _curve(model, x: np.ndarray, classes: bool) -> np.ndarray:
    """The answer over the feature. With two classes that is the chance of the second one."""
    if not classes:
        return model.predict(x)
    chances = model.predict_proba(x)
    # A sample of the rows may hold only one of the two classes.
    second = np.flatnonzero(model.classes_ == 1)
    return chances[:, second[0]] if second.size else np.zeros(len(x))
