"""Every algorithm is written twice. Both have to walk the same path."""

import inspect
from itertools import islice

import numpy as np
import pytest

from algorithms import ALGORITHMS
from recipes import RECIPES
from services import DataService
from services.surfaces.model_service import ModelService
from services.surfaces.simulation_service import walk

DATA = DataService().generate("curve", seed=1)
MODELS = ModelService()
SURFACES = ("curve_regression", "himmelblau", "rosenbrock")
ONLY_DATA = ("StochasticGradientDescent", "AveragedSGD")


def recipe_path(algorithm, model, data, start, steps):
    """The walk of the recipe, on the same surface as the app."""
    view = model.view(data)

    def cost(w):
        value = model.calculate_cost(data, w)
        return value if np.isfinite(value) else np.inf

    given = {
        "w": start,
        "cost": cost,
        "slope": lambda w: model.calculate_gradient_at_point(data, w),
        "bend": lambda w: model.calculate_hessian(data, w),
        "rate": lambda t: algorithm.rate(t - 1),
        "rows": lambda t: algorithm.rows(data, t - 1),
        "slope_of": lambda rows, w: model.calculate_gradient_at_point(data.take(rows), w),
        "center": np.array(view.center),
        "half": np.array(view.half),
        **algorithm.settings,
    }
    recipe = RECIPES[algorithm.name]
    wanted = inspect.signature(recipe).parameters
    with np.errstate(all="ignore"):
        return [start, *islice(recipe(**{name: given[name] for name in wanted}), steps)]


def test_every_algorithm_has_a_recipe():
    assert {a.name for a in ALGORITHMS} - {"OwnRule"} == set(RECIPES)


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("name", RECIPES)
def test_both_walk_the_same_path(name, surface):
    model, kind = MODELS.get(surface), ALGORITHMS.get(name)
    if not kind.works_with(model):
        pytest.skip("needs data")
    given = {"learning_rate": 0.002} if kind.follows_slope else {}
    algorithm = kind(given)
    start = np.array(model.view(DATA).start)
    path, _costs, _why = walk(model, algorithm, DATA, start, 60)
    found = recipe_path(algorithm, model, DATA, start, len(path) - 1)
    assert len(path) > 1
    assert np.array(found) == pytest.approx(np.array(path), rel=1e-7, abs=1e-7)
