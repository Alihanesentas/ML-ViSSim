"""Walks that take their steps together have to go where single walks go."""

import numpy as np
import pytest

from algorithms import ALGORITHMS
from services.data.data_service import DataService
from services.surfaces.crowd import can_walk_together, walk_together
from services.surfaces.model_service import ModelService
from services.surfaces.simulation_service import walk

DATA = {"curve_regression": "curve", "logistic_regression": "classes", "neuron": "wave"}
# RMSProp is left out: it divides by the slope, so at the lowest point it turns rounding into steps.
TOGETHER = ["GradientDescent", "Momentum", "Nesterov", "Adam"]


def both(model_name, algorithm, settings, steps=150, walks=20):
    service, model = DataService(), ModelService().get(model_name)
    data = service.get_data("default_data")
    if model_name in DATA:
        data = service.generate(DATA[model_name], 100, 0.3, 0, 1)
    view = model.view(data)
    rate = settings.get("learning_rate", 1) * (model.suggested_rate(data) or 0.05)
    chosen = ALGORITHMS.get(algorithm)(settings | {"learning_rate": rate})
    random = np.random.default_rng(3).uniform(-1, 1, (walks, 2))
    starts = np.array(view.center) + np.array(view.half) * random
    close = 1e-3 * model.cost_scale(data)
    assert can_walk_together(model, chosen, data)
    alone = [walk(model, chosen, data, start, steps, None, close) for start in starts]
    return alone, walk_together(model, chosen, data, starts, steps, close)


@pytest.mark.parametrize("algorithm", TOGETHER)
@pytest.mark.parametrize(
    "model",
    [
        "linear_regression",
        "curve_regression",
        "logistic_regression",
        "neuron",
        "rosenbrock",
        "himmelblau",
        "styblinski_tang",
    ],
)
def test_many_walks_go_where_single_ones_go(model, algorithm):
    for (path, _costs, end), (places, why) in zip(*both(model, algorithm, {}), strict=True):
        assert why == end
        assert places == pytest.approx(np.array(path), rel=1e-6, abs=1e-9)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_walk_that_flies_away_ends_alone():
    alone, together = both("himmelblau", "GradientDescent", {"learning_rate": 4})
    ends = [end for _path, _costs, end in alone]
    assert "diverged" in ends and set(ends) != {"diverged"}
    assert [why for _places, why in together] == ends
    assert [len(p) for p, _why in together] == [len(path) for path, _costs, _end in alone]


def test_an_algorithm_that_asks_for_more_walks_alone():
    model, data = ModelService().get("himmelblau"), DataService().get_data("default_data")
    assert not can_walk_together(model, ALGORITHMS.get("Newton")({}), data)
    own_pace = ALGORITHMS.get("StochasticGradientDescent")({})
    assert not can_walk_together(ModelService().get("linear_regression"), own_pace, data)
