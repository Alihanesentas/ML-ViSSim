"""The bowl that a step takes the ground for."""

import numpy as np
import pytest

from algorithms import ALGORITHMS
from services.data.data_service import DataService
from services.surfaces.model_service import ModelService
from services.surfaces.simulation_service import SimulationService

STARTS = {"rosenbrock": [-1.2, 1.0], "himmelblau": [0.5, -0.5], "curve_regression": [3.0, -2.0]}


def run(model_name, algorithm, steps=30, **settings):
    model, data = ModelService().get(model_name), DataService().get_data("default_data")
    walker = ALGORITHMS.get(algorithm)(settings)
    start = np.array(STARTS[model_name])
    return model, data, SimulationService().run(model, walker, data, start, steps)


@pytest.mark.parametrize("model_name", STARTS)
@pytest.mark.parametrize(
    ("algorithm", "settings", "part"),
    [
        ("GradientDescent", {"learning_rate": 0.002}, 1),
        ("RMSProp", {"learning_rate": 0.02}, 1),
        ("Newton", {}, 1),
        ("Newton", {"damping": 0.4}, 0.4),
    ],
)
def test_the_step_leads_to_the_bottom(model_name, algorithm, settings, part):
    """There the bowl is flat: slope + curvature · way = 0. A shorter step goes a part of it."""
    _, _, found = run(model_name, algorithm, **settings)
    checked = 0
    for k, bend in enumerate(found["bowl"][:-1]):
        if bend is None:
            continue
        aa, ab, bb = bend
        way = [(found[w][k + 1] - found[w][k]) / part for w in ("w0", "w1")]
        slope = [found["slope0"][k], found["slope1"][k]]
        size = np.hypot(*slope)
        # Next to the lowest point the numbers of the step are all rounding.
        if np.hypot(*way) < 1e-6:
            continue
        flat = [slope[0] + aa * way[0] + ab * way[1], slope[1] + ab * way[0] + bb * way[1]]
        assert np.hypot(*flat) < 1e-5 * size
        # A bowl, and not a saddle: it bends up in every direction.
        assert aa >= 0 and bb >= 0 and aa * bb - ab * ab >= -1e-9 * (aa + bb) ** 2
        checked += 1
    assert checked >= min(3, found["steps"])
    assert found["bowl"][-1] is None


def test_newton_knows_the_shape_of_a_perfect_bowl():
    """On a parabola the bowl is the surface itself, so one step is enough."""
    model, data, found = run("curve_regression", "Newton")
    aa, ab, bb = found["bowl"][0]
    assert [[aa, ab], [ab, bb]] == pytest.approx(
        model.calculate_hessian(data, np.array(STARTS["curve_regression"])), rel=1e-9
    )
    assert found["steps"] == 1


@pytest.mark.parametrize("algorithm", ["Momentum", "Nesterov", "Adam"])
def test_a_rolling_ball_has_no_bowl(algorithm):
    _, _, found = run("himmelblau", algorithm)
    assert set(found["bowl"]) == {None}


def test_without_a_rate_there_is_no_bowl():
    _, _, found = run("himmelblau", "GradientDescent", steps=2, learning_rate=0)
    assert set(found["bowl"]) == {None}


def test_the_numbers_in_the_example():
    """The text in the web client says that twice the rate lands higher than before."""
    model, data = ModelService().get("himmelblau"), DataService().get_data("default_data")
    for rate, higher in ((0.01, False), (0.02, True)):
        walker = ALGORITHMS.get("GradientDescent")({"learning_rate": rate})
        found = SimulationService().run(model, walker, data, np.array([4.6, 0.6]), 1)
        assert (found["cost"][1] > found["cost"][0]) is higher
