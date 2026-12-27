"""The ground that a step sees when it looks at a few rows only."""

from base64 import b64decode

import numpy as np
import pytest

from algorithms import ALGORITHMS
from services.data.data_service import DataService
from services.surfaces.batch_service import SIDE, batch_grounds
from services.surfaces.model_service import ModelService
from services.surfaces.simulation_service import SimulationService

DATA = DataService().get_data("default_data")


def made(model_name="linear_regression", first=0, count=5, **settings):
    model = ModelService().get(model_name)
    walker = ALGORITHMS.get("StochasticGradientDescent")(settings)
    answer = batch_grounds(model, walker, DATA, first, count)
    costs = np.frombuffer(b64decode(answer["costs"]), "<f4").reshape(-1, SIDE, SIDE)
    return model, walker, answer, costs


@pytest.mark.parametrize("model_name", ["linear_regression", "curve_regression", "neuron"])
def test_the_ground_is_the_cost_of_its_rows(model_name):
    model, _, answer, costs = made(model_name, first=11, batch_size=16)
    view = model.view(DATA)
    w0, w1 = (np.linspace(c - h, c + h, SIDE) for c, h in zip(view.center, view.half, strict=True))
    assert costs.shape == (5, SIDE, SIDE) and answer["first"] == 11
    for points, ground in zip(answer["points"], costs, strict=True):
        rows = [int(np.flatnonzero((DATA.x == a) & (DATA.y == b))[0]) for a, b in points]
        for i, j in ((0, 0), (3, 20), (24, 7)):
            here = np.array([w0[j], w1[i]])
            assert ground[i, j] == pytest.approx(
                model.calculate_cost(DATA.take(np.array(rows)), here), rel=1e-6
            )


def test_a_step_goes_down_the_ground_it_sees():
    """The rows of step k are those with which the walk takes its step from place k."""
    settings = {"learning_rate": 0.1, "batch_size": 1, "seed": 3}
    model, walker, answer, _ = made(count=100, **settings)
    found = SimulationService().run(model, walker, DATA, np.array([-3.0, -3.0]), 100)
    path = np.array([found["w0"], found["w1"]]).T
    for k, [(x, y)] in enumerate(answer["points"]):
        row = np.flatnonzero((DATA.x == x) & (DATA.y == y))[:1]
        slope = model.calculate_gradient_at_point(DATA.take(row), path[k])
        assert path[k + 1] == pytest.approx(path[k] - 0.1 * slope, rel=1e-9)


def test_all_batches_of_an_epoch_together_make_the_surface():
    model, _, _, costs = made(count=10, batch_size=300)
    view = model.view(DATA)
    w0, w1 = np.meshgrid(
        *(np.linspace(c - h, c + h, SIDE) for c, h in zip(view.center, view.half, strict=True))
    )
    assert DATA.size == 3000
    assert costs.mean(axis=0) == pytest.approx(model.cost_map(DATA, w0, w1), rel=1e-5)


def test_large_batches_name_no_rows():
    _, _, answer, costs = made(count=2, batch_size=100)
    assert answer["points"] == [[], []] and np.isfinite(costs).all()


def test_the_interface(client):
    body = {"model": "linear_regression", "data_id": "default_data", "count": 3}
    answer = client.post(
        "/batch_grounds", json=body | {"algorithm": "StochasticGradientDescent"}
    ).get_json()
    assert answer["side"] == SIDE and len(answer["points"]) == 3
    refused = client.post("/batch_grounds", json=body | {"algorithm": "GradientDescent"})
    assert refused.status_code == 400 and "every row" in refused.get_json()["error"]
