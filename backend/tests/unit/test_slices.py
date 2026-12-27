"""The cost as curves along one number, and the loss of single rows."""

from base64 import b64decode

import numpy as np
import pytest

from app import create_app
from models.own_function import OwnFunction, Window
from services.data.data_service import DataService
from services.surfaces.model_service import ModelService
from services.surfaces.slice_service import MOST_ROWS, SIDE, slices

DATA = DataService()
LINE = DATA.get_data("default_data")
CLASSES = DATA.generate("classes", 200, 0.3, 0, 1)
PLACES = np.array([[0.4, -0.3], [-1.0, 2.0], [0.0, 0.0]])


def numbers(text, *shape):
    return np.frombuffer(b64decode(text), "<f4").reshape(shape)


def model_and_data(name, settings):
    model = ModelService().configure(name, settings)
    return model, CLASSES if model.task == "classification" else LINE


CASES = [
    ("linear_regression", {}),
    ("curve_regression", {"loss": "robust", "delta": 0.5, "penalty_l1": 0.2}),
    ("neuron", {"shift": 0.4, "offset": -0.2}),
    ("logistic_regression", {"weight": 3}),
]


@pytest.mark.parametrize(("name", "settings"), CASES)
def test_every_curve_goes_through_its_place_at_the_exact_cost(name, settings):
    model, data = model_and_data(name, settings)
    found = slices(model, data, PLACES)
    for key, moved in (("along0", 0), ("along1", 1)):
        axis = np.array(found[f"w{moved}"])
        costs = numbers(found[key], len(PLACES), axis.size)
        for place, curve in zip(PLACES, costs, strict=True):
            for k in (0, 17, axis.size - 1):
                here = place.copy()
                here[moved] = axis[k]
                assert curve[k] == pytest.approx(model.calculate_cost(data, here), rel=1e-6)


@pytest.mark.parametrize(("name", "settings"), CASES)
def test_the_losses_of_all_rows_make_the_cost(name, settings):
    model, data = model_and_data(name, settings)
    few = data.take(np.arange(100))
    found = slices(model, few, PLACES)["loss"]
    rows = numbers(found["rows"], len(PLACES), 2, 100)
    bare = model.variant(**{k: 1e-5 if name != "curve_regression" else 0 for k in ("penalty",)})
    if name == "curve_regression":
        bare = bare.variant(penalty_l1=0)
    for place, (_, losses) in zip(PLACES, rows, strict=True):
        assert losses.mean() == pytest.approx(bare.calculate_cost(few, place), rel=1e-4)


@pytest.mark.parametrize(("name", "settings"), CASES)
def test_rows_lie_on_the_curves(name, settings):
    model, data = model_and_data(name, settings)
    found = slices(model, data, PLACES)["loss"]
    values, losses = numbers(found["rows"], len(PLACES), 2, found["count"])[0]
    curves = np.array(found["curves"])
    assert curves.shape[1] == SIDE and found["count"] == min(data.size, MOST_ROWS)
    on = np.array([np.interp(values, found["x"], curve) for curve in curves])
    # Between two points of the curve a straight line is not exact, so this is a wide check.
    assert np.abs(on - losses).min(axis=0).max() < 0.02 * max(losses.max(), 1)


def test_weighted_classes_have_a_curve_each():
    model, data = model_and_data("logistic_regression", {"weight": 3})
    plain, heavy = slices(model, data, PLACES)["loss"]["curves"]
    assert heavy == pytest.approx([3 * value for value in plain])


def test_a_surface_without_data_has_no_rows():
    window = Window((-1, -1), (1, 1))
    bowl = OwnFunction("own", "w0^2 + 3 w1^2", "", {}, window)
    found = slices(bowl, LINE, np.array([[0.5, 0.0]]))
    assert found["loss"] is None
    assert numbers(found["along1"], SIDE)[0] == pytest.approx(3.25)
    assert numbers(found["along1"], SIDE)[SIDE // 2] == pytest.approx(0.25)


def test_an_own_loss_shows_its_rows():
    window = Window((-1, -1), (1, 1))
    model = OwnFunction("own", "w0 + w1 x", "abs(p - y)", {}, window)
    found = slices(model, LINE, np.array([[0.5, 0.2]]))["loss"]
    errors, losses = numbers(found["rows"], 2, found["count"])
    assert found["curves"] == []
    assert losses == pytest.approx(np.abs(errors), rel=1e-6)


@pytest.mark.parametrize("places", [None, [], [[0, 1]] * 51, [[0]], [[0, "a"]], [3]])
def test_wrong_places_are_refused(places):
    client = create_app().test_client()
    names = {"model": "linear_regression", "data_id": "default_data"}
    assert client.post("/slices", json={**names, "places": places}).status_code == 400
    assert client.post("/slices", json={**names, "places": [[1, 2]]}).status_code == 200
