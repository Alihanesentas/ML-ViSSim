"""What one weight alone does to the cost, against differences of costs worked out here."""

import numpy as np
import pytest

from app import create_app
from core.errors import InvalidInput
from services.playground import checks, own_data
from services.playground.own_model import Formulas, OwnModel

AT = np.array([0.6, -0.4, 0.9, 0.2])


@pytest.fixture(scope="module")
def task():
    seen, _new = own_data.make("sin(2 x1) + x2", 2, 100, 0.1, 0, 3, 0)
    formulas = Formulas("v * tanh(a*x1 + b*x2) + c", "(p - y)^2 / 2", tuple(seen.columns))
    return OwnModel(formulas, formulas.weights, {}), seen


def cost(task, w):
    model, seen = task
    named, x = dict(zip(model.learned, w, strict=True)), seen.columns
    said = named["v"] * np.tanh(named["a"] * x["x1"] + named["b"] * x["x2"]) + named["c"]
    return float(np.mean((said - seen.y) ** 2) / 2)


def test_slope_bend_and_changes_are_those_of_the_cost(task):
    model, seen = task
    told, h, here = checks.effects(model, seen, AT), 1e-4, cost(task, AT)
    assert told["weights"] == list(model.learned) and told["cost"] == pytest.approx(here)
    for k, one in enumerate(np.eye(len(AT))):
        up, down = cost(task, AT + h * one), cost(task, AT - h * one)
        assert told["slope"][k] == pytest.approx((up - down) / (2 * h), abs=1e-7)
        assert told["bend"][k] == pytest.approx((up - 2 * here + down) / h**2, abs=1e-5)
        moved = [cost(task, AT + part * AT[k] * one) - here for part in (-0.1, -0.01, 0.01, 0.1)]
        assert told["changes"][k] == pytest.approx(moved, abs=1e-12)


def test_a_cost_that_is_no_number_is_told_as_such():
    seen, _new = own_data.make("x", 1, 30, 0, 0, 3, 0)
    formulas = Formulas("w0 + w1*x", "log(w0) + (p - y)^2", tuple(seen.columns))
    model = OwnModel(formulas, formulas.weights, {})
    told = checks.effects(model, seen, np.array([-1.0, 2.0]))
    assert told["cost"] is None and told["changes"][0] == [None] * 4


def test_more_weights_than_anybody_reads_are_refused(task, monkeypatch):
    monkeypatch.setattr(checks, "MOST_MOVED", 3)
    with pytest.raises(InvalidInput, match="up to 3 weights"):
        checks.effects(*task, AT)


def test_the_page_can_ask_for_it():
    body = {
        "data": {"formula": "x1", "columns": [{"name": "x1"}], "rows": 20},
        "formula": "w0 + w1*x1",
        "loss": "(p - y)^2",
        "at": {"w0": 0.5, "w1": 1.0},
    }
    answer = create_app().test_client().post("/weight_effects", json=body)
    assert answer.status_code == 200, answer.get_json()
    assert answer.get_json()["weights"] == ["w0", "w1"]
