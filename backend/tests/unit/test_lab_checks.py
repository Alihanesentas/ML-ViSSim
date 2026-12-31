"""The checks somebody can ask for in the lab."""

import numpy as np
import pytest

from algorithms import ALGORITHMS
from core.errors import InvalidInput
from services.playground import checks, own_data
from services.playground.own_model import Formulas, OwnModel
from services.playground.walks import walk


def model_of(formula, loss="(p - y)^2 / 2", rule="1 + 2 x1 - x2", **more):
    seen, new = own_data.make(rule, 2, 80, 0.1, 0, 3, 0)
    formulas = Formulas(formula, loss, tuple(seen.columns), **more)
    return OwnModel(formulas, formulas.weights, {}), seen, new


def test_the_slope_agrees_and_a_wrong_one_does_not(monkeypatch):
    model, seen, _new = model_of("v * tanh(a*x1 + b*x2) + c", "log(cosh(p - y)) + 0.1*abs(v)")
    at = np.array([0.7, -0.3, 1.1, 0.2])
    found = checks.slope(model, seen, at)
    assert found["weights"] == 4 and found["without"] == 0
    assert found["off"] < 1e-8 * max(1, found["size"])
    right = model.calculate_gradient_at_point
    broken = np.array([0, 0, 1e-3, 0])
    monkeypatch.setattr(model, "calculate_gradient_at_point", lambda d, w: right(d, w) + broken)
    found = checks.slope(model, seen, at)
    assert found["off"] == pytest.approx(1e-3, rel=1e-3) and found["worst"] == model.learned[2]


def test_other_starts_agree_for_a_plane_and_not_for_two_valleys():
    model, seen, new = model_of("w0 + w1*x1 + w2*x2")
    algorithm = ALGORITHMS.get("LBFGS")
    end = walk(model, seen, new, algorithm({}), np.zeros(3), 50)["path"][-1]
    found = checks.starts(model, seen, new, lambda: algorithm({}), np.zeros(3), end, 50, 0)
    assert max(one["off"] for one in found["others"]) < 1e-6
    model, seen, new = model_of("sin(a*x1) + sin(b*x2)", rule="sin(4 x1) + sin(3 x2)")
    end = np.array([4.0, 3.0])
    found = checks.starts(model, seen, new, lambda: algorithm({}), np.ones(2), end, 50, 0)
    assert max(one["off"] for one in found["others"]) > 0.1


def test_the_curvature_is_that_of_the_least_squares():
    model, seen, _new = model_of("w0 + w1*x1 + w2*x2")
    order = [model.learned.index(name) for name in ("w0", "w1", "w2")]
    table = np.column_stack([np.ones(seen.size), *seen.columns.values()])
    exact = np.zeros((3, 3))
    exact[np.ix_(order, order)] = table.T @ table / seen.size
    ways = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 2)))[0].T
    found = checks.bend(model, seen, np.zeros(3), ways.tolist())
    assert found["values"] == pytest.approx(sorted(np.linalg.eigvalsh(exact), reverse=True))
    inner = ways @ exact @ ways.T
    values, turned = np.array(found["plane"]["values"]), np.array(found["plane"]["ways"])
    assert turned.T @ np.diag(values) @ turned == pytest.approx(inner)
    with pytest.raises(InvalidInput):
        checks.bend(model, seen, np.zeros(3), [[1, 0]])


def test_every_start_knows_its_valley():
    model, seen, _new = model_of("w^4 / 4 - w^2 / 2 + v + 0*x1", loss="p", rule="x1")
    algorithm = ALGORITHMS.get("GradientDescent")
    model, seen, _new = model_of("a^2 * x1", rule="4 x1")
    places = np.array([[-3.0], [-0.5], [0.5], [3.0]])
    ends = checks.arrivals(model, seen, lambda: algorithm({"learning_rate": 0.02}), places, 400, 0)
    # a = 2 and a = -2 are the same model, so all of them end at the same answer.
    marks = np.array([one["mark"] for one in ends])
    assert marks == pytest.approx(np.tile(marks[0], (4, 1)), abs=1e-6)
    model, seen, _new = model_of("sin(a*x1)", rule="sin(2 x1)")
    lbfgs = ALGORITHMS.get("LBFGS")
    ends = checks.arrivals(model, seen, lambda: lbfgs({}), np.array([[1.9], [6.0]]), 60, 0)
    assert abs(ends[0]["mark"][0] - ends[1]["mark"][0]) > 1e-3 or ends[0]["cost"] < ends[1]["cost"]


def test_every_term_of_a_cost_has_its_own_pull():
    model, seen, _new = model_of("a*x1 + b", loss="(p - y)^2 + 0.5*a^2", rule="3 x1")
    w = np.array([1.5, 0.5])
    x, off = seen.columns["x1"], w[0] * seen.columns["x1"] + w[1] - seen.y
    first = np.hypot(np.mean(2 * off * x), np.mean(2 * off))
    assert np.array(checks.pulls(model, seen, w[None])) == pytest.approx(
        np.array([[first], [1.5]]), rel=1e-9
    )
