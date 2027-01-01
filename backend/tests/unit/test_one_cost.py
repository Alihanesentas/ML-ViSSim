"""One cost: a term for the data and differential equations, side by side."""

import numpy as np
import pytest

from algorithms import ALGORITHMS
from core.errors import InvalidInput
from services.playground import own_data, walks
from services.playground.own_model import Formulas, OwnModel

NET, SQUARED = "sum(i, 1, 4, v[i]*tanh(a[i]*t + b[i])) + c", "(p - y)^2 / 2"
LAW = (("p' = -k p", 2.0), ("p(0) = 2", 10.0))
TIME = own_data.Shape(columns=(("t", 0.0, 5.0, "even"),))


def rows(count=40, noise=0.1):
    return own_data.make("2 exp(-0.7 t)", 1, count, noise, 0, 3, 2, TIME)


def model_of(loss, equations=(), penalties=(0, 0), clip=0):
    formulas = Formulas(NET, loss, ("t",), *penalties, equations)
    return OwnModel(formulas, formulas.weights, {}, clip)


def start(model, seed=0):
    return np.random.default_rng(seed).normal(size=len(model.learned))


def test_the_cost_is_that_of_the_data_and_of_the_equations():
    seen, _ = rows()
    both = model_of(SQUARED, LAW, (0.01, 0.003))
    w = start(both)
    data, only = model_of(SQUARED), model_of("", LAW)
    beside = [w[both.learned.index(name)] for name in data.learned]
    penalty = 0.01 * np.abs(w).sum() + 0.003 * (w**2).sum()
    alone = data.calculate_cost(seen, beside) + only.calculate_cost(seen, w)
    assert both.calculate_cost(seen, w) == pytest.approx(alone + penalty, rel=1e-12)
    cost, parts = both.calculate_parts(seen, w)
    assert len(parts) == 3 and sum(parts) + penalty == pytest.approx(cost, rel=1e-12)
    assert parts[-1] == pytest.approx(data.calculate_cost(seen, beside), rel=1e-12)


def test_it_is_the_cost_that_one_can_type_as_a_single_formula():
    seen, _ = rows()
    both = model_of(SQUARED, LAW)
    typed = model_of(SQUARED + " + 2*(diff(p,t) + k*p)^2 + 10*(p(0) - 2)^2")
    w = start(both)
    same = [w[both.learned.index(name)] for name in typed.learned]
    assert both.calculate_cost(seen, w) == pytest.approx(typed.calculate_cost(seen, same))
    slope = dict(zip(both.learned, both.calculate_gradient_at_point(seen, w), strict=True))
    other = typed.calculate_gradient_at_point(seen, np.array(same))
    assert [slope[name] for name in typed.learned] == pytest.approx(other)


def test_slope_and_curvature_of_both_together():
    seen, _ = rows()
    model = model_of(SQUARED, LAW, (0, 0.003))
    w = start(model)
    steps = 1e-6 * np.eye(w.size)
    measured = (model.costs_at(seen, w + steps) - model.costs_at(seen, w - steps)) / 2e-6
    assert model.calculate_gradient_at_point(seen, w) == pytest.approx(measured, rel=1e-5)
    slope = model.calculate_gradient_at_point
    bend = np.array([(slope(seen, w + one) - slope(seen, w - one)) / 2e-6 for one in steps])
    assert model.calculate_hessian(seen, w) == pytest.approx(bend, rel=1e-4, abs=1e-3)
    each = model.pulls(seen, w)
    alone = model_of(SQUARED)
    beside = np.array([w[model.learned.index(name)] for name in alone.learned])
    own = np.linalg.norm(alone.calculate_gradient_at_point(seen, beside))
    assert len(each) == 3 and each[-1] == pytest.approx(own)


def test_the_equation_finds_a_number_that_the_data_alone_do_not_have():
    seen, new = rows(noise=0.02)
    model = model_of(SQUARED, LAW[:1])
    chosen = [("LBFGS", {"memory": 20})]
    found, *_ = walks.run(model, seen, new, chosen, 0.5 * start(model, 1), 600)
    k = found["path"][-1][model.learned.index("k")]
    assert k == pytest.approx(0.7, abs=0.03)
    assert len(found["parts"]) == len(found["pulls"]["each"]) == 2


@pytest.mark.parametrize(
    "text, spelled",
    [
        ("u'' + 4u = 0", "diff(diff(p, t), t) + 4p = 0"),
        ("du/dt = -k u", "diff(p, t) = -k p"),
        ("u_tt = -u", "diff(diff(p, t), t) = -p"),
        ("u(0) = 1", "at(p, t, 0) = 1"),
    ],
)
def test_an_equation_from_a_book_is_about_the_model(text, spelled):
    found = Formulas(NET, SQUARED, ("t",), equations=((text, 1.0),)).explain()
    assert found["texts"] == [spelled] and found["fits"]


@pytest.mark.parametrize(
    "text, says", [("y' = -y", "y stands for"), ("u_x = 1", "along x"), ("u' = v'", "u and v")]
)
def test_what_cannot_be_an_equation_of_the_model_is_said(text, says):
    with pytest.raises(InvalidInput, match=says):
        Formulas(NET, SQUARED, ("t",), equations=((text, 1.0),))


# ---- Training


def test_a_long_gradient_is_shortened_and_keeps_its_direction():
    seen, new = rows()
    w = start(model_of(SQUARED, LAW))
    sgd = [("GradientDescent", {"learning_rate": 0.01})]
    free, held = (
        walks.run(model_of(SQUARED, LAW, clip=clip), seen, new, sgd, w, 1)[0] for clip in (0, 0.5)
    )
    first, short = (np.subtract(one["path"][1], one["path"][0]) for one in (free, held))
    assert np.linalg.norm(short) == pytest.approx(0.01 * 0.5)
    assert short / np.linalg.norm(short) == pytest.approx(first / np.linalg.norm(first))
    # What the page shows is the true slope.
    assert held["slope"][0] == free["slope"][0]


def test_an_algorithm_without_a_learning_rate_needs_the_true_gradient():
    seen, new = rows()
    w = start(model_of(SQUARED))
    for name, settings in (("LBFGS", {}), ("Newton", {})):
        ends = [
            walks.run(model_of(SQUARED, clip=clip), seen, new, [(name, settings)], w, 5)[0]
            for clip in (0, 1e-3)
        ]
        assert np.array_equal(ends[0]["path"], ends[1]["path"])


def test_early_stopping_ends_after_so_many_steps_without_a_lower_cost():
    seen, new = rows()
    some, valid = seen.take(slice(0, 25)), seen.take(slice(25, 40))
    model = model_of(SQUARED)
    way = [("Adam", {"learning_rate": 0.2})]
    whole, *_ = walks.run(model, some, new, way, start(model), 300, valid=valid)
    found, *_ = walks.run(model, some, new, way, start(model), 300, valid=valid, patience=15)
    assert found["stop"] == "early" and len(found["valid"]) - 1 - np.argmin(found["valid"]) == 15
    assert found["valid"] == whole["valid"][: len(found["valid"])]
    # Without validation rows there is nothing to watch.
    alone, *_ = walks.run(model, seen, new, way, start(model), 50, patience=5)
    assert alone["stop"] == "steps"


def test_how_many_connections_a_weight_has():
    text = (
        "h[i] = tanh(sum(j, 1, 2, a[i, j]*x[j]) + b[i])\n"
        "g[k] = tanh(sum(i, 1, 5, w[k, i]*h[i]) + d[k])\nsum(k, 1, 3, v[k]*g[k]) + c"
    )
    found = Formulas(text, SQUARED, ("x1", "x2")).explain()["fans"]
    assert found["a1_1"] == (2, 5) and found["w2_3"] == (5, 3) and found["v1"] == (3, 1)
    assert found["b1"] == found["d2"] == found["c"] == (0, 0)


def test_every_algorithm_with_a_learning_rate_is_one_that_follows_the_gradient():
    assert walks.with_rate(ALGORITHMS.get("Adam")) and walks.with_rate(
        ALGORITHMS.get("AveragedSGD")
    )
    assert not walks.with_rate(ALGORITHMS.get("LBFGS"))
