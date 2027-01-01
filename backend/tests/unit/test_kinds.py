"""The kind of a typed-in model, and the exact minimum of a cost that is a square."""

import numpy as np
import pytest

from services.playground import own_data, walks
from services.playground.kinds import exact, kind_of, loss_kind, same_as_linear
from services.playground.own_model import Formulas, OwnModel

SQUARED, LOGISTIC = "(p - y)^2 / 2", "softplus(p) - y*p"


def model_of(formula, loss=SQUARED, columns=("x",), fixed=None, **more):
    formulas, fixed = Formulas(formula, loss, columns, **more), fixed or {}
    return OwnModel(formulas, tuple(n for n in formulas.weights if n not in fixed), fixed)


@pytest.mark.parametrize(
    "formula, loss, name",
    [
        ("a*x + b", SQUARED, "Linear regression"),
        ("a*x + b", "3*(y - p)^2 + 1", "Linear regression"),
        ("(x - 1)*a + b*2", SQUARED, "Linear regression"),
        ("w1*x + w2*x^2 + b", SQUARED, "Polynomial regression, degree 2"),
        ("a*(x + 1)^3 + b", SQUARED, "Polynomial regression, degree 3"),
        ("a*sin(2*x) + b*exp(-x)", SQUARED, "Linear regression on fixed functions of the columns"),
        ("a + b*relu(x)", SQUARED, "Linear regression on fixed functions of the columns"),
        ("a*x + b", LOGISTIC, "Logistic regression"),
        ("a*x + b*x^2 + c", LOGISTIC, "Logistic regression, polynomial of degree 2"),
        ("a*x + b", "abs(p - y)", "Linear in its weights, linear"),
        ("a*sin(b*x)", SQUARED, "Nonlinear in b"),
        ("a + b*x + c*relu(x - d)", SQUARED, "Nonlinear in d"),
        ("a*b*x", SQUARED, "Nonlinear: products of weights"),
        ("sum(i, 1, 4, v[i]*tanh(a[i]*x + b[i])) + c", SQUARED, "Nonlinear in 8 of 13 weights"),
    ],
)
def test_the_name_comes_from_the_mathematics(formula, loss, name):
    assert kind_of(model_of(formula, loss), loss)["name"] == name


def test_what_is_not_sure_gets_no_name():
    # These are linear, but no rule here can see it, and no measurement speaks against it.
    for formula in ("log(exp(a))*x", "sqrt(a^2)*0 + log(exp(b))*x"):
        assert kind_of(model_of(formula), SQUARED) is None
    assert kind_of(model_of("(a - 1)^2", "", ()), "") is None


def test_a_weight_that_is_fixed_does_not_bend_the_model():
    assert kind_of(model_of("a*sin(b*x)", fixed={"b": 2.0}), SQUARED)["linear"]


def test_what_a_loss_is():
    formulas = Formulas("a*x", SQUARED, ("x",))
    assert loss_kind(formulas, "softplus(p) - y*p + 0.01*a^2") == "logistic"
    assert loss_kind(formulas, "abs(p - y)") == loss_kind(formulas, "(p - y)^4") == ""
    assert loss_kind(formulas, SQUARED + " + diff(p, x)^2") == ""


def test_when_a_ready_linear_regression_is_the_same_model():
    def same(formula, columns=("x1", "x2")):
        model = model_of(formula, columns=columns)
        return same_as_linear(model, kind_of(model, SQUARED), columns)

    assert same("w0 + w1*x1 + w2*x2") and same("a*(x1 + x2) + b*(x1 - x2) + c")
    assert not same("w1*x1 + w2*x2") and not same("w0 + w1*x1") and not same("a*x1*x2 + b")


# ---- The exact minimum


def rows(rule="1 + 2 x", features=1, noise=0.3):
    return own_data.make(rule, features, 60, noise, 0, 3, 0, own_data.Shape())[0]


def test_it_is_that_of_least_squares():
    seen = rows("1 + 2 x - x^2")
    found = exact(model_of("a + b*x + c*x^2"), seen)
    x = seen.columns["x"]
    there, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(x), x, x**2]), seen.y, rcond=None)
    assert list(found["weights"].values()) == pytest.approx(there, rel=1e-9) and found["unique"]


def test_penalties_and_equations_belong_to_it():
    seen = rows()
    model = model_of("a + b*x", l2=0.1, equations=(("p' = 1", 2.0),))
    found = exact(model, seen)
    w = np.array(list(found["weights"].values()))
    assert np.linalg.norm(model.calculate_gradient_at_point(seen, w)) < 1e-10
    nearby = w + 1e-3 * np.random.default_rng(0).normal(size=(50, 2))
    assert (model.costs_at(seen, nearby) > found["cost"]).all()


def test_an_algorithm_arrives_there():
    seen = rows()
    model = model_of("a + b*x")
    found, (walk, *_) = (
        exact(model, seen),
        walks.run(model, seen, seen, [("LBFGS", {})], np.zeros(2), 50),
    )
    assert walk["path"][-1] == pytest.approx(list(found["weights"].values()), rel=1e-5)


def test_where_there_is_none():
    seen = rows()
    for model in (
        model_of("a*sin(b*x)"),
        model_of("a + b*x", "abs(p - y)"),
        model_of("a + b*x", l1=0.1),
        model_of("a + b*x", LOGISTIC),
    ):
        assert exact(model, seen) is None
    # Two weights that do the same have no single best value, but a lowest cost.
    assert exact(model_of("a + b*x + c*x"), seen)["unique"] is False
