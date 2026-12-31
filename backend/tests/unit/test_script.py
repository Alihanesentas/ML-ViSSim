"""The language of the playground: sums, indices, cases, slopes and integrals."""

import numpy as np
import pytest
from scipy.integrate import quad

from algorithms import ALGORITHMS
from core.errors import InvalidInput
from core.graph import CALLS, OFTEN, Program
from core.script import Script
from services.playground.own_data import Rows, make
from services.playground.own_model import Formulas, OwnModel
from services.playground.walks import walk

X = np.linspace(-1.5, 2, 9)


def result(text, columns=("x",), **values):
    script = Script(text, columns)
    with np.errstate(over="ignore"):
        return Program(script.graph, script.end)({"x": X, **values})


@pytest.mark.parametrize(
    ("text", "wanted"),
    [
        ("sum(i, 1, 4, i * x^i)", X + 2 * X**2 + 3 * X**3 + 4 * X**4),
        ("prod(k, 1, 5, k) * x", 120 * X),
        ("sum(i, 1, 0, x) + x", X),
        ("sum(i, 1, 2, sum(j, i, 3, i * j)) + x", 17 - 1 + X),
        ("if(x > 0, x, -x)", np.abs(X)),
        ("if(x <= 0.5, 1, if(x < 1, 2, 3))", np.where(X <= 0.5, 1, np.where(X < 1, 2, 3))),
        ("f(u) = u^2 + 1\nf(f(x))", (X**2 + 1) ** 2 + 1),
        ("h[i] = x + i\nh[1] * h[3]", (X + 1) * (X + 3)),
        ("s = x + 1; p = s^2", (X + 1) ** 2),
        ("diff(x^3 * sin(x), x)", 3 * X**2 * np.sin(X) + X**3 * np.cos(X)),
        ("diff(diff(exp(-x^2), x), x)", (4 * X**2 - 2) * np.exp(-(X**2))),
        ("f(u) = diff(u^3, u)\nf(2x)", 12 * X**2),
        ("int(t, 0, x, 3 t^2)", X**3),
        ("x^0", np.ones(9)),
        ("at(x^2 + 1, x, 3)", np.full(9, 10)),
        ("at(diff(x^3, x), x, 2) * x", 12 * X),
    ],
)
def test_what_a_formula_means(text, wanted):
    assert np.broadcast_to(result(text), 9) == pytest.approx(np.asarray(wanted, float), abs=1e-9)


def test_an_integral_is_the_one_of_scipy():
    ours = result("int(t, 0, x, exp(-t^2) * cos(3t))")
    theirs = [quad(lambda t: np.exp(-(t**2)) * np.cos(3 * t), 0, x)[0] for x in X]
    assert ours == pytest.approx(theirs, abs=1e-9)


def test_indices_make_weights_and_the_same_name_is_the_same_weight():
    script = Script(
        "sum(i, 1, 2, sum(j, 1, 2, w[i, j]*x[j])) + w[1, 1] + a1[2] + a[12]", ("u", "v")
    )
    names = {*Program(script.graph, script.end).names} - {"u", "v"}
    assert names == {"w1_1", "w1_2", "w2_1", "w2_2", "a1_2", "a12"}


@pytest.mark.parametrize("name", CALLS)
def test_every_slope_is_exact_in_all_three_ways(name):
    """The slope as a formula, the slope by going back, and the measured one."""
    at = np.array([0.31, 0.64])
    formula, slope = Script(f"{name}(x)", ("x",)), Script(f"diff({name}(x), x)", ("x",))
    function = Program(formula.graph, formula.end)
    measured = (function({"x": at + 1e-6}) - function({"x": at - 1e-6})) / 2e-6
    _value, back = function.value_and_slopes({"x": at}, {"x"})
    there = np.broadcast_to(Program(slope.graph, slope.end)({"x": at}), 2)
    assert there == pytest.approx(measured, abs=1e-8)
    assert back["x"] == pytest.approx(measured, abs=1e-8)


RICH = (
    "h[i] = tanh(a[i] * x + b[i])\nsum(i, 1, 2, c[i] * h[i]) + int(t, 0, x, d^t) / x^e2 + max(r, x)"
)
BENT = "if(x > 1, k * x^2, k^2 / x) + asin(q / 2) * cosh(q * x) - gauss(x / s) + abs(x - s)^k"


@pytest.mark.parametrize("formula", [RICH, BENT])
@pytest.mark.parametrize("loss", ["(p - y)^2 / 2", "(diff(p, x) + p * y)^2 + (p(1) - 1)^2"])
def test_slopes_and_curvature_of_whole_models_are_exact(formula, loss):
    rng = np.random.default_rng(1)
    rows = Rows({"x": rng.uniform(0.3, 2, 30)}, rng.normal(size=30))
    formulas = Formulas(formula, loss, ("x",))
    model, w = (
        OwnModel(formulas, formulas.weights, {}),
        rng.uniform(0.4, 1.2, len(formulas.weights)),
    )
    steps, slope = 1e-6 * np.eye(w.size), model.calculate_gradient_at_point
    measured = (model.costs_at(rows, w + steps) - model.costs_at(rows, w - steps)) / 2e-6
    assert slope(rows, w) == pytest.approx(measured, rel=1e-6, abs=1e-6)
    rise = np.array([(slope(rows, w + s) - slope(rows, w - s)) / 2e-6 for s in steps])
    assert model.calculate_hessian(rows, w) == pytest.approx(rise, rel=1e-5, abs=1e-5)


def test_a_differential_equation_is_solved():
    """The slope of p is −p, and p(0) is 1. Nobody tells the model that this is e to the −x."""
    formulas = Formulas("sum(k, 0, 8, a[k] * x^k)", "(diff(p, x) + p)^2 + (p(0) - 1)^2", ("x",))
    rows, _new = make("0", 1, 200, 0, 0, 1, 0)
    model = OwnModel(formulas, formulas.weights, {})
    found = walk(model, rows, rows, ALGORITHMS.get("Newton")({}), np.zeros(9), 20)
    x = rows.columns["x"]
    assert model.predict(rows, found["path"][-1]) == pytest.approx(np.exp(-x), abs=1e-5)


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("a = a + 1\na", "uses itself"),
        ("h[i] = x\nh", "needs something behind it"),
        ("f(u) = u\nf(x, x)", "takes 1 values"),
        ("sum(i, 1, x, x)", "Whole numbers"),
        ("sum(i, 1, 999, x)", "at most 200"),
        ("sum(i, 1, 200, sum(j, 1, 200, sin(i * j * x)))", "more than 6000 steps"),
        ("sum(3, 1, 2, x)", "letter that counts"),
        ("x[4]", "no column x[4]"),
        ("x + 1\nx", "Give 'x + 1' a name"),
        ("sin = x\nsin", "already has a meaning"),
        ("a = 1\na = 2\na", "Two lines"),
        ("q = x", "begin with p ="),
        ("if(x, 1, 2)", "needs a comparison"),
        ("diff(x, x + 1)", "is missing"),
        ("diff(x^2, 3)", "needs a name"),
        ("at(x^2, 3, 1)", "needs a name"),
        ("(" * 3000 + "x", "brackets"),
        ("x" * 5000, "longer"),
        ("", "empty"),
    ],
)
def test_what_makes_no_sense_is_refused_with_a_reason(text, why):
    with pytest.raises(InvalidInput) as refused:
        Script(text, ("x",))
    assert why in str(refused.value)


def test_huge_powers_do_not_stop_the_reading():
    assert np.isinf(result("x + 9^9^9")).all()


# ---- Equations

SPRING = ("diff(diff(p, t), t) + 0.6*diff(p, t) + 4*p = 0", 1), ("at(p, t, 0) = 1", 10)


def test_an_equation_costs_the_square_of_what_its_sides_differ():
    formulas = Formulas("a * t^2", "", ("t",), equations=(("diff(p, t) = 3", 2), ("p", 0.5)))
    rows = Rows({"t": X}, np.zeros(9))
    model, a = OwnModel(formulas, ("a",), {}), 0.7
    wanted = 2 * (2 * a * X - 3) ** 2 + 0.5 * (a * X**2) ** 2
    assert model.calculate_cost(rows, [a]) == pytest.approx(wanted.mean())
    each = [np.mean(one({"a": a, "t": X})) for one in formulas.equations]
    assert each == pytest.approx([((2 * a * X - 3) ** 2).mean(), ((a * X**2) ** 2).mean()])


def test_slopes_and_curvature_of_equations_are_exact():
    net = "h[i] = tanh(a[i]*t + b[i])\nsum(i, 1, 3, v[i]*h[i]) + c"
    formulas = Formulas(net, "", ("t",), equations=SPRING)
    rows = Rows({"t": np.linspace(0, 3, 20)}, np.zeros(20))
    model, w = OwnModel(formulas, formulas.weights, {}), np.linspace(-0.8, 0.9, 10)
    steps, slope = 1e-6 * np.eye(w.size), model.calculate_gradient_at_point
    measured = (model.costs_at(rows, w + steps) - model.costs_at(rows, w - steps)) / 2e-6
    assert slope(rows, w) == pytest.approx(measured, rel=1e-5, abs=1e-5)
    rise = np.array([(slope(rows, w + s) - slope(rows, w - s)) / 2e-6 for s in steps])
    assert model.calculate_hessian(rows, w) == pytest.approx(rise, rel=1e-4, abs=1e-4)


@pytest.mark.parametrize(
    ("text", "why"),
    [("p = 1 = 2", "more than one ="), ("diff(p, u) = ", "empty"), ("t = 1", "needs p"),
     ("diff(p, t = 1", "equation 1")],
)  # fmt: skip
def test_what_is_no_equation_is_refused(text, why):
    with pytest.raises(InvalidInput) as refused:
        Formulas("a * t", "", ("t",), equations=((text, 1),))
    assert why in str(refused.value)


@pytest.mark.parametrize(
    "formula",
    [
        "w0*tanh(w1*x + w2)^2 + max(w0, x) - min(x^3, w1)/(1 + w2^2)",
        "if(x > w0, w1*x, abs(w2)^x)",
        "w0^2 + w1^0 + sqrt(x^2 + 1)*w2 + gauss(w0*x) + softplus(w1)*relu(x)*sigmoid(w2 x)",
        "w0^x + x^(0 - 2) + w1^1e999",
        "w0",
    ],
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_program_written_out_gives_the_same_digits(formula):
    script = Script(formula, ("x",))
    often, once = (Program(script.graph, script.end) for _ in range(2))
    draws = np.random.default_rng(1)
    for turn in range(OFTEN + 6):
        values = {"x": draws.normal(size=5), "w0": 0.7 + turn, "w1": -0.4, "w2": np.float64(1.3)}
        wanted = {"w0", "w1", "w2"} if turn % 2 else {"x", "w1"}
        once._asked = 0  # so this one always goes through the list
        for mine, expected in (
            (often(values), once(values)),
            (often.value_and_slopes(values, wanted), once.value_and_slopes(values, wanted)),
        ):
            np.testing.assert_equal(mine, expected)
    assert often._written and not once._written
