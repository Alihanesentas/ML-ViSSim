"""Models that a person types in, with any number of weights."""

import base64
import re
from pathlib import Path

import numpy as np
import pytest

from algorithms import ALGORITHMS
from app import WEB_CLIENT, create_app
from core.backward import value_and_slopes
from core.expressions import FUNCTIONS, Expression, variable
from services.playground import own_data
from services.playground.own_data import NOISES, NOTHING, Shape, from_table, make, read_table
from services.playground.own_model import Formulas, OwnModel
from services.playground.walks import walk

SQUARED = "(p - y)^2 / 2"
NET = "v1 * tanh(a1*x1 + b1*x2) + v2 * exp(-a2*x1^2) + max(c, x2) * abs(d) + x1^e / f"
BOWL = "(a - 1)^2 + 2 * (b + 2)^2 + 3 * (c - 3)^2 + a * b / 5"


def model_of(formula, loss, columns, fixed=None):
    formulas, fixed = Formulas(formula, loss, columns), fixed or {}
    return OwnModel(formulas, tuple(n for n in formulas.weights if n not in fixed), fixed)


def numbers(count, seed=0):
    return np.random.default_rng(seed).uniform(0.3, 1.4, count)


def rows_of(columns, count=40):
    rng = np.random.default_rng(3)
    return own_data.Rows({n: rng.uniform(0.2, 2, count) for n in columns}, rng.normal(size=count))


# ---- The slopes


@pytest.mark.parametrize("loss", [SQUARED, "softplus(p) - y*p + c^2 / 9", "sqrt(1 + (p-y)^2)"])
def test_slope_and_curvature_are_those_of_the_cost(loss):
    model, rows = model_of(NET, loss, ("x1", "x2")), rows_of(("x1", "x2"))
    w = numbers(len(model.learned))
    steps = 1e-6 * np.eye(w.size)
    slope = model.calculate_gradient_at_point(rows, w)
    measured = (model.costs_at(rows, w + steps) - model.costs_at(rows, w - steps)) / 2e-6
    assert slope == pytest.approx(measured, abs=1e-7)
    bend = model.calculate_hessian(rows, w)
    rise = [
        (
            model.calculate_gradient_at_point(rows, w + one)
            - model.calculate_gradient_at_point(rows, w - one)
        )
        / 2e-6
        for one in steps
    ]
    assert bend == pytest.approx(np.array(rise), abs=1e-6)
    assert bend == pytest.approx(bend.T)


@pytest.mark.parametrize("name", [*FUNCTIONS, "max", "min"])
def test_going_back_gives_what_going_along_gives(name):
    """Two different ways to the same slope."""
    inner = "a * b + 0.3" if name not in {"max", "min"} else "a * b, b - a / 3"
    formula = Expression(f"{name}({inner}) ^ 2 - b / a")
    a, b = 0.4, 0.7
    along = formula({"a": variable(a, 0), "b": variable(b, 1)})
    value, slopes = value_and_slopes(formula, {"a": a, "b": b}, ("a", "b"))
    assert value == pytest.approx(along.value)
    assert [slopes["a"], slopes["b"]] == pytest.approx([float(s) for s in along.slope])


# ---- Every algorithm with more than two weights


@pytest.mark.parametrize("name", [a.name for a in ALGORITHMS if a.any_count and not a.needs_data])
def test_every_algorithm_goes_down_with_three_weights(name):
    algorithm = ALGORITHMS.get(name)({})
    start = np.array([0.0, 0.0, 0.0])
    found = walk(model_of(BOWL, "", ()), NOTHING, NOTHING, algorithm, start, 400)
    assert found["path"].shape[1] == 3 and found["stop"] != "diverged"
    assert min(found["cost"]) < 0.6 * found["cost"][0]
    # No weight was forgotten.
    assert (np.ptp(found["path"], axis=0) > 0).all()


@pytest.mark.parametrize("name", ["BFGS", "LBFGS", "ConjugateGradient", "Newton", "TrustRegion"])
@pytest.mark.parametrize("count", [1, 3, 8])
def test_those_with_the_curvature_find_the_lowest_point(name, count):
    formula = " + ".join(f"{k + 1} * (w{k} - {k})^2" for k in range(count))
    model, start = model_of(formula, "", ()), np.full(count, 9.0)
    found = walk(model, NOTHING, NOTHING, ALGORITHMS.get(name)({}), start, 100)
    assert found["path"][-1] == pytest.approx(np.arange(count), abs=1e-6)
    assert found["stop"] == "flat"


def test_a_line_in_many_directions_is_the_one_of_least_squares():
    seen, new = make("1 + 2 x1 - 3 x2 + x4 / 2", 4, 200, 0.3, 0, 3, 0)
    model = model_of("w0 + w1*x1 + w2*x2 + w3*x3 + w4*x4", SQUARED, own_data.names_of(4))
    found = walk(model, seen, new, ALGORITHMS.get("LBFGS")({}), np.zeros(5), 100)
    table = np.column_stack([np.ones(seen.size), *seen.columns.values()])
    order = [model.learned.index(f"w{k}") for k in range(5)]
    exact = np.linalg.lstsq(table, seen.y, rcond=None)[0]
    assert found["path"][-1][order] == pytest.approx(exact, abs=1e-8)


def test_a_logistic_regression_is_the_one_of_scikit_learn():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3))
    y = (rng.random(300) < 1 / (1 + np.exp(-(x @ [1, -2, 0.5] + 0.3)))) * 1.0
    rows = own_data.Rows({f"x{k + 1}": x[:, k] for k in range(3)}, y)
    loss = "softplus(p) - y*p + (a^2 + b^2 + c^2) / 600"
    model = model_of("d + a*x1 + b*x2 + c*x3", loss, ("x1", "x2", "x3"))
    found = walk(model, rows, rows, ALGORITHMS.get("Newton")({}), np.zeros(4), 50)
    theirs = LogisticRegression(tol=1e-12, max_iter=1000).fit(x, y)
    ours = dict(zip(model.learned, found["path"][-1], strict=True))
    assert [ours[n] for n in "abc"] == pytest.approx(theirs.coef_[0], abs=1e-5)
    assert ours["d"] == pytest.approx(theirs.intercept_[0], abs=1e-5)


# ---- What was typed in


@pytest.mark.parametrize(
    ("formula", "loss", "why"),
    [
        ("w * x3", SQUARED, "no column x3"),
        ("w * x + y", SQUARED, "cannot use y or p"),
        ("x + 1", SQUARED, "no weight"),
        ("w * x", "y^2", "needs p"),
        ("sum(k, 1, 121, a[k])", "", "More than 120"),
        ("w * x", "", "without data there is none"),
        ("w * (x", SQUARED, "missing"),
        ("", SQUARED, "formula"),
    ],
)
def test_what_is_no_model_is_refused_with_a_reason(formula, loss, why):
    body = {"formula": formula, "loss": loss, "columns": ["x"]}
    answer = create_app().test_client().post("/read_model", json=body)
    assert answer.status_code == 400 and why in answer.get_json()["error"]


def ask(**more):
    body = {
        "formula": "a + b * x", "loss": SQUARED, "data": {"formula": "1 + 2 x"},
        "walkers": [{"algorithm": "Adam", "settings": {}}], "steps": 20,
    }  # fmt: skip
    return create_app().test_client().post("/run_playground", json=body | more)


@pytest.mark.parametrize(
    "wrong",
    [
        {"walkers": []},
        {"walkers": [{"algorithm": "Adam"}] * 5},
        {"walkers": [{"algorithm": "BruteForce"}]},
        {"walkers": [3]},
        {"steps": 0},
        {"fixed": ["a", "b"]},
        {"fixed": "a"},
        {"weights": {"a": "one"}},
        {"formula": "log(a) + b * x", "weights": {"a": -1}},
        {"data": {"formula": "log(x)"}},
        {"data": {"formula": "z"}},
        {"data": {"kind": "table", "content": "a,b\n1,2\n", "target": "b"}},
        {"loss": "", "formula": "a+b", "walkers": [{"algorithm": "StochasticGradientDescent"}]},
        {
            "steps": 2000,
            "data": {"formula": "x", "rows": 5000},
            "formula": "sum(k, 1, 40, a * sin(k * x))",
        },
    ],
)
def test_wrong_requests_are_explained(wrong):
    answer = ask(**wrong)
    assert answer.status_code == 400 and answer.get_json()["error"]


def test_the_same_request_gives_the_same_answer_and_a_kept_weight_stays():
    one, two = ask(weights={"a": 0.25}, fixed=["a"]), ask(weights={"a": 0.25}, fixed=["a"])
    assert one.data == two.data
    answer = one.get_json()
    assert answer["learned"] == ["b"] and answer["fixed"] == {"a": 0.25}
    assert answer["surface"] is None


def test_a_walk_that_runs_away_ends_and_leaves_a_picture():
    fast = {"algorithm": "GradientDescent", "settings": {"learning_rate": 50}}
    answer = ask(walkers=[fast, {"algorithm": "Adam"}], steps=300).get_json()
    assert answer["runs"][0]["stop"] == "diverged"
    assert answer["calm"] == 1 and max(answer["surface"]["w0"]) < 100
    alone = ask(walkers=[fast], steps=300).get_json()
    assert alone["calm"] is None and max(alone["surface"]["w0"]) < 1000


def test_the_cut_goes_through_the_end_of_the_first_walk():
    plane = "a + b*x1 + c*x2"
    answer = ask(formula=plane, data={"formula": "x1 - x2", "features": 2}, axes=["c", "a"])
    answer = answer.get_json()
    assert answer["axes"] == ["c", "a"]
    model, (seen, _) = model_of(plane, SQUARED, ("x1", "x2")), make("x1 - x2", 2, 200, 0.2, 0, 3, 0)
    values = answer["through"] | {
        "c": answer["surface"]["w0"][7],
        "a": answer["surface"]["w1"][30],
    }
    cost = model.calculate_cost(seen, np.array([values[n] for n in model.learned]))
    assert answer["surface"]["cost"][30][7] == pytest.approx(cost)


# ---- A table with many columns

TABLE = "Size (m2),rooms,city,p,price\n" + "\n".join(
    f"{40 + 7 * k},{1 + k % 4},town{k},{k % 3},{100 + 9 * k}" for k in range(30)
)


def test_every_column_with_numbers_gets_a_name_for_formulas():
    columns = read_table(TABLE + "\n,3,none,1,200")
    assert [name for name, _, _ in columns] == ["size_m2", "rooms", "c_p", "price"]
    assert [label for _, label, _ in columns][0] == "Size (m2)"
    assert len(columns[0][2]) == 30  # the row with the empty cell is left out


def test_the_rows_held_back_are_not_learned_from():
    seen, new = from_table(TABLE, "price", True, 0.2, 0)
    assert (seen.size, new.size) == (24, 6) and "price" not in seen.columns
    assert not set(seen.y) & set(new.y)
    # The scale is that of the rows to learn from.
    assert seen.columns["rooms"].mean() == pytest.approx(0, abs=1e-12)
    assert seen.columns["rooms"].std() == pytest.approx(1)
    assert abs(new.columns["rooms"].mean()) > 1e-6


def test_a_table_is_learned_from_end_to_end():
    data = {"kind": "table", "content": TABLE, "target": "price", "scaled": False}
    answer = ask(formula="a + b * size_m2", data=data, walkers=[{"algorithm": "BFGS"}], steps=60)
    run = answer.get_json()["runs"][0]
    assert run["good"] == {"kind": "explained", "value": pytest.approx(1)}


# ---- The page

EXAMPLES = (WEB_CLIENT / "js" / "playground" / "examples.js").read_text("utf-8")


def test_the_first_of_all_has_the_numbers_it_names():
    model = model_of("100*(b - a^2)^2 + (1 - a)^2 + 100*(c - b^2)^2 + (1 - b)^2"
                     " + 100*(d - c^2)^2 + (1 - c)^2", "", ())  # fmt: skip
    assert "the cost is 3.70" in EXAMPLES
    start = np.array([{"a": -1, "b": 1, "c": -1, "d": 1}[n] for n in model.learned], dtype=float)
    ends = [
        walk(model, NOTHING, NOTHING, ALGORITHMS.get(name)({}), start, 400)["cost"][-1]
        for name in ("BFGS", "Newton", "CMAES")
    ]
    assert min(ends) < 1e-12 and max(ends) == pytest.approx(3.7014, abs=1e-3)


def test_the_wave_has_another_valley_for_adam_alone():
    assert "Begin with c = 4: Adam stays in the wrong one, BFGS leaps" in EXAMPLES
    data = {"formula": "2 exp(-0.3 x) sin(2 x + 0.5)", "noise": 0.3}
    walkers = [{"algorithm": "Adam", "settings": {"learning_rate": 0.05}}, {"algorithm": "BFGS"}]
    wave, weights = "a * exp(-b * x) * sin(c * x + d)", {"a": 1, "b": 0.1, "c": 4, "d": 0}
    answer = ask(formula=wave, weights=weights, data=data, walkers=walkers, steps=300).get_json()
    adam, bfgs = (run["cost"][-1] for run in answer["runs"])
    assert adam > 3 * bfgs


def test_the_absolute_error_does_not_run_after_outliers():
    seen, new = make("1 + 2 x", 1, 200, 0.2, 0.1, 3, 0)
    off = {}
    for loss in ("abs(p - y)", SQUARED):
        model = model_of("a + b*x", loss, ("x",))
        path = walk(
            model, seen, new, ALGORITHMS.get("NelderMead")({}), np.array([-1.0, -1.0]), 200
        )["path"]
        off[loss] = np.abs(path[-1] - [1, 2]).max()
    assert off["abs(p - y)"] < 0.1 < off[SQUARED]


def test_the_examples_use_only_algorithms_that_there_are():
    names = set(re.findall(r'plain\("(\w+)"', EXAMPLES))
    assert names and all(ALGORITHMS.get(name).any_count for name in names)
    page = Path(WEB_CLIENT / "playground.html").read_text("utf-8")
    assert f"{sum(a.any_count for a in ALGORITHMS) - 1} algorithms" in page


# ---- More settings


@pytest.mark.parametrize("kind", NOISES)
def test_every_kind_of_noise_is_equally_strong(kind):
    noise = NOISES[kind](np.random.default_rng(0), 400_000)
    assert noise.mean() == pytest.approx(0, abs=0.01)
    assert noise.std() == pytest.approx(1, abs=0.05)


def test_noise_can_grow_and_the_middle_can_be_empty():
    seen, new = make("0 * x", 1, 4000, 1, 0, 2, 0, Shape(growth=1, gap=0.5))
    x, y = np.abs(seen.columns["x"]), seen.y
    assert 1 <= x.min() and x.max() <= 2
    assert y[x > 1.9].std() > 1.5 * y[x < 1.2].std()
    # What is asked later lies in the gap as well.
    assert np.abs(new.columns["x"]).min() < 0.1


@pytest.mark.parametrize("spacing", ["uniform", "normal", "even"])
@pytest.mark.parametrize("related", [0, 0.9])
def test_rows_stay_in_the_range_and_columns_can_be_alike(spacing, related):
    seen, _new = make("x1 + x2", 2, 3000, 0, 0, 5, 1, Shape(spacing=spacing, related=related))
    first, second = seen.columns["x1"], seen.columns["x2"]
    assert max(np.abs(first).max(), np.abs(second).max()) <= 5
    assert np.corrcoef(first, second)[0, 1] == pytest.approx(related, abs=0.06)
    if spacing == "even":
        assert np.diff(np.sort(first)) == pytest.approx(np.full(2999, 10 / 2999))


def test_a_penalty_gives_the_ridge_and_the_lasso_of_scikit_learn():
    from sklearn.linear_model import Lasso, Ridge

    seen, _new = make("2 x1 + 0.05 x2 - x3", 3, 200, 0.5, 0, 2, 0)
    table, names = np.column_stack([*seen.columns.values()]), ("x1", "x2", "x3")
    plane = "a*x1 + b*x2 + c*x3"
    ridge = Formulas(plane, SQUARED, names, l2=0.3)
    found = walk(
        OwnModel(ridge, ridge.weights, {}), seen, seen, ALGORITHMS.get("Newton")({}), np.ones(3), 20
    )
    theirs = Ridge(alpha=2 * 0.3 * 200, fit_intercept=False).fit(table, seen.y).coef_
    assert found["path"][-1] == pytest.approx(theirs, abs=1e-8)
    lasso = Formulas(plane, SQUARED, names, l1=0.4)
    model = OwnModel(lasso, lasso.weights, {})
    theirs = Lasso(alpha=0.4, fit_intercept=False, tol=1e-12).fit(table, seen.y).coef_
    # No other place around it is cheaper.
    around = theirs + 0.01 * np.random.default_rng(0).normal(size=(300, 3))
    assert model.costs_at(seen, around).min() >= model.calculate_cost(seen, theirs)


def test_a_step_can_see_a_few_rows_only():
    walkers = [{"algorithm": name, "settings": {}} for name in ("Adam", "LBFGS")]
    every, some = ask(walkers=walkers).get_json(), ask(walkers=walkers, batch=8).get_json()
    assert every["runs"][0]["cost"] != some["runs"][0]["cost"]
    # An algorithm that measures how steep the way is needs all of them.
    assert every["runs"][1]["cost"] == some["runs"][1]["cost"]
    assert some == ask(walkers=walkers, batch=8).get_json()


@pytest.mark.parametrize(
    "wrong",
    [{"l1": -1}, {"batch": 1.5}, {"data": {"formula": "x", "spacing": "odd"}},
     {"data": {"formula": "x", "gap": 1}}, {"data": {"formula": "x", "noise_kind": 3}}],
)  # fmt: skip
def test_settings_outside_their_range_are_refused(wrong):
    assert ask(**wrong).status_code == 400


# ---- Equations with conditions


def solved(**more):
    body = {
        "formula": "h[i] = tanh(a[i]*t + b[i])\nsum(i, 1, 8, v[i]*h[i]) + c",
        "equations": [
            {"text": "diff(diff(p, t), t) + k*diff(p, t) + s*p = 0", "weight": 1},
            {"text": "p = y", "weight": 20},
        ],
        "data": {
            "formula": "exp(-0.3 t)*(cos(1.9774 t) + 0.3/1.9774*sin(1.9774 t))",
            "rows": 150, "noise": 0.05, "columns": [{"name": "t", "low": 0, "high": 6}],
        },
        "weights": {
            name: 0.9 * np.sin(5 * k + 1) for k, name in enumerate(
                [f"{letter}{i}" for i in range(1, 9) for letter in "vab"] + ["c"]
            )
        } | {"k": 1, "s": 1},
        "walkers": [{"algorithm": "LBFGS", "settings": {"memory": 20}}], "steps": 700,
    }  # fmt: skip
    return create_app().test_client().post("/run_playground", json=body | more)


def test_the_friction_of_a_spring_is_found_from_noisy_measurements():
    answer = solved().get_json()
    end = np.frombuffer(base64.b64decode(answer["runs"][0]["path"]), "f4")[-27:]
    found = dict(zip(answer["learned"], end, strict=True))
    assert found["k"] == pytest.approx(0.6, abs=0.08)
    assert found["s"] == pytest.approx(4, abs=0.1)
    assert answer["runs"][0]["good"]["kind"] == "off"
    assert answer["runs"][0]["good"]["value"] < 0.05
    assert min(answer["seen"]["columns"]["t"]) >= 0 and max(answer["seen"]["columns"]["t"]) <= 6


def test_an_equation_can_do_without_a_known_solution():
    law = [{"text": "diff(p, t) = -p"}, {"text": "at(p, t, 0) = 1"}]
    data = {"formula": "", "columns": [{"name": "t", "low": 0, "high": 1}]}
    answer = solved(equations=law, data=data, steps=5).get_json()
    assert answer["truth"] is None and answer["runs"][0]["good"] is None


@pytest.mark.parametrize(
    "columns",
    [[{"name": "p"}], [{"name": "sin"}], [{"name": "1t"}], [{"name": "t"}, {"name": "t"}],
     [{"name": "t", "low": 2, "high": 1}], "t", [3]],
)  # fmt: skip
def test_columns_need_a_name_and_a_range(columns):
    assert solved(data={"formula": "1", "columns": columns}).status_code == 400
