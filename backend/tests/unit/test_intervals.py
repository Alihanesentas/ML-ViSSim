"""The interval of a prediction holds new rows as often as it says, also if the model is wrong."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from algorithms import ALGORITHMS
from core.errors import InvalidInput
from services.playground import intervals, own_data
from services.playground.own_data import Rows
from services.playground.own_model import Formulas, OwnModel

LEVEL, ROWS, NEW = 0.9, 60, 200


def model_of(formula):
    formulas = Formulas(formula, "(p - y)^2 / 2", ("x",))
    return OwnModel(formulas, formulas.weights, {})


def learning(model, steps=25):
    return (lambda: ALGORITHMS.get("LBFGS")({})), np.full(len(model.learned), 0.3), steps, 0


def drawn(rng, count, noise, true):
    x = rng.uniform(-2, 2, count)
    return Rows({"x": x}, true(x) + noise(rng, x))


def normal(rng, x):
    return rng.normal(0, 0.5, x.size)


def heavy(rng, x):
    """Much wider on the right, with long tails: nothing that a formula expects."""
    return 0.2 * (1.2 + x / 2) * rng.standard_t(2.5, x.size)


def share(make, noise, true, tables):
    """How many of the new rows lie inside, over many tables."""
    inside = 0
    for k in range(tables):
        rng = np.random.default_rng(k)
        band = make(drawn(rng, ROWS, noise, true))
        inside += intervals.covered(band, drawn(rng, NEW, noise, true))["inside"]
    return inside / (tables * NEW)


def line(x):
    return 1 + 2 * x


@pytest.mark.parametrize(
    ("formula", "noise", "true"),
    [
        ("a + b*x", normal, line),
        ("a + b*x", heavy, line),
        # A line through a sine is a poor model. The interval is wide, and it holds all the same.
        ("a + b*x", normal, lambda x: 3 * np.sin(2 * x)),
        ("a*tanh(b*x) + c", normal, lambda x: 2 * np.tanh(x)),
    ],
    ids=["right", "heavy tails", "wrong model", "nonlinear"],
)
def test_the_cross_validated_interval_keeps_its_word(formula, noise, true):
    model = model_of(formula)
    found = share(
        lambda rows: intervals.cross(model, learning(model), rows, LEVEL), noise, true, 40
    )
    assert 0.875 < found < 0.95


def test_the_formula_is_exact_for_the_right_model_with_normal_noise():
    model = model_of("a + b*x + c*x^2")
    found = share(lambda rows: intervals.exact(model, rows, LEVEL), normal, line, 400)
    assert found == pytest.approx(LEVEL, abs=0.008)


def test_the_formula_promises_too_much_where_the_noise_is_not_even():
    """That is why the other way is the usual one: on the right this one is too narrow."""
    model, right = model_of("a + b*x"), [0, 0]
    for k in range(60):
        rng = np.random.default_rng(k)
        rows, new = (drawn(rng, count, heavy, line) for count in (ROWS, NEW))
        there = new.take(new.columns["x"] > 1.5)
        told = intervals.covered(intervals.exact(model, rows, LEVEL), there)
        right = [right[0] + told["inside"], right[1] + told["rows"]]
    assert right[0] / right[1] < 0.87


def test_the_formula_agrees_with_a_textbook_calculation():
    rng, model = np.random.default_rng(3), model_of("a + b*x")
    rows = drawn(rng, 20, normal, line)
    x, y, at = rows.columns["x"], rows.y, 1.7
    fit = LinearRegression().fit(x[:, None], y)
    s = np.sqrt(((y - fit.predict(x[:, None])) ** 2).sum() / 18)
    half = 1.734064 * s * np.sqrt(1 + 1 / 20 + (at - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    low, high = intervals.exact(model, rows, 0.9).around({"x": np.array([at])})
    middle = fit.predict([[at]])[0]
    assert (low[0], high[0]) == (pytest.approx(middle - half), pytest.approx(middle + half))


def test_a_higher_level_is_wider_and_few_rows_cannot_promise_much():
    model, rows = model_of("a + b*x"), drawn(np.random.default_rng(0), 40, normal, line)
    wide = [
        intervals.covered(intervals.cross(model, learning(model), rows, level), rows)["width"]
        for level in (0.5, 0.8, 0.95)
    ]
    assert wide == sorted(wide) and wide[0] < wide[2]
    with pytest.raises(InvalidInput, match="at least 100 rows"):
        intervals.cross(model, learning(model), rows, 0.99)


def test_honest_chances_come_true_and_bold_ones_do_not():
    rng = np.random.default_rng(1)
    x = rng.uniform(-3, 3, 1500)
    rows = Rows({"x": x}, (rng.random(x.size) < 1 / (1 + np.exp(-x))).astype(float))
    formulas = Formulas("a + b*x", "softplus(p) - y*p", ("x",))
    model = OwnModel(formulas, formulas.weights, {})

    def chance(p):
        return 1 / (1 + np.exp(-p))

    good = intervals.calibration(model, learning(model), rows, chance)
    bold = intervals.calibration(model, learning(model), rows, lambda p: chance(6 * p))
    assert good["off"] < 0.05 < 0.15 < bold["off"] and good["brier"] < bold["brier"]
    assert sum(one["rows"] for one in good["bins"]) == 1500
    held = [one["low"] <= one["said"] <= one["high"] for one in good["bins"]]
    assert sum(held) >= len(held) - 2


def test_the_page_gets_the_interval_and_never_the_test_rows(client):
    rng = np.random.default_rng(0)
    x = rng.normal(50, 10, 120)
    lines = [f"{a:.4f},{3 * a + rng.normal():.4f}" for a in x]
    data = {"kind": "table", "content": "\n".join(["size,price", *lines]), "target": "price"}
    body = {
        "formula": "a + b*size",
        "loss": "(p - y)^2 / 2",
        "walkers": [{"algorithm": "LBFGS", "settings": {}}],
        "data": data | {"validation": 0.2},
        "level": 0.9,
        "held": {},
    }
    told = client.post("/interval", json=body).get_json()
    assert told["ways"] == ["cross", "exact"] and told["check"]["rows"] > 10
    assert told["check"]["inside"] >= 0.7 * told["check"]["rows"]
    assert 2 < told["check"]["width"] < 6
    assert set(told["along"]) == {"size"}
    # Without validation rows nothing says how well it holds. The test rows are not asked.
    assert client.post("/interval", json=body | {"data": data}).get_json()["check"] is None
    bent = client.post("/interval", json=body | {"formula": "a * tanh(b*size)", "way": "exact"})
    assert bent.status_code == 400 and "linear in its weights" in bent.get_json()["error"]


def test_a_long_table_is_judged_by_rows_from_all_of_it():
    """Its end is much noisier than its start, and the interval knows it."""
    rng, model, count = np.random.default_rng(4), model_of("a + b*x"), 4 * intervals.MOST
    x = rng.uniform(-2, 2, count)
    rows = Rows({"x": x}, line(x) + rng.normal(size=count) * np.linspace(0.1, 2, count))
    told = intervals.covered(intervals.cross(model, learning(model), rows, LEVEL), rows)
    assert told["inside"] / told["rows"] == pytest.approx(LEVEL, abs=0.02)


def test_a_rare_class_is_not_lost_in_a_long_table():
    count = 3 * intervals.MOST
    y = np.zeros(count)
    y[[7, count // 2]] = 1
    some = intervals._some(Rows({"x": np.arange(count, dtype=float)}, y))
    assert some.size == intervals.MOST and some.y.sum() >= 1
    assert some.columns["x"].max() > 0.99 * count


def test_the_page_says_what_an_interval_cannot_be_made_of(client):
    data = {"kind": "table", "content": "", "target": "price", "share": 0.1, "scaled": False}
    body = {
        "formula": "a + b*x",
        "walkers": [{"algorithm": "LBFGS", "settings": {}}],
        "level": 0.5,
        "held": {},
    }

    def asked(lines, **more):
        content = "\n".join(["x,price", *lines])
        return client.post("/interval", json=body | more | {"data": data | {"content": content}})

    # Fifteen rows are enough for the formula, whatever the folds would need.
    few = asked([f"{k},{2 * k + k % 3}" for k in range(15)], loss="(p - y)^2 / 2", way="exact")
    assert few.status_code == 200, few.get_json()
    assert few.get_json()["rows"] < 20
    # The only row of the other class is a test row. A band around a score would say nothing.
    _held, rest = own_data.held_back(30, 0.1, 0)
    one = next(k for k in range(30) if k not in rest)
    lone = asked([f"{k},{int(k == one)}" for k in range(30)], loss="softplus(p) - y*p")
    assert lone.status_code == 400 and "both classes" in lone.get_json()["error"]


def test_new_rows_without_outliers_are_called_that(client):
    data = {"kind": "made", "formula": "1 + 2*x", "rows": 80, "features": 1, "noise": 0.5}
    body = {
        "formula": "a + b*x",
        "loss": "(p - y)^2 / 2",
        "walkers": [{"algorithm": "LBFGS", "settings": {}}],
        "held": {},
    }
    for share in (0, 0.1):
        told = client.post("/interval", json=body | {"data": data | {"outliers": share}})
        assert told.status_code == 200, told.get_json()
        assert told.get_json()["check"]["clean"] is (share > 0)
