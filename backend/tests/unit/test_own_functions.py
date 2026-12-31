"""Functions typed in by a person, and functions made up at random."""

import numpy as np
import pytest

from models import MODELS
from models.own_function import OwnFunction, Window
from services import DataService

SQUARED = "(p - y)^2 / 2"


@pytest.fixture
def define(post):
    def send(formula, loss=SQUARED, window=(-4, 4), **parameters):
        window = {"w0": list(window), "w1": list(window)}
        body = {"formula": formula, "loss": loss, "parameters": parameters, "window": window}
        return post("/define_function", **body)

    return send


@pytest.fixture
def facts(client):
    def ask(name, data_id="default_data"):
        query = {"model": name, "data_id": data_id}
        answer = client.get("/analyze", query_string=query)
        assert answer.status_code == 200, answer.get_json()
        return answer.get_json()

    return ask


@pytest.mark.parametrize(
    ("typed", "built_in", "pattern"),
    [
        ("w0 + w1 x", "linear_regression", "line"),
        ("w0 x + w1 x^3", "curve_regression", "curve"),
    ],
)
def test_a_typed_model_is_the_built_in_one(define, facts, post, typed, built_in, pattern):
    data_id = post("/generate_data", pattern=pattern, seed=5)["id"]
    own = define(typed)
    mine, theirs = facts(own["name"], data_id), facts(built_in, data_id)
    assert mine["minimum"]["w"] == pytest.approx(theirs["minimum"]["w"], rel=1e-10)
    assert mine["minimum"]["cost"] == pytest.approx(theirs["minimum"]["cost"], rel=1e-13)
    assert mine["condition_number"] == pytest.approx(theirs["condition_number"], rel=1e-10)
    assert mine["uncertainty"]["cost"] == pytest.approx(theirs["uncertainty"]["cost"], rel=1e-8)
    body = {
        "data_id": data_id,
        "algorithm": "Adam",
        "start": [-1, 0.5],
        "max_steps": 100,
    }
    a = post("/run_simulation", model=own["name"], **body)
    b = post("/run_simulation", model=built_in, **body)
    for key in ("w0", "w1", "cost", "slope0", "slope1"):
        assert a[key] == pytest.approx(b[key], rel=1e-9, abs=1e-12)


def test_logistic_regression_can_be_typed_in():
    data = DataService().generate("classes", 200, 1, 0, 2, "")
    loss = "softplus(p) - y p"
    own = OwnFunction("own", "w0 + w1 x", loss, {}, Window((-4, -4), (4, 4)))
    built_in = MODELS.get("logistic_regression")
    for w in np.array([[0, 0], [-0.5, 2.5], [30, -40]], dtype=float):
        # The built-in one has a small penalty on top.
        penalty = built_in.penalty * w @ w / 2
        cost, theirs = own.calculate_cost(data, w), built_in.calculate_cost(data, w)
        assert cost + penalty == pytest.approx(theirs, rel=1e-13)
        slope = own.calculate_gradient_at_point(data, w) + built_in.penalty * w
        assert slope == pytest.approx(built_in.calculate_gradient_at_point(data, w), rel=1e-12)


def test_a_parameter_changes_the_surface(define, facts):
    for a in (0.5, 1.0, 2.0):
        own = define("(w0 - a)^2 + a * w1^2 + a", a=a)
        assert own["parameters"] == {"a": a}
        minimum = facts(own["name"])["minimum"]
        assert minimum["w"] == pytest.approx([a, 0], abs=1e-9)
        assert minimum["cost"] == pytest.approx(a)


def test_parameters_are_found_in_function_and_loss(define):
    own = define("w0 * sin(k * x) + w1", "delta * abs(p - y)", k=2.0)
    assert own["parameters"] == {"k": 2.0, "delta": 1.0}
    assert own["task"] == "any"


def test_a_function_without_x_needs_no_data(define):
    own = define("w0^2 + w1^2", loss="this ( is not read")
    assert own["task"] is None
    assert own["loss"] == ""
    assert "StochasticGradientDescent" not in own["algorithms"]


def test_all_lowest_places_are_found(define, facts):
    own = define("(w0^2 - 4)^2 + (w1^2 - 1)^2")
    places = facts(own["name"])["minimum"]["places"]
    expected = [[a, b] for a in (-2, 2) for b in (-1, 1)]
    assert sorted(places) == [pytest.approx(w, abs=1e-9) for w in expected]


def test_a_sharp_fold_has_an_exact_lowest_point(define, facts):
    minimum = facts(define("abs(w0 - 1.3) + 0.5 abs(w1 + w0)")["name"])["minimum"]
    assert minimum["w"] == pytest.approx([1.3, -1.3], abs=1e-9)
    assert minimum["is_bottom"]


def test_a_slope_without_a_bottom_says_so(define, facts):
    minimum = facts(define("w0 + 2 * w1")["name"])["minimum"]
    assert not minimum["is_bottom"]
    assert minimum["w"] == pytest.approx([-4, -4])


@pytest.mark.parametrize(
    ("formula", "loss", "message"),
    [
        ("x + 1", SQUARED, "needs w0 or w1"),
        ("w0 * y", SQUARED, "cannot use y or p"),
        ("w0 * x", "y^2", "needs p"),
        ("w0 * x", "p - w1", "not w0, w1 or x"),
        ("w0 * x +", SQUARED, "ends too early"),
        ("w0 + a + b + c + d + f + g + h + i + j", "", "More than 8"),
        ("w0 + " + "(" * 390, "", "read"),
    ],
)
def test_what_is_wrong_is_explained(client, formula, loss, message):
    window = {"w0": [-1, 1], "w1": [-1, 1]}
    body = {"formula": formula, "loss": loss, "window": window}
    answer = client.post("/define_function", json=body)
    assert answer.status_code == 400
    assert message in answer.get_json()["error"]


def test_a_cost_that_is_no_number(client, define):
    own = define("log(w0) + w1^2")
    query = {"model": own["name"], "data_id": "default_data"}
    for path in ("/cost_grid", "/analyze"):
        answer = client.get(path, query_string=query)
        assert answer.status_code == 400
        assert "not a number" in answer.get_json()["error"]


def test_the_same_function_keeps_its_name(define):
    assert define("w0^2 + a w1^2", a=1.0)["name"] == define("w0^2 + a w1^2", a=1.0)["name"]
    assert define("w0^2 + a w1^2", a=1.0)["name"] != define("w0^2 + a w1^2", a=2.0)["name"]


def test_a_forgotten_function(client):
    answer = client.get("/analyze", query_string={"model": "own_x", "data_id": "default_data"})
    assert answer.status_code == 404


@pytest.mark.parametrize("seed", range(25))
def test_made_up_functions(client, post, facts, seed):
    made = client.get("/made_up_function", query_string={"seed": seed}).get_json()
    assert made == client.get("/made_up_function", query_string={"seed": seed}).get_json()
    own = post("/define_function", **made)
    minimum = facts(own["name"])["minimum"]
    assert minimum["is_bottom"]
    # Nothing on a fine grid is lower than the lowest point that was found.
    query = {"model": own["name"], "data_id": "default_data", "resolution": 100}
    grid = client.get("/cost_grid", query_string=query).get_json()
    assert np.min(grid["cost"]) >= minimum["cost"]


def test_made_up_functions_differ(client):
    seen = {
        client.get("/made_up_function", query_string={"seed": s}).get_json()["formula"]
        for s in range(25)
    }
    assert len(seen) == 25


def test_every_example_works(client, post, facts):
    for example in client.get("/catalog").get_json()["functions"]:
        own = post("/define_function", **{k: v for k, v in example.items() if k != "label"})
        assert facts(own["name"])["gradient_error"] < 1e-5, example["label"]


def test_a_deeper_valley_outside_the_range(define, post):
    own = define("(w0^2 - 4)^2 + w0 + w1^2", window=(0, 4))
    body = {"data_id": "default_data", "algorithm": "GradientDescent", "max_steps": 500}
    body["hyperparameters"] = {"learning_rate": 0.02}
    inside = post("/run_simulation", model=own["name"], start=[1, 1], **body)
    outside = post("/run_simulation", model=own["name"], start=[-1, 1], **body)
    assert inside["stopped"] == "minimum"
    assert outside["stopped"] == "outside"
    assert outside["excess_cost"][-1] < -3


@pytest.mark.parametrize(
    "formula", ["w0 * w1", "w0 / w1", "w1 / w0 + w0 / 0", "log(w1)", "abs(w0 w1)^-1", "1e200^w0"]
)
def test_awkward_functions_are_drawn_or_refused(client, define, formula):
    """Poles, saddles and huge numbers end in an answer or in a message, never in a crash."""
    query = {"model": define(formula, window=(-1, 2))["name"], "data_id": "default_data"}
    body = query | {"start": [0, 0], "current_w": [0, 0], "w": [0, 0], "algorithm": "Newton"}
    answers = [client.get(path, query_string=query) for path in ("/analyze", "/cost_grid")]
    answers += [client.post(p, json=body) for p in ("/run_simulation", "/calculate_next_step")]
    assert {answer.status_code for answer in answers} <= {200, 400}
    assert not any("NaN" in answer.text or "Infinity" in answer.text for answer in answers)
