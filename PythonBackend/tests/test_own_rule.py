"""Algorithms that somebody typed in."""

import pytest

from algorithms.own_rule import EXAMPLES

RULES = {label: (rule, parameters) for label, rule, parameters in EXAMPLES}
RMSPROP = "s = d s + (1 - d) g^2\nw = w - rate * g / (sqrt(s) + 1e-8)"
WALK = {"data_id": "default_data", "model": "neuron", "start": [-0.4, 1.3]}


@pytest.mark.parametrize(
    ("rule", "parameters", "name", "settings"),
    [
        (*RULES["Gradient descent"], "GradientDescent", {"learning_rate": 0.1}),
        (*RULES["Momentum"], "Momentum", {"learning_rate": 0.05, "momentum": 0.9}),
        (RMSPROP, {"d": 0.9, "rate": 0.05}, "RMSProp", {"learning_rate": 0.05, "decay": 0.9}),
        (*RULES["Adam"], "Adam", {"learning_rate": 0.2, "beta1": 0.9, "beta2": 0.999}),
    ],
)
def test_a_typed_rule_walks_like_the_built_in_one(post, rule, parameters, name, settings):
    body = WALK | {"max_steps": 60}
    own = post(
        "/run_simulation", algorithm="OwnRule", hyperparameters={"rule": rule} | parameters, **body
    )
    built_in = post("/run_simulation", algorithm=name, hyperparameters=settings, **body)
    for key in ("w0", "w1", "cost"):
        assert own[key] == pytest.approx(built_in[key], rel=1e-9)


def test_the_parameters_of_a_rule(post):
    rule = "v = m * v - rate * g / (1 + d t); w ← w + v"
    assert post("/read_rule", rule=rule) == {"parameters": ["m", "rate", "d"]}


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ("\n;", "is empty"),
        ("v = g", "begins with w ="),
        ("w - g", "must look like"),
        ("w = w - ", "ends too early"),
        ("w = w - [g]", "is not allowed"),
        ("g = 1\nw = w", "cannot change g"),
        ("sin = 1\nw = w", "cannot change sin"),
        ("w = w\n" * 9, "more than 8 lines"),
        ("w = a+b+c+d+f+h+i+j+k", "More than 8 parameters"),
    ],
)
def test_what_is_wrong_with_a_rule(client, rule, message):
    answer = client.post("/read_rule", json={"rule": rule})
    assert answer.status_code == 400
    assert message in answer.get_json()["error"]


@pytest.mark.parametrize("settings", [{"rule": 3}, {"rate": "x"}, {"rate": True}, {"rate": 1e9}])
def test_unusable_settings_of_a_rule(client, settings):
    body = WALK | {"algorithm": "OwnRule", "hyperparameters": settings}
    assert client.post("/run_simulation", json=body).status_code == 400


@pytest.mark.parametrize("rule", ["w = w / 0", "w = log(-1)", "w = w + 10^(t^3)", "w = 3"])
def test_a_rule_without_a_result(post, rule):
    """A rule can lead anywhere, but the answer is always one that can be drawn."""
    body = WALK | {"algorithm": "OwnRule", "hyperparameters": {"rule": rule}}
    run = post("/run_simulation", max_steps=30, **body)
    assert run["stopped"] == ("step_limit" if rule == "w = 3" else "diverged")
