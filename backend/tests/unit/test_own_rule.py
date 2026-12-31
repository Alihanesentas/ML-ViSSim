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
    assert post("/read_rule", rule=rule)["parameters"] == ["m", "rate", "d"]


@pytest.mark.parametrize(
    "rule",
    [
        "w = w - lr g",
        "theta = theta - lr*grad",
        "W := W - lr * G  # plain descent",
        "w -= lr * ∇L(w)",
        "x = x - lr · slope",
        "θ_{t+1} = θ_t − lr ∇_θL(θ_t)",
        "w_new = w_old - lr * dL/dw",
        "w <- w - lr * ∂L/∂w",
    ],
)
def test_many_spellings_of_the_same_rule(post, rule):
    found = post("/read_rule", rule=rule)
    assert found["lines"] == ["w = w − lr·g"]
    assert found["parameters"] == ["lr"] and found["doubts"] == []


def test_the_words_of_a_rule_are_explained(post):
    found = post("/read_rule", rule="v_t = β v_{t-1} + grad\nw = w - η v_t / t")
    assert found["lines"] == ["v = β·v + g", "w = w − η·v / t"]
    assert [word["word"] for word in found["words"]] == ["w", "g", "t", "v", "β", "η"]
    assert found["translated"] == [{"from": "grad", "to": "g"}]


def test_a_line_of_its_own_beats_the_dictionary(post):
    """Whoever gives grad a line means that line, and theta next to w is a number."""
    found = post("/read_rule", rule="grad = 0.9 grad + g; w = w - theta grad")
    assert found["lines"] == ["grad = 0.9·grad + g", "w = w − theta·grad"]
    assert found["parameters"] == ["theta"] and found["translated"] == []


@pytest.mark.parametrize(
    ("rule", "meant"),
    [
        ("w = w - lr grda", "grad?"),
        ("w = w - lr sqr(g)", "sqrt?"),
        ("w = w - rateg", "rate * g?"),
        ("w = w - lr", "The gradient g does not appear"),
    ],
)
def test_doubts_are_said(post, rule, meant):
    assert any(meant in doubt for doubt in post("/read_rule", rule=rule)["doubts"])


@pytest.mark.parametrize(
    ("rule", "does"),
    [
        ("w = w - rate g", ["downhill", "proportional to the gradient"]),
        ("w = w + rate g", ["uphill", "proportional to the gradient"]),
        ("w = w - rate g / (abs(g) + 1e-12)", ["downhill", "the same length"]),
        (
            "v = m v - rate g; w = w + v",
            ["downhill", "proportional to the gradient", "keeps moving"],
        ),
        ("w = w - rate g^3", ["downhill"]),
        ("w = w", ["does not move"]),
        ("w = w / 0", []),
    ],
)
def test_what_a_rule_does_is_measured(post, rule, does):
    found = post("/read_rule", rule=rule, settings={"m": 0.9, "rate": 0.05})["does"]
    assert len(found) == len(does)
    assert all(part in sentence for part, sentence in zip(does, found, strict=True))


def test_the_numbers_decide_what_a_rule_does(post):
    found = post("/read_rule", rule="w = w - rate g", settings={"rate": -0.1})
    assert "uphill" in found["does"][0]


def test_the_examples_leave_no_doubts(post):
    for rule, parameters in RULES.values():
        found = post("/read_rule", rule=rule)
        assert found["doubts"] == [] and set(found["parameters"]) == set(parameters)
        # What the page shows can be typed in again and means the same.
        assert post("/read_rule", rule="\n".join(found["lines"]))["lines"] == found["lines"]


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ("\n;", "is empty"),
        ("v = g", "starts with w ="),
        ("w - g", "must have the form"),
        ("w = w - ", "ends too early"),
        ("w = w - [g]", "is not allowed"),
        ("g = 1\nw = w", "cannot assign to g"),
        ("sin = 1\nw = w", "cannot assign to sin"),
        ("w = w\n" * 9, "more than 8 lines"),
        ("w = a+b+c+d+f+h+i+j+k", "More than 8 parameters"),
        ("w = w - 0,1 g", "write 0.1 with a point"),
        ("w = w - rate * g )", "')' is not expected, after w - rate * g"),
        ("w -= ", "ends too early"),
        ("v = g; w = w - (g + v_{t-1})", "v_{t-1} was already replaced"),
        ("w = w - g; v = w_t", "w_t was already replaced"),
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
