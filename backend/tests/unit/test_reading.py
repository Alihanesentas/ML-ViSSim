"""What the page says about a function while a person types it."""

import pytest

SQUARED = "(p - y)^2 / 2"
WINDOW = {"w0": [-4, 4], "w1": [-4, 4]}


@pytest.fixture
def read(post):
    def read(formula, loss=SQUARED, window=WINDOW, **parameters):
        body = {"formula": formula, "loss": loss, "window": window, "parameters": parameters}
        return post("/read_function", **body)

    return read


def test_a_function_that_predicts(read):
    found = read("w_0 + a w₁ x", loss="abs(pred - target)")
    assert found["lines"] == ["p = w0 + a·w1·x", "cost = mean of abs(p − y)"]
    assert [word["word"] for word in found["words"]] == ["w0", "w1", "x", "p", "y", "a"]
    assert {word["from"] for word in found["translated"]} == {"w_0", "pred", "target"}
    assert found["doubts"] == []


def test_a_function_that_is_the_cost(read):
    found = read("w0^2 + 3 w1^2")
    assert found["lines"] == ["cost = w0² + 3·w1²"]
    assert found["does"] == [
        "This is the cost itself. No data is needed. Use x to predict y instead.",
        "Symmetric: changing the signs of w0 and w1 together leaves the cost unchanged.",
    ]


@pytest.mark.parametrize(
    ("formula", "adds_up"),
    [("w0 + w1 x", True), ("w0 sin(3x) - w1 x^2 + 1", True), ("w0 w1 x", False)]
    + [("w1 tanh(w0 x)", False), ("w0 + w1^2 x", False)],
)
def test_whether_the_two_numbers_only_add_up(read, formula, adds_up):
    assert any("enter linearly" in text for text in read(formula)["does"]) == adds_up


@pytest.mark.parametrize(
    ("formula", "loss", "doubt"),
    [
        ("w0 + tnah w1", "", "Did you mean tanh?"),
        ("w0^2", "", "w1 does not occur"),
        ("w0 + w1 x", "p^2", "does not use y"),
        ("log(w0) + w1", "", "no value at about 50 % of the points shown"),
    ],
)
def test_doubts(read, formula, loss, doubt):
    assert any(doubt in text for text in read(formula, loss)["doubts"])


def test_the_parameters_decide(read):
    assert read("sqrt(w0 + w1 + a)", a=8)["doubts"] == []
    assert "no value" in read("sqrt(w0 + w1 + a)", a=7)["doubts"][0]


def test_every_example_is_read_without_doubts(client, read):
    for own in client.get("/catalog").get_json()["functions"]:
        found = read(own["formula"], own["loss"], own["window"], **own["parameters"])
        assert found["doubts"] == [], own["label"]


def test_what_cannot_be_read(client):
    body = {"formula": "w0 +", "loss": "", "window": WINDOW, "parameters": {}}
    answer = client.post("/read_function", json=body)
    assert answer.status_code == 400 and "after w0 +" in answer.get_json()["error"]
