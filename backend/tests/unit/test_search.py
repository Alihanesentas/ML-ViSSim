"""The search for hyperparameters: judged on validation folds, and never on the test rows."""

import numpy as np
import pytest

from services.playground import own_data

SQUARED = "(p - y)^2 / 2"


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, (80, 2))
    y = 3 * x[:, 0] - x[:, 1] + rng.normal(0, 0.5, 80)
    lines = [f"{a:.5f},{b:.5f},{c:.5f}" for (a, b), c in zip(x, y, strict=True)]
    return "\n".join(["a,b,price", *lines])


def asked(content, rate=0.1, **more):
    return {
        "formula": "w0 + w1*a + w2*b",
        "loss": SQUARED,
        "walkers": [{"algorithm": "GradientDescent", "settings": {"learning_rate": rate}}],
        "steps": 60,
        "data": {"kind": "table", "content": content, "target": "price"},
        "test": {"folds": 5, "rounds": 1, "starts": 1},
    } | more


def errors(client, body):
    answer = client.post("/search_trial", json=body)
    assert answer.status_code == 200, answer.get_json()
    return answer.get_json()["errors"]


def test_a_better_learning_rate_has_a_lower_error(client, table):
    good, slow = errors(client, asked(table, 0.3)), errors(client, asked(table, 0.0005))
    assert len(good) == 5 and np.mean(good) < 0.7 < 2 < np.mean(slow)


def test_a_penalty_that_is_too_strong_is_seen(client, table):
    free, tied = errors(client, asked(table)), errors(client, asked(table, l2=5))
    assert np.mean(free) < np.mean(tied)


def test_a_trial_says_the_same_as_the_cross_validation(client, table):
    body = asked(table)
    split = client.post("/test_split", json=body | {"rivals": [], "split": 2}).get_json()
    assert errors(client, body)[2] == split["models"][0]["error"]


def test_a_trial_never_sees_the_test_rows(client, table):
    held, _rest = own_data.held_back(80, 0.2, 0)
    cells = table.split("\n")
    for row in held:
        cells[row + 1] = "1e6,1e6,-1e9"
    assert errors(client, asked(table)) == errors(client, asked("\n".join(cells)))


def test_a_trial_that_runs_away_has_no_error(client, table):
    assert errors(client, asked(table, 50, steps=400)) == [None] * 5


def test_a_trial_has_a_limit_of_folds(client, table):
    body = asked(table, test={"folds": 10, "rounds": 2})
    answer = client.post("/search_trial", json=body)
    assert answer.status_code == 400 and "at most 10 folds" in answer.get_json()["error"]
