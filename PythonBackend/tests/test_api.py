"""What the Unity client relies on. The numbers were recorded before the backend was rewritten."""

import pytest


def test_surface_is_the_same_as_before(client):
    surface = client.get("/get_cost_surface").get_json()
    assert len(surface["vertices"]) == 400
    assert len(surface["triangles"]) == 19 * 19 * 6
    assert surface["triangles"][:12] == [0, 20, 1, 1, 20, 21, 1, 21, 2, 2, 21, 22]
    recorded = {
        0: (-10.0, 109.46767961373527, -10.0),
        1: (-8.947368421052632, 99.4953804447602, -10.0),
        20: (-10.0, 98.55141416963018, -8.947368421052632),
        210: (0.5263157894736832, 0.3050251726842924, 0.5263157894736832),
        399: (10.0, 91.5323203862647, 10.0),
    }
    for i, (x, y, z) in recorded.items():
        assert surface["vertices"][i] == pytest.approx({"x": x, "y": y, "z": z}, rel=1e-12)


def test_step_is_the_same_as_before(step):
    answer = step().get_json()
    assert answer["w"] == pytest.approx([3.6, -5.310323203862647], rel=1e-12)
    assert answer["cost"] == pytest.approx(25.841893978503474, rel=1e-12)


def test_learning_rate_zero_only_asks_for_the_cost(step):
    answer = step(hyperparameters={"learning_rate": 0.0}).get_json()
    assert answer["w"] == [4.0, -6.0]
    assert answer["cost"] == pytest.approx(31.880607768241166, rel=1e-12)


def test_brute_force_moves_on(step):
    seen = set()
    for i in range(9):
        answer = step(algorithm="BruteForce", hyperparameters={"resolution": 3}, iteration=i)
        seen.add(tuple(answer.get_json()["w"]))
    assert len(seen) == 9
    again = step(algorithm="BruteForce", hyperparameters={"resolution": 3}, iteration=9)
    assert again.get_json()["w"] == [-10, -10]


def test_brute_force_with_the_empty_field_of_unity(step):
    answer = step(algorithm="BruteForce", hyperparameters={"learning_rate": 0.1, "resolution": 0})
    assert answer.status_code == 200


def test_divergence_is_an_error_and_not_nan(step):
    answer = step(current_w=[1e200, 1e200], hyperparameters={"learning_rate": 1e6})
    assert answer.status_code == 400
    assert "diverged" in answer.get_json()["error"]


@pytest.mark.parametrize(
    ("changes", "status", "message"),
    [
        ({"model": "x"}, 404, "Unknown model"),
        ({"algorithm": "x"}, 404, "Unknown algorithm"),
        ({"data_id": "x"}, 404, "Unknown dataset"),
        ({"model": None}, 400, "model"),
        ({"model": ["x"]}, 400, "model"),
        ({"current_w": [1]}, 400, "current_w"),
        ({"current_w": [1, "2"]}, 400, "current_w"),
        ({"current_w": [1, 10**400]}, 400, "current_w"),
        ({"current_w": [1, float("nan")]}, 400, "current_w"),
        ({"iteration": -1}, 400, "iteration"),
        ({"hyperparameters": [1]}, 400, "hyperparameters"),
        ({"hyperparameters": {"learning_rate": -1}}, 400, "learning_rate"),
        ({"hyperparameters": {"learning_rate": "0.1"}}, 400, "learning_rate"),
        ({"algorithm": "BruteForce", "hyperparameters": {"resolution": 1}}, 400, "resolution"),
    ],
)
def test_wrong_values_are_explained(step, changes, status, message):
    answer = step(**changes)
    assert answer.status_code == status
    assert message in answer.get_json()["error"]


@pytest.mark.parametrize("body", ["", "[]", "{", "1"])
def test_a_body_that_is_no_object(client, body):
    answer = client.post("/calculate_next_step", data=body, content_type="application/json")
    assert answer.status_code == 400
    assert "JSON" in answer.get_json()["error"]


def test_a_slope_too_long_to_measure_is_null(step):
    # The cost still fits into a number here, but the square of the slope does not.
    answer = step(model="rosenbrock", current_w=[0, 1.2e153], hyperparameters={"learning_rate": 0})
    assert answer.status_code == 200
    assert "Infinity" not in answer.text and "NaN" not in answer.text
    assert answer.get_json()["gradient_norm"] is None
