"""The parts of the interface that the web client uses."""

import pytest

RUN = {
    "model": "linear_regression",
    "data_id": "default_data",
    "algorithm": "GradientDescent",
    "hyperparameters": {"learning_rate": 0.5},
    "start": [3, 3],
}


def test_every_choice_in_the_catalog_works(client, post):
    data = {None: "default_data", "regression": "default_data"}
    data["classification"] = post("/generate_data", pattern="classes")["id"]
    catalog = client.get("/catalog").get_json()
    assert len(catalog["models"]) == 8 and len(catalog["algorithms"]) == 37
    for model in catalog["models"]:
        chosen = {"model": model["name"], "data_id": data[model["task"]]}
        grid = client.get("/cost_grid", query_string=chosen | {"resolution": 10}).get_json()
        assert len(grid["cost"]) == len(grid["cost"][0]) == 10
        for name in model["algorithms"]:
            run = post("/run_simulation", **chosen, algorithm=name, start=[0.5, 0.5], max_steps=5)
            assert len(run["cost"]) == run["steps"] + 1
    linear, *_rest, landscape = catalog["models"]
    assert "StochasticGradientDescent" in linear["algorithms"]
    assert "StochasticGradientDescent" not in landscape["algorithms"]


def test_model_and_data_must_fit(client):
    answer = client.post("/run_simulation", json=RUN | {"model": "logistic_regression"})
    assert answer.status_code == 400
    assert "classification" in answer.get_json()["error"]


@pytest.mark.parametrize(
    ("path", "changes", "message"),
    [
        ("/run_simulation", {"max_steps": 10**6}, "max_steps"),
        ("/run_simulation", {"start": None}, "start"),
        ("/run_simulation", {"start": [1e200, 1e200]}, "too large"),
        ("/run_simulation", {"hyperparameters": {"learning_rate": 1e9}}, "learning_rate"),
        ("/search_learning_rate", {"algorithm": "Newton"}, "no learning rate"),
        ("/generate_data", {"pattern": "x"}, "pattern"),
        ("/generate_data", {"noise": "x"}, "noise"),
        ("/generate_data", {"name": 5}, "name"),
        ("/import_data", {}, "content"),
        ("/import_data", {"content": "1,2\n3,4", "standardize": 1}, "standardize"),
        ("/predict", {"model": "himmelblau", "w": [1, 1]}, "no predictions"),
    ],
)
def test_wrong_requests_are_explained(client, path, changes, message):
    answer = client.post(path, json=RUN | changes)
    assert answer.status_code == 400
    assert message in answer.get_json()["error"]


def test_learning_rates_have_a_best_place(post):
    result = post("/search_learning_rate", **{**RUN, "count": 25})
    assert result["largest_stable"] == pytest.approx(2)
    ends = [run["stopped"] for run in result["runs"]]
    assert ends[0] == "step_limit" and "minimum" in ends
    assert all(run["excess_cost"] > 1 for run in result["runs"] if run["learning_rate"] > 2.0001)


def test_points_and_prediction(client, post):
    points = client.get("/data").get_json()
    assert points["size"] == 3000 and len(points["x"]) == len(points["y"]) == 1000
    line = post("/predict", model="linear_regression", data_id="default_data", w=[1, 2])
    assert line["y"] == pytest.approx([1 + 2 * x for x in line["x"]])


def test_ready(client):
    assert client.get("/health").get_json() == {"status": "ready"}
