"""Nearest neighbours, trees and forests: which setting predicts new rows best."""

import numpy as np
import pytest

from services.surfaces.settings_service import TUNABLES


@pytest.fixture
def search(post):
    def send(model, **data):
        data_id = post("/generate_data", **{"samples": 200, "noise": 0.3} | data)["id"]
        return post("/search_hyperparameter", model=model, data_id=data_id)

    return send


@pytest.mark.parametrize("model", TUNABLES)
@pytest.mark.parametrize("pattern", ["wave", "classes"])
def test_every_model_learns_every_kind_of_data(search, model, pattern):
    result = search(model, pattern=pattern)
    count = len(result["values"])
    for key in ("error_seen", "error_unseen", "standard_error", "curves"):
        assert len(result[key]) == count
    assert all(len(curve) == len(result["x"]) for curve in result["curves"])
    # Rows a model has learned from flatter it.
    assert result["error_seen"][result["best"]] <= result["error_unseen"][result["best"]]
    if pattern == "classes":
        assert np.min(result["curves"]) >= 0 and np.max(result["curves"]) <= 1


def test_one_neighbour_learns_the_noise_by_heart(search):
    result = search("knn", pattern="wave", samples=1000, noise=0.5)
    assert result["values"][0] == 1
    assert result["error_seen"][0] == 0
    # A new row and its nearest neighbour both carry the noise, so the error is twice its variance.
    assert result["error_unseen"][0] == pytest.approx(2 * 0.5**2, rel=0.15)
    # The best setting comes close to the noise, which no model can beat.
    assert result["error_unseen"][result["best"]] == pytest.approx(0.5**2, rel=0.15)


@pytest.mark.parametrize(("model", "simpler"), [("knn", 1), ("decision_tree", -1)])
def test_the_simplest_of_the_equally_good_settings(search, model, simpler):
    result = search(model, pattern="wave")
    best, simplest = result["best"], result["simplest"]
    unseen, limit = result["error_unseen"], result["standard_error"][best]
    assert (simplest - best) * simpler >= 0
    assert unseen[simplest] <= unseen[best] + limit
    beyond = unseen[simplest + 1 :] if simpler > 0 else unseen[:simplest]
    assert all(error > unseen[best] + limit for error in beyond)


def test_the_standard_error_is_the_real_scatter(post):
    """Collect the data again and again: the error of one setting scatters as much as announced."""
    errors, announced = [], []
    for seed in range(30):
        data = post("/generate_data", pattern="line", samples=200, noise=0.5, seed=seed)
        result = post("/search_hyperparameter", model="knn", data_id=data["id"])
        at = result["values"].index(15)
        errors.append(result["error_unseen"][at])
        announced.append(result["standard_error"][at])
    assert np.std(errors, ddof=1) == pytest.approx(np.mean(announced), rel=0.4)


def test_few_rows(search, client, post):
    result = search("knn", pattern="line", samples=20)
    assert max(result["values"]) <= 16
    small = post("/generate_data", pattern="line", samples=10)["id"]
    answer = client.post("/search_hyperparameter", json={"model": "knn", "data_id": small})
    assert answer.status_code == 400 and "20 rows" in answer.get_json()["error"]


def test_unknown_model(client):
    body = {"model": "x", "data_id": "default_data"}
    assert client.post("/search_hyperparameter", json=body).status_code == 404
