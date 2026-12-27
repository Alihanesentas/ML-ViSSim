"""Walks from many places, to compare algorithms by more than one lucky start."""

from base64 import b64decode

import numpy as np
import pytest


@pytest.fixture
def starts(post):
    def send(**changes):
        body = {"model": "himmelblau", "data_id": "default_data", "algorithm": "Newton", "side": 6}
        return post("/try_starts", **body | changes)

    return send


def test_every_start_gives_the_same_as_a_run_of_its_own(starts, post):
    body = {
        "model": "styblinski_tang",
        "algorithm": "Momentum",
        "hyperparameters": {"learning_rate": 0.01},
        "max_steps": 60,
    }
    result = starts(**body)
    for i, steps in enumerate(result["steps"]):
        start = [result["w0"][i % 6], result["w1"][i // 6]]
        run = post("/run_simulation", data_id="default_data", start=start, **body)
        close = [excess <= result["close_enough"] for excess in run["excess_cost"]]
        if result["stopped"][i] == "minimum":
            assert close.index(True) == steps
        else:
            assert not any(close)
            assert result["stopped"][i] == run["stopped"]


def test_the_place_is_the_nearest_of_the_lowest_ones(starts, client):
    query = {"model": "himmelblau", "data_id": "default_data"}
    lowest = client.get("/analyze", query_string=query).get_json()["minimum"]["places"]
    result = starts(algorithm="GradientDescent", hyperparameters={"learning_rate": 0.002})
    assert result["arrived"] == 1
    assert set(result["place"]) == {0, 1, 2, 3}
    # With small steps, a start next to a valley ends in that valley.
    for i, place in enumerate(result["place"]):
        start = np.array([result["w0"][i % 6], result["w1"][i // 6]])
        distance = [np.linalg.norm(start - w) for w in lowest]
        if min(distance) < 1.3:
            assert place == np.argmin(distance)


@pytest.mark.parametrize(
    ("algorithm", "settings", "looks_per_step"),
    [
        ("GradientDescent", {}, 1),
        ("Newton", {}, 2),
        ("RandomSearch", {}, 2),
        ("StochasticGradientDescent", {"batch_size": 1}, None),
    ],
)
def test_looks_at_the_data(starts, client, algorithm, settings, looks_per_step):
    size = client.get("/data", query_string={"data_id": "default_data"}).get_json()["size"]
    result = starts(model="linear_regression", algorithm=algorithm, hyperparameters=settings)
    looks_per_step = looks_per_step or 1 / size
    assert result["median_looks"] == pytest.approx(result["median_steps"] * looks_per_step)


def test_nothing_to_say_about_the_steps_when_no_walk_arrives(starts):
    result = starts(algorithm="GradientDescent", hyperparameters={"learning_rate": 0})
    assert result["arrived"] == 0
    assert result["median_steps"] is None and result["median_looks"] is None
    assert set(result["place"]) == {None}


def test_an_odd_side_is_refused(client):
    body = {"model": "himmelblau", "data_id": "default_data", "algorithm": "Newton", "side": 5}
    answer = client.post("/try_starts", json=body)
    assert answer.status_code == 400
    assert "even" in answer.get_json()["error"]


def test_a_large_table_is_walked_on_a_part_of_it(starts, post):
    large = post("/generate_data", pattern="line", samples=10_000)["id"]
    result = starts(model="linear_regression", data_id=large)
    assert result["rows"] == 3000
    assert result["arrived"] == 1


def test_the_paths_are_those_of_runs_of_their_own(starts, post):
    body = {"algorithm": "Momentum", "hyperparameters": {"learning_rate": 0.004}, "max_steps": 80}
    result = starts(paths=True, **body)
    places = np.frombuffer(b64decode(result["paths"]), "<f4").reshape(-1, 2)
    ends = np.cumsum([steps + 1 for steps in result["steps"]])
    assert ends[-1] == len(places)
    for i in (0, 9, 35):
        path = places[ends[i] - result["steps"][i] - 1 : ends[i]]
        start = [result["w0"][i % 6], result["w1"][i // 6]]
        run = post(
            "/run_simulation", data_id="default_data", model="himmelblau", start=start, **body
        )
        # A walk of the many ends as soon as it is close enough.
        right = np.column_stack([run["w0"], run["w1"]])[: len(path)]
        assert path == pytest.approx(right, rel=1e-6, abs=1e-6)


def test_every_walk_knows_its_valley(starts):
    body = {"model": "styblinski_tang", "algorithm": "GradientDescent", "side": 8, "paths": True}
    result = starts(hyperparameters={"learning_rate": 0.02}, **body)
    assert [valley["lowest"] for valley in result["valleys"]] == [True, False, False, False]
    # Four valleys, one in every corner, and a start near one of them ends there.
    for i, valley in enumerate(result["valley"]):
        start = np.array([result["w0"][i % 8], result["w1"][i // 8]])
        if np.abs(start).min() > 0.5:
            assert (np.sign(result["valleys"][valley]["w"]) == np.sign(start)).all()
    assert [v == 0 for v in result["valley"]] == [p == 0 for p in result["place"]]


def test_the_paths_come_only_when_they_are_asked_for(starts):
    assert not {"paths", "valley", "valleys"} & starts().keys()
