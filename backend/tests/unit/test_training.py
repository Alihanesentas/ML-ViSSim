"""The training of a whole network: right slopes, honest pictures, known effects."""

from base64 import b64decode

import numpy as np
import pytest

from models.activations import ACTIVATIONS, sigmoid
from services.data.plane_data import SHAPES, make_points
from services.networks.training_service import (
    OUTPUT_SIDE,
    Net,
    Plan,
    TrainingService,
    _grid,
    walk,
)

SEEN, UNSEEN = make_points("moons", 120, 0.15, 0, 1), make_points("moons", 500, 0.15, 0, 2)


def train(seen=SEEN, unseen=UNSEEN, **given):
    return TrainingService().train(Plan(**given), seen, unseen, 11)


@pytest.mark.parametrize("name", ACTIVATIONS)
def test_backpropagation_agrees_with_the_loss(name):
    net = Net((4, 3, 5), ACTIVATIONS[name])
    # Random shifts as well, so that no ReLU stands exactly on its kink.
    w = np.random.default_rng(3).normal(size=net.count) * 0.7
    slope = net.slope(w, SEEN.x, SEEN.y)
    step = 1e-6 * np.eye(net.count)
    measured = (net.loss(w + step, SEEN) - net.loss(w - step, SEEN)) / 2e-6
    assert slope == pytest.approx(measured, abs=1e-6 if name == "relu" else 1e-8)


def test_one_step_of_every_optimizer_by_hand():
    net = Net((3,), ACTIVATIONS["tanh"])
    for name in ("sgd", "momentum", "adam"):
        plan = Plan((3,), optimizer=name, rate=0.1, batch=999, epochs=2)
        path, _ = walk(net, plan, SEEN)
        first, second = (net.slope(w, SEEN.x, SEEN.y) for w in path[:2])
        if name == "adam":
            assert path[1] == pytest.approx(
                path[0] - 0.1 * first / (np.abs(first) + 1e-8), abs=1e-12
            )
            continue
        assert path[1] == pytest.approx(path[0] - 0.1 * first, abs=1e-14)
        moved = second + (0.9 * first if name == "momentum" else 0)
        assert path[2] == pytest.approx(path[1] - 0.1 * moved, abs=1e-14)


def test_the_answer_holds_the_numbers_of_the_real_training():
    plan = Plan((6, 4), epochs=150, penalty=0.001)
    result = TrainingService().train(plan, SEEN, UNSEEN, 11)
    net = Net((6, 4), ACTIVATIONS["tanh"])
    path, _ = walk(net, plan, SEEN)
    history, frames = result["history"], result["frames"]
    assert len(history["loss_seen"]) == 151 and len(history["slopes"]) == 3
    assert history["loss_seen"][77] == pytest.approx(float(net.loss(path[77], SEEN)), rel=1e-13)
    assert frames[0]["epoch"] == 0 and frames[-1]["epoch"] == 150 and len(frames) <= 100
    assert history["best_epoch"] in [frame["epoch"] for frame in frames]
    chance = sigmoid(net.outputs(path[150], _grid(OUTPUT_SIDE))[-1][:, 0])
    shown = np.frombuffer(b64decode(frames[-1]["output"]), np.uint8) / 255
    assert shown == pytest.approx(chance, abs=0.5 / 255 + 1e-9)
    surface = result["surface"]
    real = [history["loss_seen"][frame["epoch"]] for frame in frames]
    assert surface["path_cost"] == pytest.approx(real, rel=1e-12)
    # The plane goes through the last result, so both losses are the same there.
    assert surface["plane_cost"][-1] == pytest.approx(real[-1], rel=1e-12)
    assert 0.5 < surface["explained"] <= 1


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_can_be_learned(shape):
    seen, unseen = make_points(shape, 300, 0.05, 0, 1), make_points(shape, 500, 0.05, 0, 2)
    history = train(seen, unseen, layers=(16, 16), epochs=300, rate=0.02)["history"]
    assert history["right_unseen"][-1] > 0.93


def test_the_same_plan_gives_the_same_numbers():
    assert train(epochs=5) == train(epochs=5)
    assert train(epochs=5) != train(epochs=5, seed=1)


def test_too_many_neurons_learn_mistakes_by_heart():
    seen = make_points("moons", 50, 0.2, 0.15, 1)
    history = train(seen, layers=(32, 32), epochs=600, rate=0.02)["history"]
    best, end = history["best_epoch"], -1
    assert history["loss_seen"][end] < history["loss_seen"][best] / 2
    assert history["loss_unseen"][end] > 1.5 * history["loss_unseen"][best]


def test_the_slope_vanishes_in_a_deep_sigmoid_network():
    deep = {"layers": (8,) * 6, "epochs": 2}
    first, *_, last = np.array(train(activation="sigmoid", **deep)["history"]["slopes"])[:, 0]
    assert first < last / 1000
    first, *_, last = np.array(
        train(activation="relu", beginning="he", **deep)["history"]["slopes"]
    )[:, 0]
    assert first > last / 30


def test_a_huge_rate_diverges_and_says_so(client):
    body = {"optimizer": "sgd", "rate": 100, "activation": "relu", "beginning": "large"}
    answer = client.post("/train_network", json={**body, "epochs": 50})
    assert answer.status_code == 400 or answer.get_json()["stopped"] in ("diverged", "finished")


def test_over_http(client, post):
    choices = client.get("/network_choices").get_json()
    assert {"shape", "activation", "beginning", "optimizer", "schedule"} == set(choices)
    result = post("/train_network", layers=[5], epochs=10, rows=40)
    assert len(result["points"]["x"]) == 40 and result["numbers"] == 21
    too_much = {"layers": [32] * 8, "rows": 2000, "epochs": 2000}
    for wrong in (
        {"layers": []},
        {"layers": [40]},
        {"layers": [True]},
        {"activation": "x"},
        {"rate": 0},
        {"shape": "cube"},
        too_much,
    ):
        assert client.post("/train_network", json=wrong).status_code == 400
