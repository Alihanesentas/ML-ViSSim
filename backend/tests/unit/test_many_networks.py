"""Networks that learn side by side have to learn what they would learn alone."""

from base64 import b64decode
from dataclasses import replace

import numpy as np
import pytest

from core.errors import InvalidInput
from services.data.plane_data import make_points
from services.networks.many_networks import MANY, SIDE, train_many, walk_many
from services.networks.training_service import ACTIVATIONS, Net, Plan, _grid, sigmoid, walk

SEEN = make_points("moons", 90, 0.15, 0, 0)
UNSEEN = make_points("moons", 300, 0.15, 0, 1)


@pytest.mark.parametrize("optimizer", ["adam", "momentum", "sgd"])
@pytest.mark.parametrize("activation", ["tanh", "relu", "sigmoid"])
def test_side_by_side_is_the_same_as_alone(optimizer, activation):
    plan = Plan((5, 4), activation, "xavier", optimizer, 0.02, 32, 0.001, epochs=12)
    net = Net(plan.layers, ACTIVATIONS[activation])
    plans = [replace(plan, seed=seed) for seed in range(4)]
    alone = [walk(net, one, SEEN)[0] for one in plans]
    for epoch, w, alive in walk_many(net, plans, SEEN):
        assert alive.all()
        assert w == pytest.approx(np.stack([path[epoch] for path in alone]), abs=1e-9)
    assert epoch == 12


def test_the_answer_holds_the_numbers_of_every_network():
    plan = Plan((6,), epochs=100, seed=20)
    found = train_many(plan, SEEN, UNSEEN)
    # The seed 20 lies in the second block of sixteen.
    assert found["seeds"] == list(range(16, 32)) and found["ended"] == [None] * MANY
    assert found["epochs"][0] == 0 and found["epochs"][-1] == 100
    assert len(found["pictures"]) == len(found["epochs"]) == len(found["right_seen"]) <= 60
    net = Net((6,), ACTIVATIONS["tanh"])
    path, _ = walk(net, plan, SEEN)
    shown = np.frombuffer(b64decode(found["pictures"][-1]), np.uint8).reshape(MANY, SIDE * SIDE)
    chance = sigmoid(net.outputs(path[-1], _grid(SIDE))[-1][:, 0])
    assert shown[4] / 255 == pytest.approx(chance, abs=0.5 / 255 + 1e-6)
    says = net.outputs(path[-1], UNSEEN.x)[-1][:, 0] > 0
    assert found["right_unseen"][-1][4] == pytest.approx((says == (UNSEEN.y == 1)).mean())


def test_a_network_that_blows_up_does_not_harm_the_others():
    plan = Plan((3,), "relu", "large", "sgd", rate=60, batch=90, epochs=60)
    net = Net((3,), ACTIVATIONS["relu"])
    plans = [replace(plan, seed=seed) for seed in range(MANY)]
    alone = [walk(net, one, SEEN) for one in plans]
    ends = [None if how == "finished" else len(path) for path, how in alone]
    assert None in ends and len(set(ends)) > 1
    found = train_many(plan, SEEN, UNSEEN)
    assert found["ended"] == ends
    assert np.isfinite(found["right_seen"]).all()


def test_only_a_few_find_the_rule_in_the_example():
    """The text in the web client says so."""
    plan = Plan((3,), "relu", rate=0.05)
    seen, unseen = make_points("squares", 200, 0.05, 0, 0), make_points("squares", 1000, 0.05, 0, 1)
    right = train_many(plan, seen, unseen)["right_unseen"][-1]
    assert 2 <= sum(share > 0.95 for share in right) <= 6


def test_too_much_work_is_refused():
    with pytest.raises(InvalidInput, match="too long"):
        train_many(Plan((32,) * 8, epochs=1000), SEEN, UNSEEN)


def test_over_http(client, post):
    found = post("/train_many", layers=[4], epochs=6, rows=40)
    assert len(found["seeds"]) == MANY
    assert client.post("/train_many", json={"layers": [0]}).status_code == 400
