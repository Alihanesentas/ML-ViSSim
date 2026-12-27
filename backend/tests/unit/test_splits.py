"""Train, validation and test: every score has to be that of exactly its own points."""

from base64 import b64decode

import numpy as np
import pytest

from core.errors import InvalidInput
from services.data.plane_data import Points, make_points
from services.networks.many_networks import MANY, SIDE
from services.networks.split_service import PARTS, divide, train_splits
from services.networks.training_service import ACTIVATIONS, Net, Plan, _grid, sigmoid, walk

POINTS = make_points("moons", 90, 0.2, 0.1, 0)
WORLD = make_points("moons", 500, 0.2, 0.1, 1)


@pytest.mark.parametrize("rows", [10, 57, 1000])
def test_every_point_lies_in_exactly_one_part(rows):
    parts = divide(rows, 0.2, 0.1, 3)
    assert sorted(np.concatenate(parts)) == list(range(rows))
    assert [len(part) for part in parts][1:] == [round(0.2 * rows), round(0.1 * rows)]


def test_another_share_for_validation_leaves_the_test_alone():
    assert (divide(200, 0.1, 0.2, 5)[2] == divide(200, 0.4, 0.2, 5)[2]).all()
    assert (divide(200, 0.1, 0.2, 5)[2] != divide(200, 0.1, 0.2, 6)[2]).any()


@pytest.mark.parametrize("vary", ["split", "start"])
def test_every_score_is_that_of_a_training_alone(vary):
    plan = Plan((5,), epochs=30, seed=20)
    found = train_splits(plan, POINTS, WORLD, 0.2, 0.3, 35, vary)
    assert found["seeds"] == list(range(32, 48) if vary == "split" else range(16, 32))
    k = 7
    seed = found["seeds"][k]
    split = divide(90, 0.2, 0.3, seed if vary == "split" else 35)
    alone = Plan((5,), epochs=30, seed=20 if vary == "split" else seed)
    net = Net((5,), ACTIVATIONS["tanh"])
    path, _ = walk(net, alone, Points(POINTS.x[split[0]], POINTS.y[split[0]]))
    member = np.frombuffer(b64decode(found["parts"]), np.uint8).reshape(MANY, 90)[k]
    for part, (name, rows) in enumerate(zip(PARTS, split, strict=True)):
        assert sorted(np.flatnonzero(member == part)) == sorted(rows)
        assert found["sizes"][name] == len(rows)
        for epoch in (0, 11, 30):
            own = Points(POINTS.x[rows], POINTS.y[rows])
            assert found["loss"][name][epoch][k] == pytest.approx(net.loss(path[epoch], own))
            good = (net.outputs(path[epoch], own.x)[-1][:, 0] > 0) == (own.y == 1)
            assert found["right"][name][epoch][k] == pytest.approx(good.mean())
    assert found["loss"]["world"][30][k] == pytest.approx(net.loss(path[30], WORLD))
    shown = np.frombuffer(b64decode(found["pictures"][30]), np.uint8).reshape(MANY, -1)[k]
    chance = sigmoid(net.outputs(path[30], _grid(SIDE))[-1][:, 0])
    assert shown / 255 == pytest.approx(chance, abs=0.5 / 255 + 1e-6)
    bits = np.frombuffer(b64decode(found["hits"][30]), np.uint8).reshape(MANY, -1)[k]
    good = (net.outputs(path[30], POINTS.x)[-1][:, 0] > 0) == (POINTS.y == 1)
    assert (np.unpackbits(bits)[:90] == good).all()


def test_the_best_frame_has_the_lowest_loss_on_validation():
    found = train_splits(Plan((8,), rate=0.05, epochs=150), POINTS, WORLD, 0.2, 0.2, 0)
    validation = np.array(found["loss"]["validation"])
    assert len(found["best"]) == MANY and len(validation) == len(found["epochs"]) <= 102
    assert (validation[found["best"], range(MANY)] == validation.min(axis=0)).all()


def test_too_much_work_is_refused():
    with pytest.raises(InvalidInput, match="too long"):
        train_splits(Plan((32,) * 8, epochs=1000), POINTS, WORLD, 0.2, 0.2, 0)


def test_over_http(client, post):
    found = post("/train_splits", layers=[4], epochs=6, rows=40, validation=25, test=10)
    assert found["sizes"] == {"train": 26, "validation": 10, "test": 4, "world": 2000}
    smallest = post("/train_splits", layers=[2], epochs=2, rows=10, validation=5, test=5)
    assert smallest["sizes"]["validation"] == smallest["sizes"]["test"] == 1
    for bad in ({"test": 50}, {"validation": 0}, {"vary": "all"}, {"split_seed": -1}):
        assert client.post("/train_splits", json=bad).status_code == 400
