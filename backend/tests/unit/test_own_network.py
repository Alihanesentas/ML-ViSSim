"""Own points and own activations for the whole network."""

import numpy as np
import pytest

from app import create_app
from core.errors import InvalidInput
from models.activations import ACTIVATIONS
from models.own_activation import activation_of
from services.data.own_points import own_points, part, read_points
from services.data.plane_data import make_points
from services.networks.training_service import Net

PLAN = {"layers": [5, 4], "epochs": 30, "rows": 60, "rate": 0.02}


def post(path, **body):
    return create_app().test_client().post(path, json=body)


# ---- Activations


@pytest.mark.parametrize(
    ("formula", "name"),
    [("tanh(z)", "tanh"), ("1 / (1 + exp(-z))", "sigmoid"), ("max(z, 0)", "relu"),
     ("ln(1 + exp(z))", "softplus"), ("sin(z)", "sine")],
)  # fmt: skip
def test_typed_in_it_trains_like_the_built_in_one(formula, name):
    ours = post("/train_network", **PLAN, activation=formula).get_json()["history"]
    theirs = post("/train_network", **PLAN, activation=name).get_json()["history"]
    assert ours["loss_seen"] == pytest.approx(theirs["loss_seen"], rel=1e-9)
    assert np.array(ours["slopes"]) == pytest.approx(np.array(theirs["slopes"]), rel=1e-7)


@pytest.mark.parametrize("formula", ["z * sigmoid(z)", "sin(z) + z / 2", "exp(-z^2)", "z^3 / 9"])
def test_the_slope_of_the_whole_network_is_the_measured_one(formula):
    net, points = Net((4, 3), activation_of(formula)), make_points("moons", 30, 0.1, 0, 0)
    w = net.begin("xavier", np.random.default_rng(1))
    steps = 1e-6 * np.eye(w.size)
    measured = (net.loss(w + steps, points) - net.loss(w - steps, points)) / 2e-6
    assert net.slope(w, points.x, points.y) == pytest.approx(measured, abs=1e-8)


@pytest.mark.parametrize(
    ("formula", "why"),
    [("x + z", "only use z"), ("3", "needs z"), ("ln(z)", "no value at z = -20"),
     ("1 / z", "no value at z = 0"), ("sin(", "ends too early"), ("", "")],
)  # fmt: skip
def test_what_is_no_activation_is_refused(formula, why):
    for path, body in (("/read_activation", {"formula": formula}),):
        answer = post(path, **body)
        assert answer.status_code == 400 and why in answer.get_json()["error"]
    if formula:
        assert post("/train_network", **PLAN, activation=formula).status_code == 400


@pytest.mark.parametrize(
    "path", ["train_network", "train_many", "train_algorithms", "train_splits"]
)
@pytest.mark.parametrize("formula", ["exp(z)", "z^3", "exp(-z) - z^2"])
@pytest.mark.parametrize("layers", [[4], [4, 4], [4, 4, 4]])
def test_one_that_explodes_ends_the_training_and_nothing_else(path, formula, layers):
    """Every number in the answer is still a number."""
    plan = PLAN | {"activation": formula, "rate": 3, "optimizer": "sgd", "layers": layers}
    answer = post(f"/train_{path}", **plan)
    assert answer.status_code in (200, 400)
    assert "NaN" not in answer.text and "Infinity" not in answer.text


def test_the_known_ones_are_untouched():
    assert not any(a.own for a in ACTIVATIONS.values())
    assert activation_of("tanh") is ACTIVATIONS["tanh"]


# ---- Points


def drawn(count=40):
    points = make_points("clouds", count, 0, 0, 0)
    return {"x": points.x.round(2).tolist(), "y": points.y.astype(int).tolist()}


def test_own_points_are_learned_from_and_a_part_is_kept_aside():
    given = drawn()
    answer = post("/train_network", **PLAN, shape="own", points=given).get_json()
    assert (len(answer["points"]["y"]), answer["new"]) == (28, 12)
    assert all(point in given["x"] for point in answer["points"]["x"])
    assert answer["history"]["right_unseen"][-1] == 1


def test_the_parts_have_the_same_share_of_both_classes():
    points = own_points({"x": [[k / 50, 0] for k in range(50)], "y": [0] * 40 + [1] * 10})
    seen, new = part(points, 3)
    assert ((seen.y == 1).sum(), (new.y == 1).sum()) == (7, 3)
    together = np.concatenate([seen.x, new.x])[:, 0]
    assert sorted(together) == sorted(points.x[:, 0])


def test_the_split_counts_its_own_new_points():
    body = PLAN | {"shape": "own", "points": drawn(60), "layers": [3]}
    answer = post("/train_splits", **body).get_json()
    assert answer["sizes"] == {"train": 26, "validation": 8, "test": 8, "world": 18}


@pytest.mark.parametrize(
    "points",
    [None, {}, [], {"x": [[0, 0]] * 9, "y": [0] * 9}, {"x": [[0, 0]] * 12, "y": [0, 1]},
     {"x": [[0, 9]] * 12, "y": [0, 1] * 6}, {"x": [[0, None]] * 12, "y": [0, 1] * 6},
     {"x": [[0, 1, 2]] * 12, "y": [0, 1] * 6}, {"x": [[0, 0]] * 12, "y": [0, 2] * 6},
     {"x": [], "y": []}, {"x": [[0, 0]] * 2002, "y": [0, 1] * 1001}],
)  # fmt: skip
def test_what_are_no_points_is_refused(points):
    assert post("/train_network", **PLAN, shape="own", points=points).status_code == 400


TABLE = "height;weight;age;smokes\n" + "\n".join(
    f"{150 + k},5;{50 + k * 3 % 37};{20 + k};{'yes' if k % 3 else 'no'}" for k in range(30)
)


def test_a_table_becomes_points():
    read = read_points(TABLE + "\n;60;30;yes", None, None, None)
    assert read["numbers"] == ["height", "weight", "age"] and read["classes"] == ["smokes"]
    assert read["chosen"] == {"x1": "height", "x2": "weight", "label": "smokes"}
    assert read["names"] == ["no", "yes"] and read["rows"] == 31
    points = read["points"]
    assert len(points["y"]) == 30 and points["y"][:4] == [0, 1, 1, 0]
    assert np.min(points["x"], axis=0).tolist() == [-1.5, -1.5]
    assert np.max(points["x"], axis=0).tolist() == [1.5, 1.5]
    assert read_points(TABLE, "age", "height", "smokes")["chosen"]["x1"] == "age"
    assert post("/train_network", **PLAN, shape="own", points=points).status_code == 200


def test_a_large_table_is_drawn_from():
    rows = "\n".join(f"{k},{k * 7 % 101},{k % 2}" for k in range(5000))
    read = read_points("a,b,c\n" + rows, None, None, None)
    assert read["rows"] == 5000 and len(read["points"]["y"]) == 2000


@pytest.mark.parametrize(
    "table",
    ["a,b\n1,2\n3,4\n5,6", "a,c\n1,x\n2,y\n3,x", "a,a,c\n1,2,x\n2,3,y", "", "a,b,c\n1,2,x\n1,,y"],
)
def test_a_table_without_two_classes_is_explained(table):
    with pytest.raises(InvalidInput):
        read_points(table, None, None, None)
