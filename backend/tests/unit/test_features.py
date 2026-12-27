"""What a network is given of a point."""

import re
from pathlib import Path

import numpy as np
import pytest

from app import create_app
from models.activations import ACTIVATIONS
from services.data.plane_data import make_points
from services.networks.features import FEATURES, MOST, PLANE, seen
from services.networks.many_networks import train_many
from services.networks.training_service import Net, Plan, TrainingService, walk

RING = make_points("circles", 200, 0.05, 0, 0), make_points("circles", 1000, 0.05, 0, 1)
ALL = tuple(FEATURES)


def test_every_feature_by_hand():
    a, b = 0.7, -1.2
    by_hand = [a, b, 0.49, 1.44, -0.84, np.sin(2.1), np.sin(-3.6)]
    assert seen(np.array([[a, b]]), ALL)[0] == pytest.approx(by_hand)
    many = np.random.default_rng(0).normal(size=(3, 5, 2))
    assert seen(many, ALL).shape == (3, 5, 7)
    assert seen(many, PLANE) is many


@pytest.mark.parametrize("features", [("x1",), ("x2", "product"), ALL])
def test_the_slope_is_the_one_of_the_loss(features):
    net = Net((4, 3), ACTIVATIONS["tanh"], features)
    assert net.sizes[0] == len(features)
    w = net.begin("xavier", np.random.default_rng(1))
    slope = net.slope(w, RING[0].x, RING[0].y)
    steps = 1e-6 * np.eye(net.count)
    measured = (net.loss(w + steps, RING[0]) - net.loss(w - steps, RING[0])) / 2e-6
    assert slope == pytest.approx(measured, abs=1e-8)


def test_one_neuron_parts_a_ring_when_it_sees_squares():
    def score(features):
        plan = Plan(layers=(1,), rate=0.05, features=features)
        return TrainingService().train(plan, *RING)["history"]["right_unseen"][-1]

    assert score(PLANE) < 0.8
    assert score(("x1_squared", "x2_squared")) > 0.97


def test_the_first_of_sixteen_is_the_single_training():
    plan = Plan(layers=(3,), epochs=5, features=("x1", "sin_x2"))
    net = Net(plan.layers, ACTIVATIONS["tanh"], plan.features)
    path, _ = walk(net, plan, RING[0])
    right = ((net.outputs(path[-1], RING[0].x)[-1][:, 0] > 0) == (RING[0].y == 1)).mean()
    assert train_many(plan, *RING)["right_seen"][-1][0] == pytest.approx(right)


@pytest.mark.parametrize("features", [[], ["x3"], ["x1", "x1"], "x1", [1], None])
def test_wrong_features_are_refused(features):
    client = create_app().test_client()
    assert client.post("/train_network", json={"features": features}).status_code == 400


def test_the_order_of_the_request_does_not_matter():
    client = create_app().test_client()
    one, two = (
        client.post("/train_network", json={"features": names, "epochs": 3, "rows": 20}).get_json()
        for names in (["product", "x1"], ["x1", "product"])
    )
    assert one == two


def test_the_page_knows_the_same_features():
    text = (
        Path(__file__).resolve().parents[3] / "frontend" / "js" / "network" / "features.js"
    ).read_text("utf-8")
    assert dict(re.findall(r'^  (\w+): \["(.+?)"', text, re.M)) == {
        name: label for name, (label, _) in FEATURES.items()
    }


def test_a_typed_in_feature_is_calculated_and_learned_from():
    a, b = 0.7, -1.2
    assert seen(np.array([[a, b]]), ("x1", "sin(3 x1) * x2"))[0] == pytest.approx(
        [a, np.sin(2.1) * -1.2]
    )
    net = Net((4,), ACTIVATIONS["tanh"], ("x1", "exp(x1 - x2^2)", "max(x1, x2)"))
    w = net.begin("xavier", np.random.default_rng(1))
    steps = 1e-6 * np.eye(net.count)
    measured = (net.loss(w + steps, RING[0]) - net.loss(w - steps, RING[0])) / 2e-6
    assert net.slope(w, RING[0].x, RING[0].y) == pytest.approx(measured, abs=1e-8)


def test_a_typed_in_square_learns_like_the_known_one():
    client = create_app().test_client()
    plan = {"layers": [2], "epochs": 5, "rows": 40}
    known, typed = (
        client.post("/train_network", json=plan | {"features": names}).get_json()
        for names in (["x1", "x1_squared"], ["x1", "x1 * x1"])
    )
    assert known["history"] == typed["history"]


@pytest.mark.parametrize("path", ["train_many", "train_algorithms", "train_splits"])
def test_typed_in_features_work_in_every_view(path):
    plan = {"features": ["x1", "x1^2 + x2^2"], "epochs": 3, "rows": 40, "layers": [2]}
    assert create_app().test_client().post(f"/{path}", json=plan).status_code == 200


@pytest.mark.parametrize(
    ("formula", "why"),
    [
        ("a * x1", "only use x1 and x2, not a"),
        ("2 + 3", "needs x1 or x2"),
        ("log(x1)", "no value"),
        ("1 / x1", "no value"),
        ("exp(9 x1)", "above 1000"),
        ("sin(x1", "missing"),
        ("__import__('os')", "cannot be read"),
        ("", "formula"),
    ],
)
def test_what_is_no_feature_is_refused_with_a_reason(formula, why):
    client = create_app().test_client()
    answer = client.post("/read_feature", json={"formula": formula})
    assert answer.status_code == 400 and why in answer.get_json()["error"]
    assert client.post("/train_network", json={"features": [formula]}).status_code == 400


def test_there_is_room_for_many_features():
    client = create_app().test_client()
    names = [f"sin({k} x1)" for k in range(1, MOST + 1)]
    plan = {"features": names, "epochs": 2, "rows": 20, "layers": [2]}
    assert client.post("/train_network", json=plan).status_code == 200
    plan["features"] = [*names, "x2"]
    assert client.post("/train_network", json=plan).status_code == 400
