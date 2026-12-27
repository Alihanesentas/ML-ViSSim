"""Every algorithm that trains a network."""

from dataclasses import replace

import numpy as np
import pytest

from algorithms.schedules import PLANS
from core.errors import InvalidInput
from models.activations import ACTIVATIONS
from services.data.plane_data import make_points
from services.networks.many_networks import train_algorithms, walk_many
from services.networks.optimizers import OPTIMIZERS, Steps
from services.networks.training_service import Net, Plan, walk

SEEN, UNSEEN = make_points("moons", 90, 0.15, 0, 0), make_points("moons", 400, 0.15, 0, 1)
PLAN = Plan((5, 4), penalty=0.001, epochs=12)
NET = Net(PLAN.layers, ACTIVATIONS["tanh"])


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_side_by_side_is_the_same_as_alone(name):
    plan = replace(PLAN, optimizer=name, rate=OPTIMIZERS[name].rate, schedule="cosine")
    plans = [replace(plan, seed=seed) for seed in range(3)]
    alone = np.stack([walk(NET, one, SEEN)[0] for one in plans])
    for epoch, w, alive in walk_many(NET, plans, SEEN):
        assert alive.all()
        assert w == pytest.approx(alone[:, epoch], abs=1e-8)


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_all_of_them_learn(name):
    plan = Plan((6, 6), optimizer=name, rate=OPTIMIZERS[name].rate, epochs=150)
    plan = replace(plan, batch=90) if OPTIMIZERS[name].whole else plan
    path, how = walk(net := Net((6, 6), ACTIVATIONS["tanh"]), plan, SEEN)
    losses = net.loss(path, SEEN)
    assert how == "finished" and losses[-1] < 0.65 * losses[0]


def test_muon_stretches_no_direction():
    plan, w = replace(PLAN, optimizer="muon", rate=1.0, penalty=0), np.zeros(NET.count)
    slope = np.random.default_rng(0).normal(size=NET.count)
    step = -Steps(plan, NET, 10)(w, lambda _: slope)
    for weights, _shifts in NET.parts(step):
        into, out = weights.shape
        sizes = np.linalg.svd(weights, compute_uv=False)
        assert sizes == pytest.approx(np.full(min(into, out), np.sqrt(max(1, out / into))))


def test_a_step_of_lamb_is_a_part_of_the_length_of_a_layer():
    plan, w = replace(PLAN, optimizer="lamb", rate=0.01, penalty=0), np.arange(1.0, NET.count + 1)
    slope = np.random.default_rng(0).normal(size=NET.count)
    step = Steps(plan, NET, 10)(w, lambda _: slope) - w
    for before, moved in zip(NET.parts(w), NET.parts(step), strict=True):
        for a, b in zip(before, moved, strict=True):
            assert np.linalg.norm(b) == pytest.approx(0.01 * np.linalg.norm(a))


def test_adafactor_agrees_with_rmsprop_when_rows_and_columns_say_it_all():
    """If the squares of a layer are a product of its rows and columns, nothing is left out."""
    plan = replace(PLAN, optimizer="adafactor", rate=0.1, penalty=0)
    slope = np.empty(NET.count)
    rng = np.random.default_rng(2)
    for weights, shifts in NET.parts(slope):
        weights[:] = np.outer(*(rng.uniform(1, 2, n) for n in weights.shape))
        shifts[:] = 1
    step = Steps(plan, NET, 10)(np.zeros(NET.count), lambda _: slope)
    assert step == pytest.approx(np.full(NET.count, -0.1))


def test_the_pull_of_adamw_is_no_part_of_the_slope():
    w, slope = np.ones(NET.count), np.full(NET.count, 0.5)
    plan = replace(PLAN, rate=0.1, penalty=0.2)
    plain, apart = (
        Steps(replace(plan, optimizer=name), NET, 10)(w, lambda _: slope)
        for name in ("adam", "adamw")
    )
    # Adam hides the penalty in the slope and then divides by its size: nothing is left of it.
    assert plain == pytest.approx(np.full(NET.count, 0.9))
    assert apart == pytest.approx(0.9 - 0.1 * 0.2 * NET.is_weight)


def test_a_plan_changes_the_rate_over_the_whole_training():
    steps = Steps(replace(PLAN, optimizer="sgd", rate=1.0, schedule="linear"), NET, 100)
    rates = []
    for _ in range(100):
        rates.append(steps.rate())
        steps(np.zeros(NET.count), lambda _: np.zeros(NET.count))
    assert rates[0] == 1 and rates[50] == pytest.approx(0.505) and rates[-1] < 0.03


def test_the_wall_shows_every_algorithm_from_the_same_beginning():
    found = train_algorithms(replace(PLAN, epochs=30), SEEN, UNSEEN)
    assert found["algorithms"] == list(OPTIMIZERS)
    assert len(found["pictures"]) == len(found["epochs"]) == len(found["right_seen"]) == 31
    assert len(set(found["right_unseen"][0])) == 1
    path, _ = walk(NET, replace(PLAN, epochs=30, optimizer="lion", rate=0.002), SEEN)
    right = ((NET.outputs(path[-1], UNSEEN.x)[-1][:, 0] > 0) == (UNSEEN.y == 1)).mean()
    assert found["right_unseen"][-1][found["algorithms"].index("lion")] == right
    with pytest.raises(InvalidInput, match="too long"):
        train_algorithms(Plan((32,) * 8, epochs=1000), SEEN, UNSEEN)


def test_over_http(client, post):
    choices = client.get("/network_choices").get_json()
    assert [o["name"] for o in choices["optimizer"]] == list(OPTIMIZERS)
    assert all(o["rate"] > 0 for o in choices["optimizer"])
    assert [s["name"] for s in choices["schedule"]] == list(PLANS)
    found = post("/train_algorithms", layers=[4], epochs=5, rows=40)
    assert len(found["ended"]) == len(OPTIMIZERS)
    post("/train_network", layers=[4], epochs=5, rows=40, optimizer="muon", schedule="one_cycle")
    assert client.post("/train_network", json={"schedule": "x"}).status_code == 400
