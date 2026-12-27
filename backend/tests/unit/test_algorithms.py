import json

import numpy as np
import pytest

from algorithms import ALGORITHMS
from models import MODELS
from services import DataService
from services.surfaces.simulation_service import SimulationService

DATA = DataService().generate("curve", seed=1)
CURVE = MODELS.get("curve_regression")
START = np.array(CURVE.view(DATA).start)
RUN = SimulationService().run


def algorithm(name, **settings):
    return ALGORITHMS.get(name)(settings)


@pytest.mark.parametrize(
    ("name", "settings"),
    [
        ("GradientDescent", {"learning_rate": 0.05}),
        ("Momentum", {}),
        ("Nesterov", {}),
        ("Adam", {}),
        ("Newton", {}),
    ],
)
def test_slopes_lead_to_the_minimum(name, settings):
    run = RUN(CURVE, algorithm(name, **settings), DATA, START, 2000)
    assert run["stopped"] == "minimum"
    assert [run["w0"][-1], run["w1"][-1]] == pytest.approx(CURVE.minimum(DATA), abs=1e-4)


def test_rmsprop_trembles_around_the_minimum():
    """Its steps never get much shorter than the learning rate, so it gets near and stays near."""
    run = RUN(CURVE, algorithm("RMSProp", learning_rate=0.01), DATA, START, 800)
    assert run["stopped"] == "step_limit"
    assert max(run["excess_cost"][-100:]) < 1e-3


def test_newton_needs_one_step_for_a_bowl():
    assert RUN(CURVE, algorithm("Newton"), DATA, START, 10)["steps"] == 1


def test_momentum_is_faster_in_a_long_valley():
    plain, rolling = (
        RUN(CURVE, algorithm(name, learning_rate=0.05), DATA, START, 5000)["steps"]
        for name in ("GradientDescent", "Momentum")
    )
    assert rolling < plain / 2


def test_first_adam_step_is_as_long_as_the_learning_rate():
    """Adam divides the slope by its own size, so its first step does not depend on the slope."""
    run = RUN(CURVE, algorithm("Adam", learning_rate=0.03), DATA, START, 1)
    moved = [abs(run[w][1] - run[w][0]) for w in ("w0", "w1")]
    assert moved == pytest.approx([0.03, 0.03], rel=1e-6)


def test_random_algorithms_repeat_exactly():
    for name in ("StochasticGradientDescent", "RandomSearch"):
        first, again, other = (
            RUN(CURVE, algorithm(name, seed=s), DATA, START, 30)["cost"] for s in (1, 1, 2)
        )
        assert first == again != other


def test_all_rows_make_stochastic_descent_plain():
    settings = {"learning_rate": 0.05}
    plain = RUN(CURVE, algorithm("GradientDescent", **settings), DATA, START, 50)
    rows = algorithm("StochasticGradientDescent", batch_size=10**5, **settings)
    assert RUN(CURVE, rows, DATA, START, 50)["cost"] == pytest.approx(plain["cost"], rel=1e-12)


def test_random_search_never_climbs():
    assert (np.diff(RUN(CURVE, algorithm("RandomSearch"), DATA, START, 200)["cost"]) <= 0).all()


def test_brute_force_ends_and_knows_its_best_point():
    run = RUN(CURVE, algorithm("BruteForce", resolution=5), DATA, START, 100)
    assert run["stopped"] == "finished" and run["steps"] == 25
    assert run["cost"][run["best_step"]] == min(run["cost"]) < run["cost"][-1]


def test_where_a_walk_can_end():
    neuron, hills = MODELS.get("neuron"), MODELS.get("styblinski_tang")
    wave = DataService().generate("wave")
    descent = algorithm("GradientDescent", learning_rate=0.02)
    assert RUN(neuron, descent, wave, np.zeros(2), 100)["stopped"] == "saddle"
    assert RUN(hills, descent, DATA, np.array([3.0, 3]), 500)["stopped"] == "local_minimum"
    assert RUN(hills, descent, DATA, np.array([-3.0, -3]), 500)["stopped"] == "minimum"
    assert RUN(hills, descent, DATA, np.array([3.0, 3]), 3)["stopped"] == "step_limit"
    wild = RUN(hills, algorithm("GradientDescent", learning_rate=1), DATA, np.array([3.0, 3]), 500)
    assert wild["stopped"] == "diverged"
    assert np.isfinite(wild["cost"]).all()


@pytest.mark.parametrize("name", [a.name for a in ALGORITHMS])
def test_single_steps_equal_a_run(post, name):
    """A client that steps gets the same path, even if it rounds positions to single precision."""
    chosen = {"model": "curve_regression", "algorithm": name, "hyperparameters": {}}
    data_id = post("/generate_data", pattern="curve")["id"]
    run = post("/run_simulation", **chosen, data_id=data_id, start=[1.5, 0.5], max_steps=25)
    w, state = [1.5, 0.5], ""
    for i in range(run["steps"]):
        answer = post(
            "/calculate_next_step",
            **chosen,
            data_id=data_id,
            current_w=np.float32(w).tolist(),
            iteration=i,
            state=state,
        )
        w, state = answer["w"], answer["state"]
        assert (w, answer["cost"]) == ([run["w0"][i + 1], run["w1"][i + 1]], run["cost"][i + 1])


def test_moving_the_point_clears_the_memory(step):
    settings = {"algorithm": "Momentum", "hyperparameters": {}}
    state = step(**settings).get_json()["state"]
    fresh = step(**settings, current_w=[1, 1]).get_json()
    assert step(**settings, current_w=[1, 1], state=state).get_json() == fresh


@pytest.mark.parametrize(
    "state",
    [
        "x",
        "[]",
        "{}",
        "1",
        json.dumps({"w": [1], "memory": {}}),
        json.dumps({"w": [1, 2], "memory": {"velocity": [1, 2, 3]}}),
        json.dumps({"w": [1, 2], "memory": {"velocity": "x"}}),
        '{"w": [NaN, 1], "memory": {}}',
        '{"w": [1, 2], "memory": []}',
        "[" * 100_000,
    ],
)
def test_a_broken_state_is_refused(step, state):
    answer = step(state=state)
    assert answer.status_code == 400
    assert "state" in answer.get_json()["error"]


@pytest.mark.parametrize("batch_size", [1, 16, 40, 100])
def test_an_epoch_reads_every_row_once(batch_size):
    data = DataService().generate("line", 40, 0.3, 0, 0, "")
    read = []

    class Watched:
        def calculate_gradient_at_point(self, rows, w):
            read.extend(rows.x.tolist())
            return np.zeros(2)

    algorithm = ALGORITHMS.get("StochasticGradientDescent")({"batch_size": batch_size})
    orders = []
    step = 0
    for epoch in range(3):
        while algorithm.epochs(step, data) < epoch + 1:
            algorithm.step(Watched(), data, np.zeros(2), step, {})
            step += 1
        assert algorithm.epochs(step, data) == epoch + 1
        assert sorted(read) == sorted(data.x.tolist())
        orders.append(tuple(read))
        read.clear()
    assert len(set(orders)) == 3


def test_steps_and_epochs(post):
    body = {"model": "linear_regression", "data_id": "default_data", "start": [1, 1]}
    rows = post("/generate_data", pattern="line", samples=100)["id"]
    settings = {"batch_size": 30}
    body |= {"data_id": rows, "max_steps": 8, "hyperparameters": settings}
    run = post("/run_simulation", algorithm="StochasticGradientDescent", **body)
    assert run["epoch"] == pytest.approx([0, 0.3, 0.6, 0.9, 1, 1.3, 1.6, 1.9, 2])
    body["hyperparameters"] = {}
    assert post("/run_simulation", algorithm="Adam", **body)["epoch"] == list(range(9))
    body["model"] = "himmelblau"
    assert set(post("/run_simulation", algorithm="Adam", **body)["epoch"]) == {None}
