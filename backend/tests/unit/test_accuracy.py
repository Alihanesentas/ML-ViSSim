import math
from fractions import Fraction

import numpy as np
import pytest

from models import LinearRegression
from services import DataService, Dataset
from services.surfaces.analysis_service import analyze, gradient_error

MODEL = LinearRegression()


@pytest.fixture(scope="module")
def data():
    return DataService().get_data("default_data")


def test_minimum_against_exact_fractions():
    rng = np.random.default_rng(1)
    x, y = rng.normal(3, 2, 40), rng.normal(size=40)
    fx, fy, n = [Fraction(v) for v in x], [Fraction(v) for v in y], 40
    sx, sy = sum(fx), sum(fy)
    sxx, sxy = sum(v * v for v in fx), sum(a * b for a, b in zip(fx, fy, strict=True))
    w1 = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    w0 = (sy - w1 * sx) / n
    data = Dataset("t", "t", x, y)
    assert MODEL.minimum(data) == pytest.approx([float(w0), float(w1)], rel=1e-13)

    w = np.array([float(w0) + 1e-6, float(w1)])
    exact = sum(((Fraction(w[0]) - w0) + (Fraction(w[1]) - w1) * v) ** 2 for v in fx) / (2 * n)
    # The plain difference of the two costs has no right digit left beyond the fourth.
    assert MODEL.excess_cost(data, w) == pytest.approx(float(exact), rel=1e-8)


def test_cost_against_an_exact_sum(data):
    w = np.array([0.3, -0.7])
    exact = math.fsum((w[0] + w[1] * x - y) ** 2 for x, y in zip(data.x, data.y, strict=True))
    assert MODEL.calculate_cost(data, w) == pytest.approx(exact / 2 / data.size, rel=1e-14)


def test_slope_and_curvature_formulas(data):
    assert gradient_error(MODEL, data) < 1e-8
    numeric = super(LinearRegression, MODEL).calculate_hessian(data, np.array([1.0, 2.0]))
    assert MODEL.calculate_hessian(data, np.zeros(2)) == pytest.approx(numeric, abs=1e-9)


def test_a_wrong_slope_is_noticed(data):
    class Wrong(LinearRegression):
        def calculate_gradient_at_point(self, data, w):
            return super().calculate_gradient_at_point(data, w) * [1, 1.001]

    assert gradient_error(Wrong(), data) > 1e-4


def test_steps_follow_the_exact_solution(step, data):
    """Gradient descent on a parabola has a closed form: w_k = w* + (I - rate H)^k (w_0 - w*)."""
    rate, w = 0.3, [6.0, -6.0]
    lowest, curvature = MODEL.minimum(data), MODEL.calculate_hessian(data, np.zeros(2))
    for _ in range(40):
        w = step(current_w=w, hyperparameters={"learning_rate": rate}).get_json()["w"]
    shrink = np.linalg.matrix_power(np.eye(2) - rate * curvature, 40)
    assert w == pytest.approx(lowest + shrink @ (np.array([6.0, -6.0]) - lowest), abs=1e-14)


def test_largest_stable_learning_rate(step, data):
    limit = analyze(MODEL, data)["learning_rate"]["largest_stable"]
    for factor, grows in ((0.98, False), (1.02, True)):
        w, costs = [3.0, 3.0], []
        for _ in range(60):
            answer = step(current_w=w, hyperparameters={"learning_rate": limit * factor}).get_json()
            w = answer["w"]
            costs.append(answer["excess_cost"])
        assert (costs[-1] > costs[0]) == grows


def test_a_slow_walk_has_not_arrived(step):
    """The old rule, "the cost changed by less than 0.0001", stopped at 1.5 times the lowest."""
    w, cost = [0.5, 0.4], math.inf
    for _ in range(4000):
        answer = step(current_w=w, hyperparameters={"learning_rate": 0.001}).get_json()
        if abs(cost - answer["cost"]) < 1e-4:
            break
        w, cost = answer["w"], answer["cost"]
    assert answer["cost"] > 1.4 * (answer["cost"] - answer["excess_cost"])
    assert not answer["converged"]


def test_arriving(step, data):
    assert step(current_w=MODEL.minimum(data).tolist()).get_json()["converged"]


def test_error_of_the_mesh(client):
    """For a parabola the error is curvature * step^2 / 8 along an edge, so it can be checked."""
    coarse = client.get("/get_cost_surface").get_json()["accuracy"]
    fine = client.get("/get_cost_surface?resolution=39").get_json()["accuracy"]
    # mean(x) = 0 and mean(x^2) = 1 make the longest edge, the diagonal, bend by 2 * step^2 / 8.
    assert coarse["max_error"] == pytest.approx((20 / 19) ** 2 / 4, rel=1e-9)
    assert fine["max_error"] == pytest.approx(coarse["max_error"] / 4, rel=1e-9)


@pytest.mark.parametrize("query", ["resolution=1", "resolution=x", "bound=0", "bound=nan"])
def test_wrong_surface_settings(client, query):
    assert client.get(f"/get_cost_surface?{query}").status_code == 400


def test_analysis(client):
    facts = client.get("/analyze").get_json()
    assert facts["condition_number"] == pytest.approx(1)
    assert facts["learning_rate"]["largest_stable"] == pytest.approx(2)
    assert facts["gradient_error"] < 1e-8


@pytest.mark.parametrize("scale", [0.01, 1, 40, 5000])
def test_suggested_learning_rate_works_for_any_unit(scale):
    x = np.random.default_rng(2).normal(size=50) * scale
    data = Dataset("t", "t", x, 3 * x + 1)
    rates = analyze(MODEL, data)["learning_rate"]
    assert 0 < rates["suggested"] <= min(0.1, rates["largest_stable"] / 2)


def test_a_valley_with_a_flat_floor():
    facts = analyze(MODEL, Dataset("t", "t", [2.0, 2.0, 2.0], [1.0, 2.0, 3.0]))
    assert facts["condition_number"] is None
    assert facts["curvature"][0] == 0
    assert facts["minimum"]["cost"] == pytest.approx(1 / 3)


def test_a_step_of_gradient_descent_never_turns(post):
    run = post(
        "/run_simulation",
        model="rosenbrock",
        data_id="default_data",
        algorithm="GradientDescent",
        hyperparameters={"learning_rate": 0.005},
        start=[-0.75, 1.5],
        max_steps=50,
    )
    assert run["turn"][-1] is None
    assert max(run["turn"][:-1]) < 1e-6
    # The two parts of the slope are the slope.
    for k, norm in enumerate(run["gradient_norm"]):
        assert math.hypot(run["slope0"][k], run["slope1"][k]) == pytest.approx(norm)


def test_the_numbers_in_the_saddle_example(post):
    """The text of the example in the web client names these steps."""
    data_id = post("/generate_data", pattern="wave", samples=200, noise=0.3, seed=1)["id"]
    body = {"model": "neuron", "data_id": data_id, "start": [0.02, -0.03]}
    for algorithm, rate, steps in (("GradientDescent", 0.1, 51), ("RMSProp", 0.05, 7)):
        settings = {"learning_rate": rate}
        run = post("/run_simulation", **body, algorithm=algorithm, hyperparameters=settings)
        first = run["excess_cost"][0]
        lower = next(k for k, excess in enumerate(run["excess_cost"]) if excess < 0.9 * first)
        assert lower == steps


def test_newton_turns_towards_the_minimum(post):
    """In a parabola the step leads straight to the lowest point, whatever the slope says."""
    query = {"model": "curve_regression", "data_id": "default_data"}
    start = [3.0, -2.0]
    run = post("/run_simulation", **query, algorithm="Newton", start=start, max_steps=5)
    step = [run["w0"][1] - start[0], run["w1"][1] - start[1]]
    down = [-run["slope0"][0], -run["slope1"][0]]
    cosine = (step[0] * down[0] + step[1] * down[1]) / math.hypot(*step) / math.hypot(*down)
    assert run["turn"][0] == pytest.approx(math.degrees(math.acos(cosine)), abs=1e-6)
    assert run["turn"][0] > 1
