"""Independent checks for the search methods, a typed update and the world lab."""

from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import brute
from scipy.stats import ncx2
from test_lab_methods import settings

from algorithms.search import RandomSearch
from labs import world


@pytest.mark.parametrize("side", [4, 7])
def test_grid_against_scipy(post, side):
    # Neither the start nor a grid point is the exact minimum at (1, 1).
    def valley(point):
        x, y = point
        return (1 - x) ** 2 + 20 * (y - x**2) ** 2

    best, cost, grid, costs = brute(
        valley, [(-2, 2), (-2, 2)], Ns=side, full_output=True, finish=None
    )
    body = dict(
        model="rosenbrock",
        algorithm="BruteForce",
        data_id="default_data",
        hyperparameters={"resolution": side, "bound": 2},
        start=[-2, 2],
    )
    run = post("/run_simulation", **body, max_steps=side**2)
    points = np.column_stack((run["w0"], run["w1"]))
    np.testing.assert_allclose(points[1:], grid.reshape(2, -1).T, atol=1e-14, rtol=0)
    np.testing.assert_allclose(run["cost"][1:], costs.ravel(), atol=1e-13, rtol=1e-13)
    k = run["best_step"]
    assert points[k] == pytest.approx(best)
    assert run["cost"][k] == pytest.approx(cost)
    assert run["looks"] == list(range(side**2 + 1))
    assert run["stopped"] == "finished"
    partial = post("/run_simulation", **body, max_steps=side**2 - 1)
    assert partial["stopped"] == "step_limit"
    assert partial["looks"] == run["looks"][:-1]


@pytest.mark.parametrize("algorithm", ["BruteForce", "RandomSearch"])
def test_search_can_leave_a_saddle(post, algorithm):
    data = post("/generate_data", pattern="wave")["id"]
    run = post(
        "/run_simulation",
        model="neuron",
        data_id=data,
        start=[0, 0],
        algorithm=algorithm,
        hyperparameters={"resolution": 5, "bound": 2} if algorithm == "BruteForce" else {},
        max_steps=25,
    )
    assert min(run["cost"]) < run["cost"][0]


def test_local_minimum_stops_descent_but_a_search_can_continue(post):
    # The positive local minimum of (x**4 - 16*x**2 + 5*x)/2 on both axes.
    x = 2.746802770990837
    body = dict(model="styblinski_tang", data_id="default_data", current_w=[x, x])
    for method, options in [
        ("GradientDescent", {}),
        ("RandomSearch", {"reach": 5}),
        ("BruteForce", {"bound": x, "resolution": 3}),
    ]:
        step = post(
            "/calculate_next_step",
            **body,
            algorithm=method,
            hyperparameters=options,
            iteration=8 if method == "BruteForce" else 0,
        )
        assert step["w"] == pytest.approx([x, x])
        assert step["converged"] == (method == "GradientDescent")


def test_grid_work_for_multiple_starts(post):
    # On [-1, 1]², (1, 1) is the last of nine points and the global minimum.
    runs = post(
        "/try_starts",
        model="rosenbrock",
        data_id="default_data",
        algorithm="BruteForce",
        hyperparameters={"resolution": 3, "bound": 1},
        side=2,
        max_steps=9,
    )
    assert runs["arrived"] == 1
    assert runs["median_looks"] == runs["median_steps"] == 9


def test_random_search_against_noncentral_chi_square():
    # For a Gaussian proposal Y around x, ||Y||² / reach² has this exact law.
    # Below ||x||² the accepted result has the same CDF. The rest stay at x.
    class Sphere:
        def calculate_cost(self, data, w):
            return w @ w

    start = np.array([1.0, -0.5, 0.25])
    reach = 0.75
    radius = start @ start
    model = Sphere()
    search = RandomSearch({"reach": reach, "seed": 17})
    trials = 4096
    costs = []
    for step in range(trials):
        point = search.step(model, None, start, step, {})
        costs.append(point @ point)
    assert max(costs) == radius
    for cutoff in (radius / 2, radius):
        chance = ncx2.cdf(cutoff / reach**2, len(start), radius / reach**2)
        observed = np.mean(np.array(costs) < cutoff)
        assert abs(observed - chance) < 6 * np.sqrt(chance * (1 - chance) / trials)


def test_typed_rule_against_fractions(post):
    # A time-dependent rule with memory on Rosenbrock's valley.
    run = post(
        "/run_simulation",
        model="rosenbrock",
        data_id="default_data",
        start=[-0.5, 0.125],
        algorithm="OwnRule",
        hyperparameters={"rule": "v = v/2 + g\nw = w - v/(100*t)"},
        max_steps=6,
    )
    x, y = Fraction(-1, 2), Fraction(1, 8)
    vx = vy = Fraction(0)
    assert run["steps"] == 6
    for t in range(1, 7):
        vx = vx / 2 + 2 * (x - 1) + 80 * x * (x**2 - y)
        vy = vy / 2 + 40 * (y - x**2)
        x, y = x - vx / (100 * t), y - vy / (100 * t)
        assert run["w0"][t] == pytest.approx(float(x), abs=1e-14)
        assert run["w1"][t] == pytest.approx(float(y), abs=1e-14)


def test_tree_rollout_and_optimum(monkeypatch):
    # With no slip, three right moves reach a pit. A shortest safe path to
    # the goal takes eight moves: up, four right, twice up, right.
    class GoRight:
        def choice(self, moves):
            return 1

        def random(self):
            return 0.5

        def integers(self, high):
            return 1

    monkeypatch.setattr(world.np.random, "default_rng", lambda seed: GoRight())
    plan = settings("world", "tree_search", slip=0, cost=0.02, thoughts=8)
    first = next(world.tree_search(plan))
    values = first.marks["expected return from the current cell"]
    discount = 0.95
    pit = -0.5 * discount**2 - plan.cost * (1 + discount + discount**2)
    goal = discount**7 - plan.cost * (1 - discount**8) / (1 - discount)
    assert values["expected"] == pytest.approx(pit, abs=1e-14)
    assert values["optimal"] == pytest.approx(goal, abs=1e-12)
