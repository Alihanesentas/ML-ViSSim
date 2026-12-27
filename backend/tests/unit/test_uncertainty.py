import numpy as np
import pytest

from models import MODELS
from services import DataService, Dataset
from services.surfaces.analysis_service import analyze, uncertainty

LINE = MODELS.get("linear_regression")


@pytest.mark.parametrize(
    ("name", "pattern"),
    [
        ("linear_regression", "line"),
        ("curve_regression", "curve"),
        ("logistic_regression", "classes"),
        ("neuron", "wave"),
    ],
)
def test_rows_add_up_to_the_slope(name, pattern):
    model, data = MODELS.get(name), DataService().generate(pattern)
    w = np.array([0.7, -0.4])
    whole = model.row_slopes(data, w).mean(axis=0) + getattr(model, "penalty", 0) * w
    assert model.calculate_gradient_at_point(data, w) == pytest.approx(whole, rel=1e-12)


def repeat(noise, count=600, rows=150):
    """Collect the same kind of data many times, with y = 0.5 + 2 x behind it."""
    rng = np.random.default_rng(7)
    for _ in range(count):
        x = rng.normal(1, 1.5, rows)
        yield Dataset("t", "t", x, 0.5 + 2 * x + noise(rng, x))


@pytest.mark.parametrize(
    "noise",
    [
        lambda rng, x: rng.normal(size=x.size),
        lambda rng, x: rng.normal(size=x.size) * (0.2 + np.abs(x)),  # uneven
        lambda rng, x: rng.standard_t(5, size=x.size),  # with outliers
    ],
    ids=["even", "uneven", "outliers"],
)
def test_the_region_holds_the_truth_95_times_in_100(noise):
    inside, found, claimed, costs = 0, [], [], []
    for data in repeat(noise):
        lowest, facts = LINE.minimum(data), uncertainty(LINE, data)
        away = np.array([0.5, 2]) - lowest
        ring = np.array(facts["ring"])
        # Every pair of opposite points on the ring spans it: turn the ellipse into a circle.
        axes = np.stack([ring[0], ring[18]], axis=1)
        inside += np.linalg.norm(np.linalg.solve(axes, away)) <= 1
        found.append(lowest)
        claimed.append(facts["standard_error"])
        costs.append((LINE.excess_cost(data, np.array([0.5, 2])), facts["cost"]))
    assert 0.92 <= inside / len(found) <= 0.97
    assert np.mean(claimed, axis=0) == pytest.approx(np.std(found, axis=0), rel=0.1)
    real, expected = np.mean(costs, axis=0)
    assert expected == pytest.approx(real, rel=0.12)


def test_nothing_to_say_without_data():
    landscape = MODELS.get("himmelblau")
    data = DataService().get_data("default_data")
    assert analyze(landscape, data)["uncertainty"] is None
    assert analyze(LINE, Dataset("t", "t", [1, 2, 3], [1, 2, 4]))["uncertainty"] is None
