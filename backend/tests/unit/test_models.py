import numpy as np
import pytest

from models import MODELS
from services import DataService, Dataset
from services.surfaces.analysis_service import gradient_error

SERVICE = DataService()
SUITABLE = {"curve_regression": "curve", "logistic_regression": "classes", "neuron": "wave"}


@pytest.fixture(params=MODELS, ids=lambda model: model.name)
def model(request):
    return request.param


@pytest.fixture
def data(model):
    return SERVICE.generate(SUITABLE.get(model.name, "line"), seed=3)


def test_slope_belongs_to_the_cost(model, data):
    assert gradient_error(model, data, bound=4) < 1e-7


def test_curvature_belongs_to_the_slope(model, data):
    w = np.array([0.4, -0.9])
    numeric = super(type(model), model).calculate_hessian(data, w)
    assert model.calculate_hessian(data, w) == pytest.approx(numeric, rel=1e-6, abs=1e-6)


def test_nothing_is_lower_than_the_minimum(model, data):
    lowest = model.minimum(data)
    assert np.linalg.norm(model.calculate_gradient_at_point(data, lowest)) < 1e-12
    view = model.view(data)
    axes = [np.linspace(c - h, c + h, 150) for c, h in zip(view.center, view.half, strict=True)]
    grid = model.cost_grid(data, *np.meshgrid(*axes))
    assert model.calculate_cost(data, lowest) <= grid.min()


def test_all_lowest_places_are_equally_low(model, data):
    places = model.lowest_places(data)
    assert len(places) == {"himmelblau": 4, "neuron": 2}.get(model.name, 1)
    assert len({tuple(np.round(w, 3)) for w in places}) == len(places)
    for w in places:
        assert model.excess_cost(data, w) < 1e-15


def test_view_shows_the_minimum_and_the_start(model, data):
    view = model.view(data)
    for place in (model.minimum(data), view.start):
        assert (np.abs(np.subtract(place, view.center)) < view.half).all()
    assert model.excess_cost(data, np.array(view.start)) > 0.01 * model.cost_scale(data)


def test_excess_cost_is_the_height_above_the_minimum(model, data):
    w = np.array([1.5, -1.0])
    plain = model.calculate_cost(data, w) - model.calculate_cost(data, model.minimum(data))
    assert model.excess_cost(data, w) == pytest.approx(plain, rel=1e-9)


def test_classes_without_overlap_still_have_a_minimum():
    data = Dataset("t", "t", [-2, -1, 1, 2], [0, 0, 1, 1])
    lowest = MODELS.get("logistic_regression").minimum(data)
    assert np.isfinite(lowest).all()
    assert lowest[0] == pytest.approx(0, abs=1e-9)


def test_very_sure_predictions_do_not_overflow():
    model = MODELS.get("logistic_regression")
    data = Dataset("t", "t", [-1, 1], [0, 1])
    # Wrong by 1000 on both rows, so the cost is 1000 and not infinite. The rest is the penalty.
    assert model.calculate_cost(data, np.array([0, -1000.0])) == pytest.approx(1000 + 500)


@pytest.mark.parametrize("tails", ["normal", "heavy"])
@pytest.mark.parametrize("rows", [50, 20_000])
def test_the_short_way_to_a_cost_map_gives_the_same_numbers(model, rows, tails):
    rng = np.random.default_rng(3)
    x = rng.normal(size=rows) if tails == "normal" else rng.standard_t(2, size=rows)
    x = (x - x.mean()) / x.std()
    y = np.sin(x) + rng.normal(size=rows)
    if model.task == "classification":
        y = (y > 0).astype(float)
    data = Dataset("map", "map", x, y)
    view = model.view(data)
    axes = [np.linspace(c - h, c + h, 7) for c, h in zip(view.center, view.half, strict=True)]
    pairs = np.meshgrid(*axes)
    direct = model.cost_grid(data, *pairs)
    condensed = model.task == "classification" and rows > 1600
    allowed = 1e-6 if condensed else 1e-12
    assert np.abs(model.cost_map(data, *pairs) - direct).max() <= allowed * direct.max()
