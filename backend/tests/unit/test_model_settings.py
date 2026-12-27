"""Every setting of a built-in model changes the surface, and all numbers stay right."""

import numpy as np
import pytest

from app import create_app
from core.errors import InvalidInput
from core.hyperparameters import Choice
from models import MODELS, configure
from services import DataService
from services.surfaces.analysis_service import analyze, gradient_error
from services.surfaces.cost_surface_service import CostSurfaceService

SERVICE = DataService()
DATA = {
    "logistic_regression": SERVICE.generate("classes", 150, 0.6, seed=2),
    "curve_regression": SERVICE.generate("curve", 150, 0.3, seed=2),
    "neuron": SERVICE.generate("wave", 150, 0.3, seed=2),
    "network": SERVICE.generate("wave", 60, 0.3, seed=2),
}
LINE = SERVICE.generate("line", 150, 0.3, 0.05, seed=2)


def make(name, **given):
    return configure(type(MODELS.get(name)), given)


def data_for(name):
    return DATA.get(name, LINE)


def others(setting):
    if isinstance(setting, Choice):
        return [name for name, _label in setting.options]
    middle = (setting.low + setting.high) / 2
    small = setting.default + 0.1 * (setting.high - setting.default)
    values = [setting.low, small, middle, setting.high]
    return sorted({round(v) for v in values}) if setting.whole else values


ONE_CHANGED = [
    (model.name, {setting.name: value})
    for model in MODELS
    for setting in model.hyperparameters
    for value in others(setting)
    if value != setting.default and not (setting.name == "seed" and value > 1000)
]
SEVERAL = [
    ("linear_regression", {"loss": "robust", "delta": 0.1, "penalty": 0.5}),
    ("linear_regression", {"loss": "robust", "delta": 0.2, "penalty_l1": 0.3}),
    ("linear_regression", {"penalty": 0.3, "penalty_l1": 0.3}),
    ("curve_regression", {"power": 2, "penalty_l1": 0.4, "penalty": 0.1}),
    ("neuron", {"activation": "relu", "shift": 1.0}),
    ("neuron", {"activation": "softplus", "offset": -1.0, "penalty": 0.05}),
    ("neuron", {"activation": "sine", "shift": 0.7}),
    ("neuron", {"shift": -5.0, "offset": -5.0, "penalty": 0.03}),
    ("neuron", {"activation": "relu", "shift": -4.45, "offset": -4.75}),
    ("logistic_regression", {"weight": 8.0, "penalty": 0.2}),
    ("network", {"activation": "relu", "neurons": 3}),
    ("himmelblau", {"a": 3.0, "b": 18.0}),
]


@pytest.fixture(params=ONE_CHANGED + SEVERAL, ids=lambda case: f"{case[0]}-{case[1]}")
def case(request):
    name, given = request.param
    return make(name, **given), data_for(name)


def test_the_slope_and_the_lowest_point_stay_right(case):
    model, data = case
    kinks = model.settings.get("activation") == "relu"
    assert gradient_error(model, data) < (1e-3 if kinks else 1e-5)
    lowest = model.minimum(data)
    cost = model.calculate_cost(data, lowest)
    scale = model.cost_scale(data)
    rng = np.random.default_rng(4)
    view = model.view(data)
    close = lowest + rng.normal(size=(400, 2)) * np.array(view.half) * 1e-3
    wide = np.array(view.center) + rng.uniform(-1, 1, (4000, 2)) * np.array(view.half)
    assert model.cost_grid(data, *close.T).min() >= cost - 1e-12 * scale
    if model.name.split("~")[0] != "network":  # a cut can have deeper valleys
        assert model.cost_grid(data, *wide.T).min() >= cost - 1e-9 * scale


def test_the_picture_shows_the_lowest_point(case):
    model, data = case
    grid = CostSurfaceService().get_grid(model, data, 24)
    view = model.view(data)
    for w in model.lowest_places(data):
        assert (np.abs(w - view.center) < view.half).all()
    exact = model.cost_grid(data, *np.meshgrid(grid["w0"], grid["w1"]))
    assert np.array(grid["cost"]) == pytest.approx(exact, rel=1e-6, abs=1e-6)
    facts = analyze(model, data)
    assert np.isfinite(facts["minimum"]["cost"])
    assert facts["learning_rate"]["suggested"] > 0


@pytest.mark.parametrize("name", [model.name for model in MODELS])
def test_every_setting_moves_the_surface(name):
    usual, data = MODELS.get(name), data_for(name)
    w0, w1 = np.meshgrid(np.linspace(-2, 2, 9), np.linspace(-2, 2, 9))
    before = usual.cost_grid(data, w0, w1)
    for setting in usual.hyperparameters:
        given = {setting.name: others(setting)[-1]}
        if setting.name == "delta":
            before_it, given = make(name, loss="robust"), {**given, "loss": "robust"}
            assert not np.allclose(before_it.cost_grid(data, w0, w1), before)
        assert not np.allclose(make(name, **given).cost_grid(data, w0, w1), before)


@pytest.mark.parametrize("given", [{"penalty": 0.7}, {"penalty_l1": 0.5}, {"penalty_l1": 9.0}])
def test_height_above_the_lowest_point_keeps_its_digits(given):
    model, data = make("linear_regression", **given), LINE
    lowest = model.minimum(data)
    for size in (1.0, 1e-3):
        w = lowest + size * np.array([0.6, -0.8])
        difference = model.calculate_cost(data, w) - model.calculate_cost(data, lowest)
        assert model.excess_cost(data, w) == pytest.approx(difference, rel=1e-6)
    # Far below what the plain difference could show.
    assert 0 < model.excess_cost(data, lowest + 1e-12)
    assert model.excess_cost(data, lowest) == 0


def test_an_l1_penalty_sets_a_number_to_exactly_zero():
    data = SERVICE.generate("line", 200, 0.3, seed=1)
    lowest = [make("linear_regression", penalty_l1=v).minimum(data) for v in (0.0, 0.2, 5.0)]
    assert lowest[0].all()
    assert (np.abs(lowest[1]) < np.abs(lowest[0])).all()
    assert (lowest[2] == 0).all()


def test_an_l2_penalty_is_the_known_formula():
    data, penalty = LINE, 0.4
    x = np.stack([np.ones(data.size), data.x], axis=1)
    known = np.linalg.solve(x.T @ x / data.size + penalty * np.eye(2), x.T @ data.y / data.size)
    found = make("linear_regression", penalty=penalty).minimum(data)
    assert found == pytest.approx(known, rel=1e-12)


def test_robust_error_listens_less_to_outliers():
    data = SERVICE.generate("line", 400, 0.2, 0.1, seed=6)
    clean = SERVICE.generate("line", 400, 0.2, 0, seed=6)
    truth = MODELS.get("linear_regression").minimum(clean)
    squared = MODELS.get("linear_regression").minimum(data)
    robust = make("linear_regression", loss="robust", delta=0.1).minimum(data)
    assert np.linalg.norm(robust - truth) < np.linalg.norm(squared - truth) / 2


def test_the_same_settings_are_the_same_model():
    assert make("neuron") is MODELS.get("neuron")
    assert make("neuron", penalty=1e-3) is MODELS.get("neuron")
    assert make("neuron", shift=1) is make("neuron", shift=1.0)
    assert make("neuron", shift=1).name != make("neuron", shift=2).name


@pytest.mark.parametrize(
    "given", [{"penalty": -1}, {"penalty": "much"}, {"activation": "step"}, {"activation": 3}]
)
def test_unusable_settings_are_refused(given):
    with pytest.raises(InvalidInput):
        make("neuron", **given)


def test_over_http():
    client = create_app().test_client()
    known = {m["name"]: m for m in client.get("/catalog").get_json()["models"]}
    assert known["neuron"]["settings"]["activation"] == "tanh"
    body = {"model": "neuron", "settings": {"activation": "relu", "penalty": 0.01}}
    model = client.post("/configure_model", json=body).get_json()
    assert "relu" in model["formula"] and model["name"] != "neuron"
    names = {"model": model["name"], "data_id": "default_data"}
    assert client.get("/cost_grid", query_string=names).status_code == 200
    assert client.get("/analyze", query_string=names).status_code == 200
    walk = {**names, "algorithm": "Adam", "hyperparameters": {}, "start": [1, 1], "max_steps": 20}
    assert client.post("/run_simulation", json=walk).status_code == 200
    # Another server has never heard of these settings.
    assert create_app().test_client().get("/analyze", query_string=names).status_code == 404
    wrong = {"model": "neuron", "settings": {"penalty": 99}}
    assert client.post("/configure_model", json=wrong).status_code == 400
    assert client.post("/configure_model", json={"model": "none"}).status_code == 404
