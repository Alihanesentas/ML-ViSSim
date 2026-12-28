"""The point that is called the lowest, against searches that share no code with the models.

Tables that are not standardized have values of 30 or 1/30, and there a search with fixed starts or
a fixed range misses it.
"""

import numpy as np
import pytest
from scipy.optimize import least_squares, minimize
from scipy.special import expit
from sklearn.linear_model import ElasticNet

from models import MODELS, configure
from services import Dataset

BENDS = {
    "tanh": np.tanh,
    "sigmoid": expit,
    "relu": lambda z: np.maximum(z, 0),
    "softplus": lambda z: np.logaddexp(0, z),
    "sine": np.sin,
}


def rows(seed, scale, count=40):
    chance = np.random.default_rng(seed)
    x = chance.normal(size=count)
    y = 1.2 * np.tanh(1.5 * x) + 0.3 * chance.normal(size=count)
    return Dataset(f"rows {seed} {scale}", "", scale * x, y)


@pytest.mark.parametrize("scale", [1 / 30, 1, 30])
@pytest.mark.parametrize("activation", BENDS)
@pytest.mark.parametrize(("shift", "penalty"), [(0, 1e-3), (-3, 1e-4)])
def test_one_neuron(activation, shift, penalty, scale):
    """For every w0 the best w1 is a quotient. So 20,001 of them show the whole surface."""
    data, bend = rows(3, scale), BENDS[activation]
    given = {"activation": activation, "shift": shift, "penalty": penalty}
    model = configure(type(MODELS.get("neuron")), given)

    def cost(w):
        errors = w[1] * bend(w[0] * data.x + shift) - data.y
        return (errors @ errors) / data.size / 2 + penalty / 2 * (w @ w)

    near = np.geomspace(1e-4, 200, 10_000) / data.x.std()
    line = np.concatenate([-near[::-1], [0], near])
    bent = bend(line[:, None] * data.x + shift)
    best = bent @ data.y / ((bent**2).sum(axis=1) + penalty * data.size)
    costs = [((v * b - data.y) ** 2).mean() / 2 + penalty / 2 * (w * w + v * v)
             for w, v, b in zip(line, best, bent, strict=True)]  # fmt: skip
    k = int(np.argmin(costs))
    fine = {"xatol": 1e-9, "fatol": 1e-15}
    lowest = minimize(cost, [line[k], best[k]], method="Nelder-Mead", options=fine)
    # At a flat bottom an error of 1e-9 in w changes the cost by far less than a part of 1e-9.
    assert cost(model.minimum(data)) <= min(lowest.fun, costs[k]) * (1 + 1e-9)


@pytest.mark.parametrize("scale", [1 / 30, 1, 30])
@pytest.mark.parametrize("power", [2, 3, 6])
@pytest.mark.parametrize("loss", ["squared", "robust"])
def test_two_terms(loss, power, scale):
    """Least squares of SciPy with the loss it calls soft_l1, in units that suit each column."""
    data = rows(4, scale)
    model = configure(
        type(MODELS.get("curve_regression")), {"loss": loss, "power": power, "delta": 0.4}
    )
    table = np.stack([data.x, data.x**power], axis=1)
    unit = np.linalg.norm(table, axis=0)
    kind = {"loss": "soft_l1", "f_scale": 0.4} if loss == "robust" else {}
    options = {"xtol": 1e-15, "ftol": 1e-15, "gtol": 1e-15, **kind}
    found = least_squares(lambda v: table / unit @ v - data.y, [0, 0], **options)
    cost = found.cost / data.size
    assert model.calculate_cost(data, model.minimum(data)) == pytest.approx(cost, rel=1e-10)


@pytest.mark.parametrize("scale", [1 / 30, 1, 30])
@pytest.mark.parametrize("price", [0.03, 0.3])
@pytest.mark.parametrize("power", [2, 6])
def test_two_terms_with_an_l1_penalty(power, price, scale):
    """The conditions of a lowest point say it without any search (Karush, Kuhn and Tucker)."""
    data = rows(5, scale)
    given = {"penalty_l1": price, "penalty": 0.1, "power": power}
    model = configure(type(MODELS.get("curve_regression")), given)
    w = model.minimum(data)
    table = np.stack([data.x, data.x**power], axis=1)
    pull = table.T @ (table @ w - data.y) / data.size + 0.1 * w
    for value, slope, column in zip(w, pull, table.T, strict=True):
        # What rounding leaves of a sum of these products.
        size = 1e-14 * np.linalg.norm(column) * np.linalg.norm(data.y) + 1e-12
        if value == 0:
            assert abs(slope) <= price + size
        else:
            assert slope == pytest.approx(-price * np.sign(value), abs=size)
    if power == 2:
        exact = {"fit_intercept": False, "tol": 1e-12, "max_iter": 100_000}
        net = ElasticNet(price + 0.1, l1_ratio=price / (price + 0.1), **exact)
        assert net.fit(table, data.y).coef_ == pytest.approx(w, rel=1e-5, abs=1e-9)
