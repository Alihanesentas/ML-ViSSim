"""Every number of every step against the same sum done with 60 digits.

Computers round after each addition. Here the whole walk is measured again with so many digits that
nothing is lost, to see how many digits of the answers are right.
"""

from decimal import Decimal, localcontext

import numpy as np
import pytest

from algorithms import ALGORITHMS
from models import MODELS, configure
from models.own_function import OwnFunction, Window
from services import DataService
from services.surfaces.simulation_service import SimulationService

DIGITS = 60


def tanh(z):
    up, down = z.exp(), (-z).exp()
    return (up - down) / (up + down)


# For every model: prediction and loss of one row, and the slopes of both, all as decimals.
def line(w, x, y):
    e = w[0] + w[1] * x - y
    return e * e / 2, e, e * x


def curve(w, x, y):
    e = w[0] * x + w[1] * x**3 - y
    return e * e / 2, e * x, e * x**3


def neuron(w, x, y):
    t = tanh(w[0] * x)
    e = w[1] * t - y
    return e * e / 2, e * w[1] * (1 - t * t) * x, e * t


def with_penalty(rule, name):
    """The rule of a built-in model that adds a small bowl to the cost."""
    return bowl_added(rule, MODELS.get(name).penalty)


def logistic(w, x, y):
    z = w[0] + w[1] * x
    chance = 1 / (1 + (-z).exp())
    return -(chance if y == 1 else 1 - chance).ln(), chance - y, (chance - y) * x


def bent_neuron(w, x, y):
    chance = 1 / (1 + (-(w[0] * x + Decimal(0.5))).exp())
    e = w[1] * chance - 1 - y
    return e * e / 2, e * w[1] * chance * (1 - chance) * x, e * chance


def robust_line(w, x, y):
    d = Decimal(0.3)
    e = w[0] + w[1] * x - y
    root = (1 + (e / d) ** 2).sqrt()
    return d * d * (root - 1), e / root, e / root * x


def bowl_added(rule, penalty):
    little = Decimal(penalty)

    def total(w, x, y):
        cost, a, b = rule(w, x, y)
        bowl = little * (w[0] ** 2 + w[1] ** 2) / 2
        return cost + bowl, a + little * w[0], b + little * w[1]

    return total


SET = {
    "set_line": ("linear_regression", {"loss": "robust", "delta": 0.3, "penalty": 0.2}),
    "set_curve": ("curve_regression", {"penalty": 0.2}),
    "set_neuron": ("neuron", {"activation": "sigmoid", "shift": 0.5, "offset": -1.0}),
}

CASES = {
    "set_line": ("line", bowl_added(robust_line, 0.2)),
    "set_curve": ("curve", bowl_added(curve, 0.2)),
    "set_neuron": ("wave", bowl_added(bent_neuron, 1e-3)),
    "linear_regression": ("line", line),
    "curve_regression": ("curve", curve),
    "neuron": ("wave", with_penalty(neuron, "neuron")),
    "logistic_regression": ("classes", with_penalty(logistic, "logistic_regression")),
    "own_line": ("line", line),
    "own_neuron": ("wave", neuron),
}
OWN = {"own_line": "w0 + w1 x", "own_neuron": "w1 tanh(w0 x)"}


def measure(rule, data, w):
    """Cost and slopes at `w` with 60 digits. A float is an exact decimal number."""
    rows = [rule(w, Decimal(x), Decimal(y)) for x, y in data]
    return [sum(column) / len(rows) for column in zip(*rows, strict=True)]


def lowest(rule, data, near):
    """The lowest cost with 60 digits: Newton's method with slopes of slopes from tiny steps."""
    w, h = [Decimal(v) for v in near], Decimal(10) ** -25
    for _ in range(6):
        _, a, b = measure(rule, data, w)
        _, a0, b0 = measure(rule, data, [w[0] + h, w[1]])
        _, a1, b1 = measure(rule, data, [w[0], w[1] + h])
        aa, ab, ba, bb = (a0 - a) / h, (a1 - a) / h, (b0 - b) / h, (b1 - b) / h
        size = aa * bb - ab * ba
        w = [w[0] - (bb * a - ab * b) / size, w[1] - (aa * b - ba * a) / size]
    return measure(rule, data, w)[0]


@pytest.mark.parametrize("case", CASES)
def test_every_step_is_measured_exactly(case):
    pattern, rule = CASES[case]
    data = DataService().generate(pattern, 40, 0.3, 0, 3, "")
    if case in OWN:
        window = Window((-4.0, -4.0), (4.0, 4.0))
        model = OwnFunction(case, OWN[case], "(p - y)^2 / 2", {}, window)
    elif case in SET:
        name, settings = SET[case]
        model = configure(type(MODELS.get(name)), settings)
    else:
        model = MODELS.get(case)
    rate = {"learning_rate": 0.1}
    algorithm = ALGORITHMS.get("Momentum")(rate | {"momentum": 0.5})
    run = SimulationService().run(model, algorithm, data, np.array([0.7, 0.9]), 400)
    with localcontext() as context:
        context.prec = DIGITS
        rows = list(zip(data.x.tolist(), data.y.tolist(), strict=True))
        bottom = lowest(rule, rows, model.minimum(data).tolist())
        typical = Decimal(model.cost_scale(data))
        worst = {"cost": 0, "slope": 0, "excess": 0}
        for k in range(run["steps"] + 1):
            w = [Decimal(run["w0"][k]), Decimal(run["w1"][k])]
            cost, a, b = measure(rule, rows, w)
            worst["cost"] = max(worst["cost"], abs(Decimal(run["cost"][k]) / cost - 1))
            for found, true in ((run["slope0"][k], a), (run["slope1"][k], b)):
                worst["slope"] = max(worst["slope"], abs(Decimal(found) - true) / typical)
            above = cost - bottom
            off = abs(Decimal(run["excess_cost"][k]) - above)
            # Below this a walk stands on the lowest point for all purposes.
            worst["excess"] = max(worst["excess"], off / max(above, typical * Decimal("1e-20")))
    assert worst["cost"] < 1e-14
    assert worst["slope"] < 1e-13
    assert worst["excess"] < 1e-4
