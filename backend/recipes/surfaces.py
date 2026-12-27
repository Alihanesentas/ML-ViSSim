"""The surface somebody looks at, written as a few lines of Python for a notebook."""

import base64
import re

import numpy as np

from models import BaseModel
from models.landscapes import Himmelblau, Rosenbrock, StyblinskiTang
from models.linear_regression import LinearRegression
from models.logistic_regression import LogisticRegression
from models.neuron import Neuron
from models.own_function import OwnFunction
from models.two_terms import TwoTerms
from recipes.own import helpers_in, python, safe
from services.data.dataset import Dataset

MOST_WRITTEN = 500  # more rows than this are packed

ACTIVATIONS = {
    "tanh": ("np.tanh(z)", "1 - np.tanh(z) ** 2"),
    "sigmoid": ("sigmoid(z)", "sigmoid(z) * (1 - sigmoid(z))"),
    "relu": ("relu(z)", "(z > 0) * 1.0"),
    "softplus": ("softplus(z)", "sigmoid(z)"),
    "sine": ("np.sin(z)", "np.cos(z)"),
}
BEND = """def bend(w):
    \"\"\"The curvature, measured: how the slope changes on a very short way.\"\"\"
    columns = []
    for i in range(2):
        h = np.zeros(2)
        h[i] = 6e-6 * max(1.0, abs(w[i]))
        columns.append((slope(w + h) - slope(w - h)) / (2 * h[i]))
    return (np.array(columns) + np.array(columns).T) / 2"""
MEASURED = """def slope(w):
    \"\"\"The slope, measured on a very short way. Right to about 9 digits.\"\"\"
    g = np.zeros(2)
    for i in range(2):
        h = np.zeros(2)
        h[i] = 6e-6 * max(1.0, abs(w[i]))
        g[i] = (cost(w + h) - cost(w - h)) / (2 * h[i])
    return g"""
WHOLE = """def slope(w):
    return slope_of(slice(None), w)  # all rows"""


def data_text(data: Dataset) -> str:
    if data.size <= MOST_WRITTEN:
        x, y = (np.array2string(v, separator=", ", floatmode="unique", threshold=10**6,
                                max_line_width=96) for v in (data.x, data.y))  # fmt: skip
        return f"x = np.array({x})\ny = np.array({y})"
    x, y = (base64.b64encode(v.astype("<f8").tobytes()).decode() for v in (data.x, data.y))
    return (
        f"# {data.size} rows, packed as 64-bit numbers\nimport base64\n\n"
        f'x = np.frombuffer(base64.b64decode("{x}"), "<f8")\n'
        f'y = np.frombuffer(base64.b64decode("{y}"), "<f8")'
    )


def surface_text(model: BaseModel) -> str:
    """The functions `cost`, `slope` and `bend`, and `slope_of` for a few rows if there is data."""
    if isinstance(model, OwnFunction):
        parts = _own(model)
    elif model.task is None:
        parts = _landscape(model)
    else:
        parts = [*_rows(model), WHOLE]
    return "\n\n\n".join([*parts, BEND])


def _landscape(model: BaseModel) -> list[str]:
    s = {name: repr(value) for name, value in model.settings.items()}
    if isinstance(model, Rosenbrock):
        first = f"a, b = {s['a']}, {s['b']}"
        cost = "    return (a - w[0]) ** 2 + b * (w[1] - w[0] ** 2) ** 2"
        slope = (
            "    across = 2 * b * (w[1] - w[0] ** 2)\n"
            "    return np.array([-2 * (a - w[0]) - 2 * w[0] * across, across])"
        )
    elif isinstance(model, Himmelblau):
        first = f"a, b = {s['a']}, {s['b']}"
        cost = "    return (w[0] ** 2 + w[1] - a) ** 2 + (w[0] + w[1] ** 2 - b) ** 2"
        slope = (
            "    one, two = w[0] ** 2 + w[1] - a, w[0] + w[1] ** 2 - b\n"
            "    return np.array([4 * w[0] * one + 2 * two, 2 * one + 4 * w[1] * two])"
        )
    elif isinstance(model, StyblinskiTang):
        first = f"depth, tilt = {s['depth']}, {s['tilt']}"
        cost = "    return sum(v**4 - depth * v**2 + tilt * v for v in w) / 2"
        slope = "    return 2 * w**3 - depth * w + tilt / 2"
    else:
        raise TypeError(f"There is no text for {type(model).__name__}")
    return [first, f"def cost(w):\n{cost}", f"def slope(w):\n{slope}"]


def _rows(model: BaseModel) -> list[str]:
    """Models that learn from rows: what they say, what it costs, and the slope of some rows."""
    if isinstance(model, LogisticRegression):
        return _logistic(model)
    if isinstance(model, Neuron):
        return _neuron(model)
    if not isinstance(model, TwoTerms):
        raise TypeError(f"There is no text for {type(model).__name__}")
    s = model.settings
    power = s.get("power")
    line = isinstance(model, LinearRegression)
    says = "w[0] + w[1] * x" if line else f"w[0] * x + w[1] * x**{power}"
    terms = ("error", "error * x[rows]") if line else ("error * x[rows]",
                                                       f"error * x[rows] ** {power}")  # fmt: skip
    loss, bent = "error**2 / 2", ""
    if s["loss"] == "robust":
        loss = "delta**2 * (np.sqrt(1 + (error / delta) ** 2) - 1)"
        bent = "    error = error / np.sqrt(1 + (error / delta) ** 2)  # large errors count less\n"
    cost, slope = f"np.mean({loss})", f"np.array([np.mean({terms[0]}), np.mean({terms[1]})])"
    names = [f"delta = {s['delta']!r}"] if bent else []
    if s["penalty"]:
        names.append(f"l2 = {s['penalty']!r}  # pulls w towards 0")
        cost, slope = f"{cost} + l2 / 2 * np.sum(w**2)", f"{slope} + l2 * w"
    if s["penalty_l1"]:
        names.append(f"l1 = {s['penalty_l1']!r}  # pulls w to exactly 0")
        cost, slope = f"{cost} + l1 * np.sum(np.abs(w))", f"{slope} + l1 * np.sign(w)"
    return [
        *(["\n".join(names)] if names else []),
        f"def predict(x, w):\n    return {says}",
        f"def cost(w):\n    error = predict(x, w) - y\n    return {cost}",
        f"def slope_of(rows, w):\n    error = predict(x[rows], w) - y[rows]\n{bent}"
        f"    return {slope}",
    ]


def _logistic(model: LogisticRegression) -> list[str]:
    s = model.settings
    return [
        f"l2 = {s['penalty']!r}  # pulls w towards 0\n"
        f"weight = np.where(y == 1, {s['weight']!r}, 1.0)  # how much a row counts",
        helpers_in("sigmoid("),
        "def predict(x, w):\n    return sigmoid(w[0] + w[1] * x)",
        "def cost(w):\n    z = w[0] + w[1] * x\n"
        "    loss = np.logaddexp(0, np.where(y == 1, -z, z))  # −log(chance of the right class)\n"
        "    return np.mean(weight * loss) + l2 / 2 * np.sum(w**2)",
        "def slope_of(rows, w):\n    error = weight[rows] * (predict(x[rows], w) - y[rows])\n"
        "    return np.array([np.mean(error), np.mean(error * x[rows])]) + l2 * w",
    ]


def _neuron(model: Neuron) -> list[str]:
    s = model.settings
    bend, slope = ACTIVATIONS[s["activation"]]
    helpers = helpers_in(bend + slope)
    return [
        f"shift, offset = {s['shift']!r}, {s['offset']!r}\n"
        f"l2 = {s['penalty']!r}  # pulls w towards 0",
        *([helpers] if helpers else []),
        f"def predict(x, w):\n    z = w[0] * x + shift\n    return w[1] * {bend} + offset",
        "def cost(w):\n    error = predict(x, w) - y\n"
        "    return np.mean(error**2) / 2 + l2 / 2 * np.sum(w**2)",
        f"def slope_of(rows, w):\n    z = w[0] * x[rows] + shift\n"
        f"    error = predict(x[rows], w) - y[rows]\n"
        f"    first = np.mean(error * w[1] * ({slope}) * x[rows])  # the chain rule\n"
        f"    return np.array([first, np.mean(error * {bend})]) + l2 * w",
    ]


def _own(model: OwnFunction) -> list[str]:
    formula, loss = model.reading
    says, costs = python(formula.tree), python(loss.tree) if loss else ""
    names = "\n".join(f"{safe(name)} = {value!r}" for name, value in model.parameters.items())
    helpers = helpers_in(says + costs)
    first = [part for part in (names, helpers) if part]
    if not loss:
        return [*first, f"def cost(w):\n    w0, w1 = w\n    return {says}", MEASURED]
    rows = MEASURED.replace("def slope(w)", "def slope_of(rows, w)").replace(
        "cost(", "cost_of(rows, "
    )
    return [
        *first,
        f"def predict(x, w):\n    w0, w1 = w\n    return {says}",
        f"def cost_of(rows, w):\n    p, y_ = predict(x[rows], w), y[rows]\n"
        f"    return np.mean({_with_y(costs)})",
        "def cost(w):\n    return cost_of(slice(None), w)",
        rows,
        WHOLE,
    ]


def _with_y(text: str) -> str:
    """Inside `cost_of` the name y belongs to all rows, and y_ to those that are asked for."""

    return re.sub(r"\by\b", "y_", text)
