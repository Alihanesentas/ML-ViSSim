"""Keeps the functions people typed in, and makes up new ones."""

import hashlib
import json

import numpy as np

from core.errors import InvalidInput, NotFound
from models.own_function import OwnFunction, Window

MOST_FUNCTIONS = 200
PREFIX = "own_"

LOSSES = (
    ("Squared error", "(p - y)^2 / 2"),
    ("Absolute error", "abs(p - y)"),
    ("Pseudo-Huber loss", "sqrt(1 + (p - y)^2) - 1"),
    ("Logistic loss", "softplus(p) - y * p"),
)

EXAMPLES = (
    ("Straight line", "w0 + w1 * x", {}, (-5, 5)),
    ("Sine wave", "w1 * sin(w0 * x + a)", {"a": 0.0}, (-4, 4)),
    ("Tanh neuron with offset", "w1 * tanh(w0 * x + a) + b", {"a": 0.0, "b": 0.0}, (-4, 4)),
    ("Gaussian", "w1 * exp(-(x - w0)^2 / s)", {"s": 1.0}, (-4, 4)),
    ("Bowl with ripples", "a * (w0^2 + w1^2) - b * cos(k * w0) - b * cos(k * w1)",
     {"a": 0.2, "b": 1.0, "k": 3.0}, (-4, 4)),
    ("Curved valley", "(1 - w0)^2 + a * (w1 - w0^2)^2", {"a": 5.0}, (-2, 3)),
    ("Sharp fold (not differentiable)", "abs(w0 - a) + b * abs(w1 + w0)", {"a": 1.0, "b": 0.5}, (-4, 4)),
)  # fmt: skip


class FunctionService:
    def __init__(self):
        self._store: dict[str, OwnFunction] = {}

    def get(self, name: str) -> OwnFunction:
        if name not in self._store:
            raise NotFound(f"Unknown function {name!r}")
        return self._store[name]

    def read(self, formula: str, loss: str, parameters: dict, window: Window) -> OwnFunction:
        """The function a person is still typing. Nobody keeps it."""
        return OwnFunction(PREFIX, formula, loss, parameters, window)

    def define(self, formula: str, loss: str, parameters: dict, window: Window) -> OwnFunction:
        """The same function gets the same name, however often it is defined."""
        for low, high in zip(window.low, window.high, strict=True):
            if not high - low > 1e-6 * max(abs(low), abs(high), 1e-6):
                raise InvalidInput("The range of w0 and w1 must go from a lower to a higher number")
        content = json.dumps([formula, loss, parameters, window.low, window.high], sort_keys=True)
        name = PREFIX + hashlib.sha256(content.encode()).hexdigest()[:16]
        # Taken out and put back, so that the functions used last are kept.
        function = self._store.pop(name, None) or OwnFunction(
            name, formula, loss, parameters, window
        )
        while len(self._store) >= MOST_FUNCTIONS:
            del self._store[next(iter(self._store))]
        self._store[name] = function
        return function


def describe_function(function: OwnFunction) -> dict:
    low, high = function.window.low, function.window.high
    return {
        "loss": function.loss,
        "parameters": function.parameters,
        "window": {"w0": [low[0], high[0]], "w1": [low[1], high[1]]},
    }


def made_up(seed: int) -> dict:
    """A landscape nobody has seen before. The same seed gives the same one.

    A wide bowl keeps its lowest point inside. Hills, dents and waves on top make it hard.
    """
    rng = np.random.default_rng(seed)

    def pick(low: float, high: float) -> float:
        return round(float(rng.uniform(low, high)), 2)

    def place() -> tuple[str, str]:
        return tuple(f"{pick(0.8, 2.8) * rng.choice([-1, 1]):+.2f}" for _ in range(2))

    parts = ["a * (w0^2 + w1^2)"]
    parameters = {"a": pick(0.08, 0.2)}
    kinds = {
        "dent": lambda n, u, v: f"- {n} * exp(-(w0 {u})^2 - (w1 {v})^2)",
        "hill": lambda n, u, v: f"+ {n} * exp(-((w0 {u})^2 + (w1 {v})^2) / 2)",
        "wave": lambda n, u, v: f"+ {n} * sin({abs(float(u)):.2f} * w0 {v} * w1)",
        "cross": lambda n, u, v: f"+ {n} * cos({abs(float(u)):.2f} * w0) * sin(w1 {v})",
    }
    names = ["dent", *rng.choice(list(kinds), size=int(rng.integers(2, 4)))]
    for letter, kind in zip("bcdf", names, strict=False):
        parts.append(kinds[kind](letter, *place()))
        parameters[letter] = pick(0.5, 1.6)
    return {
        "formula": " ".join(parts),
        "loss": "",
        "parameters": parameters,
        "window": {"w0": [-4, 4], "w1": [-4, 4]},
    }
