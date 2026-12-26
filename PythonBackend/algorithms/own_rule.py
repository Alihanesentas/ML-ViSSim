"""An algorithm that somebody typed in."""

import re
from functools import lru_cache

import numpy as np

from algorithms.base_algorithm import BaseAlgorithm
from errors import InvalidInput
from expressions import CONSTANTS, FUNCTIONS, PAIRS, Expression

GIVEN = ("w", "g", "t")
MOST_LINES = 8
MOST_PARAMETERS = 8
LARGEST_PARAMETER = 1e6
FIRST_VALUE = 0.1

PLAIN = "w = w - rate * g"
EXAMPLES = (
    ("Gradient descent", PLAIN, {"rate": 0.1}),
    ("Rate that shrinks", "w = w - rate / (1 + decay t) * g", {"rate": 0.2, "decay": 0.05}),
    ("Momentum", "v = m v - rate g\nw = w + v", {"m": 0.9, "rate": 0.05}),
    ("Steps of one length per direction", "w = w - rate * g / (abs(g) + small)",
     {"rate": 0.02, "small": 1e-8}),
    ("Slope cut off", "w = w - rate * max(-most, min(most, g))", {"rate": 0.1, "most": 1.0}),
    ("Adam", "m = a m + (1 - a) g\ns = b s + (1 - b) g^2\n"
     "w = w - rate * (m / (1 - a^t)) / (sqrt(s / (1 - b^t)) + small)",
     {"a": 0.9, "b": 0.999, "rate": 0.2, "small": 1e-8}),
)  # fmt: skip


class Rule:
    """Lines like `v = 0.9 v - rate g`, done from top to bottom for w0 and w1 alike.

    `w` is the position, `g` the slope there and `t` the number of the step. A name with a line of
    its own is remembered until the next step and starts at 0. Every other name is a parameter.
    """

    def __init__(self, text: str):
        lines = [line for line in re.split(r"[\n;]", text) if line.strip()]
        if not lines:
            raise InvalidInput("The rule is empty")
        if len(lines) > MOST_LINES:
            raise InvalidInput(f"The rule has more than {MOST_LINES} lines")
        self.lines = []
        for line in lines:
            name, sign, formula = line.replace("←", "=").partition("=")
            name = name.strip()
            if not sign or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
                raise InvalidInput(f"A line of the rule must look like w = ..., not {line.strip()}")
            if name in {"g", "t", *FUNCTIONS, *PAIRS, *CONSTANTS}:
                raise InvalidInput(f"The rule cannot change {name}")
            self.lines.append((name, Expression(formula, f"line for {name}")))
        self.memory = {name for name, _ in self.lines} - {"w"}
        if "w" not in {name for name, _ in self.lines}:
            raise InvalidInput("The rule needs a line that begins with w =")
        used = dict.fromkeys(n for _, formula in self.lines for n in formula.names)
        self.parameters = [n for n in used if n not in self.memory and n not in GIVEN]
        if len(self.parameters) > MOST_PARAMETERS:
            raise InvalidInput(f"More than {MOST_PARAMETERS} parameters")


@lru_cache(maxsize=64)
def read_rule(text: str) -> Rule:
    return Rule(text)


class OwnRule(BaseAlgorithm):
    name = "OwnRule"
    label = "Own rule"
    formula = ""
    description = "Your own way down: w is the position, g the slope there, t the step number."

    def __init__(self, given: dict):
        text = given.get("rule", PLAIN)
        if not isinstance(text, str):
            raise InvalidInput("rule must be text")
        self._rule = read_rule(text)
        self.settings = {name: _number(given, name) for name in self._rule.parameters}

    def step(self, model, data, current_w, iteration, memory):
        values = {
            **self.settings,
            **{name: memory.get(name, np.zeros(2)) for name in self._rule.memory},
            "w": current_w,
            "g": model.calculate_gradient_at_point(data, current_w),
            "t": float(iteration + 1),
        }
        with np.errstate(all="ignore"):
            for name, formula in self._rule.lines:
                values[name] = np.broadcast_to(np.asarray(formula(values), dtype=float), 2).copy()
        memory.update({name: values[name] for name in self._rule.memory})
        return values["w"]


def _number(given: dict, name: str) -> float:
    value = given.get(name, FIRST_VALUE)
    good = isinstance(value, int | float) and not isinstance(value, bool)
    if not good or not abs(value) <= LARGEST_PARAMETER:
        raise InvalidInput(f"{name} must be a number up to {LARGEST_PARAMETER:g}, not {value!r}")
    return float(value)
