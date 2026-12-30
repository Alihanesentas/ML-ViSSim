"""An algorithm that somebody typed in."""

import re
from functools import lru_cache

import numpy as np

from algorithms.base_algorithm import OWN, BaseAlgorithm
from core.errors import InvalidInput
from core.expressions import CONSTANTS, FUNCTIONS, PAIRS, Expression, doubt, near_miss

GIVEN = {
    "w": "the position",
    "g": "the gradient at w",
    "t": "step number, from 1",
}
# What else people write for them. A name with a line of its own always means that line.
OTHER_WORDS = {
    "w": ("W", "weight", "weights", "theta", "θ", "position", "x"),
    "g": ("G", "grad", "grads", "gradient", "slope", "dw", "dtheta"),
    "t": ("iteration", "iter"),
}
WEIGHT = r"(?:w|W|x|θ|theta)"
LOSS = r"(?:[LJCEf]|loss|cost)"
SLOPE = re.compile(
    rf"∇(?:_?{WEIGHT})?{LOSS}?(?:\({WEIGHT}(?:_t)?\))?|[d∂]{LOSS}?\s*/\s*[d∂]{WEIGHT}\b"
)
# w_t, v_{t-1}, w_{t+1}, w_new: which step a value belongs to.
MOMENT = re.compile(r"(?<=\w)_(?:\{\s*t\s*([-+]\s*1)?\s*\}|(t)\b|(new|next|old|prev)\b)")
ASSIGN = re.compile(r"\s*([^\W\d]\w*)\s*(←|<-|:=|[-+*/]?=)(.*)", re.S)
MOST_LINES = 8
MOST_PARAMETERS = 8
LARGEST_PARAMETER = 1e6
FIRST_VALUE = 0.1

PLAIN = "w = w - rate * g"
EXAMPLES = (
    ("Gradient descent", PLAIN, {"rate": 0.1}),
    ("Decreasing learning rate", "w = w - rate / (1 + decay t) * g", {"rate": 0.2, "decay": 0.05}),
    ("Momentum", "v = m v - rate g\nw = w + v", {"m": 0.9, "rate": 0.05}),
    ("Normalized per coordinate", "w = w - rate * g / (abs(g) + small)",
     {"rate": 0.02, "small": 1e-8}),
    ("Sign of the gradient only", "w = w - rate * sign(g)", {"rate": 0.05}),
    ("Gradient clipping", "w = w - rate * max(-most, min(most, g))", {"rate": 0.1, "most": 1.0}),
    ("Adam", "m = a m + (1 - a) g\ns = b s + (1 - b) g^2\n"
     "w = w - rate * (m / (1 - a^t)) / (sqrt(s / (1 - b^t)) + small)",
     {"a": 0.9, "b": 0.999, "rate": 0.2, "small": 1e-8}),
)  # fmt: skip


class Rule:
    """Lines like `v = 0.9 v - rate g`, done from top to bottom for every weight alike.

    `w` is the position, `g` the slope there and `t` the number of the step. A name with a line of
    its own is remembered until the next step and starts at 0. Every other name is a parameter.
    """

    def __init__(self, text: str):
        lines = [line for line in re.split(r"[\n;]", re.sub(r"#.*", "", text)) if line.strip()]
        if not lines:
            raise InvalidInput("The rule is empty")
        if len(lines) > MOST_LINES:
            raise InvalidInput(f"The rule has more than {MOST_LINES} lines")
        parts = _assignments(lines)
        same = _same_words({name for name, _ in parts})
        self.lines, self.translated = [], {}
        for name, formula in parts:
            if name in same:
                self.translated[name] = name = same[name]
            if name in {"g", "t", *FUNCTIONS, *PAIRS, *CONSTANTS}:
                raise InvalidInput(f"The rule cannot assign to {name}")
            expression = Expression(formula, f"a line for {name}", same)
            self.translated |= expression.translated
            self.lines.append((name, expression))
        self.memory = {name for name, _ in self.lines} - {"w"}
        if "w" not in {name for name, _ in self.lines}:
            raise InvalidInput("The rule needs a line that starts with w =")
        self._used = dict.fromkeys(n for _, formula in self.lines for n in formula.names)
        self.parameters = [n for n in self._used if n not in self.memory and n not in GIVEN]
        if len(self.parameters) > MOST_PARAMETERS:
            raise InvalidInput(f"More than {MOST_PARAMETERS} parameters")

    def move(self, w, g, t: int, memory: dict, settings: dict) -> np.ndarray:
        """The next position. What the rule remembers is changed in `memory`."""
        values = {
            **settings,
            **{name: memory.get(name, np.zeros(np.shape(w))) for name in self.memory},
            **{"w": w, "g": g, "t": float(t)},
        }
        with np.errstate(all="ignore"):
            for name, formula in self.lines:
                new = np.asarray(formula(values), dtype=float)
                values[name] = np.broadcast_to(new, np.shape(w)).copy()
        memory.update({name: values[name] for name in self.memory})
        return values["w"]

    def explain(self, settings: dict | None = None) -> dict:
        """How the rule was understood, for the person who typed it."""
        words = [
            *((n, text) for n, text in GIVEN.items() if n in self._used or n == "w"),
            *((n, "kept between steps, starts at 0") for n, _ in self.lines if n in self.memory),
            *((n, "a setting of yours") for n in self.parameters),
        ]
        return {
            "parameters": self.parameters,
            "lines": [f"{name} = {formula.written()}" for name, formula in self.lines],
            "words": [{"word": word, "means": means} for word, means in dict(words).items()],
            "translated": [{"from": a, "to": b} for a, b in self.translated.items()],
            "doubts": self._doubts(),
            "does": self._does({n: _number(settings or {}, n) for n in self.parameters}),
        }

    def _does(self, settings: dict) -> list[str]:
        """What the rule does with a few slopes, tried out with these numbers."""

        def steps(*slopes) -> np.ndarray:
            w, memory, taken = np.array([0.7, -0.4]), {}, []
            for t, slope in enumerate(slopes, 1):
                after = self.move(w, slope, t, memory, settings)
                with np.errstate(all="ignore"):
                    taken.append(after - w)
                w = after
            return np.array(taken)

        slope, none = np.array([0.03, -0.02]), np.zeros(2)
        gentle, steep = steps(slope)[0], steps(10 * slope)[0]
        rolling = steps(slope, none)[1]
        if not all(np.isfinite(step).all() for step in (gentle, steep, rolling)):
            return []
        if not gentle.any():
            return ["The first step does not move."]
        found = []
        if (gentle * slope > 0).all():
            found.append("It moves uphill, along the gradient instead of against it.")
        elif (gentle * slope < 0).all():
            found.append("It moves downhill.")
        if np.allclose(steep, 10 * gentle, rtol=1e-3, atol=0):
            found.append("The step length is proportional to the gradient.")
        elif np.allclose(steep, gentle, rtol=1e-3, atol=0):
            found.append("The first step has the same length for large and small gradients.")
        if np.abs(rolling).max() > 1e-9 * np.abs(gentle).max():
            found.append("It keeps moving where the gradient is zero.")
        return found

    def _doubts(self) -> list[str]:
        """What was read in one way, but may have been meant in another."""
        more = [*(n for n in self.memory if len(n) > 2), *OTHER_WORDS["g"]]
        found = []
        for name in self.parameters:
            for k in (*GIVEN, *self.memory):
                if name.endswith(k) and name[: -len(k)] in USUAL_RATES:
                    found.append(doubt(name, f"{name[: -len(k)]} * {k}"))
                    break
            else:
                if text := near_miss(name, more):
                    found.append(text)
        if "g" not in self._used:
            found.append(
                "The gradient g does not appear, so this rule cannot know which way is down."
            )
        return found


USUAL_RATES = ("lr", "rate", "eta", "alpha", "η", "α", "a", "r")


def _assignments(lines: list[str]) -> list[tuple[str, str]]:
    """The name and the formula of every line, without marks for the step they belong to."""
    parts, done = [], set()
    for line in lines:
        plain = SLOPE.sub(" g ", line)
        match = ASSIGN.fullmatch(MOMENT.sub("", plain))
        if not match:
            raise InvalidInput(f"A line of the rule must have the form w = ..., not {line.strip()}")
        name, sign, formula = match.groups()
        # After its own line a name stands for the new value, so the old one is out of reach.
        for mark in MOMENT.finditer(plain[plain.index("=") if "=" in plain else 0 :]):
            before, now, word = mark.groups()
            whose = re.search(r"\w+$", mark.string[: mark.start()]).group()
            old = word in ("old", "prev") or (before or "").startswith("-")
            old = old or (whose in WEIGHTS and word is None and before is None)
            if old and whose in done:
                raise InvalidInput(
                    f"{whose + mark.group()} was already replaced by the line for "
                    f"{whose}. Use it in a line above that one"
                )
        if sign[0] in "-+*/":
            if not formula.strip():
                raise InvalidInput(f"A line of the rule ends too early: {line.strip()}")
            formula = f"{name} {sign[0]} ({formula})"
        done.add(name)
        parts.append((name, formula))
    return parts


WEIGHTS = {"w", *OTHER_WORDS["w"]}


def _same_words(assigned: set[str]) -> dict[str, str]:
    same = {word: name for name in "gt" for word in OTHER_WORDS[name] if word not in assigned}
    if "w" not in assigned:
        same |= {word: "w" for word in OTHER_WORDS["w"] if word in assigned}
    return same


@lru_cache(maxsize=64)
def read_rule(text: str) -> Rule:
    return Rule(text)


class OwnRule(BaseAlgorithm):
    name = "OwnRule"
    label = "Custom rule"
    formula = ""
    description = "Your own update rule: w is the position, g the gradient, t the step number."
    family = OWN

    def __init__(self, given: dict):
        text = given.get("rule", PLAIN)
        if not isinstance(text, str):
            raise InvalidInput("rule must be text")
        self._rule = read_rule(text)
        self.settings = {name: _number(given, name) for name in self._rule.parameters}

    @property
    def rule(self) -> Rule:
        return self._rule

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        return self._rule.move(current_w, slope, iteration + 1, memory, self.settings)


def _number(given: dict, name: str) -> float:
    value = given.get(name, FIRST_VALUE)
    good = isinstance(value, int | float) and not isinstance(value, bool)
    if not good or not abs(value) <= LARGEST_PARAMETER:
        raise InvalidInput(f"{name} must be a number up to {LARGEST_PARAMETER:g}, not {value!r}")
    return float(value)
