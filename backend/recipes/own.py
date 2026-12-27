"""Typed-in rules and surfaces, written as Python."""

import keyword

from algorithms.own_rule import Rule
from core.expressions import CONSTANTS, FUNCTIONS, PAIRS

# How the functions of a formula are called in Python.
CALLS = {
    "sin": "np.sin", "cos": "np.cos", "tan": "np.tan", "tanh": "np.tanh", "atan": "np.arctan",
    "exp": "np.exp", "log": "np.log", "ln": "np.log", "sqrt": "np.sqrt", "abs": "np.abs",
    "sign": "np.sign", "max": "np.maximum", "min": "np.minimum",
    "sigmoid": "sigmoid", "softplus": "softplus", "relu": "relu",
}  # fmt: skip
assert set(CALLS) == {*FUNCTIONS, *PAIRS}
HELPERS = {
    "sigmoid": "def sigmoid(z):\n    return np.exp(-np.logaddexp(0, -z))",
    "softplus": "def softplus(z):\n    return np.logaddexp(0, z)",
    "relu": "def relu(z):\n    return np.maximum(z, 0)",
}
BINDS = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 4}
# Names that already mean something where the formula will stand.
TAKEN = {"np", "count", "slope", "cost", "bend", "data", *HELPERS}


def safe(name: str) -> str:
    return f"{name}_" if keyword.iskeyword(name) or name in TAKEN else name


def python(node) -> str:
    """A formula that was read by `Expression`, as Python."""
    return _write(node)[0]


def _write(node) -> tuple[str, int]:
    kind, *parts = node
    if kind == "number":
        for name, value in CONSTANTS.items():
            if parts[0] == value:
                return f"np.{name}", 9
        text = f"{parts[0]:.15g}"
        return (text, 9) if parts[0] >= 0 else (text, 3)
    if kind == "name":
        return safe(parts[0]), 9
    if kind == "call":
        return f"{CALLS[parts[0]]}({', '.join(python(a) for a in parts[1:])})", 9
    (left, tight), (right, tight2) = _write(parts[0]), _write(parts[1])
    binds = BINDS[kind]
    if kind == "*" and parts[0] == ("number", -1.0):
        return f"-{right if tight2 >= 3 else f'({right})'}", 3
    if tight < binds + (kind == "^"):
        left = f"({left})"
    # The right side of − and / needs brackets even if it binds as strongly.
    if tight2 < binds + (kind in "-/*") or right.startswith("-"):
        right = f"({right})"
    return f"{left}{' ** ' if kind == '^' else f' {kind} '}{right}", binds


def helpers_in(text: str) -> str:
    return "\n\n\n".join(code for name, code in HELPERS.items() if f"{name}(" in text)


def rule_recipe(rule: Rule) -> str:
    """The rule as a function of the same form as the recipes."""
    parameters = [safe(name) for name in rule.parameters]
    memory = [safe(name) for name in dict.fromkeys(name for name, _ in rule.lines) if name != "w"]
    lines = [f"def own_rule({', '.join(['w', 'slope', *parameters])}):"]
    lines += [f"    {' = '.join(memory)} = np.zeros(2)"] if memory else []
    lines += ["    for t in count(1):", "        g = slope(w)"]
    lines += [f"        {safe(name)} = {python(formula.tree)}" for name, formula in rule.lines]
    text = "\n".join([*lines, "        yield w"])
    needed = helpers_in(text)
    return f"{needed}\n\n\n{text}" if needed else text
