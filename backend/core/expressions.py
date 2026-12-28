"""Reads formulas such as `w1 * tanh(w0 * x) + a` and calculates them with their exact slopes.

A formula is never run as code. It is taken apart into numbers, names and a short list of known
functions, and everything else is refused with a message that says where the problem is.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from difflib import get_close_matches

import numpy as np

from core.errors import InvalidInput

LONGEST = 400
CONSTANTS = {"pi": np.pi, "e": np.e}
SIGNS = str.maketrans(
    {"−": "-", "–": "-", "·": "*", "⋅": "*", "×": "*", "÷": "/", "√": " sqrt ", "π": " pi "}
    | {sign: f"^{digit}" for digit, sign in enumerate("⁰¹²³⁴⁵⁶⁷⁸⁹")}
    | {sign: str(digit) for digit, sign in enumerate("₀₁₂₃₄₅₆₇₈₉")}
)
# Formulas copied from a program say where their functions come from.
MODULE = re.compile(r"\b(?:np|numpy|math|torch|jnp|tf)\.(?=[A-Za-z])")
TOKEN = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+)|([^\W\d]\w*)|(\*\*|[-+*/^(),]))")


def _sigmoid(v):
    small = np.exp(-np.abs(v))
    return np.where(v >= 0, 1 / (1 + small), small / (1 + small))


def _steepness(v):
    return _sigmoid(v) * _sigmoid(-v)


# Every function with its first and second derivative.
FUNCTIONS: dict[str, tuple[Callable, Callable, Callable]] = {
    "sin": (np.sin, np.cos, lambda v: -np.sin(v)),
    "cos": (np.cos, lambda v: -np.sin(v), lambda v: -np.cos(v)),
    "tan": (np.tan, lambda v: 1 / np.cos(v) ** 2, lambda v: 2 * np.tan(v) / np.cos(v) ** 2),
    "tanh": (
        np.tanh,
        lambda v: 1 - np.tanh(v) ** 2,
        lambda v: -2 * np.tanh(v) * (1 - np.tanh(v) ** 2),
    ),
    "atan": (np.arctan, lambda v: 1 / (1 + v**2), lambda v: -2 * v / (1 + v**2) ** 2),
    "exp": (np.exp, np.exp, np.exp),
    "log": (np.log, lambda v: 1 / v, lambda v: -1 / v**2),
    "sqrt": (np.sqrt, lambda v: 0.5 / np.sqrt(v), lambda v: -0.25 / (v * np.sqrt(v))),
    "abs": (np.abs, np.sign, np.zeros_like),
    "sign": (np.sign, np.zeros_like, np.zeros_like),
    "sigmoid": (_sigmoid, _steepness, lambda v: _steepness(v) * (1 - 2 * _sigmoid(v))),
    "softplus": (lambda v: np.logaddexp(0, v), _sigmoid, _steepness),
    "relu": (
        lambda v: np.maximum(v, 0),
        lambda v: (np.asarray(v) > 0).astype(float),
        np.zeros_like,
    ),
}
FUNCTIONS["ln"] = FUNCTIONS["log"]
PAIRS = {"max": np.greater_equal, "min": np.less_equal}
OTHER_NAMES = {
    "arctan": "atan", "sgn": "sign", "logistic": "sigmoid", "maximum": "max", "minimum": "min",
}  # fmt: skip
# For the page: what they mean. All of them need brackets.
MEANINGS = {
    "sqrt": "the square root",
    "abs": "without its sign",
    "sign": "−1, 0 or 1",
    "exp": "e to the power of it",
    "log": "the natural logarithm",
    "sin": "the sine",
    "cos": "the cosine",
    "tanh": "bends to a value between −1 and 1",
    "sigmoid": "bends to a value between 0 and 1",
    "softplus": "a soft bend at 0",
    "relu": "0 below 0",
    "max": "the larger of two, as in max(a, b)",
    "min": "the smaller of two, as in min(a, b)",
}


def near_miss(name: str, more=()) -> str | None:
    """A question if a parameter looks like a known word with a slip of the finger."""
    near = get_close_matches(name, [*FUNCTIONS, *PAIRS, *more], 1, 0.75) if len(name) > 2 else []
    return doubt(name, near[0]) if near else None


def doubt(name: str, meant: str) -> str:
    return f"{name} was read as a number you choose. Did you mean {meant}?"


@dataclass(frozen=True)
class Jet:
    """A value with its slopes in w0 and w1, and its curvatures (w0 w0, w0 w1, w1 w1)."""

    value: np.ndarray
    slope: tuple
    bend: tuple

    def through(self, value, first, second) -> "Jet":
        """The chain rule for an outer function with these derivatives."""
        a, b = self.slope
        products = a * a, a * b, b * b
        return Jet(
            value,
            tuple(first * s for s in self.slope),
            tuple(first * h + second * p for h, p in zip(self.bend, products, strict=True)),
        )


def variable(value: float, which: int) -> Jet:
    return Jet(np.float64(value), (1.0, 0.0) if which == 0 else (0.0, 1.0), (0.0, 0.0, 0.0))


def as_jet(value) -> Jet:
    return value if isinstance(value, Jet) else Jet(value, (0.0, 0.0), (0.0, 0.0, 0.0))


def _add(a, b):
    if not isinstance(a, Jet) and not isinstance(b, Jet):
        return a + b
    a, b = as_jet(a), as_jet(b)
    return Jet(
        a.value + b.value,
        tuple(s + t for s, t in zip(a.slope, b.slope, strict=True)),
        tuple(s + t for s, t in zip(a.bend, b.bend, strict=True)),
    )


def _multiply(a, b):
    if not isinstance(a, Jet) and not isinstance(b, Jet):
        return a * b
    a, b = as_jet(a), as_jet(b)
    (a0, a1), (b0, b1) = a.slope, b.slope
    cross = 2 * a0 * b0, a0 * b1 + a1 * b0, 2 * a1 * b1
    return Jet(
        a.value * b.value,
        tuple(s * b.value + a.value * t for s, t in zip(a.slope, b.slope, strict=True)),
        tuple(s * b.value + a.value * t + c for s, t, c in zip(a.bend, b.bend, cross, strict=True)),
    )


def _power(a, b):
    if isinstance(b, Jet):
        return _call("exp", _multiply(b, _call("log", a)))
    if not isinstance(a, Jet):
        return np.power(np.asarray(a, dtype=float), b)
    v = np.asarray(a.value, dtype=float)
    # Written so that 0^2 has the slope 0 and not 0/0.
    first = np.where(b == 0, 0.0, b * np.power(v, np.where(b == 0, 1, b - 1)))
    flat = (b == 0) | (b == 1)
    second = np.where(flat, 0.0, b * (b - 1) * np.power(v, np.where(flat, 1, b - 2)))
    return a.through(np.power(v, b), first, second)


def _divide(a, b):
    if not isinstance(b, Jet):
        return a / b if not isinstance(a, Jet) else _multiply(a, 1 / np.asarray(b, dtype=float))
    v = b.value
    return _multiply(a, b.through(1 / v, -1 / v**2, 2 / v**3))


def _call(name: str, a):
    value, first, second = FUNCTIONS[name]
    if not isinstance(a, Jet):
        return value(a)
    return a.through(value(a.value), first(a.value), second(a.value))


def _choose(name: str, a, b):
    if not isinstance(a, Jet) and not isinstance(b, Jet):
        return np.where(PAIRS[name](a, b), a, b)
    a, b = as_jet(a), as_jet(b)
    left = PAIRS[name](a.value, b.value)
    return Jet(
        np.where(left, a.value, b.value),
        tuple(np.where(left, s, t) for s, t in zip(a.slope, b.slope, strict=True)),
        tuple(np.where(left, s, t) for s, t in zip(a.bend, b.bend, strict=True)),
    )


OPERATIONS = {
    "+": _add,
    "-": lambda a, b: _add(a, _multiply(-1.0, b)),
    "*": _multiply,
    "/": _divide,
    "^": _power,
}


class Expression:
    """A formula that has been read. `names` are its variables and parameters, in order.

    `same` tells which words are only other names, such as {"grad": "g"}. Those that were met are
    kept in `translated`. `calls` are the functions it knows.
    """

    calls = FUNCTIONS

    def __init__(
        self,
        text: str,
        what: str = "formula",
        same: dict[str, str] | None = None,
        longest: int = LONGEST,
    ):
        self.text = text.strip()
        self._what, self._same = what, OTHER_NAMES | (same or {})
        self.translated: dict[str, str] = {}
        if not self.text:
            raise InvalidInput(f"The {what} is empty")
        if len(self.text) > longest:
            raise InvalidInput(f"The {what} is longer than {longest} characters")
        self._read = MODULE.sub("", self.text.translate(SIGNS))
        self._ends: list[int] = []
        self._at = 0
        self._tokens = self._split(self._read)
        self._names: dict[str, None] = {}
        try:
            self._tree = self._sum()
        except RecursionError:
            self._refuse("it has too many brackets inside each other")
        if self._at < len(self._tokens):
            self._refuse_rest()
        self.names = tuple(self._names)

    @property
    def tree(self) -> tuple:
        """The formula taken apart, such as ("+", ("name", "w0"), ("number", 2.0))."""
        return self._tree

    def written(self) -> str:
        """The formula as it was understood, with every sign that may be left out."""
        return _write(self._tree)[0]

    def __call__(self, values: dict):
        """The result for these numbers, lists of numbers or jets."""
        return self._evaluate(self._tree, values)

    def _evaluate(self, node, values):
        kind, *parts = node
        if kind == "number":
            return np.float64(parts[0])
        if kind == "name":
            value = values[parts[0]]
            # Division by zero gives infinity in numpy and an exception in Python.
            return np.float64(value) if isinstance(value, float | int) else value
        if kind == "call":
            name, *arguments = parts
            results = [self._evaluate(a, values) for a in arguments]
            return _choose(name, *results) if name in PAIRS else _call(name, *results)
        left, right = (self._evaluate(part, values) for part in parts)
        return OPERATIONS[kind](left, right)

    # ---- Reading. A sum is made of products, a product of powers, a power of single things.

    def _split(self, text: str) -> list[tuple[str, str]]:
        tokens, at = [], 0
        text = text.rstrip()
        while at < len(text):
            match = TOKEN.match(text, at)
            if not match:
                self._at = len(tokens)
                self._refuse(f"{text[at:].strip()[0]!r} is not allowed")
            number, name, sign = match.groups()
            if number:
                tokens.append(("number", number))
            elif name:
                tokens.append(("name", name))
            else:
                tokens.append(("sign", "^" if sign == "**" else sign))
            at = match.end()
            self._ends.append(at)
        return tokens

    def _refuse(self, why: str):
        """The end of what was still clear tells where to look."""
        clear = self._read[: self._ends[self._at - 1]] if self._at and self._ends else ""
        clear = " ".join(clear.split())
        where = f", after {'… ' * (len(clear) > 24)}{clear[-24:].strip()}" if clear else ""
        raise InvalidInput(f"The {self._what} cannot be read: {why}{where}")

    def _refuse_rest(self):
        before, (_, word) = self._tokens[self._at - 1], self._tokens[self._at]
        after = self._tokens[self._at + 1 : self._at + 2]
        if word == "," and before[0] == "number" and after and after[0][0] == "number":
            self._at = 0
            self._refuse(f"write {before[1]}.{after[0][1]} with a point")
        self._refuse(f"{word!r} is not expected")

    def _next_is(self, *signs: str) -> bool:
        return self._at < len(self._tokens) and self._tokens[self._at] in {
            ("sign", sign) for sign in signs
        }

    def _take(self) -> str:
        self._at += 1
        return self._tokens[self._at - 1][1]

    def _expect(self, sign: str):
        if not self._next_is(sign):
            self._refuse(f"a {sign!r} is missing")
        self._at += 1

    def _sum(self):
        tree = self._product()
        while self._next_is("+", "-"):
            tree = (self._take(), tree, self._product())
        return tree

    def _product(self):
        tree = self._signed()
        while True:
            if self._next_is("*", "/"):
                tree = (self._take(), tree, self._signed())
            elif self._at < len(self._tokens) and (
                self._tokens[self._at][0] != "sign" or self._next_is("(")
            ):
                # 2x and 3 (a + b) mean a product.
                tree = ("*", tree, self._power_of())
            else:
                return tree

    def _signed(self):
        if self._next_is("-"):
            self._at += 1
            return ("*", ("number", -1.0), self._signed())
        if self._next_is("+"):
            self._at += 1
            return self._signed()
        return self._power_of()

    def _power_of(self):
        base = self._single()
        if self._next_is("^"):
            self._at += 1
            return ("^", base, self._signed())
        return base

    def _single(self):
        if self._at >= len(self._tokens):
            self._refuse("it ends too early")
        kind, word = self._tokens[self._at]
        if kind == "number":
            self._at += 1
            return ("number", float(word))
        if self._next_is("("):
            self._at += 1
            tree = self._sum()
            self._expect(")")
            return tree
        if kind == "sign":
            self._refuse(f"{word!r} is not expected")
        self._at += 1
        if word in self._same:
            self.translated[word] = word = self._same[word]
        if word in self.calls or word in PAIRS:
            return self._function(word)
        if word in CONSTANTS:
            return ("number", CONSTANTS[word])
        self._names[word] = None
        return ("name", word)

    def _function(self, name: str):
        if name == "sqrt" and not self._next_is("(") and self._at < len(self._tokens):
            # √x takes the next thing alone.
            return ("call", name, self._power_of())
        if not self._next_is("("):
            self._refuse(f"{name} needs brackets, as in {name}(x)")
        self._at += 1
        arguments = [self._sum()]
        while self._next_is(","):
            self._at += 1
            arguments.append(self._sum())
        self._expect(")")
        wanted = 2 if name in PAIRS else 1
        if len(arguments) != wanted:
            self._refuse(f"{name} takes {wanted} value{'s' * (wanted > 1)}, not {len(arguments)}")
        return ("call", name, *arguments)


# ---- Writing. Sums are 1, products 2, powers 3, and what needs no brackets anywhere is 4.


def _write(node) -> tuple[str, int]:
    kind, *parts = node
    if kind == "number":
        return _digits(parts[0])
    if kind == "name":
        return parts[0], 4
    if kind == "call":
        return f"{parts[0]}({', '.join(_write(a)[0] for a in parts[1:])})", 4
    left, right = parts
    if kind == "^":
        base, power = _least(left, 4), _write(right)
        if power[1] == 4 and power[0] in "23456789":
            return base + "⁰¹²³⁴⁵⁶⁷⁸⁹"[int(power[0])], 3
        return f"{base}^{_least(right, 4)}", 3
    if kind == "*":
        if left == ("number", -1.0):
            return f"−{_least(right, 3)}", 2
        return f"{_least(left, 2)}·{_least(right, 3)}", 2
    if kind == "/":
        return f"{_least(left, 2)} / {_least(right, 3)}", 2
    second = _least(right, 2 if kind == "-" else 1)
    if second.startswith("−"):
        second = f"({second})"
    return f"{_least(left, 1)} {'−' if kind == '-' else '+'} {second}", 1


def _least(node, wanted: int) -> str:
    text, binds = _write(node)
    return text if binds >= wanted else f"({text})"


def _digits(value: float) -> tuple[str, int]:
    for name, constant in CONSTANTS.items():
        if value == constant:
            return {"pi": "π"}.get(name, name), 4
    text = re.sub(r"e([+-])0+", r"e\1", f"{value:.15g}").replace("e+", "e")
    return (text, 4) if value >= 0 else (text.replace("-", "−", 1), 2)
