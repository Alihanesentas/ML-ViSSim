"""Reads formulas such as `w1 * tanh(w0 * x) + a` and calculates them with their exact slopes.

A formula is never run as code. It is taken apart into numbers, names and a short list of known
functions, and everything else is refused with a message that says where the problem is.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from errors import InvalidInput

LONGEST = 400
CONSTANTS = {"pi": np.pi, "e": np.e}
SIGNS = str.maketrans({"−": "-", "–": "-", "·": "*", "×": "*", "÷": "/", "²": "^2", "³": "^3"})
TOKEN = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+)|([A-Za-z_]\w*)|(\*\*|[-+*/^(),]))")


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
    """A formula that has been read. `names` are its variables and parameters, in order."""

    def __init__(self, text: str, what: str = "formula"):
        self.text = text.strip()
        self._what = what
        if not self.text:
            raise InvalidInput(f"The {what} is empty")
        if len(self.text) > LONGEST:
            raise InvalidInput(f"The {what} is longer than {LONGEST} characters")
        self._tokens = self._split(self.text.translate(SIGNS))
        self._at = 0
        self._names: dict[str, None] = {}
        try:
            self._tree = self._sum()
        except RecursionError:
            self._refuse("it has too many brackets inside each other")
        if self._at < len(self._tokens):
            self._refuse(f"{self._tokens[self._at][1]!r} is not expected")
        self.names = tuple(self._names)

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
                self._refuse(f"{text[at:].strip()[0]!r} is not allowed")
            number, name, sign = match.groups()
            if number:
                tokens.append(("number", number))
            elif name:
                tokens.append(("name", name))
            else:
                tokens.append(("sign", "^" if sign == "**" else sign))
            at = match.end()
        return tokens

    def _refuse(self, why: str):
        raise InvalidInput(f"The {self._what} cannot be read: {why}")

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
        if word in FUNCTIONS or word in PAIRS:
            return self._function(word)
        if word in CONSTANTS:
            return ("number", CONSTANTS[word])
        self._names[word] = None
        return ("name", word)

    def _function(self, name: str):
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
