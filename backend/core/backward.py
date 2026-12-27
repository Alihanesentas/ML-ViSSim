"""The exact slopes of a typed-in formula in any number of names, by going back through it."""

import numpy as np

from core.expressions import FUNCTIONS, OPERATIONS, PAIRS, Expression


def value_and_slopes(formula: Expression, values: dict, wanted, seed=1.0):
    """The value, and for every wanted name what `seed` times the value changes with it."""
    slopes: dict = {}
    result, back = _forward(formula.tree, values, frozenset(wanted))
    if back:
        back(seed, slopes)
    return result, slopes


def _forward(node, values, wanted):
    """The value of a part, and how a slope goes on from there: None without a wanted name."""
    kind, *parts = node
    if kind == "number":
        return np.float64(parts[0]), None
    if kind == "name":
        name, value = parts[0], values[parts[0]]
        value = np.float64(value) if isinstance(value, float | int) else value
        if name not in wanted:
            return value, None

        def arrive(slope, slopes):
            slopes[name] = slopes[name] + slope if name in slopes else slope

        return value, arrive
    if kind == "call":
        name, *parts = parts
        given = [_forward(part, values, wanted) for part in parts]
        if name in PAIRS:
            (a, back_a), (b, back_b) = given
            left = PAIRS[name](a, b)
            ways = [(back_a, lambda g: g * left), (back_b, lambda g: g * ~np.asarray(left))]
            return np.where(left, a, b), _joined(ways)
        (a, back_a) = given[0]
        value, first, _second = FUNCTIONS[name]
        return value(a), _joined([(back_a, lambda g: g * first(a))])
    (a, back_a), (b, back_b) = (_forward(part, values, wanted) for part in parts)
    result = OPERATIONS[kind](a, b)
    ways = {
        "+": lambda: (lambda g: g, lambda g: g),
        "-": lambda: (lambda g: g, lambda g: -g),
        "*": lambda: (lambda g: g * b, lambda g: g * a),
        "/": lambda: (lambda g: g / b, lambda g: -g * result / b),
        "^": lambda: (lambda g: g * _power_slope(a, b), lambda g: g * result * np.log(a)),
    }[kind]()
    return result, _joined([(back_a, ways[0]), (back_b, ways[1])])


def _power_slope(a, b):
    # Written so that 0^2 has the slope 0 and not 0/0.
    return np.where(b == 0, 0.0, b * np.power(np.asarray(a, float), np.where(b == 0, 1.0, b - 1)))


def _joined(ways):
    ways = [(back, way) for back, way in ways if back]
    if not ways:
        return None

    def back(slope, slopes):
        for one, way in ways:
            one(way(slope), slopes)

    return back
