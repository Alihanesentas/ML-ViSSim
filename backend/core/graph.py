"""Formulas as a list of small steps, each used as often as it is needed but calculated once.

A step is ("number", v), ("name", n), ("call", f, a), ("call", f, a, b), (sign, a, b) or
("if", comparison, left, right, then, otherwise), where the letters are places of earlier steps.
"""

import numpy as np

from core.errors import InvalidInput
from core.expressions import FUNCTIONS, OPERATIONS, PAIRS, Jet, _call, as_jet
from core.written import write

MOST_STEPS = 6000
OFTEN = 20  # after so many times it pays to write a program out


def _gauss(v):
    return np.exp(-np.square(v) / 2)


# Further functions for the playground, each with its first and second derivative.
MORE = {
    "sinh": (np.sinh, np.cosh, np.sinh),
    "cosh": (np.cosh, np.sinh, np.cosh),
    "asin": (np.arcsin, lambda v: 1 / np.sqrt(1 - v**2), lambda v: v / (1 - v**2) ** 1.5),
    "acos": (np.arccos, lambda v: -1 / np.sqrt(1 - v**2), lambda v: -v / (1 - v**2) ** 1.5),
    "gauss": (_gauss, lambda v: -v * _gauss(v), lambda v: (v**2 - 1) * _gauss(v)),
    "floor": (np.floor, np.zeros_like, np.zeros_like),
    "step": (lambda v: (np.asarray(v) > 0) * 1.0, np.zeros_like, np.zeros_like),
}
CALLS = FUNCTIONS | MORE
COMPARE = {"<": np.less, ">": np.greater, "<=": np.less_equal, ">=": np.greater_equal}


class Graph:
    """Builds steps. The same calculation always gets the same place."""

    def __init__(self):
        self.steps: list[tuple] = []
        self._known: dict[tuple, int] = {}

    def _put(self, step: tuple) -> int:
        if step not in self._known:
            if len(self.steps) >= MOST_STEPS:
                raise InvalidInput(
                    f"Written out, the formula has more than {MOST_STEPS} steps. Use shorter sums."
                )
            self._known[step] = len(self.steps)
            self.steps.append(step)
        return self._known[step]

    def number(self, value: float) -> int:
        return self._put(("number", float(value)))

    def name(self, name: str) -> int:
        return self._put(("name", name))

    def value(self, at: int) -> float | None:
        """The number at a place, if it is one."""
        kind, *parts = self.steps[at]
        return parts[0] if kind == "number" else None

    def operate(self, sign: str, a: int, b: int) -> int:
        u, v = self.value(a), self.value(b)
        if u is not None and v is not None:
            with np.errstate(all="ignore"):
                found = float(OPERATIONS[sign](np.float64(u), np.float64(v)))
            if np.isfinite(found):
                return self.number(found)
        if (sign == "+" and u == 0) or (sign == "*" and u == 1):
            return b
        if (sign in "+-" and v == 0) or (sign in "*/^" and v == 1):
            return a
        return self._put((sign, a, b))

    def call(self, name: str, *given: int) -> int:
        values = [self.value(a) for a in given]
        if name in CALLS and values[0] is not None:
            with np.errstate(all="ignore"):
                found = float(CALLS[name][0](np.float64(values[0])))
            if np.isfinite(found):
                return self.number(found)
        return self._put(("call", name, *given))

    def choose(self, compare: str, left: int, right: int, then: int, other: int) -> int:
        u, v = self.value(left), self.value(right)
        if u is not None and v is not None:
            return then if COMPARE[compare](u, v) else other
        return then if then == other else self._put(("if", compare, left, right, then, other))

    # ---- What is made of a graph

    def _below(self, ends) -> list[int]:
        """All places that the ends are made of, the first ones first."""
        waiting, seen = list(ends), set()
        while waiting:
            at = waiting.pop()
            if at not in seen:
                seen.add(at)
                waiting.extend(parts_of(self.steps[at]))
        return sorted(seen)

    def replaced(self, end: int, new: dict[int, int]) -> int:
        """The same calculation with other steps at some places."""
        now: dict[int, int] = {}
        for at in self._below([end]):
            now[at] = new[at] if at in new else self._again(self.steps[at], now)
        return now[end]

    def addends(self, end: int) -> list[int]:
        """The parts that a sum adds up to, the first one first."""
        found, waiting = [], [(end, True)]
        while waiting:
            at, plus = waiting.pop()
            kind, *parts = self.steps[at]
            if kind in ("+", "-"):
                waiting += [(parts[1], plus == (kind == "+")), (parts[0], plus)]
            else:
                found.append(at if plus else self.operate("*", self.number(-1), at))
        return found

    def _again(self, step: tuple, now: dict[int, int]) -> int:
        kind, *parts = step
        if kind in ("number", "name"):
            return self._put(step)
        if kind == "call":
            return self.call(parts[0], *(now[a] for a in parts[1:]))
        if kind == "if":
            return self.choose(parts[0], *(now[a] for a in parts[1:]))
        return self.operate(kind, *(now[a] for a in parts))

    def times(self, a: int, b: int) -> int:
        """A product in which 0 wins, for slopes."""
        nothing = self.value(a) == 0 or self.value(b) == 0
        return self.number(0) if nothing else self.operate("*", a, b)

    def slope(self, end: int, by: int) -> int:
        """The derivative of one step by another one, as further steps."""
        zero, one = self.number(0), self.number(1)
        slopes: dict[int, int] = {}
        for at in self._below([end]):
            step = self.steps[at]
            if at == by:
                slopes[at] = one
            elif all(slopes[a] == zero for a in parts_of(step)):
                slopes[at] = zero
            else:
                slopes[at] = self._slope_of(step, at, slopes)
        return slopes[end]

    def _slope_of(self, step: tuple, at: int, slopes: dict[int, int]) -> int:
        go, times, number = self.operate, self.times, self.number
        kind, *parts = step
        if kind == "if":
            compare, left, right, then, other = parts
            return self.choose(compare, left, right, slopes[then], slopes[other])
        if kind == "call" and parts[0] in PAIRS:
            name, a, b = parts
            return self.choose(">=" if name == "max" else "<=", a, b, slopes[a], slopes[b])
        if kind == "call":
            return times(SLOPES[parts[0]](self, parts[1], at), slopes[parts[1]])
        a, b = parts
        da, db = slopes[a], slopes[b]
        if kind in "+-":
            return go(kind, da, db)
        if kind == "*":
            return go("+", times(da, b), times(a, db))
        if kind == "/":
            # (a / b)' = (a' − (a / b) b') / b
            return go("/", go("-", da, times(at, db)), b)
        power = self.value(b)
        if power is not None:
            return times(times(b, go("^", a, number(power - 1))), da)
        grown = go("+", times(db, self.call("log", a)), times(go("/", b, a), da))
        return times(at, grown)


def parts_of(step: tuple) -> tuple[int, ...]:
    kind, *parts = step
    if kind in ("number", "name"):
        return ()
    return tuple(parts[1:]) if kind in ("call", "if") else tuple(parts)


def _one_over(g, a):
    return g.operate("/", g.number(1), a)


def _bent(sign):
    """The slope of asin and acos."""
    return lambda g, a, at: g.operate(
        "/",
        g.number(sign),
        g.call("sqrt", g.operate("-", g.number(1), g.operate("^", a, g.number(2)))),
    )


# The slope of every function, as steps. `a` is what goes in and `at` is what comes out.
SLOPES = {
    "sin": lambda g, a, at: g.call("cos", a),
    "cos": lambda g, a, at: g.operate("*", g.number(-1), g.call("sin", a)),
    "tan": lambda g, a, at: g.operate("+", g.number(1), g.operate("^", at, g.number(2))),
    "tanh": lambda g, a, at: g.operate("-", g.number(1), g.operate("^", at, g.number(2))),
    "atan": lambda g, a, at: _one_over(
        g, g.operate("+", g.number(1), g.operate("^", a, g.number(2)))
    ),
    "exp": lambda g, a, at: at,
    "log": lambda g, a, at: _one_over(g, a),
    "sqrt": lambda g, a, at: g.operate("/", g.number(0.5), at),
    "abs": lambda g, a, at: g.call("sign", a),
    "sign": lambda g, a, at: g.number(0),
    "sigmoid": lambda g, a, at: g.operate("*", at, g.operate("-", g.number(1), at)),
    "softplus": lambda g, a, at: g.call("sigmoid", a),
    "relu": lambda g, a, at: g.call("step", a),
    "sinh": lambda g, a, at: g.call("cosh", a),
    "cosh": lambda g, a, at: g.call("sinh", a),
    "asin": _bent(1),
    "acos": _bent(-1),
    "gauss": lambda g, a, at: g.operate("*", g.operate("*", g.number(-1), a), at),
    "floor": lambda g, a, at: g.number(0),
    "step": lambda g, a, at: g.number(0),
}
SLOPES["ln"] = SLOPES["log"]


class Program:
    """The steps that one result needs, ready to be calculated for numbers, lists or jets."""

    def __init__(self, graph: Graph, end: int, marks=()):
        """`marks` are places on the way whose values somebody wants to see as well."""
        below = graph._below([end])
        place = {at: k for k, at in enumerate(below)}
        self.steps = [_moved(graph.steps[at], place) for at in below]
        self.names = tuple(step[1] for step in self.steps if step[0] == "name")
        self._marks = [place.get(at) for at in marks]
        self._asked, self._written = 0, {}

    def __call__(self, values: dict):
        return self.with_marks(values)[0]

    def with_marks(self, values: dict) -> tuple:
        """The result, and the value at every mark. One that is not on the way has None."""
        if written := self._by_hand(None, values):
            return written(values)
        kept = self._run(values)
        return kept[-1], [None if at is None else kept[at] for at in self._marks]

    def _by_hand(self, wanted: frozenset | None, values: dict):
        """The steps as written lines, once they have been asked for often enough."""
        self._asked += 1
        if self._asked <= OFTEN or any(isinstance(value, Jet) for value in values.values()):
            return None
        if wanted not in self._written:
            self._written[wanted] = write(self.steps, CALLS, PAIRS, COMPARE, wanted, self._marks)
        return self._written[wanted]

    def _run(self, values: dict) -> list:
        kept = []
        for kind, *parts in self.steps:
            if kind == "number":
                kept.append(np.float64(parts[0]))
            elif kind == "name":
                value = values[parts[0]]
                kept.append(np.float64(value) if isinstance(value, float | int) else value)
            elif kind == "call":
                name, *given = parts
                given = [kept[a] for a in given]
                kept.append(_pair(name, *given) if name in PAIRS else _single(name, *given))
            elif kind == "if":
                compare, *given = parts
                left, right, then, other = (kept[a] for a in given)
                kept.append(_chosen(COMPARE[compare](_plain(left), _plain(right)), then, other))
            else:
                kept.append(OPERATIONS[kind](kept[parts[0]], kept[parts[1]]))
        return kept

    def value_and_slopes(self, values: dict, wanted) -> tuple:
        """The result and its exact slope in every wanted name, by going back through the steps."""
        if written := self._by_hand(frozenset(wanted), values):
            return written(values)
        kept, needed = self._run(values), []
        for step in self.steps:
            own = step[0] == "name" and step[1] in wanted
            needed.append(own or any(needed[a] for a in parts_of(step)))
        pull: list = [None] * len(kept)
        pull[-1] = 1.0
        slopes = {}
        for at in range(len(kept) - 1, -1, -1):
            if pull[at] is None or not needed[at]:
                continue
            step, given = self.steps[at], pull[at]
            if step[0] == "name":
                slopes[step[1]] = given
                continue
            for part, way in _ways(step, at, kept):
                if needed[part]:
                    more = given * way
                    pull[part] = more if pull[part] is None else pull[part] + more
            pull[at] = None
        return kept[-1], slopes

    def curvature(self, values: dict, wanted: tuple[str, ...]) -> list:
        """How every slope changes with every wanted name: for each name a table (names, rows).

        The slopes go back through the steps as before, and with each of them goes how it changes
        along every name, so that all pairs cost no more than one name after the other.
        """
        kept, moves = self._run(values), []
        for at, step in enumerate(self.steps):
            if step[0] == "name":
                own = np.array([[1.0 * (step[1] == name)] for name in wanted])
                moves.append(own if own.any() else None)
                continue
            parts = [(moves[a], way) for a, way in _ways(step, at, kept) if moves[a] is not None]
            moves.append(sum(move * way for move, way in parts) if parts else None)
        pull: list = [None] * len(kept)
        pull[-1] = (1.0, 0.0)
        found: dict = {}
        for at in range(len(kept) - 1, -1, -1):
            if pull[at] is None or moves[at] is None:
                continue
            step, (given, change) = self.steps[at], pull[at]
            if step[0] == "name":
                found[step[1]] = change
                continue
            ways, turns = _ways(step, at, kept), _turns(step, at, kept, moves)
            for (part, way), turn in zip(ways, turns, strict=True):
                if moves[part] is not None:
                    more, then = given * way, change * way + given * turn
                    old, older = pull[part] or (0.0, 0.0)
                    pull[part] = old + more, older + then
            pull[at] = None
        return [found.get(name, 0.0) for name in wanted]


def _moved(step: tuple, place: dict[int, int]) -> tuple:
    kind, *parts = step
    if kind in ("number", "name"):
        return step
    if kind in ("call", "if"):
        return (kind, parts[0], *(place[a] for a in parts[1:]))
    return (kind, *(place[a] for a in parts))


def _ways(step: tuple, at: int, kept: list):
    """Every part of a step with the slope of the step in it."""
    kind, *parts = step
    if kind == "number":
        return ()
    if kind == "if":
        compare, left, right, then, other = parts
        first = np.asarray(COMPARE[compare](kept[left], kept[right]))
        return (then, first * 1.0), (other, ~first * 1.0)
    if kind == "call":
        name, *given = parts
        if name in PAIRS:
            first = np.asarray(PAIRS[name](kept[given[0]], kept[given[1]]))
            return (given[0], first * 1.0), (given[1], ~first * 1.0)
        return ((given[0], CALLS[name][1](kept[given[0]])),)
    a, b = parts
    u, v = kept[a], kept[b]
    if kind == "+":
        return (a, 1.0), (b, 1.0)
    if kind == "-":
        return (a, 1.0), (b, -1.0)
    if kind == "*":
        return (a, v), (b, u)
    if kind == "/":
        return (a, 1 / v), (b, -kept[at] / v)
    # Written so that 0^2 has the slope 0 and not 0/0.
    safe = np.where(v == 0, 1.0, np.asarray(v, float) - 1)
    first = np.where(v == 0, 0.0, v * np.power(np.asarray(u, float), safe))
    return (a, first), (b, kept[at] * np.log(u))


def _turns(step: tuple, at: int, kept: list, moves: list):
    """How each slope of `_ways` changes when the wanted names change."""
    kind, *parts = step
    if kind in "+-" or kind == "if" or (kind == "call" and parts[0] in PAIRS):
        return 0.0, 0.0
    if kind == "call":
        name, a = parts
        return (CALLS[name][2](kept[a]) * moves[a],)
    a, b = parts
    u, v = kept[a], kept[b]
    du, dv = (0.0 if moves[k] is None else moves[k] for k in (a, b))
    if kind == "*":
        return dv, du
    if kind == "/":
        return -dv / v**2, (kept[at] * dv / v - moves[at]) / v
    # The slope of u^v is v u^(v-1) in u and u^v log u in v.
    flat, u = (np.asarray(v) == 0) | (np.asarray(v) == 1), np.asarray(u, float)
    first = np.where(flat, 0.0, v * (v - 1) * np.power(u, np.where(flat, 1.0, v - 2))) * du
    if moves[b] is None:
        return first, 0.0
    first = first + np.power(u, v - 1) * (1 + v * np.log(u)) * dv
    return first, moves[at] * np.log(u) + kept[at] / u * du


def _plain(value):
    return value.value if isinstance(value, Jet) else value


def _single(name: str, a):
    if name in FUNCTIONS:
        return _call(name, a)
    value, first, second = MORE[name]
    if not isinstance(a, Jet):
        return value(a)
    return a.through(value(a.value), first(a.value), second(a.value))


def _pair(name: str, a, b):
    return _chosen(PAIRS[name](_plain(a), _plain(b)), a, b)


def _chosen(first, a, b):
    if not isinstance(a, Jet) and not isinstance(b, Jet):
        return np.where(first, a, b)
    a, b = as_jet(a), as_jet(b)
    return Jet(
        np.where(first, a.value, b.value),
        tuple(np.where(first, s, t) for s, t in zip(a.slope, b.slope, strict=True)),
        tuple(np.where(first, s, t) for s, t in zip(a.bend, b.bend, strict=True)),
    )
