"""A model that somebody built from symbols, with any number of weights."""

import re
from collections import Counter

import numpy as np

from core.errors import InvalidInput
from core.expressions import FUNCTIONS, OTHER_NAMES, PAIRS, near_miss
from core.graph import Program
from core.script import WORDS, Script
from services.equations.flat import Flat
from services.equations.notation import meet, renamed, sides_of, slope, spelled, understood

MOST_WEIGHTS = 120
# So many numbers fit next to the processor. Larger pieces take several times as long.
CHUNK = 20_000
MOST_PARTS = 60
FEATURE = re.compile(r"x\d*")


class Formulas:
    """The model, and the cost of one row. `columns` are the names of the data.

    `equations` stand beside the loss, or alone: each is a text such as "diff(p, x) = -p" and how
    much it counts. Its squared difference of both sides is added to the cost.
    `l1` and `l2` add a penalty on the size of every weight to the cost.
    Every name that nothing explains is a weight. Without a loss the model is the cost itself.
    """

    def __init__(
        self,
        formula: str,
        loss: str,
        columns: tuple[str, ...],
        l1: float = 0,
        l2: float = 0,
        equations: tuple[tuple[str, float], ...] = (),
    ):
        self.learns, self.fits = bool(loss.strip() or equations), bool(loss.strip())
        script = Script(formula, columns if self.learns else ())
        graph, model = script.graph, script.end
        self.unknowns, self.shown = script.plain, script.shown
        self.model = Program(graph, model)
        if {"p", "y"} & {*self.model.names} - {*columns}:
            raise InvalidInput("The model cannot use y or p. They belong into the cost.")
        missing = [n for n in self.model.names if FEATURE.fullmatch(n) and n not in script.columns]
        if missing and not self.learns:
            raise InvalidInput(
                f"{missing[0]} is a column, and without data there is none. Learn from data, "
                "or use another name."
            )
        if missing:
            there = ", ".join(columns) or "none"
            raise InvalidInput(f"There is no column {missing[0]} in the data. There is: {there}")
        end, self.equations, self.counts, squares, self._inside = model, (), (), [], None
        # What the loss alone adds, if equations stand beside it.
        self.data = None
        self._promises = None
        if self.learns:
            given = {name: model for name in ("p", "ŷ", "pred", "prediction")}
            given |= {name: graph.name("y") for name in ("target", "truth")}
            if equations:
                equations = _in_own_words(equations, (*script.plain, "p"), script.columns)
                sides = [
                    _two_sides(script, text, k, given) for k, (text, _) in enumerate(equations)
                ]
                self._inside = (script, equations, sides, given)
                self.counts = tuple(much for _text, much in equations)
                squares = [graph.operate("^", one, graph.number(2)) for one in sides]
                self.equations = tuple(Program(graph, one) for one in squares)
                end = script.also(loss, "cost", given) if self.fits else graph.number(0)
                if self.fits:
                    self.data, squares = Program(graph, end), [*squares, end]
                for one, (_text, much) in zip(squares[: len(sides)], equations, strict=True):
                    end = graph.operate("+", end, graph.times(graph.number(much), one))
            else:
                end = script.also(loss, "cost", given)
            if graph.value(end) is not None or model not in graph._below([end]):
                # p at another place, or a slope of p, uses its weights as well.
                if not {*self.model.names} & {*Program(graph, end).names} - {*columns}:
                    raise InvalidInput("The cost needs p, the prediction")
        self.cost = Program(graph, end, squares)
        every = dict.fromkeys(self.model.names + self.cost.names)
        self.columns = tuple(name for name in columns if name in every)
        self.uses_y = "y" in self.cost.names
        self.weights = tuple(n for n in every if n not in {*self.columns, "y"})
        if unknown := [n for n in self.weights if FEATURE.fullmatch(n)]:
            raise InvalidInput(f"There is no column {unknown[0]} in the data")
        if not self.weights:
            raise InvalidInput("The model has no weight to train. Use a name such as w or a.")
        if len(self.weights) > MOST_WEIGHTS:
            raise InvalidInput(f"More than {MOST_WEIGHTS} weights: {len(self.weights)}")
        self.l1, self.l2, self.penalty = l1, l2, bool(l1 or l2)
        if self.penalty:
            for size, form in ((l1, lambda w: graph.call("abs", w)), (l2, _squared(graph))):
                total = graph.number(0)
                for name in self.weights:
                    total = graph.operate("+", total, form(graph.name(name)))
                end = graph.operate("+", end, graph.times(graph.number(size), total))
            self.cost = Program(graph, end, squares)
        self._sum = graph, end

    def terms(self) -> list[Program]:
        """What the cost adds up, every term by itself. The penalties come last."""
        graph, end = self._sum
        parts = graph.addends(end)
        return [Program(graph, at) for at in parts] if len(parts) <= MOST_PARTS else []

    @property
    def work(self) -> int:
        return len(self.cost.steps)

    def explain(self) -> dict:
        doubts = [text for name in self.weights if (text := near_miss(name))]
        return {
            "weights": list(self.weights),
            "columns": list(self.columns),
            "learns": self.learns,
            "uses_y": self.uses_y,
            "program": self.model.steps,
            "cost": self.cost.steps,
            "equations": [one.steps for one in self.equations],
            "texts": self.texts(),
            "fits": self.fits,
            "doubts": doubts,
            "fans": fans(self.model.steps, self.weights),
        }

    def texts(self) -> list[str]:
        """Every equation with diff(…) and at(…), whichever way somebody has written it."""
        if not self._inside:
            return []
        script, equations, *_ = self._inside
        return [spelled(text, (*script.plain, "p"), script.columns) for text, _much in equations]

    def promises(self) -> list[tuple[str, Program, list[Program]]]:
        """What an answer has to keep: its kind, left minus right side, and the terms of both.

        These are all laws, and the conditions for a value. One for a slope has another unit than
        the answer, so nobody can say from it alone how large a mistake is.
        """
        if self._promises is None and self._inside:
            script, equations, sides, given = self._inside
            unknowns, self._promises = (*script.plain, "p"), []
            for (text, _much), side in zip(equations, sides, strict=True):
                text = spelled(text, unknowns, script.columns)
                told = _told(text, unknowns)
                kind = _kind(told)
                if kind == "measured" or (kind == "condition" and any(by for _, by in told.slopes)):
                    continue
                terms = [term for one in sides_of(text) for term in script.terms(one, given)]
                programs = [Program(script.graph, at) for at in terms]
                self._promises.append((kind, Program(script.graph, side), programs))
        return self._promises or []

    def begins(self, spans) -> str | None:
        """The variable in which the solution is known at the beginning and goes on from there.

        Only then the range can grow piece by piece. Between two ends there is nothing to begin
        with, and measurements hold the solution everywhere.
        """
        if not self._inside or self.uses_y:
            return None
        script, equations, *_ = self._inside
        unknowns = (*script.plain, "p")
        told = [
            _told(spelled(text, unknowns, script.columns), unknowns) for text, _much in equations
        ]
        lows = {name: low for name, low, _high in spans}
        by = "t" if "t" in lows else next(iter(lows), "")
        if None in told or not lows or (by != "t" and len(lows) > 1):
            return None
        places = [one.places[by] for one in told if by in one.places and not one.free]
        return by if places and all(_value(at) == lows[by] for at in places) else None

    def inside(self) -> dict | None:
        """What a network that solves equations is made of, for the page to show how it learns.

        `parts` add up to the prediction. `slopes` are what the equations ask of it, and `sides`
        what the left side of each has more than the right one. A law holds everywhere, a
        condition at one place, and measured is what compares with the data.
        """
        if not self._inside:
            return None
        script, equations, sides, given = self._inside
        graph, unknowns = script.graph, (*script.plain, "p")
        parts, told, slopes = graph.addends(script.end), [], {}
        for text, _much in equations:
            one = _told(spelled(text, unknowns, script.columns), unknowns)
            told.append(one)
            if one and one.free:
                # First the unknown itself, and then its slopes.
                asked = one.slopes | {(name, ()) for name, _by in one.slopes}
                slopes |= dict.fromkeys(sorted(asked, key=lambda s: (s[0], len(s[1]), s[1])))
        return {
            "parts": [Program(graph, at).steps for at in parts] if len(parts) <= MOST_PARTS else [],
            "sides": [Program(graph, at).steps for at in sides],
            "kinds": [_kind(one) for one in told],
            "slopes": [
                {
                    "text": slope(name, by),
                    "steps": Program(graph, script.also(slope(name, by), "slope", given)).steps,
                }
                for name, by in slopes
            ],
        }


AT_A_PLACE = re.compile(r"^\s*([A-Za-z]\w*)\s*\((?=[^()]*\)\s*=)|\bat\(\s*([A-Za-z]\w*)\s*,")


def _in_own_words(equations, unknowns, columns) -> tuple[tuple[str, float], ...]:
    """An equation from a book is about u. If the model is no u, its prediction p is meant."""
    found, by = [], []
    for text, _much in equations:
        names, letters = meet(text)
        # A value at one place, such as u(0) = 1 or at(u, t, 0) = 1, has no slope to tell it by.
        names = [*names, *(n for pair in AT_A_PLACE.findall(text) for n in pair if n)]
        found += [
            n
            for n in names
            if n not in {*unknowns, *columns, *FUNCTIONS, *PAIRS, *OTHER_NAMES, *WORDS}
        ]
        # Without a letter below it, a slope goes along the only column there is.
        by += [n for n in letters if n not in columns and re.search(rf"_[a-z]*{n}|d{n}\b", text)]
    if by:
        there = ", ".join(columns) or "none"
        raise InvalidInput(f"The equation has a slope along {by[0]}. The columns are: {there}")
    strange = [*dict.fromkeys(found)]
    if "y" in strange:
        raise InvalidInput("y stands for the measured values. Write p for the prediction: p' = -p")
    if len(strange) > 1:
        raise InvalidInput(
            f"The model is one function, p, and the equations have {' and '.join(strange)}"
        )
    new = dict.fromkeys(strange, "p")
    return tuple((renamed(text, new), much) for text, much in equations)


def fans(steps, weights) -> dict[str, tuple[int, int]]:
    """For every weight how many of them meet in its sum, and how many its input goes to.

    This is what the usual first weights of a network ask for. One that is added alone has 0, 0.
    """
    inside = {k for kind, *parts in steps if kind in ("+", "-") for k in parts}
    sums = [k for k, (kind, *_) in enumerate(steps) if kind in ("+", "-") and k not in inside]
    edges, alone, added = [], set(), set()

    def spread(at: int, split: tuple[str, ...]) -> list[int]:
        kind, *parts = steps[at]
        return [one for k in parts for one in spread(k, split)] if kind in split else [at]

    def edge(at: int, goal: int):
        added.add(at)
        factors = spread(at, ("*",))
        own = [k for k in factors if steps[k][0] == "name" and steps[k][1] in weights]
        rest = tuple(sorted(k for k in factors if k not in own and steps[k][0] != "number"))
        if own and not rest and len(own) == 1:
            alone.add(steps[own[0]][1])
        elif len(own) == 1:
            edges.append((steps[own[0]][1], goal, rest))

    for goal in sums:
        for at in spread(goal, ("+", "-")):
            edge(at, goal)
    used = {k for kind, *parts in steps if kind == "*" for k in parts}
    for k, (kind, *_) in enumerate(steps):
        if kind == "*" and k not in added and k not in used:
            edge(k, k)
    into, out = Counter(goal for _, goal, _ in edges), Counter(rest for *_, rest in edges)
    found = {name: (0, 0) if name in alone else (1, 1) for name in weights}
    return found | {name: (into[goal], out[rest]) for name, goal, rest in reversed(edges)}


def _told(text: str, unknowns):
    try:
        return understood(text, unknowns)
    except InvalidInput:
        # It uses a function of somebody's own, which only the script knows.
        return None


def _value(tree) -> float | None:
    """The number that a tree without names is."""
    try:
        return float(Flat((), ()).program(tree)({}))
    except (InvalidInput, KeyError):
        return None


def _kind(told) -> str:
    if told and "y" in told.names:
        return "measured"
    return "law" if told is None or told.free else "condition"


def _two_sides(script: Script, text: str, k: int, given: dict[str, int]) -> int:
    """What the left side of an equation has more than the right one. Without = it is 0 there."""
    text = spelled(text, (*script.plain, "p"), script.columns)
    sides, what = sides_of(text), f"equation {k + 1}"
    if len(sides) > 2:
        raise InvalidInput(f"The {what} has more than one =")
    found = [script.also(side, what, given) for side in sides]
    return script.graph.operate("-", *found) if len(found) > 1 else found[0]


def _squared(graph):
    return lambda w: graph.operate("^", w, graph.number(2))


KNOWN = 3


class OwnModel:
    """The cost over the learned weights, as the algorithms ask for it. `fixed` stay as they are."""

    label = "Own model"

    def __init__(
        self, formulas: Formulas, learned: tuple[str, ...], fixed: dict[str, float], clip: float = 0
    ):
        self.formulas, self.learned, self.fixed = formulas, learned, fixed
        # The longest gradient an algorithm with a learning rate gets to see. 0 is no limit.
        self.clip = clip
        self.task = "any" if formulas.learns else None
        # The places asked for last, with their cost and slope: a walk asks twice for many of them.
        self._known: list[tuple] = []

    def _values(self, data, w) -> dict:
        weights = dict(zip(self.learned, w, strict=True))
        return {**self.fixed, **weights, **data.columns, "y": data.y}

    def predict(self, data, w) -> np.ndarray:
        with np.errstate(all="ignore"):
            values = self.formulas.model(self._values(data, w))
        return np.broadcast_to(np.asarray(values, dtype=float), data.size)

    def costs_at(self, data, places: np.ndarray) -> np.ndarray:
        """The costs of several places, shape (places, weights)."""
        size, found = max(1, CHUNK // data.size), []
        with np.errstate(all="ignore"):
            for i in range(0, len(places), size):
                some = places[i : i + size]
                rows = self.formulas.cost(self._values(data, some.T[..., None]))
                rows = np.broadcast_to(np.asarray(rows, dtype=float), (len(some), data.size))
                found.append(rows.mean(axis=1))
        return np.concatenate(found)

    def _at(self, data, w) -> tuple | None:
        name = np.asarray(w, float).tobytes()
        return next((one for one in self._known if one[0] is data and one[1] == name), None)

    def calculate_cost(self, data, w) -> float:
        if known := self._at(data, w):
            return known[2]
        return float(self.costs_at(data, np.asarray(w)[None])[0])

    def calculate_parts(self, data, w) -> tuple[float, list]:
        """The cost, and what every equation adds to it. One that does not count has None.

        If a loss stands beside them, what it adds comes last.
        """
        with np.errstate(all="ignore"):
            cost, found = self.formulas.cost.with_marks(self._values(data, w))
        parts = zip(self._counts(), found, strict=True)
        return float(np.mean(cost)), [
            None if one is None else float(much * np.mean(one)) for much, one in parts
        ]

    def breaks(self, data, w) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """For every promise how far its sides are apart at every row, and how large its terms."""
        values, found = self._values(data, w), []
        with np.errstate(all="ignore"):
            for kind, side, terms in self.formulas.promises():
                off = np.abs(np.broadcast_to(side(values), data.size))
                each = [np.abs(np.broadcast_to(one(values), data.size)) for one in terms]
                found.append((kind, off, np.sum(each, axis=0)))
        return found

    def pulls(self, data, w) -> list[float]:
        """For every equation the length of the slope that it alone has, and last that of a loss."""
        beside = (self.formulas.data,) if self.formulas.data else ()
        counted = zip(self._counts(), (*self.formulas.equations, *beside), strict=True)
        return self.slopes_of(counted, data, w)

    def _counts(self) -> tuple[float, ...]:
        return (*self.formulas.counts, 1.0) if self.formulas.data else self.formulas.counts

    def slopes_of(self, counted, data, w) -> list[float]:
        """The length of the slope that each of some programs has, times how much it counts."""
        found = []
        with np.errstate(all="ignore"):
            for much, one in counted:
                _value, slopes = one.value_and_slopes(self._values(data, w), {*self.learned})
                found.append(much * np.linalg.norm([np.mean(s) for s in slopes.values()]))
        return [float(one) for one in found]

    def calculate_gradient_at_point(self, data, w) -> np.ndarray:
        if known := self._at(data, w):
            return known[3].copy()
        with np.errstate(all="ignore"):
            cost, slopes = self.formulas.cost.value_and_slopes(
                self._values(data, w), {*self.learned}
            )
            slope = np.array([_mean(slopes.get(n, 0.0)) for n in self.learned])
            known = data, np.asarray(w, float).tobytes(), _mean(cost), slope
        self._known = [known, *self._known[: KNOWN - 1]]
        return slope.copy()

    def calculate_hessian(self, data, w) -> np.ndarray:
        """The exact curvature between every two weights."""
        with np.errstate(all="ignore"):
            found = self.formulas.cost.curvature(self._values(data, w), self.learned)
        shape = (len(self.learned), data.size)
        return np.array([np.broadcast_to(one, shape).mean(axis=1) for one in found])


def _mean(one) -> float:
    """What np.mean gives, in half its time. A training asks for it a hundred thousand times."""
    one = np.asarray(one, float)
    return float(np.add.reduce(one, axis=None) / one.size)
