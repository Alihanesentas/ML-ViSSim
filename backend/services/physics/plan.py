"""From what somebody typed in to networks that can be trained: the terms, the points, the scales.

The equations a network is told and the ones the measurements come from are two different things
here. Only so one can see what a wrong equation or a wrong number does.
"""

import re
from dataclasses import dataclass, field

import numpy as np

from core.errors import InvalidInput
from services.equations import reference
from services.equations.notation import read_known
from services.equations.set_up import Law, marks_of, read_law
from services.physics.loss import Equations, Loss, Rows, Series, Term, alike, padded
from services.physics.measuring import Measured, Split, Typed, grid
from services.physics.network import Network, Scales

SOLUTION = re.compile(r"\s*([^\W\d_][^\W_]*)\s*(?:\([^()]*\))?\s*=(?!=)\s*(.+)")
PLACE = re.compile(r"at\((.*), (\w+), ([^,]+)\) = (.*)")
LAW_POINTS, EDGE_POINTS = 120, 30
TRIED = 8


@dataclass(frozen=True)
class Choices:
    """Everything besides the equations."""

    neurons: int = 12
    layers: int = 1
    seed: int = 0
    steps: int = 400
    algorithm: str = "L-BFGS"
    rate: float = 0.01
    small: float = 0.0


@dataclass
class Told:
    """The equations as a network is told them, and what is known besides."""

    law: Law
    # For names that a table gives: the variable and the values.
    series: dict[str, Series] = field(default_factory=dict)

    @property
    def spans(self):
        return self.law.columns

    @property
    def trees(self) -> dict:
        return read_known(self.law.known, self.law.unknowns, self.law.variables)

    def numbers(self) -> dict[str, float]:
        return {k: v for k, v in self.law.numbers.items() if k not in self.series}

    def texts(self) -> list[str]:
        return [one.text for one in (*self.law.laws, *self.law.given)] + self.law.missing

    def solved(self, numbers=None):
        """The solution by classical methods. No network has a part in it."""
        series = {name: (one.by, one.places, one.values) for name, one in self.series.items()}
        marks = marks_of(self.law.unknowns)
        # A line that compares with measurements says nothing about the solution.
        texts = [
            one.text for one in (*self.law.laws, *self.law.given) if not {*one.names} & {*marks}
        ]
        return reference.solve(
            [*texts, *self.law.missing],
            self.law.unknowns,
            self.spans,
            self.numbers() | (numbers or {}),
            self.trees,
            series,
        )

    def terms(self) -> list[Term]:
        """The parts of the loss that come from the text, with names somebody can read."""
        marks, unknowns = marks_of(self.law.unknowns), self.law.unknowns
        given = [one for one in (*self.law.laws, *self.law.given)]
        found, several = [], sum(one.free and not {*one.names} & {*marks} for one in given) > 1
        number = 0
        for one in given:
            if own := [u for u, mark in zip(unknowns, marks, strict=True) if mark in one.names]:
                title = f"Measurements of {own[0]}" if len(unknowns) > 1 else "Measurements"
                found.append(Term(title, one.wrote, 1, 0))
            elif one.free:
                number += 1
                title = f"Equation {number}" if several else "Equation"
                found.append(Term(title, one.wrote, 1, LAW_POINTS))
            else:
                found.append(self._condition(one.wrote, one.places))
        for text in self.law.missing:
            place = PLACE.fullmatch(text)[2]
            found.append(self._condition(self.friendly(text), {place: None}))
        if not any(re.search(rf"(?<!\w){mark}(?!\w)", one.text) for one in found for mark in marks):
            many = len(unknowns) > 1
            for name, mark in zip(unknowns, marks, strict=True):
                title = f"Measurements of {name}" if many else "Measurements"
                found.append(Term(title, f"{name} = {mark}", 1, 0))
        names: dict[str, int] = {}
        for k, one in enumerate(found):
            names[one.name] = names.get(one.name, 0) + 1
            if names[one.name] > 1:
                found[k] = Term(f"{one.name} ({names[one.name]})", one.text, one.weight, one.points)
        return found

    def _condition(self, text: str, places) -> Term:
        start = "t" in places or len(self.law.variables) == 1
        points = EDGE_POINTS if len(self.law.variables) > 1 else 1
        return Term("Initial condition" if start else "Boundary condition", text, 1, points)

    def friendly(self, text: str) -> str:
        """at(diff(u, x), x, 0) = 0 as somebody would write it: u_x(0, t) = 0"""
        what, by, value, right = PLACE.fullmatch(text).groups()
        letters = re.findall(r", (\w+)\)", what)
        name = what.replace("diff(", "").split(",")[0]
        alone = len(self.law.variables) == 1
        name += "'" * len(letters) if alone else f"_{''.join(letters)}" if letters else ""
        places = ", ".join(value if one == by else one for one in self.law.variables)
        return f"{name}({places}) = {right}"


def told(text: str, spans, series=None, table=False) -> Told:
    law = read_law(text, spans, table, own=True)
    series = series or {}
    if odd := [name for name in series if name not in law.numbers]:
        raise InvalidInput(f"{odd[0]} is no open name in the equations")
    for name in series:
        if name in law.open:
            law.open.remove(name)
    return Told(law, series)


def truth_of(text: str, own: Told, numbers: dict):
    """The world the measurements come from: other equations, or solutions typed in directly."""
    lines = [line for line in re.split(r"[\n;]", text) if line.strip()]
    if not re.search(r"['′″]|_[a-z]|diff\(|/\s*[d∂]", text):
        found = {}
        given = dict(numbers)
        for line in lines:
            match = SOLUTION.fullmatch(line)
            if not match:
                raise InvalidInput(f"Write the true solution as {own.law.unknowns[0]} = …")
            try:
                given[match[1]] = float(match[2])
            except ValueError:
                found[match[1]] = match[2]
        if missing := [name for name in own.law.unknowns if name not in found]:
            raise InvalidInput(f"The true solution does not say what {missing[0]} is")
        return Typed({n: found[n] for n in own.law.unknowns}, own.law.variables, given)
    other = told(text, own.spans, None)
    if {*other.law.variables} != {*own.law.variables}:
        raise InvalidInput("The true equations have to use the same variables as the others")
    if missing := [name for name in own.law.unknowns if name not in other.law.unknowns]:
        raise InvalidInput(f"The true equations do not say what {missing[0]} is")
    shared = {n: one for n, one in own.series.items() if n in other.law.numbers}
    return Told(other.law, shared).solved()


class Plan:
    """Networks for one set of terms. Every method of the page is a choice of their weights."""

    def __init__(
        self,
        own: Told,
        terms: list[Term],
        numbers: dict[str, float],
        sought: tuple[str, ...],
        choices: Choices,
        split: Split,
    ):
        self.own, self.terms, self.choices, self.split = own, terms, choices, split
        self.marks = dict(zip(own.law.unknowns, marks_of(own.law.unknowns), strict=True))
        self.equations = Equations(
            own.law.unknowns,
            own.spans,
            own.trees,
            own.numbers() | numbers,
            sought,
            own.series,
            tuple(self.marks.values()),
        )
        self.reads = [self.equations.read(one) for one in terms]
        self.network = Network(
            len(own.law.variables), choices.neurons, choices.layers, len(own.law.unknowns)
        )
        self.source = [self._source(one) for one in self.reads]

    @property
    def spans(self) -> dict[str, tuple[float, float]]:
        return self.equations.spans

    def _source(self, one) -> str | None:
        """The unknown whose measurements a term is compared with."""
        found = [name for name, mark in self.marks.items() if mark in one.needs]
        if len(found) > 1:
            raise InvalidInput(
                f"The term “{one.term.name}” compares with two kinds of measurements. "
                "Make two terms of it."
            )
        return found[0] if found else None

    @property
    def measured(self) -> list[str]:
        """The unknowns that somebody measures, as far as a term asks for them."""
        return [name for name in self.own.law.unknowns if name in self.source]

    def kinds(self) -> list[str]:
        return [one.kind for one in self.reads]

    def rows(self, seen: list[Measured], seeds: list[int], only=None) -> list[Rows]:
        """The points of every term, for every network its own."""
        found = []
        for one, source in zip(self.reads, self.source, strict=True):
            if source is None:
                each = [self.equations.points(one, one.term.points, seed) for seed in seeds]
                each = [self.equations.with_series(columns) for columns in each]
            else:
                each = [
                    self.equations.with_series(
                        {name: rows[name] for name in self.equations.variables}
                    )
                    | {self.marks[source]: rows["value"]}
                    for rows in (some.seen[source] for some in seen)
                ]
            found.append(alike(each[0]) if len({*seeds}) == 1 and _one(each) else padded(each))
        return found

    def scales(self, seen: list[Measured]) -> Scales:
        """The size of every unknown, from the measurements to learn from and nothing else.

        One that nobody measures gets the size its conditions speak of, or 1.
        """
        lows, highs = (np.array(some, float) for some in zip(*self.spans.values(), strict=True))
        middles, sizes = [], []
        for some in seen:
            each = [self._size(name, some) for name in self.equations.unknowns]
            middles.append([middle for middle, _size in each])
            sizes.append([size for _middle, size in each])
        return Scales(lows, highs, np.array(middles)[:, None], np.array(sizes)[:, None])

    def directly(self, name: str) -> bool:
        """Whether an unknown itself is measured, as in u = y, and not only its slope."""
        wanted = f"{name}={self.marks[name]}"
        return any(
            source == name and re.sub(r"\s", "", one.term.text) == wanted
            for one, source in zip(self.reads, self.source, strict=True)
        )

    def _size(self, name: str, seen: Measured) -> tuple[float, float]:
        if self.directly(name):
            values = seen.seen[name]["value"]
            return float(values.mean()), float(values.std()) or 1.0
        return 0.0, self._told_size(name)

    def _told_size(self, name: str) -> float:
        """How large the conditions say an unknown is, by the value that fulfils them."""
        found = []
        for one in self.reads:
            slopes = [some for _p, wanted in one.places for some in wanted]
            if one.kind != "condition" or len(slopes) != 1:
                continue
            word, unknown, orders = slopes[0]
            if self.equations.unknowns[unknown] != name or sum(orders):
                continue
            columns = self.equations.with_series(self.equations.points(one, 20, 0))
            values = self.equations.numbers | columns
            with np.errstate(all="ignore"):
                at = [np.asarray(one.program(values | {word: v}), float) for v in (0.0, 1.0)]
                found.append(np.abs(at[0] / (at[1] - at[0])).max())
        good = [size for size in found if np.isfinite(size) and size > 0]
        return float(max(good)) if good else 1.0

    def loss(self, rows, scales, weights: np.ndarray, small: np.ndarray) -> Loss:
        return Loss(self.equations, self.network, scales, self.reads, rows, weights, small)

    def suggested(self, seen: Measured) -> list[float]:
        """Weights with which every term counts about 1 at the start.

        The sides of an equation have units, so that one term can be a million times another one.
        The measure is the median over some untrained networks.
        """
        count = len(self.reads)
        rows = [one for one in self.rows([seen], [0])]
        loss = self.loss(rows, self.scales([seen]), np.ones((1, count)), np.zeros(1))
        found = np.median(loss.parts(loss.start(range(TRIED)))[:, :count], axis=0)
        return [
            float(f"{1 / one:.2g}") if np.isfinite(one) and 1e-12 < one < 1e12 else 1.0
            for one in found
        ]

    def everywhere(self) -> dict[str, np.ndarray]:
        return grid(self.spans)


def _one(each: list) -> bool:
    return len(each) == 1 or all(one is each[0] for one in each)
