"""The total loss: any number of terms, each an equation with its own weight and its own points.

    L = w₁·mean((left − right)²) + w₂·mean((left − right)²) + … + w·mean(weights²)

A term compares with measurements, holds everywhere, or holds at one place. All three are the same
thing: the two sides of a typed-in equation, taken at some points.
"""

from copy import copy
from dataclasses import dataclass

import numpy as np

from core.errors import InvalidInput
from core.graph import Program
from services.equations.flat import Flat
from services.equations.notation import spelled, understood
from services.physics.network import Network, Scales

HIGHEST = 4
MOST_PLACES = 40
MOST_TERM_STEPS = 1500
# Steps between two points that never repeat, for one, two and three directions (R. Roberts, 2018).
STRIDES = {
    1: (0.6180339887498949,),
    2: (0.7548776662466927, 0.5698402909980532),
    3: (0.8191725133961645, 0.6710436067037893, 0.5497004779019703),
}


@dataclass(frozen=True)
class Term:
    name: str
    text: str
    weight: float = 1.0
    points: int = 100


@dataclass(frozen=True)
class Series:
    """What a table says about a push from outside, over one variable."""

    by: str
    places: np.ndarray
    values: np.ndarray

    def __call__(self, at) -> np.ndarray:
        return np.interp(at, self.places, self.values)


@dataclass
class Read:
    """A term that has been understood."""

    term: Term
    kind: str
    program: Program
    # For every place at which the network is asked: the programs of its variables, and what is
    # wanted there, as (name in the program, unknown, orders).
    places: list
    fixed: dict[str, float]
    needs: tuple[str, ...]


class Equations:
    """Everything the terms are about: unknown functions, variables, numbers, one's own functions.

    `numbers` have a value, and those in `sought` are learned and only begin there. `measured`
    are the names of columns with measurements.
    """

    def __init__(self, unknowns, spans, known, numbers, sought=(), series=None, measured=("y",)):
        self.unknowns, self.spans = tuple(unknowns), {n: (low, high) for n, low, high in spans}
        self.variables, self.known = tuple(self.spans), known
        self.numbers, self.sought = dict(numbers), tuple(sought)
        self.series: dict[str, Series] = series or {}
        self.measured = tuple(measured)
        if missing := [name for name in self.sought if name not in self.numbers]:
            raise InvalidInput(f"There is no parameter {missing[0]} to estimate")

    def read(self, term: Term) -> Read:
        what = f"term “{term.name}”"
        text = spelled(term.text, self.unknowns, self.variables)
        told = understood(text, self.unknowns, what, self.known)
        by = {name: one.by for name, one in self.series.items()}
        flat = Flat(self.unknowns, self.variables, by)
        program = flat.program(told.tree)
        if len(program.steps) > MOST_TERM_STEPS:
            raise InvalidInput(
                f"The {what} takes more than {MOST_TERM_STEPS} steps. Make it shorter."
            )
        met = [name for name in program.names if name in flat.met]
        if not met:
            raise InvalidInput(f"The {what} does not use {' or '.join(self.unknowns)}")
        there = {*self.variables, *self.numbers, *self.series, *self.measured}
        if open_ := [name for name in program.names if name not in there and name not in flat.met]:
            raise InvalidInput(f"The {what} uses {open_[0]}, which has no value")
        kind = (
            "measured"
            if any(name in self.measured for name in program.names)
            else "law"
            if told.free
            else "condition"
        )
        return Read(
            term,
            kind,
            program,
            self._places(flat, met, what),
            self._fixed(told, kind),
            tuple(program.names),
        )

    def _places(self, flat: Flat, met, what) -> list:
        found: dict[int, list] = {}
        for name in met:
            unknown, letters, place = flat.met[name]
            orders = tuple(letters.count(one) for one in self.variables)
            if sum(orders) > HIGHEST:
                raise InvalidInput(f"The {what} has derivatives above the order {HIGHEST}")
            found.setdefault(place, []).append((name, self.unknowns.index(unknown), orders))
        if len(found) > MOST_PLACES:
            raise InvalidInput(f"The {what} looks at more than {MOST_PLACES} places at once")
        ways = []
        for place, wanted in found.items():
            programs = [Program(flat.graph, at) for at in flat.places[place]]
            for name in (name for one in programs for name in one.names):
                if name in self.sought:
                    raise InvalidInput(
                        f"The {what} is evaluated at a point that depends on {name}, but "
                        "an estimated parameter cannot be a position"
                    )
            ways.append((programs, wanted))
        return ways

    def _fixed(self, told, kind) -> dict[str, float]:
        """The variables that a condition holds still. No points are wasted on them."""
        fixed = {}
        for name, tree in told.places.items():
            program = Flat((), self.variables).program(tree)
            if kind == "condition" and not {*program.names} - {*self.numbers}:
                fixed[name] = float(program(self.numbers))
                low, high = self.spans[name]
                if not low - 1e-9 <= fixed[name] <= high + 1e-9:
                    raise InvalidInput(
                        f"“{told.text}” is about {name} = {fixed[name]:g}, "
                        f"but {name} runs from {low:g} to {high:g}"
                    )
        return fixed

    def points(self, one: Read, count: int, seed: int) -> dict[str, np.ndarray]:
        """Where a term is looked at: spread evenly over the ranges, moved by the seed."""
        free = [name for name in self.variables if name not in one.fixed]
        count = count if free else 1
        found = {name: np.full(count, value) for name, value in one.fixed.items()}
        if not free:
            return found
        shift = np.random.default_rng([seed, 7]).uniform(size=len(free))
        for name, begin, stride in zip(free, shift, STRIDES[len(free)], strict=True):
            low, high = self.spans[name]
            found[name] = low + (high - low) * ((begin + stride * np.arange(count)) % 1)
        return found

    def with_series(self, columns: dict) -> dict:
        return columns | {name: one(columns[one.by]) for name, one in self.series.items()}


@dataclass
class Rows:
    """The points of one term. The arrays are (networks or 1, points).

    `share` is how much a point counts. It adds up to 1, so networks can have different numbers of
    them: the rest of the row counts nothing.
    """

    columns: dict[str, np.ndarray]
    share: np.ndarray

    def take(self, which) -> "Rows":
        def some(x):
            return x if len(x) == 1 else x[which]

        return Rows({name: some(x) for name, x in self.columns.items()}, some(self.share))


def alike(columns: dict[str, np.ndarray]) -> Rows:
    """The same points for all networks."""
    size = next(iter(columns.values())).size
    return Rows({name: x[None] for name, x in columns.items()}, np.full((1, size), 1 / size))


def padded(several: list[dict[str, np.ndarray]]) -> Rows:
    """Other points for every network, also other numbers of them."""
    sizes = [next(iter(one.values())).size for one in several]
    most = max(sizes)
    columns = {
        name: np.stack([np.resize(one[name], most) for one in several]) for name in several[0]
    }
    share = np.array([(np.arange(most) < size) / size for size in sizes])
    return Rows(columns, share)


class Loss:
    """The loss of many networks at once. `weights` is (networks, terms), `small` (networks,).

    The vector of a network holds its weights and then the numbers that are looked for, each in
    parts of where it began, so that a number of 0.001 is as easy to move as one of 1000.
    """

    def __init__(
        self,
        equations: Equations,
        network: Network,
        scales,
        reads: list[Read],
        rows: list[Rows],
        weights: np.ndarray,
        small: np.ndarray,
    ):
        self.equations, self.network, self.reads, self.rows = equations, network, reads, rows
        self.scales: Scales = scales
        self.weights, self.small = weights, small
        self.units = np.array([equations.numbers[name] or 1.0 for name in equations.sought])
        self.first = np.array([float(equations.numbers[name] != 0) for name in equations.sought])

    @property
    def count(self) -> int:
        return self.network.count + len(self.units)

    def start(self, seeds) -> np.ndarray:
        return np.stack([np.concatenate([self.network.start(seed), self.first]) for seed in seeds])

    def take(self, which) -> "Loss":
        some = copy(self)
        some.scales = self.scales.take(which)
        some.rows = [one.take(which) for one in self.rows]
        some.weights, some.small = self.weights[which], self.small[which]
        return some

    def numbers(self, theta) -> np.ndarray:
        """The numbers that are looked for, in their own size: (networks, numbers)."""
        return theta[:, self.network.count :] * self.units

    def values(self, k: int, theta) -> tuple[dict, list]:
        """Everything that term `k` is calculated from at its points, and how the network gave it."""
        one, rows, equations = self.reads[k], self.rows[k], self.equations
        inner, found = theta[:, : self.network.count], self.numbers(theta)
        values = equations.numbers | rows.columns
        values |= {name: found[:, i, None] for i, name in enumerate(equations.sought)}
        size, ways = rows.share.shape[1], []
        for programs, wanted in one.places:
            x = np.stack(
                np.broadcast_arrays(*(p(values) for p in programs), np.zeros((1, size)))[:-1],
                axis=-1,
            )
            orders = frozenset(orders for _name, _unknown, orders in wanted)
            slopes, way = self.network.forward(inner, x, orders, self.scales)
            values |= {name: slopes[orders][..., unknown] for name, unknown, orders in wanted}
            ways.append((wanted, slopes, way))
        return values, ways

    def off(self, k: int, theta, back=False):
        """How far the two sides of term `k` are apart at its points, and the way back."""
        one, shape = self.reads[k], (len(theta), self.rows[k].share.shape[1])
        values, ways = self.values(k, theta)
        equations = self.equations
        if not back:
            return np.broadcast_to(one.program(values), shape), None
        names = {name for wanted, *_ in ways for name, *_ in wanted} | {*equations.sought}
        result, pulls = one.program.value_and_slopes(values, names)

        def way_back(slope, each=False):
            """From slopes in the differences to those in the vector of every network.

            With `each` the rows are not added up: how every difference moves with the vector.
            """
            inner, total = (
                self.network.count,
                np.zeros((*shape, self.count) if each else theta.shape),
            )
            for wanted, slopes, way in ways:
                gathered = {}
                for name, unknown, orders in wanted:
                    if name in pulls:
                        to = gathered.setdefault(orders, np.zeros_like(slopes[orders]))
                        to[..., unknown] += slope * pulls[name]
                if gathered:
                    total[..., :inner] += way(gathered, each)
            for i, name in enumerate(equations.sought):
                if name in pulls:
                    moved = np.broadcast_to(slope * pulls[name], shape)
                    total[..., inner + i] = (moved if each else moved.sum(axis=1)) * self.units[i]
            return total

        return np.broadcast_to(result, shape), way_back

    def penalty(self, theta) -> np.ndarray:
        inner = theta[:, : self.network.count]
        return (inner**2 @ self.network.multiplies) / self.network.multiplies.sum()

    def parts(self, theta) -> np.ndarray:
        """Every term before its weight: (networks, terms), with the size of the weights last."""
        with np.errstate(all="ignore"):
            found = [
                (self.off(k, theta)[0] ** 2 * self.rows[k].share).sum(axis=1)
                for k in range(len(self.reads))
            ]
        return np.stack([*found, self.penalty(theta)], axis=1)

    def value(self, theta) -> np.ndarray:
        with np.errstate(all="ignore"):
            total = self.small * self.penalty(theta)
            for k in range(len(self.reads)):
                if self.weights[:, k].any():
                    off = self.off(k, theta)[0]
                    total = total + self.weights[:, k] * (off**2 * self.rows[k].share).sum(axis=1)
        return total

    def value_and_slope(self, theta) -> tuple[np.ndarray, np.ndarray]:
        value, slope = np.zeros(len(theta)), np.zeros_like(theta)
        for k in range(len(self.reads)):
            if self.weights[:, k].any():
                more, down = self.of_term(k, theta)
                value += self.weights[:, k] * more
                slope += self.weights[:, k, None] * down
        more, down = self.of_penalty(theta)
        return value + self.small * more, slope + self.small[:, None] * down

    def differences(self, theta) -> tuple[np.ndarray, np.ndarray]:
        """All differences with their weights, so that the loss is the sum of their squares.

        And how each of them moves with the vector: (networks, differences, vector).
        """
        offs, moves = [], []
        for k in range(len(self.reads)):
            if self.weights[:, k].any():
                off, way_back = self.off(k, theta, back=True)
                much = np.sqrt(self.weights[:, k, None] * self.rows[k].share)
                offs.append(off * much)
                moves.append(way_back(np.ones_like(off), each=True) * much[..., None])
        inner = np.flatnonzero(self.network.multiplies)
        much = np.sqrt(self.small / inner.size)
        if much.any():
            offs.append(theta[:, inner] * much[:, None])
            more = np.zeros((len(theta), inner.size, self.count))
            more[:, np.arange(inner.size), inner] = much[:, None]
            moves.append(more)
        return np.concatenate(offs, axis=1), np.concatenate(moves, axis=1)

    def of_term(self, k: int, theta) -> tuple[np.ndarray, np.ndarray]:
        """One term alone, without its weight, and its slope."""
        with np.errstate(all="ignore"):
            off, way_back = self.off(k, theta, back=True)
            share = self.rows[k].share
            return (off**2 * share).sum(axis=1), way_back(2 * off * share)

    def of_penalty(self, theta) -> tuple[np.ndarray, np.ndarray]:
        slope = np.zeros_like(theta)
        multiplies = self.network.multiplies
        slope[:, : self.network.count] = (
            2 * theta[:, : self.network.count] * multiplies / multiplies.sum()
        )
        return self.penalty(theta), slope

    def pulls(self, theta) -> np.ndarray:
        """How hard every weighted term pulls at the weights: the length of its slope."""
        found = []
        for k in range(len(self.reads)):
            _value, slope = self.of_term(k, theta)
            found.append(self.weights[:, k] * np.linalg.norm(slope, axis=1))
        found.append(self.small * np.linalg.norm(self.of_penalty(theta)[1], axis=1))
        return np.stack(found, axis=1)

    def predict(self, theta, columns: dict) -> np.ndarray:
        """All unknown functions: (networks, places, unknowns).

        The places are the same for all networks, or every network has a row of its own.
        """
        x = np.stack([np.atleast_2d(columns[n]) for n in self.equations.variables], axis=-1)
        zero = (0,) * x.shape[-1]
        inner = theta[:, : self.network.count]
        return self.network.forward(inner, x, frozenset([zero]), self.scales)[0][zero]
