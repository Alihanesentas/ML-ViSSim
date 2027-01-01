"""The data of the playground: any number of columns, made by a formula or read from a table."""

import re
from dataclasses import dataclass, replace
from functools import lru_cache
from math import erf

import numpy as np

from core.errors import InvalidInput
from core.graph import Program
from core.script import RESERVED, Script
from services.data.data_service import standardized
from services.data.table import LARGEST, Table

MOST_COLUMNS = 40
MOST_ROWS = 5000
NEW_ROWS = 500
# Fewer rows than this say nothing about a model, and none could be left to learn from.
LEAST_PART = 5


@dataclass(frozen=True, eq=False)
class Rows:
    """The columns by name, each of the shape (rows,), and the target."""

    columns: dict[str, np.ndarray]
    y: np.ndarray
    # The target without noise, if a rule made it.
    clean: np.ndarray | None = None
    # Which row of the table each one is, if somebody has brought one.
    places: np.ndarray | None = None

    @property
    def size(self) -> int:
        return self.y.size

    def take(self, rows) -> "Rows":
        return replace(
            self,
            columns={name: x[rows] for name, x in self.columns.items()},
            y=self.y[rows],
            clean=None if self.clean is None else self.clean[rows],
            places=None if self.places is None else self.places[rows],
        )


# What a cost without data is calculated on.
NOTHING = Rows({}, np.zeros(1))


def names_of(count: int) -> tuple[str, ...]:
    return ("x",) if count == 1 else tuple(f"x{k + 1}" for k in range(count))


# All of them are as wide as a bell curve of width 1.
NOISES = {
    "normal": lambda rng, count: rng.normal(size=count),
    "uniform": lambda rng, count: rng.uniform(-(3**0.5), 3**0.5, count),
    # Student's t with 3 degrees of freedom has the variance 3.
    "heavy": lambda rng, count: rng.standard_t(3, count) / 3**0.5,
}
SPACINGS = ("uniform", "normal", "even")


@dataclass(frozen=True)
class Shape:
    """How the rows lie and how they are disturbed, beyond what every rule needs.

    growth: from 0, the same noise everywhere, to 1, none in the middle and twice as much outside
    gap: the part of the range, around its middle, that has no rows to learn from
    related: how alike the columns are, as the correlation of the bell curves behind them
    """

    noise_kind: str = "normal"
    growth: float = 0
    spacing: str = "uniform"
    gap: float = 0
    related: float = 0
    # The name of every column with its lowest and its highest value and one of KINDS, instead of
    # x1, x2, … and reach
    columns: tuple[tuple[str, float, float, str], ...] = ()


PLAIN = Shape()


def _whole(x, low, high):
    """As often every whole number of the range, its ends as well."""
    first, last = np.ceil(low), np.floor(high)
    return np.clip(first + np.floor((x + 1) / 2 * (last - first + 1)), first, last)


# What the numbers of a column are like, from places between −1 and 1.
KINDS = {
    "even": lambda x, low, high: (low + high) / 2 + (high - low) / 2 * x,
    "whole": _whole,
    # Only the two ends, as for yes and no
    "two": lambda x, low, high: np.where(x < 0, low, high),
}


def checked_columns(given: list) -> tuple[tuple[str, float, float, str], ...]:
    names = [name for name, *_ in given]
    for name, low, high, kind in given:
        if not re.fullmatch(r"[^\W\d]\w*", name) or name in RESERVED:
            raise InvalidInput(f"{name or 'Nothing'} cannot be the name of a column")
        if low >= high:
            raise InvalidInput(f"{name} has to begin below its end")
        if kind == "whole" and np.ceil(low) >= np.floor(high):
            raise InvalidInput(f"{name} needs two whole numbers between its beginning and its end")
    if len(set(names)) < len(names):
        raise InvalidInput("Two columns have the same name")
    return tuple(given)


def _places(rng, features: int, count: int, more: Shape) -> np.ndarray:
    """Where the rows lie in every column, from −1 to 1. Shape (features, rows)."""
    if more.spacing == "uniform" and not more.related:
        return np.array([rng.uniform(-1, 1, count) for _ in range(features)])
    bells = rng.normal(size=(features, count))
    bells = more.related**0.5 * rng.normal(size=count) + (1 - more.related) ** 0.5 * bells
    if more.spacing == "normal":
        return np.clip(bells / 2.5, -1, 1)
    if more.spacing == "even":
        # The order decides which row gets which of the even places.
        return 2 * bells.argsort(axis=1).argsort(axis=1) / (count - 1) - 1
    return np.vectorize(erf)(bells / 2**0.5)


def rule_of(formula: str, columns: tuple[str, ...]) -> Program:
    script = Script(formula, columns, "rule of the data")
    return Program(script.graph, script.end)


def make(
    formula: str,
    features: int,
    rows: int,
    noise: float,
    outliers: float,
    reach: float,
    seed: int,
    more: Shape = PLAIN,
    known=None,
) -> tuple[Rows, Rows]:
    """Rows around a rule somebody typed in, and new ones of the same kind without outliers.

    `known` gives the values of the rule, if it is a solution that was calculated.
    New rows lie in the gap as well, so one sees what a model says where it has never been.
    """
    spans = more.columns or tuple((name, -reach, reach, "even") for name in names_of(features))
    names, features = tuple(name for name, *_ in spans), len(spans)
    rule = rule_of(formula or "0", names)
    if unknown := [name for name in rule.names if name not in names]:
        raise InvalidInput(f"The rule can only use {', '.join(names)}, not {unknown[0]}")

    def rows_of(count: int, seed: int, far: float, gap: float) -> Rows:
        rng = np.random.default_rng(seed)
        places = _places(rng, features, count, more)
        places = np.sign(places) * (gap + np.abs(places) * (1 - gap)) if gap else places
        columns = {
            name: KINDS[kind](x, low, high)
            for (name, low, high, kind), x in zip(spans, places, strict=True)
        }
        with np.errstate(all="ignore"):
            values = np.asarray((known or rule)(columns), dtype=float)
        size = 1 - more.growth + 2 * more.growth * np.abs(places[0])
        clean = np.broadcast_to(values, count)
        y = clean + noise * size * NOISES[more.noise_kind](rng, count)
        if not (np.abs(y) <= LARGEST).all():
            raise InvalidInput("The rule of the data has no usable value at some places")
        wild = rng.permutation(count)[: round(far * count)]
        y[wild] += rng.choice([-1, 1], wild.size) * rng.uniform(4, 8, wild.size) * (y.std() or 1)
        return Rows(columns, y, clean if formula or known else None)

    return rows_of(rows, seed, outliers, more.gap), rows_of(NEW_ROWS, seed + 1, 0, 0)


@lru_cache(maxsize=4)
def read_table(content: str) -> tuple[tuple[str, str, np.ndarray], ...]:
    """The columns with numbers: the name in formulas, the name in the table, and the values.

    A row with an empty cell in one of them is left out.
    """
    table = Table(content)
    width = max(len(row) for row in table.rows) if table.rows else 0
    cells = [[*row, *[""] * (width - len(row))] for row in table.rows]
    numbers = [[table.number(cell) for cell in row] for row in cells]
    good = [
        k
        for k in range(width)
        if any(row[k] is not None for row in numbers)
        # A word in a column makes it a column of words.
        and not any(n[k] is None and c[k].strip() for n, c in zip(numbers, cells, strict=True))
    ]
    if len(good) < 2:
        raise InvalidInput("The table needs at least two columns with numbers")
    if len(good) > MOST_COLUMNS:
        raise InvalidInput(f"The table has more than {MOST_COLUMNS} columns with numbers")
    full = [[row[k] for k in good] for row in numbers if all(row[k] is not None for k in good)]
    if not 5 <= len(full) <= MOST_ROWS:
        raise InvalidInput(f"The table has {len(full)} complete rows. It needs 5 to {MOST_ROWS}.")
    values, taken, found = np.array(full), set(), []
    for column, k in enumerate(good):
        label = table.header[k] if table.named and k < len(table.header) else f"Column {k + 1}"
        found.append((_word(label, taken), label, values[:, column]))
    return tuple(found)


def _word(label: str, taken: set[str]) -> str:
    """The name of a column as a formula can use it."""
    word = re.sub(r"\W+", "_", label.strip()).strip("_").lower() or "column"
    if not word[0].isalpha() or word in RESERVED:
        word = f"c_{word}"
    known, k = word, 2
    while word in taken:
        word, k = f"{known}_{k}", k + 1
    taken.add(word)
    return word


def from_table(
    content: str, target: str, scaled: bool, share: float, seed: int
) -> tuple[Rows, Rows]:
    """The rows to learn from and the ones held back, which are drawn by chance."""
    seen, _valid, new = parts_of_table(content, target, scaled, share, 0, seed)
    return seen, new


def held_back(count: int, share: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The test rows of a table, and all others. Nothing that chooses a model may see the first."""
    order, held = np.random.default_rng(seed).permutation(count), max(1, round(share * count))
    return order[:held], order[held:]


def parts_of_table(
    content: str, target: str, scaled: bool, share: float, validation: float, seed: int
) -> tuple[Rows, Rows | None, Rows]:
    """Training, validation and test rows. Without a validation share there are only two parts.

    The test rows are the same ones for every validation share.
    """
    columns = {name: values for name, _label, values in read_table(content)}
    if target not in columns:
        raise InvalidInput(f"There is no column {target!r}. There is: {', '.join(columns)}")
    y = columns.pop(target)
    new, rest = held_back(y.size, share, seed)
    more = _validation(y.size, validation, new.size)
    valid, seen = rest[:more], rest[more:]
    if scaled:
        # The scale comes from the rows to learn from alone, or the others would not be new.
        for name, values in columns.items():
            _, scale = standardized(values[seen])
            columns[name] = (values - scale.shift) / scale.scale
    rows = Rows(columns, y, places=np.arange(y.size))
    return rows.take(seen), rows.take(valid) if more else None, rows.take(new)


def with_validation(rows: Rows, share: float, seed: int) -> tuple[Rows, Rows | None]:
    """Training and validation rows out of made ones. The test rows are made anew, not taken."""
    more = _validation(rows.size, share)
    if not more:
        return rows, None
    order = np.random.default_rng([seed, 1]).permutation(rows.size)
    return rows.take(np.sort(order[more:])), rows.take(np.sort(order[:more]))


def _validation(count: int, share: float, test: int | None = None) -> int:
    """How many rows are for validation, if every part is large enough to say something."""
    if not share:
        return 0
    more = round(share * count)
    left = count - more - (test or 0)
    if min(left, more, LEAST_PART if test is None else test) < LEAST_PART:
        parts = [f"{left} for training", f"{more} for validation"]
        parts += [] if test is None else [f"{test} for testing"]
        raise InvalidInput(
            f"{count} rows are too few for this split: {', '.join(parts)}. Every part needs at "
            f"least {LEAST_PART}. Use more rows, or set validation to 0 %."
        )
    return more
