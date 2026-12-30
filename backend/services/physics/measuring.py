"""Where the measurements come from, which of them are held back, and how far a guess is off.

They are taken from a truth that no network has a part in: the solution of the equations by
classical methods, a solution somebody typed in, or a table of one's own.
"""

from dataclasses import dataclass

import numpy as np

from core.errors import InvalidInput
from core.graph import Program
from core.script import Script

REGIONS = ("inside", "gap", "beyond")
GRID = {1: 241, 2: 41, 3: 15}
HELD = 300
NEAREST = 4


@dataclass(frozen=True)
class Split:
    """The part that is learned from: up to `until` in one variable, but not inside of the gap."""

    by: str
    low: float
    until: float
    gap: tuple[float, float] | None = None

    def region(self, columns: dict) -> np.ndarray:
        """0 where it was measured, 1 in the gap and 2 behind the last measurement."""
        at = columns[self.by]
        found = np.where(at > self.until, 2, 0)
        if self.gap:
            found[(at >= self.gap[0]) & (at <= self.gap[1])] = 1
        return found

    def places(self, parts: np.ndarray) -> np.ndarray:
        """From 0 … 1 to the measured part, over the gap."""
        begin, end = self.gap or (self.until, self.until)
        before = begin - self.low
        at = self.low + parts * (before + max(0.0, self.until - end))
        return np.where(at > begin, at + (end - begin), at)


class Typed:
    """A truth given as formulas, one for every unknown function."""

    def __init__(self, texts: dict[str, str], variables, numbers: dict[str, float]):
        self.programs, self.numbers = {}, numbers
        for name, text in texts.items():
            script = Script(text, tuple(variables), f"solution for {name}")
            program = Program(script.graph, script.end)
            if open_ := [n for n in program.names if n not in {*variables, *numbers}]:
                raise InvalidInput(f"The solution for {name} uses {open_[0]}, which has no value")
            self.programs[name] = program

    def __getitem__(self, name):
        def values(columns):
            with np.errstate(all="ignore"):
                found = self.programs[name](self.numbers | columns)
            return np.broadcast_to(found, next(iter(columns.values())).shape)

        return values


@dataclass
class Measured:
    """For every measured unknown the places and values to learn from, and those held back."""

    seen: dict[str, dict[str, np.ndarray]]
    held: dict[str, dict[str, np.ndarray]]


def make(truth, measured, spans, split: Split, count: int, noise: float, sensors: int, seed: int):
    """Measurements of a truth. `noise` is given in parts of how much the truth itself varies.

    With `sensors` they are taken at that many fixed places in the other variables.
    """
    rng = np.random.default_rng([seed, 1])
    spans = {name: (low, high) for name, low, high in spans}
    sizes = sizes_of(truth, measured, spans)

    def rows(places: dict, name: str, chance) -> dict:
        values = np.asarray(truth[name](places), dtype=float)
        good = np.isfinite(values)
        if not good.all():
            raise InvalidInput("The true solution has no value at some of the points")
        noisy = values + noise * sizes[name] * chance.normal(size=values.size)
        return places | {"value": noisy}

    # One in every stretch of the same length, somewhere in it.
    at = {split.by: split.places((np.arange(count) + rng.uniform(size=count)) / count)}
    for name, (low, high) in spans.items():
        if name == split.by:
            continue
        if sensors:
            fixed = (np.arange(sensors) + 0.5) / sensors
            at[name] = low + (high - low) * fixed[np.arange(count) % sensors]
        else:
            at[name] = rng.uniform(low, high, count)
    places = {name: at[name] for name in spans}
    other = np.random.default_rng([seed, 2])
    new = {name: other.uniform(low, high, HELD) for name, (low, high) in spans.items()}
    return Measured(
        {name: rows(places, name, rng) for name in measured},
        {name: rows(new, name, other) for name in measured},
    )


def sizes_of(truth, names, spans: dict) -> dict[str, float]:
    """How much the truth varies over the whole range."""
    places = grid({name: span for name, span in spans.items()})
    return {name: float(np.nanstd(truth[name](places))) or 1.0 for name in names}


def grid(spans: dict) -> dict[str, np.ndarray]:
    axes = axes_of(spans)
    tables = np.meshgrid(*axes.values(), indexing="ij")
    return {name: one.ravel() for name, one in zip(axes, tables, strict=True)}


def axes_of(spans: dict) -> dict[str, np.ndarray]:
    return {name: np.linspace(*span, GRID[len(spans)]) for name, span in spans.items()}


def of_table(
    columns: dict[str, np.ndarray], measured: dict[str, str], variables, split: Split, share, seed
) -> Measured:
    """The rows of a table. Those in the gap and behind the end are held back, and a share more."""
    seen, held = {}, {}
    for unknown, name in measured.items():
        rows = {one: columns[one] for one in variables} | {"value": columns[name]}
        good = np.all([np.isfinite(one) for one in rows.values()], axis=0)
        rows = {one: values[good] for one, values in rows.items()}
        kept = split.region(rows) == 0
        some = np.random.default_rng([seed, 3]).permutation(np.flatnonzero(kept))
        kept[some[: round(share * some.size)]] = False
        if kept.sum() < 3:
            raise InvalidInput(f"Only {kept.sum()} rows of {unknown} are left to learn from")
        seen[unknown] = {one: values[kept] for one, values in rows.items()}
        held[unknown] = {one: values[~kept] for one, values in rows.items()}
    return Measured(seen, held)


def fewer(rows: dict[str, np.ndarray], count: int, seed: int) -> dict[str, np.ndarray]:
    size = rows["value"].size
    if count >= size:
        return rows
    some = np.sort(np.random.default_rng([seed, 4]).permutation(size)[:count])
    return {name: values[some] for name, values in rows.items()}


def simple(rows: dict[str, np.ndarray], spans: dict, places: dict) -> np.ndarray:
    """What needs no learning: straight lines between the measurements, flat behind the last one.

    With several variables it is the mean of the nearest measurements, near ones counting more.
    """
    names = [*spans]
    if len(names) == 1:
        at, back = np.unique(rows[names[0]], return_inverse=True)
        means = np.bincount(back, rows["value"]) / np.bincount(back)
        return np.interp(places[names[0]], at, means)
    own, there = (
        np.stack([some[n] / (spans[n][1] - spans[n][0]) for n in names], axis=-1)
        for some in (rows, places)
    )
    far = ((there[:, None] - own[None]) ** 2).sum(axis=-1)
    near = np.argsort(far, axis=1)[:, :NEAREST]
    counts = 1 / (np.take_along_axis(far, near, axis=1) + 1e-12)
    return (counts * rows["value"][near]).sum(axis=1) / counts.sum(axis=1)


def errors(off: np.ndarray, regions: np.ndarray) -> list:
    """The root of the mean squared error in every region. `off` is (…, places)."""
    found = []
    for k in range(len(REGIONS)):
        here = regions == k
        if not here.any():
            found.append(None)
            continue
        found.append(np.sqrt((off[..., here] ** 2).mean(axis=-1)))
    return found
