"""The HTTP interface of the page on what physics adds: own equations, own data, own loss terms."""

import json
from functools import lru_cache

import numpy as np
from flask import Blueprint, jsonify

from api import requests as read
from core.errors import InvalidInput
from core.packing import packed
from services.data.table import Table
from services.equations.reference import NoReference
from services.equations.set_up import marks_of
from services.physics import comparing, measuring
from services.physics.loss import Series, Term
from services.physics.plan import Choices, Plan, told, truth_of
from services.physics.training import ALGORITHMS
from services.playground.own_data import checked_columns

MOST_TERMS = 16
MOST_POINTS = 1000
MOST_COUNT = 400
MOST_SEEDS = 10
MOST_ROWS = 5000
# Measured on a laptop (M1): 1e8 to 4e8 in a second, so this is 15 to 60 seconds. Without a server
# the browser needs about twice as long.
MOST_WORK = 6e9
# What programs write into a cell without a value.
EMPTY = {"nan", "na", "n/a", "null", "none", "-"}
AXES = ("count", "noise", "weight", "number")


def _objects(body: dict, key: str, most: int) -> list[dict]:
    found = body.get(key) or []
    if (
        not isinstance(found, list)
        or len(found) > most
        or not all(isinstance(one, dict) for one in found)
    ):
        raise InvalidInput(f"{key} must be a list of up to {most} objects")
    return found


def _spans(body: dict) -> tuple:
    return checked_columns(
        [
            (
                read.text(one, "name"),
                read.number(one, "low", 0, -1e6, 1e6),
                read.number(one, "high", 1, -1e6, 1e6),
            )
            for one in _objects(body, "columns", 3)
        ]
    )


@lru_cache(maxsize=4)
def _table(content: str) -> tuple[tuple[str, np.ndarray], ...]:
    """Every column with numbers, by its own name. An empty cell is no number."""
    table = Table(content)
    width = max((len(row) for row in table.rows), default=0)
    rows = [[*row, *[""] * (width - len(row))] for row in table.rows]
    if not 5 <= len(rows) <= MOST_ROWS:
        raise InvalidInput(f"The table has {len(rows)} rows. It needs 5 to {MOST_ROWS}.")
    found = []
    for k in range(width):
        cells = ["" if row[k].strip().lower() in EMPTY else row[k].strip() for row in rows]
        numbers = [table.number(cell) for cell in cells]
        # A word in a column makes it a column of words.
        if any(n is None and cell for n, cell in zip(numbers, cells, strict=True)):
            continue
        values = np.array([np.nan if n is None else n for n in numbers], dtype=float)
        if np.isfinite(values).any():
            named = table.named and k < len(table.header) and table.header[k].strip()
            found.append((named or f"Column {k + 1}", values))
    if len(found) < 2:
        raise InvalidInput("The table needs at least two columns with numbers")
    return tuple(found)


class Asked:
    """One request, read once: the equations, the data and what the networks are told."""

    def __init__(self, body: dict):
        self.body, self.data = body, read.table(body, "data")
        self.text, self.world = read.text(body, "text"), read.optional_text(body, "world")
        self.table = read.one_of(self.data, "kind", "made", ("made", "table")) == "table"
        self.columns, self.roles, spans = {}, {}, _spans(body)
        if self.table:
            self.columns = dict(_table(read.text(self.data, "content")))
            self.roles = {
                name: column
                for name, column in read.table(self.data, "roles").items()
                if isinstance(column, str) and column
            }
            if odd := [one for one in self.roles.values() if one not in self.columns]:
                raise InvalidInput(f"The table has no column {odd[0]!r} with numbers")
        # First without the table, to learn which name is what.
        # Where something else says how it begins, no start is made up.
        own = told(self.text, spans, None, bool(self.world.strip()))
        if self.table:
            spans = spans if len(spans) == len(own.law.variables) else self._ranges(own)
            own = told(self.text, spans, self._series(own), True)
        self.own, self.spans = own, own.spans
        self.split = self._split()
        self.sought = self._sought()
        self.choices = self._choices()

    def _ranges(self, own) -> tuple:
        found = []
        for name in own.law.variables:
            values = self.columns[self._column(name)]
            low, high = np.nanmin(values), np.nanmax(values)
            if low == high:
                raise InvalidInput(f"The column for {name} has only one value")
            found.append((name, float(low), float(high)))
        return tuple(found)

    def _column(self, name: str) -> str:
        if name not in self.roles:
            raise InvalidInput(f"Choose the column of the table that holds {name}")
        return self.roles[name]

    def _series(self, own) -> dict[str, Series]:
        """Columns for open names of the equations: a push from outside, over one variable."""
        found = {}
        for name in own.law.numbers:
            if name not in self.roles:
                continue
            values = self.columns[self.roles[name]]
            for by in sorted(own.law.variables, key=lambda one: one != "t"):
                at = self.columns[self._column(by)]
                good = np.isfinite(at) & np.isfinite(values)
                places, back = np.unique(at[good], return_inverse=True)
                if places.size < 2:
                    continue
                means = np.bincount(back, values[good]) / np.bincount(back)
                if np.allclose(means[back], values[good]):
                    found[name] = Series(by, places, means)
                    break
            else:
                raise InvalidInput(
                    f"{name} has several values at the same {' or '.join(own.law.variables)}. "
                    "A column can only drive the equations if it depends on one variable."
                )
        return found

    def _split(self) -> measuring.Split:
        names = [name for name, *_ in self.spans]
        by = read.one_of(self.data, "by", "t" if "t" in names else names[0], names)
        low, high = next((low, high) for name, low, high in self.spans if name == by)
        until = read.number(self.data, "until", low + 0.65 * (high - low), -1e6, 1e6)
        gap = self.data.get("gap") or None
        if gap is not None:
            if not isinstance(gap, list) or len(gap) != 2:
                raise InvalidInput("gap must be two numbers")
            ends = {"begin": gap[0], "end": gap[1]}
            gap = tuple(read.number(ends, one, 0, -1e6, 1e6) for one in ends)
            if not low <= gap[0] < gap[1] <= until:
                raise InvalidInput(f"The gap in {by} has to lie between {low:g} and {until:g}")
            if gap[0] <= low and gap[1] >= until:
                raise InvalidInput("The gap leaves nothing to learn from")
        if not low < until <= high:
            raise InvalidInput(f"The measurements have to end between {low:g} and {high:g}")
        return measuring.Split(by, low, until, gap)

    def _sought(self) -> dict[str, float]:
        given = read.table(self.body, "sought")
        known = self.own.numbers()
        if odd := [name for name in given if name not in known]:
            raise InvalidInput(f"There is no number {odd[0]} in the equations to look for")
        return {name: read.number(given, name, 1, -1e6, 1e6) for name in given}

    def _choices(self) -> Choices:
        net = read.table(self.body, "network")
        return Choices(
            read.whole_number(net, "neurons", 12, 2, 40),
            read.whole_number(net, "layers", 1, 1, 3),
            read.whole_number(net, "seed", 0, 0, 9999),
            read.whole_number(net, "steps", 400, 1, 3000),
            read.one_of(net, "algorithm", "L-BFGS", ALGORITHMS),
            read.number(net, "rate", 0.01, 1e-5, 1),
            read.number(self.body, "small", 0, 0, 1e6),
        )

    def terms(self) -> list[Term]:
        """The parts of the loss: those of the request, or the ones the text suggests."""
        given = _objects(self.body, "terms", MOST_TERMS)
        if not given:
            found = self.own.terms()
            if self.table:
                marks = dict(zip(self.own.law.unknowns, self.marks(), strict=True))
                found = [
                    one
                    for one in found
                    if one.name.split(" of ")[0] != "Measurements"
                    or any(u in self.roles and one.text == f"{u} = {m}" for u, m in marks.items())
                ]
            return found
        return [
            Term(
                read.text(one, "name")[:60],
                read.text(one, "equation"),
                read.number(one, "weight", 1, 0, 1e12),
                read.whole_number(one, "points", 100, 0, MOST_POINTS) or 1,
            )
            for one in given
        ]

    def marks(self) -> tuple[str, ...]:
        return marks_of(self.own.law.unknowns)

    def plan(self, terms=None, numbers=None) -> Plan:
        return Plan(
            self.own,
            terms or self.terms(),
            {**self.sought, **(numbers or {})},
            tuple(self.sought),
            self.choices,
            self.split,
        )

    def truth(self):
        """The solution the measurements are made with. A table has none that anybody knows."""
        if self.table:
            return None
        key = json.dumps([self.text, self.world, self.spans])
        return _solved(key)

    def measured(self, plan: Plan, truth, seed: int, count=None, noise=None) -> measuring.Measured:
        if not self.table:
            count = (
                read.whole_number(self.data, "count", 20, 3, MOST_COUNT) if count is None else count
            )
            return measuring.make(
                truth,
                plan.measured,
                self.spans,
                self.split,
                count,
                read.number(self.data, "noise", 0.05, 0, 10) if noise is None else noise,
                read.whole_number(self.data, "sensors", 0, 0, 20),
                seed,
            )
        columns = {name: self.columns[self._column(name)] for name in self.own.law.variables}
        roles = {name: self._column(name) for name in plan.measured}
        columns |= {column: self.columns[column] for column in roles.values()}
        share = read.number(self.data, "share", 0.2, 0, 0.8)
        found = measuring.of_table(columns, roles, self.own.law.variables, self.split, share, seed)
        if count is not None:
            found.seen = {n: measuring.fewer(rows, count, seed) for n, rows in found.seen.items()}
        return found

    def shown(self) -> str:
        names = self.own.law.unknowns
        return read.one_of(self.body, "shown", names[0], names)


@lru_cache(maxsize=8)
def _solved(key: str):
    text, world, spans = json.loads(key)
    own = told(text, [tuple(one) for one in spans])
    try:
        return truth_of(world, own, own.numbers()) if world.strip() else own.solved()
    except NoReference as why:
        raise InvalidInput(
            f"The classical methods have no solution to measure: {why}. Type the true solution "
            f"as {own.law.unknowns[0]} = …, or bring a table of measurements."
        ) from None


def _check_work(plan: Plan, seen: list, methods=()):
    """How many numbers are to be calculated, roughly, before anything is begun."""
    own, count = plan.choices, plan.network.count
    points = measured = 0
    for one, read_, kind in zip(plan.terms, plan.reads, plan.kinds(), strict=True):
        if kind == "measured":
            measured += max(max(rows["value"].size for rows in some.seen.values()) for some in seen)
        else:
            points += max(1, one.points) * max(1, len(read_.places))
    methods = methods or comparing.methods_of(plan)
    # The careful one guesses left-out measurements with many small networks.
    tries = comparing.PARTS * len(comparing.SMALL) * ("regular" in methods)
    work = 0
    for rows, networks in ((points + measured, len(methods)), (measured, tries)):
        each = rows * own.neurons * own.layers * 12
        if own.algorithm == "Gauss-Newton":
            each += rows * count**2 / 25 + count**3 / 200
        work += networks * each
    if len(seen) * own.steps * work > MOST_WORK:
        raise InvalidInput(
            "This is too much work. Use fewer steps, points, neurons or repetitions."
        )


def _list(x):
    """Numbers for JSON, which knows no infinity."""
    if x is None:
        return None
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        return float(x) if np.isfinite(x) else None
    return [_list(one) for one in x]


def _rows(rows: dict) -> dict:
    return {name: _list(values) for name, values in rows.items()}


def create_physics_api() -> Blueprint:
    api = Blueprint("physics", __name__)

    @api.post("/read_physics_table")
    def read_physics_table():
        """The columns of a table that have numbers, with their ranges."""
        columns = _table(read.text(read.json_body(), "content"))
        return jsonify(
            {
                "columns": [
                    {
                        "name": name,
                        "low": float(np.nanmin(values)),
                        "high": float(np.nanmax(values)),
                        "count": int(np.isfinite(values).sum()),
                    }
                    for name, values in columns
                ]
            }
        )

    @api.post("/read_equations")
    def read_equations():
        """The names in a typed-in text, before anything is known about data."""
        body = read.json_body()
        law = told(read.text(body, "text"), _spans(body)).law
        return jsonify(
            {
                "unknowns": law.unknowns,
                "variables": law.variables,
                "numbers": law.numbers,
                "open": law.open,
                "notes": law.notes,
            }
        )

    @api.post("/set_up_physics")
    def set_up_physics():
        """What a typed-in text means: the unknowns, the numbers, and a loss with its terms."""
        asked = Asked(read.json_body())
        law = asked.own.law
        plan = asked.plan()
        seen = asked.measured(
            plan, asked.truth(), read.whole_number(asked.data, "seed", 0, 0, 9999)
        )
        weights = plan.suggested(seen)
        return jsonify(
            {
                "unknowns": law.unknowns,
                "marks": list(asked.marks()),
                "columns": [{"name": n, "low": low, "high": high} for n, low, high in law.columns],
                "numbers": asked.own.numbers(),
                "open": law.open,
                "driven": {name: one.by for name, one in asked.own.series.items()},
                "own": {name: list(letters) for name, (letters, _text) in law.known.items()},
                "terms": [
                    {
                        "name": one.term.name,
                        "kind": one.kind,
                        "equation": one.term.text,
                        "weight": weight,
                        "points": one.term.points,
                        "at": one.fixed,
                    }
                    for one, weight in zip(plan.reads, weights, strict=True)
                ],
                "added": len(law.missing),
                "notes": law.notes,
                "until": asked.split.until,
                "weights": plan.network.count,
            }
        )

    @api.post("/compare_physics")
    def compare_physics():
        """The same network with and without the equations, step by step."""
        asked = Asked(read.json_body())
        plan, truth, shown = asked.plan(), asked.truth(), asked.shown()
        seen = asked.measured(plan, truth, read.whole_number(asked.data, "seed", 0, 0, 9999))
        _check_work(plan, [seen])
        found = comparing.compare(plan, truth, seen, shown)
        judge, others = found["judge"], found["others"]
        axes = measuring.axes_of(plan.spans)
        loss = found["loss"]
        return jsonify(
            {
                "frames": found["frames"],
                "methods": [
                    {
                        "name": name,
                        "label": comparing.METHODS[name],
                        "weights": _list(found["weights"][k]),
                        "small": float(found["small"][k]),
                        "stop": found["stops"][k],
                        "parts": _list(found["parts"][:, k]),
                        "pulls": _list(found["pulls"][:, k]),
                        "numbers": _list(found["numbers"][:, k]),
                        "off": [
                            {
                                kind: [_list(None if e is None else e[k]) for e in some]
                                for kind, some in one.items()
                            }
                            for one in found["off"]
                        ],
                        "guess": packed(
                            np.nan_to_num(found["guesses"][:, k], posinf=1e30, neginf=-1e30)
                        ),
                        "stuck": bool(found["stuck"][k]),
                    }
                    for k, name in enumerate(found["methods"])
                ],
                "kinds": [one.kind for one in plan.reads],
                "sought": {
                    name: {
                        "start": value,
                        "true": None if asked.table else asked.own.numbers()[name],
                    }
                    for name, value in asked.sought.items()
                },
                "axes": [{"name": name, "values": x.tolist()} for name, x in axes.items()],
                "truth": None if judge.right is None else _list(judge.right),
                "solver": _list(others["solver"].pop("values")) if "solver" in others else None,
                "others": {
                    name: {
                        kind: [_list(None if e is None else e[0]) for e in some]
                        for kind, some in others[name].items()
                    }
                    for name in ("simple", "solver")
                    if name in others
                },
                "no_solver": others.get("no_solver"),
                "seen": {name: _rows(rows) for name, rows in seen.seen.items()},
                "held": {name: _rows(rows) for name, rows in seen.held.items()},
                "points": [
                    None
                    if source
                    else {
                        name: _list(x[0]) for name, x in rows.columns.items() if name in plan.spans
                    }
                    for source, rows in zip(plan.source, loss.rows, strict=True)
                ],
                "driven": {
                    name: {
                        "by": one.by,
                        "places": one.places.tolist(),
                        "values": one.values.tolist(),
                    }
                    for name, one in asked.own.series.items()
                },
                "split": {"by": asked.split.by, "until": asked.split.until, "gap": asked.split.gap},
                "count": found["count"],
                "shown": shown,
            }
        )

    @api.post("/measure_physics")
    def measure_physics():
        """The comparison again with other measurements and other first weights, for one setting."""
        body = read.json_body()
        asked = Asked(body)
        axis = read.one_of(body, "axis", "count", AXES)
        value = read.number(body, "value", 1, 0, 1e9)
        begin = read.whole_number(body, "first", 0, 0, 9999)
        repeats = read.whole_number(body, "repeats", 5, 1, MOST_SEEDS)
        seeds = [begin + k for k in range(repeats)]
        numbers, count, noise, factor = {}, None, None, 1.0
        if axis == "count":
            if value != round(value) or not 3 <= value <= MOST_COUNT:
                raise InvalidInput(f"The number of measurements goes from 3 to {MOST_COUNT}")
            count = int(value)
        elif axis == "noise":
            if asked.table:
                raise InvalidInput("The noise in a table is what it is")
            noise = min(value, 10.0)
        elif axis == "weight":
            factor = value
        else:
            name = read.text(body, "number")
            if name not in asked.own.numbers():
                raise InvalidInput(f"There is no number {name} in the equations")
            if name in asked.sought:
                raise InvalidInput(f"{name} is looked for, so it cannot be told wrongly")
            numbers[name] = asked.own.numbers()[name] * value
        plan, truth = asked.plan(numbers=numbers), asked.truth()
        seen = [asked.measured(plan, truth, seed, count, noise) for seed in seeds]
        only = body.get("only") or ()
        if not isinstance(only, list | tuple) or any(one not in comparing.METHODS for one in only):
            raise InvalidInput(f"only must be some of {', '.join(comparing.METHODS)}")
        _check_work(plan, seen, only)
        found = comparing.experiment(plan, truth, seen, seeds, asked.shown(), only, factor)
        return jsonify(
            {
                "seeds": seeds,
                "size": None
                if truth is None
                else measuring.sizes_of(truth, [asked.shown()], plan.spans)[asked.shown()],
                "counts": [min(rows["value"].size for rows in one.seen.values()) for one in seen]
                if plan.measured
                else [],
                "methods": {
                    name: {
                        "off": [
                            {
                                kind: [
                                    _list(None if e is None else np.ravel(e)[0]) for e in one[kind]
                                ]
                                for kind in ("truth", "held")
                                if kind in one
                            }
                            for one in some["off"]
                        ],
                        "numbers": _list(some["numbers"])
                        if name == "physics" and asked.sought
                        else None,
                        "small": _list(some["small"]) if name == "regular" else None,
                        "stops": _list(some["stops"]) if name == "regular" else None,
                    }
                    for name, some in found.items()
                },
            }
        )

    return api
