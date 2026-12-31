"""From a typed-in differential equation to everything that is needed to solve it with a network."""

import re
from dataclasses import dataclass

import numpy as np

from core.errors import InvalidInput
from core.script import LONGEST
from services.equations.flat import Flat, key
from services.equations.notation import (
    NAME,
    allowed,
    defined,
    meet,
    read_known,
    renamed,
    slope,
    spelled,
    understood,
)

MOST_UNKNOWNS, MOST_VARIABLES, HIGHEST = 4, 3, 4
CONDITION_WEIGHT = 10
DATA_WEIGHT = 20
NUMBER = re.compile(rf"({NAME})\s*=\s*([-−]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")
GOLDEN = 0.6180339887
# How much the inside of a neuron changes over the whole range at first, for one variable and for
# several. Tried from 1 to 12 on twelve equations: steeper ones wiggle where the solution is smooth.
STEEP = 3, 1


@dataclass
class Law:
    """What somebody typed in, understood: the equations, the conditions, and what is missing."""

    lines: list[str]
    unknowns: list[str]
    variables: list[str]
    columns: list[tuple[str, float, float]]
    laws: list
    given: list
    missing: list[str]
    # Functions and short names of one's own, as texts, and the numbers with their values.
    known: dict
    numbers: dict[str, float]
    # Names without a value. Each is 1 at first.
    open: list[str]
    names: list[str]
    notes: list[str]
    # What compares with the measurements.
    measured: bool


def read_law(text: str, spans=(), table: bool = False, own: bool = False) -> Law:
    """Takes a text apart. With `own` it may have functions such as K(u) = k*exp(u)."""
    if len(text) > LONGEST:
        raise InvalidInput(f"The equations are longer than {LONGEST} characters")
    lines = [line.strip() for line in re.split(r"[\n;]", text) if line.strip()]
    if not lines:
        raise InvalidInput("Write an equation, such as u'' + u = 0 or u_t = u_xx")
    # k = 0.6 says what a number is.
    numbers = {
        m[1]: float(m[2].replace("−", "-")) for line in lines if (m := NUMBER.fullmatch(line))
    }
    every = lines
    lines = [line for line in lines if not NUMBER.fullmatch(line)]
    # A short name for something with slopes, as in q = -k u_x, is no unknown function.
    short = {*(defined(lines)[0] if own else ())}
    unknowns, variables = meet("\n".join(lines))
    unknowns = [name for name in unknowns if name not in short]
    if not unknowns:
        raise InvalidInput("There is no derivative in it. Write one as u', u_t, u_xx or du/dt")
    if len(unknowns) > MOST_UNKNOWNS or len(variables) > MOST_VARIABLES:
        raise InvalidInput(
            f"At most {MOST_UNKNOWNS} unknown functions of {MOST_VARIABLES} variables"
        )
    new, notes = _free_names("\n".join(lines), unknowns, variables)
    lines = [renamed(line, new) for line in lines]
    unknowns, variables = ([new.get(name, name) for name in some] for some in (unknowns, variables))
    ranges = {name: (low, high) for name, low, high in spans}
    if {*ranges} != {*variables}:
        # Those were the ranges of another equation.
        ranges = {}
    columns = [(name, *ranges.get(name, (0, _far(name, variables)))) for name in variables]

    known: dict = {}
    if own:
        known, lines = defined(lines)
    trees = read_known(known, unknowns, variables)
    told = [
        understood(spelled(line, unknowns, variables), unknowns, f"line {k + 1}", trees)
        for k, line in enumerate(lines)
    ]
    laws, given = [one for one in told if one.free], [one for one in told if not one.free]
    if not laws:
        raise InvalidInput("These are only conditions. An equation has to hold everywhere.")
    orders = {name: dict.fromkeys(variables, 0) for name in unknowns}
    for law in laws:
        for name, by in law.slopes:
            for one in {*by}:
                if one not in variables:
                    raise InvalidInput(f"{one} is no variable of {name}")
                orders[name][one] = max(orders[name][one], by.count(one))
    if max(max(some.values()) for some in orders.values()) > HIGHEST:
        raise InvalidInput(f"Derivatives are supported up to the order {HIGHEST}")
    for one, line in zip(told, lines, strict=True):
        one.wrote = line
    marks = marks_of(unknowns) if own else ("y",)
    measured = any(name in marks for one in told for name in one.names)
    missing = _missing(
        orders, columns, given, _has_source(laws, unknowns), _from_above(laws, columns, numbers)
    )
    names = [*dict.fromkeys(n for one in told for n in one.names if n not in variables)]
    constants = [name for name in names if name not in marks]
    for name in constants:
        if len(name) > 1 and all(one in {*unknowns, *variables} for one in name):
            notes.append(f"{name} was read as one number. Write {'*'.join(name)} for a product.")
    return Law(
        every,
        unknowns,
        variables,
        columns,
        laws,
        given,
        [] if table and (measured or own) else missing,
        known,
        {name: numbers.get(name, 1.0) for name in constants},
        [name for name in constants if name not in numbers],
        names,
        notes,
        measured,
    )


def set_up(
    text: str, spans=(), neurons: int = 8, layers: int = 1, table: bool = False, seed: int = 0
) -> dict:
    """The network, the equations with their weights, the columns, and what is still open.

    `spans` are ranges somebody has chosen before. Conditions that are typed in are kept, and
    those that are missing are added: at the beginning for a time, at the edges for a place.
    Measurements from a `table` say themselves how it begins, so nothing is made up beside them.
    Another `seed` gives other first weights.
    """
    law = read_law(text, spans, table)
    texts = [(one.text, DATA_WEIGHT if "y" in one.names else 1) for one in law.laws]
    texts += [(one.text, CONDITION_WEIGHT) for one in law.given]
    formula, weights = _network(law.unknowns, law.columns, {*law.names}, neurons, layers, seed)
    # With measurements the numbers are looked for, and begin somewhere else.
    start = {n: (0.5 if v == 1 else 1.0) if law.measured else v for n, v in law.numbers.items()}
    return {
        "law": "\n".join(law.lines),
        "formula": formula,
        "weights": weights | start,
        "equations": [
            {"text": text, "weight": weight}
            for text, weight in [*texts, *((text, CONDITION_WEIGHT) for text in law.missing)]
        ],
        "columns": [{"name": n, "low": low, "high": high} for n, low, high in law.columns],
        "constants": law.numbers,
        "fixed": [] if law.measured else [*law.numbers],
        "unknowns": law.unknowns,
        "added": len(law.missing),
        "notes": law.notes,
    }


def marks_of(unknowns) -> tuple[str, ...]:
    """What the measurements of every unknown are called: y, or yu and yv if there are several."""
    return ("y",) if len(unknowns) == 1 else tuple(f"y{name}" for name in unknowns)


def _far(name: str, variables) -> float:
    return 5 if len(variables) == 1 else 1


def _free_names(text: str, unknowns, variables) -> tuple[dict[str, str], list[str]]:
    """y is a measurement here and x a column, so an unknown with that name gets another one."""
    used, new, notes = {*re.findall(r"[^\W\d_]+", text), *unknowns, *variables}, {}, []
    for some, free in ((unknowns, "uvwqfg"), (variables, "zrsq")):
        for name in some:
            if allowed(name) or (name == "x" and some is variables):
                continue
            new[name] = next(one for one in free if one not in used)
            used.add(new[name])
            notes.append(f"{name} has another meaning on this page, so it is called {new[name]}.")
    return new, notes


def _has_source(laws, unknowns) -> bool:
    """Whether something is left of a law where the unknown is 0 everywhere."""

    def zero(node):
        kind, *parts = node
        if kind == "number":
            return parts[0] == 0
        if kind == "name":
            return parts[0] in unknowns
        if kind in ("diff", "at"):
            return zero(parts[0])
        if kind == "*":
            return any(map(zero, parts))
        if kind in ("+", "-"):
            return all(map(zero, parts))
        if kind == "^":
            return zero(parts[0])
        return kind == "/" and zero(parts[0])

    return not all(zero(law.tree) for law in laws)


def _from_above(laws, columns, numbers) -> set[tuple[str, str]]:
    """The unknowns and places in which everything moves from high to low, as in u_t = u_x.

    What such a law carries along comes in at the upper edge. A value at the lower one would
    contradict what arrives there, and the problem would have no solution.
    """
    found, grid = set(), np.linspace(0, 1, 9)
    where = np.meshgrid(*[grid] * len(columns), indexing="ij")
    at = {name: low + (high - low) * g for (name, low, high), g in zip(columns, where, strict=True)}
    for law in laws:
        for name, letters in law.slopes:
            if len(letters) != 1 or letters == ("t",) or (name, ("t",)) not in law.slopes:
                continue
            (place,) = letters
            flat = Flat({n for n, _ in law.slopes}, list(at))
            run = flat.program(law.tree)
            rest = {n: numbers.get(n, 1.0) for n in law.names} | at
            rest |= {word: 0.0 if by else 0.5 for word, (_n, by, _at) in flat.met.items()}
            still, along, later = (
                np.asarray(run(rest | more), float)
                for more in ({}, {key(name, place): 1.0}, {key(name, "t"): 1.0})
            )
            with np.errstate(all="ignore"):
                if np.all((along - still) / (later - still) < 0):
                    found.add((name, place))
    return found


def _missing(orders, columns, given, source, from_above) -> list[str]:
    """The conditions a solution still needs: one for every order in every direction."""
    found, spans = [], {name: (low, high) for name, low, high in columns}
    alone = len(columns) == 1
    for name, by in orders.items():
        have = [
            (one, [len(letters) for n, letters in one.slopes if n == name])
            for one in given
            if any(n == name for n, _ in one.slopes)
        ]
        for variable, order in by.items():
            there = sum(1 for one, _ in have if variable in one.places)
            if there >= order:
                continue
            low, high = spans[variable]
            time = alone or variable == "t"
            wanted = (
                [(k, low) for k in range(order)]
                if time
                else [(k, low) for k in range((order + 1) // 2)]
                + [(k, high) for k in range(order // 2)]
            )
            if order == 1 and (name, variable) in from_above:
                wanted = [(0, high)]
            if there:
                # Somebody has begun with them. The lowest slopes that are not there are added.
                taken = [k for one, orders_of in have if variable in one.places for k in orders_of]
                for k in taken:
                    same = next((one for one in wanted if one[0] == k), None)
                    if same:
                        wanted.remove(same)
                wanted = wanted[: order - there]
            for k, place in wanted:
                value = "0"
                if time and k == 0:
                    value = (
                        f"{0.5 ** [*orders].index(name):g}" if alone else _bump(columns, variable)
                    )
                elif not time and not source and "t" not in spans and k == 0 and place == high:
                    # Without a source and with 0 at every edge nothing would happen at all.
                    value = _bump(columns, variable) if variable == columns[-1][0] else "0"
                found.append(f"at({slope(name, [variable] * k)}, {variable}, {place:g}) = {value}")
    return found


def _bump(columns, without) -> str:
    """0 at every edge and 1 in the middle, for the variables that are left."""
    parts = []
    for name, low, high in columns:
        if name == without:
            continue
        inside = name if low == 0 else f"({name} - {low:g})" if low > 0 else f"({name} + {-low:g})"
        wide = "" if high - low == 1 else f"/{high - low:g}"
        parts.append(f"sin(pi*{inside}{wide})")
    return "*".join(parts)


def _network(unknowns, columns, names, neurons: int, layers: int, seed: int) -> tuple[str, dict]:
    """A network with one output for every unknown, whose weights have names nobody uses.

    Its first weights spread the bends of the neurons over the whole range. Begun by pure chance
    most of them would lie outside of a long range, where they are flat and learn nothing.
    """
    variables = [name for name, _low, _high in columns]
    used = {*unknowns, *variables, *(re.sub(r"\d+$", "", name) for name in names), "p", "y", "e"}

    def free(wanted: str) -> str:
        every = wanted + "abcdfghjklmnoqrsuvwzABCDFGHKLMNPQRSUVW"
        name = next(one for one in every if one not in used)
        used.add(name)
        return name

    i, h, c = free("ijn"), free("hgf"), free("c")
    a, b = [free("adgkqr") for _ in variables], free("b")
    inputs = " + ".join(f"{w}[{i}]*{name}" for w, name in zip(a, variables, strict=True))
    lines = [f"{h}[{i}] = tanh({inputs} + {b}[{i}])"]
    steepness = STEEP[len(columns) > 1]
    chance, first = np.random.default_rng(seed), {}
    for k in range(1, neurons + 1):
        shift = 0.0
        for d, (w, (_name, low, high)) in enumerate(zip(a, columns, strict=True)):
            # Evenly in the first direction, and in the others by steps that never repeat.
            part = (k - 0.5) / neurons if d == 0 else (k * GOLDEN**d) % 1
            steep = steepness * chance.uniform(0.5, 1.5) * chance.choice([-1, 1]) / (high - low)
            first[f"{w}{k}"] = steep
            shift -= steep * (low + part * (high - low))
        first[f"{b}{k}"] = shift
    if layers > 1:
        j, g, w, r = free("jkm"), free("gfs"), free("wmq"), free("rsz")
        lines.append(f"{g}[{j}] = tanh(sum({i}, 1, {neurons}, {w}[{j},{i}]*{h}[{i}]) + {r}[{j}])")
        h = g
        for m in range(1, neurons + 1):
            first[f"{r}{m}"] = chance.normal()
            for k in range(1, neurons + 1):
                first[f"{w}{m}_{k}"] = chance.normal() / neurons**0.5
    v, many = free("vwm"), len(unknowns) > 1
    for k, name in enumerate(unknowns, 1):
        out, bias = (f"{v}[{k},{i}]", f"{c}[{k}]") if many else (f"{v}[{i}]", c)
        lines.append(f"{name} = sum({i}, 1, {neurons}, {out}*{h}[{i}]) + {bias}")
        first[f"{c}{k}" if many else c] = 0.0
        for m in range(1, neurons + 1):
            first[f"{v}{k}_{m}" if many else f"{v}{m}"] = chance.normal() / neurons**0.5
    weights = {name: round(float(value), 3) for name, value in first.items()}
    return "\n".join([*lines, unknowns[0]]), weights
