"""Measurements over time, and two ways to write down the law behind them (sparse identification, SINDy)."""

import re
from itertools import product

import numpy as np

from core.errors import InvalidInput
from core.told import equation, largest, line
from labs.lab import (
    Choice,
    Dial,
    Example,
    Frame,
    Lab,
    Method,
    cells,
    dots,
    lines,
    number,
    of_desk,
    percent,
    words,
)

NAMES = "xyz"
FINE = 12  # steps of Runge–Kutta between two moments, for the truth and for what is found
COARSE = 3
MOST_VARIABLES, FEWEST = 3, 12
TIMES = {"t", "time", "zeit", "zaman", "sec", "s"}


# ---- The laws the measurements are made with: slopes, a box of starts, how long, and the terms


def _spring(u):
    return [u[1], -4 * u[0] - 0.4 * u[1]]


def _hunters(u):
    return [u[0] - 0.5 * u[0] * u[1], 0.25 * u[0] * u[1] - 0.75 * u[1]]


def _pulse(u):
    return [u[1], -u[0] + 1.5 * u[1] - 1.5 * u[0] ** 2 * u[1]]


def _pendulum(u):
    return [u[1], -4 * np.sin(u[0])]


def _growth(u):
    return [2 * u[0] - 2 * u[0] ** 2]


def _butterfly(u):
    return [10 * (u[1] - u[0]), 28 * u[0] - u[0] * u[2] - u[1], u[0] * u[1] - 8 / 3 * u[2]]


LAWS = {
    "spring": (_spring, [(-2.5, 2.5), (-4, 4)], 8, [{"y": 1}, {"x": -4, "y": -0.4}]),
    "hunters": (
        _hunters,
        [(1, 6), (0.5, 3.5)],
        10,
        [{"x": 1, "x y": -0.5}, {"y": -0.75, "x y": 0.25}],
    ),
    "pulse": (_pulse, [(-2.5, 2.5), (-2.5, 2.5)], 8, [{"y": 1}, {"x": -1, "y": 1.5, "x² y": -1.5}]),
    "pendulum": (_pendulum, [(-2.4, 2.4), (-1, 1)], 8, [{"y": 1}, {"sin x": -4}]),
    "growth": (_growth, [(0.02, 1.6)], 4, [{"x": 2, "x²": -2}]),
    "butterfly": (
        _butterfly,
        [(-15, 15), (-20, 20), (10, 40)],
        4,
        [{"x": -10, "y": 10}, {"x": 28, "y": -1, "x z": -1}, {"z": -8 / 3, "x y": 1}],
    ),
}

# Furs that the Hudson's Bay Company bought in the years 1900 to 1920, in thousands. Hares and lynx.
FURS = {
    "Hare": [30, 47.2, 70.2, 77.4, 36.3, 20.6, 18.1, 21.4, 22, 25.4, 27.1, 40.3, 57, 76.6, 52.3, 19.5, 11.2, 7.6, 14.6, 16.2, 24.7],
    "Lynx": [4, 6.1, 9.8, 35.2, 59.4, 41.7, 19, 13, 8.3, 9.1, 7.4, 8, 12.3, 19.5, 45.7, 51.1, 29.7, 15.8, 9.7, 10.1, 8.6],
}  # fmt: skip


def walk(slope, state, times, steps):
    """Runge–Kutta of the fourth order. The first axis of the state are the variables."""
    state = np.array(state, float)
    found = [state]
    with np.errstate(all="ignore"):
        for h in np.diff(times) / steps:
            for _ in range(steps):
                a = slope(state)
                b = slope(state + h / 2 * a)
                c = slope(state + h / 2 * b)
                state = state + h / 6 * (a + 2 * b + 2 * c + slope(state + h * c))
            found.append(state)
    return np.array(found)


def finer(times):
    """At least 150 moments, so that a path between a few measurements is no polygon."""
    more = -(-150 // len(times))
    whole = np.arange(len(times))
    return np.interp(np.linspace(0, whole[-1], more * whole[-1] + 1), whole, times)


class Data:
    """Some runs, each with its times and its measurements (moments, variables)."""

    def __init__(self, s):
        self.true = self.terms = None
        if of_desk(s):
            self._own([(name, of_desk(s).x[:, k]) for k, name in enumerate(of_desk(s).names)])
            return
        if s.table or s.law == "furs":
            years = ("Year", np.arange(1900.0, 1921))
            furs = [years, *((name, np.array(one, float)) for name, one in FURS.items())]
            self._own(s.table or furs)
            return
        slope, starts, far, self.terms = LAWS[s.law]
        low, high = np.array(starts, float).T
        # Always the same starts, so that more runs only add to what was there.
        begin = np.random.default_rng(1).uniform(low, high, (6, len(low)))[: s.runs]
        times = np.linspace(0, far, s.moments)
        every = walk(lambda u: np.array(slope(u)), begin.T, times, FINE).transpose(2, 0, 1)
        self.true, self.times, self.names = list(every), [times] * s.runs, list(NAMES[: len(low)])
        spread = every.reshape(-1, len(low)).std(axis=0)
        chance = np.random.default_rng(s.data_seed).normal(size=(6, *every.shape[1:]))
        self.seen = list(every + s.noise * spread * chance[: s.runs])

    def _own(self, columns):
        names = [name for name, _values in columns]
        when = next((k for k, name in enumerate(names) if name.lower() in TIMES), 0)
        others = [k for k in range(len(names)) if k != when][:MOST_VARIABLES]
        if not others:
            raise InvalidInput("The table needs a column with the time and one with measurements")
        every = np.column_stack([columns[k][1] for k in (when, *others)])
        every = every[np.isfinite(every).all(axis=1)]
        times, values = every[:, 0], every[:, 1:]
        if len(times) < FEWEST:
            raise InvalidInput(f"A run needs at least {FEWEST} rows, sorted by the time")
        if np.ptp(values, axis=0).min() == 0:
            raise InvalidInput("A column of the table never changes")
        # Where the time jumps back, another run begins.
        parts = np.split(np.arange(len(times)), np.flatnonzero(np.diff(times) < 0) + 1)
        parts = [one for one in parts if len(one) >= FEWEST]
        if not parts:
            raise InvalidInput(f"A run needs at least {FEWEST} rows, sorted by the time")
        if any((np.diff(times[one]) == 0).any() for one in parts):
            raise InvalidInput("The same time stands in two rows that follow each other")
        self.times, self.seen = [times[one] for one in parts], [values[one] for one in parts]
        self.names = [names[k][:12] for k in others]


# ---- The candidates


def candidates(names, power, waves) -> list[tuple]:
    """Every product of the variables up to a power, and sines if they are wanted: (name, function)."""
    found = []
    every = [one for one in product(range(power + 1), repeat=len(names)) if sum(one) <= power]
    for one in sorted(every, key=lambda some: (sum(some), [-n for n in some])):
        written = [name + ("", "", "²", "³")[n] for name, n in zip(names, one, strict=True) if n]
        found.append((" ".join(written) or "1", _power(one)))
    for k, name in enumerate(names if waves else ()):
        found += [(f"sin {name}", _wave(np.sin, k)), (f"cos {name}", _wave(np.cos, k))]
    return found


def _power(powers):
    def term(u):
        out = np.ones_like(u[0])
        for one, n in zip(u, powers, strict=True):
            for _ in range(n):
                out = out * one
        return out

    return term


def _wave(wave, k):
    return lambda u: wave(u[k])


def table(terms, u):
    """All candidates (last axis) for a state whose first axis are the variables."""
    return np.stack([term(u) for _name, term in terms], axis=-1)


# ---- From measurements to sums: every row says what the candidates add up to


def smooth(times, seen, window):
    """A cubic laid through the neighbours of every moment: its value and its slope there."""
    window = min(window, len(times))
    value, slope = np.empty_like(seen), np.empty_like(seen)
    for i, now in enumerate(times):
        begin = min(max(i - window // 2, 0), len(times) - window)
        near = slice(begin, begin + window)
        away = times[near] - now
        size = np.abs(away).max()
        powers = np.vander(away / size, min(4, window), increasing=True)
        found = np.linalg.lstsq(powers, seen[near], rcond=None)[0]
        value[i], slope[i] = found[0], found[1] / size
    return value, slope


def _wide(window, times) -> int:
    """No more than a third of a run, so that a short one gives some rows as well."""
    return min(window, max(5, len(times) // 3))


def from_slopes(data, terms, window):
    left, right = [], []
    for times, seen in zip(data.times, data.seen, strict=True):
        value, slope = smooth(times, seen, _wide(window, times))
        left.append(table(terms, value.T))
        right.append(slope)
    return np.concatenate(left), np.concatenate(right)


def from_sums(data, terms, window):
    """The weak form. A bump of weights over some moments, and by parts ∫ bump · x′ = −∫ bump′ · x."""
    left, right = [], []
    for times, seen in zip(data.times, data.seen, strict=True):
        wide, share = _wide(window, times), np.zeros(len(times))
        share[:-1] += np.diff(times) / 2
        share[1:] += np.diff(times) / 2
        values = table(terms, seen.T)
        for begin in range(0, len(times) - wide + 1, max(1, wide // 6)):
            part = slice(begin, begin + wide)
            first, last = times[part][[0, -1]]
            half = (last - first) / 2
            at = (times[part] - (first + last) / 2) / half
            bump, slope = (1 - at**2) ** 4, -8 * at * (1 - at**2) ** 3 / half
            left.append((bump * share[part]) @ values[part] / half)
            right.append(-(slope * share[part]) @ seen[part] / half)
    return np.array(left), np.array(right)


# ---- One candidate after the other goes


class Sum:
    """The candidates for one variable. `rise` is what is lost without each of those that are left."""

    def __init__(self, left, right):
        self.sizes = np.sqrt((left**2).mean(axis=0)) + 1e-300
        self.left, self.right = left / self.sizes, right
        self.whole = np.sqrt((right**2).mean()) + 1e-300
        self.on = list(range(left.shape[1]))
        self.fit()

    def fit(self):
        some = self.left[:, self.on]
        self.found = np.linalg.lstsq(some, self.right, rcond=None)[0] if self.on else np.zeros(0)
        apart = (
            np.linalg.pinv(some.T @ some, rcond=1e-14, hermitian=True)
            if self.on
            else np.ones((0, 0))
        )
        # Taking away one term adds exactly so much to the mean square.
        self.apart = np.maximum(np.diag(apart), 1e-300)
        more = self.found**2 / self.apart / len(self.right)
        self.rise = np.sqrt(more) / self.whole
        self.missed = float(np.sqrt(((some @ self.found - self.right) ** 2).mean()) / self.whole)

    def drop(self, k):
        many = len(self.right)
        gone = {"w": self.found[k], "A": self.apart[k], "N": many, "s_0": self.whole}
        self.gone = line("ρ = sqrt(w^2/(A*N))/s_0", self.rise[k], **gone)
        self.on.pop(k)
        self.fit()

    def numbers(self, scaled=False) -> np.ndarray:
        out = np.zeros(len(self.sizes))
        out[self.on] = self.found / (self.whole if scaled else self.sizes[self.on])
        return out


def _search(s, rows):
    data = Data(s)
    terms = candidates(data.names, s.power, s.waves == "waves")
    left, right = rows(data, terms, s.window)
    if len(left) < len(terms) + 2:
        raise InvalidInput(f"{len(terms)} candidates need more moments, or a smaller window")
    sums, kept = [Sum(left, one) for one in right.T], []
    said = f"All {len(terms)} candidate terms are active for every variable. The least important one is removed first."
    steps, gone = [], []
    while True:
        steps.append([*_told(sums, terms, data.names, rows is from_slopes), *gone])
        kept.append(
            (
                said,
                [one.numbers() for one in sums],
                [one.numbers(True) for one in sums],
                [one.missed for one in sums],
            )
        )
        weakest = [
            (one.rise.min(), v, int(one.rise.argmin())) for v, one in enumerate(sums) if one.on
        ]
        if not weakest or min(weakest)[0] >= s.keep:
            break
        rise, v, k = min(weakest)
        gone_name = terms[sums[v].on[k]][0]
        said = f"{gone_name} is removed from the equation for {data.names[v]}′. The unexplained part grows by only {percent(rise)}."
        sums[v].drop(k)
        gone = [equation(f"Removed from {data.names[v]}′: {gone_name}", sums[v].gone)]
    yield from _frames(s, data, terms, kept, steps)


def _told(sums, terms, names, plain):
    """The equation of every variable at one measured moment: numbers times candidates. In the weak
    form a candidate is its integral with the bump, and then it stands as Θ."""
    some, at = [], len(sums[0].right) // 3
    ours = [name if name.isidentifier() and name not in ("sin", "cos") else NAMES[k] for k, name in enumerate(names)]  # fmt: skip
    for place, (one, name) in enumerate(zip(sums, names, strict=True)):
        there, numbers, rows = one.left[at] * one.sizes, one.numbers(), []
        for k in one.on:
            c = f"{'abc'[place]}_{k + 1}"
            if not plain:
                given = {c: numbers[k], f"Θ_{k + 1}": there[k]}
                rows.append(line(f"{c}*Θ_{k + 1}", numbers[k] * there[k], **given))
                continue
            text = terms[k][0]
            for word, letter in zip(names, ours, strict=True):
                text = text.replace(word, letter)
            text = text.replace("sin ", "sin(").replace("cos ", "cos(")
            text = text + ")" * text.count("(")
            text = text.replace(" ", "*").replace("²", "^2").replace("³", "^3")
            given = {v: there[1 + i] for i, v in enumerate(ours) if v in re.split(r"[^\w]", text)}
            text = c if text == "1" else f"{c}*{text}"
            rows.append(line(text, numbers[k] * there[k], **{c: numbers[k]}, **given))
        if not rows:
            continue
        lead = f"{name}′ at measured moment {at + 1}" if plain else f"{name}′, window {at + 1}"
        total = sum(numbers[k] * there[k] for k in one.on)
        some.append(equation(lead, largest(rows, 8, total), total=(f"{name}′", total)))
        away = one.left[:, one.on] @ one.found - one.right
        here, whole = f"S_{place + 1}", f"D_{place + 1}"
        given = {here: (away**2).sum(), whole: (one.right**2).sum()}
        some.append(
            equation(
                f"Unexplained part of {name}′",
                line(f"U_{place + 1} = sqrt({here}/{whole})", one.missed, **given),
            )
        )
    return some


def _frames(s, data, terms, kept, steps):
    names, many = [name for name, _term in terms], len(data.names)
    every = np.array([numbers for _said, numbers, _parts, _missed in kept])  # step, variable, term

    def slope(u):
        # All steps move at once: the state has the shape (variables, steps, 1).
        return np.einsum("srt,svt->vsr", table(terms, u), every)

    walks, fine = [], [finer(times) for times in data.times]
    for times, seen, when in zip(data.times, data.seen, fine, strict=True):
        first = smooth(times, seen, _wide(s.window, times))[0][0]
        begin = np.tile(first[:, None, None], (1, len(kept), 1))
        walks.append(walk(slope, begin, when, COARSE)[..., 0].transpose(2, 0, 1))
    sheet = Sheet(s, data, names)
    right = sum(len(one) for one in data.terms) if data.terms else 0
    for step, (said, numbers, parts, missed) in enumerate(kept):
        written = [_written(names, one) for one in numbers]
        facts = {f"{name}′": text for name, text in zip(data.names, written, strict=True)}
        left = sum(int(np.count_nonzero(one)) for one in numbers)
        if data.terms:
            off = [
                abs(one[names.index(name)] / value - 1)
                for one, wanted in zip(numbers, data.terms, strict=True)
                for name, value in wanted.items()
                if name in names and one[names.index(name)]
            ]
            others = left - len(off)
            told = {"right": len(off), "others": others}
            scores = [
                (
                    f"{len(off)} of {right}",
                    f"correct terms, and {others} wrong{' one' if others == 1 else ''}",
                ),
                (
                    percent(float(np.mean(off))) if off else "–",
                    "error of the correct coefficients",
                ),
            ]
            for name, one in zip(data.names, data.terms, strict=True):
                facts[f"True {name}′"] = _written(list(one), list(one.values()))
        else:
            told = {"left": left}
            scores = [
                (str(left), "terms left"),
                (percent(max(missed)), "of the derivative unexplained, at most"),
            ]
        yield Frame(
            step,
            said if step < len(kept) - 1 else _end(data.names, written),
            sheet.layers([one[step] for one in walks], fine, numbers, parts),
            scores,
            {
                "terms in the equation": told,
                "unexplained part, in %": {f"{data.names[v]}′": 100 * missed[v] for v in range(many)},
            },
            facts,
            sheet.box,
            steps[step],
        )  # fmt: skip


class Sheet:
    """The picture: the measurements, and below them a line of candidates for every variable."""

    def __init__(self, s, data, names):
        many, seen = len(data.names), np.concatenate(data.seen)
        self.data, self.names = data, names
        self.over_time = many == 1 or s.view == "time"
        self.middle, self.spread = seen.mean(axis=0), np.ptp(seen, axis=0)
        # Over time one run is enough to look at, with a colour for every variable.
        self.runs = [0] if self.over_time else range(len(data.seen))
        across = data.times[0] if self.over_time else seen[:, 0]
        up = data.seen[0] if self.over_time else seen[:, -1]
        low, high = float(up.min()), float(up.max())
        side = 0 if self.over_time else 0.05 * float(np.ptp(across))
        self.left, self.right = float(across.min()) - side, float(across.max()) + side
        room = 0.08 * (high - low)
        self.tall = 0.085 * (high - low)
        self.head = low - room - 1.2 * self.tall
        self.foot = self.head - many * self.tall
        self.box = (self.left, self.foot, self.right, high + room)
        # The first place of every line is for the name of its variable.
        wide = (self.right - self.left) / (len(names) + 1)
        self.first = self.left + wide
        self.middles = self.first + wide * (np.arange(len(names)) + 0.5)
        rows = self.head - self.tall * (np.arange(many) + 0.5)
        self.titles = words(
            [(self.left + wide / 2, row) for row in rows],
            [f"{name}′" for name in data.names],
            size=12,
        )
        self.below = [
            dots(path, color, size=0.55, alpha=0.6)
            for path, color in self._drawn(data.seen, data.times, 2)
        ]
        if data.true:
            truth = [path for path, _color in self._drawn(data.true, data.times, 0)]
            self.below.insert(0, lines(truth, "ink", width=5, alpha=0.25))
        if data.terms:
            places = [
                (self.middles[names.index(name)], rows[v])
                for v, wanted in enumerate(data.terms)
                for name in wanted
                if name in names
            ]
            if places:
                self.below.append(dots(places, "ink", size=0.6, ring=True))

    def _drawn(self, every, times, color):
        """The paths in the picture with their colours, each up to where it leaves for good."""
        found = []
        for run in self.runs:
            path = every[run]
            with np.errstate(invalid="ignore"):
                inside = (np.abs(path - self.middle) < 4 * self.spread).all(axis=1)
            path = path if inside.all() else path[: int(inside.argmin())]
            if len(path) > 1 and self.over_time:
                when = times[run][: len(path)]
                found += [(np.column_stack([when, one]), k) for k, one in enumerate(path.T)]
            elif len(path) > 1:
                found.append((path[:, [0, -1]], color))
        return found

    def layers(self, walks, times, numbers, parts):
        found = [lines([path], color, width=2.4) for path, color in self._drawn(walks, times, 0)]
        shares = [np.sign(one) * np.sqrt(np.minimum(np.abs(one), 1)) for one in parts]
        bars = cells(shares, (self.first, self.foot, self.right, self.head), alpha=0.95)
        left = [k for k in range(len(self.names)) if any(one[k] for one in numbers)]
        at = [(self.middles[k], self.head + 0.6 * self.tall) for k in left]
        # So many names would lie on top of each other.
        named = [words(at, [self.names[k] for k in left], size=12)] if 0 < len(left) < 9 else []
        # The rings of the true terms lie on top of the colours.
        return [self.below[0], bars, *self.below[1:], *found, self.titles, *named]


def _written(names, numbers) -> str:
    left = [(name, value) for name, value in zip(names, numbers, strict=True) if value]
    if not left:
        return "0"
    if len(left) > 5:
        return f"{len(left)} terms"
    said = ""
    for name, value in left:
        size = number(abs(value))
        size = "" if size == "1" and name != "1" else size
        sign = ("−" if value < 0 else "") if not said else (" − " if value < 0 else " + ")
        said += sign + " ".join(part for part in (size, "" if name == "1" else name) if part)
    return said


def _end(names, written) -> str:
    laws = " and ".join(f"{name}′ = {text}" for name, text in zip(names, written, strict=True))
    return f"No more terms can be removed. Result: {laws}."


def slopes(s):
    yield from _search(s, from_slopes)


def weak(s):
    yield from _search(s, from_sums)


LAW = Lab(
    "Equation discovery (SINDy)",
    "Given measurements of a moving system, sparse regression looks for the differential equation behind them in a library of candidate terms. The bars at the bottom show the contribution of each term, one row per variable. Terms are removed one at a time until the rest is needed. Rings mark the terms of the true equation.",
    {
        "slopes": Method(
            "SINDy (derivatives)",
            "Derivatives are estimated with a local cubic fit. The candidate terms are then fitted to these derivatives.",
            slopes,
            (Dial("window", "Samples per derivative", 11, 5, 41, whole=True),),
        ),
        "weak": Method(
            "Weak form (integrals)",
            "Noise is amplified most when differentiating. Here the equation is integrated against smooth test functions, so the derivative moves from the data to the test function, where it is known exactly.",
            weak,
            (Dial("window", "Samples per test function", 21, 7, 61, whole=True),),
        ),
    },
    (
        Choice("law", "System", {
            "spring": "Damped spring",
            "hunters": "Predator and prey (Lotka–Volterra)",
            "pulse": "Nerve pulse (FitzHugh–Nagumo)",
            "pendulum": "Pendulum",
            "growth": "Logistic growth",
            "butterfly": "Lorenz system",
            "furs": "Hare and lynx data",
        }),
        Dial("noise", "Noise, relative to the spread", 0.03, 0, 0.3, fine=True, most=3),
        Dial("runs", "Trajectories", 4, 1, 6, whole=True),
        Dial("moments", "Samples per trajectory", 150, 40, 300, whole=True),
        Dial("keep", "Threshold for removing a term", 0.03, 0.002, 0.3, fine=True, least=0, most=10),
        Dial("power", "Highest power", 3, 1, 3, whole=True),
        Choice("waves", "Library", {"powers": "Polynomials", "waves": "Polynomials and sines"}),
        Choice("view", "View", {"plane": "x against y", "time": "Over time"}),
        Dial("data_seed", "Seed of the noise", 0, 0, 99, whole=True),
    ),
    (
        Example(
            "Damped spring from noisy data",
            "Four trajectories of a damped spring with a little noise. The library has 20 terms, and 17 of them are removed. The result is x′ = y and y′ = −4x − 0.4y, almost to the digit.",
            "slopes",
        ),
        Example(
            "Noise and derivatives",
            "Predator and prey, with more noise. A derivative is the difference of two nearly equal values, so noise dominates it. Wrong terms stay and correct ones are removed. Open the next example for comparison.",
            "slopes",
            {"law": "hunters", "noise": 0.1, "data_seed": 2},
        ),
        Example(
            "The same data in weak form",
            "The same measurements, but no derivative is taken from them, and the correct equation is found. With 20 other noise seeds this worked 18 times, with derivatives 9 times.",
            "weak",
            {"law": "hunters", "noise": 0.1, "data_seed": 2},
        ),
        Example(
            "A term missing from the library",
            "The restoring force of a pendulum is the sine of the angle, and the library has only polynomials. The best fit is close to −4x + 0.6x³, the start of the Taylor series. Add sines to the library, and the result is −4 sin x.",
            "weak",
            {"law": "pendulum"},
        ),
        Example(
            "Lorenz system",
            "The trajectory never repeats and small differences grow. So the simulated path separates from the true one although all seven terms are correct.",
            "weak",
            {"law": "butterfly", "power": 2, "noise": 0.01, "moments": 250},
        ),
        Example(
            "Real data: hare and lynx",
            "Fur records of the Hudson’s Bay Company from 1900 to 1920, in thousands. From 21 rows the page recovers the Lotka–Volterra equations: hares grow, lynx die off, and both change where they meet. The threshold is a choice: at 0.1 a fifth term stays.",
            "weak",
            {"law": "furs", "power": 2, "window": 7, "keep": 0.2, "view": "time"},
        ),
        Example(
            "Threshold above every coefficient",
            "All 20 terms are removed, the correct ones too. What is left says that nothing ever changes.",
            "slopes",
            {"keep": 1},
        ),
    ),
    equal=False,
    table="A time column and up to three measured columns. Where the time jumps back, a new trajectory begins. The table stays on your computer.",
    own=True,
)  # fmt: skip
