"""How a run has ended, judged by its own numbers, and the limits that theory knows for a step size.

A run is judged by one number per step, such as its cost. The outcome says what this number has done
and gives the number that shows it. It never names a cause: a limit of the theory stands beside it
with its formula, and whether the run is inside.
"""

from dataclasses import dataclass

import numpy as np

CONVERGED, MOVING, OSCILLATING = "converged", "moving", "oscillating"
PLATEAU, DIVERGED, COLLAPSED = "plateau", "diverged", "collapsed"

LAST = 0.2  # the part of the steps that tells how a run ends
STILL = 0.01  # a change below this part of the whole range counts as none
GROWN = 100.0  # a cost this many times as high as at the start has diverged
GAINED = 0.05  # who has come less than this part further since the start, has learned nothing
NARROW = 1e-3  # points that have drawn together to this part of their spread have collapsed
FAR = 1e30  # no picture and no chart needs larger numbers


class Diverged(Exception):
    """The numbers of a run have become too large. The run is shown up to there."""

    def __init__(self, step: int | None, what: str, value: float):
        super().__init__(f"{what} {value:g}")
        self.step, self.what, self.value = step, what, value


@dataclass(frozen=True)
class Watched:
    """The number of a run that is judged: a chart, one of its lines, and what would be best."""

    chart: str
    line: str | None = None
    name: str = "the error"
    low: bool = True  # whether less is better
    log: bool = False  # whether it is a power of ten already
    goal: float | None = None  # the best value there is, if it is known
    near: float = 0.0  # so close to the goal counts as arrived
    best: str = ""  # what the best value is, in words, if a number does not say it
    best_line: str | None = None  # the line of the chart that holds the best value, if one does


def held(numbers, step: int | None, what: str, most: float = FAR):
    """The same numbers, or the end of the run if one of them is too large to go on with."""
    size = float(np.abs(numbers).max(initial=0))
    if not size <= most:
        raise Diverged(step, what, size)
    return numbers


def judged(steps, values, watched: Watched) -> dict | None:
    """What the watched number has done over the steps. None if there are too few to tell."""
    pairs = [(k, float(v)) for k, v in zip(steps, values, strict=True) if v is not None]
    name = watched.name
    if len(pairs) < 3:
        return None
    steps, values = (np.array(one) for one in zip(*pairs, strict=True))
    bad = ~np.isfinite(values)
    if bad.any():
        return diverged(steps[bad.argmax()], f"{name} is too large to be calculated")
    first, last = float(values[0]), float(values[-1])
    worse = (values - first) * (1 if watched.low else -1)
    over = worse > (np.log10(GROWN) if watched.log else GROWN * abs(first) or np.inf)
    if over[-1]:
        at = int(np.flatnonzero(~over)[-1]) + 1
        now, before = (short(_plain(one, watched)) for one in (last, first))
        return diverged(steps[at], f"{name} is {now} at the end and was {before} at the start")
    whole = float(np.ptp(values))
    late = steps >= steps[-1] - LAST * (steps[-1] - steps[0])
    late[-3:] = True
    tail = values[late]
    part = float(np.ptp(tail)) / whole if whole else 0.0
    if watched.goal is not None and abs(last - watched.goal) <= watched.near:
        return _told(CONVERGED, f"{name} has come to {short(_plain(last, watched))}", last)
    if part <= STILL:
        if watched.goal is not None:
            return _stuck(steps, values, watched, whole)
        gained = _gained(first, last, watched)
        if gained < 0:
            now, before = (short(_plain(one, watched)) for one in (last, first))
            says = (
                f"{name} no longer changes and is worse than at the start: {now}, before {before}"
            )
            return _told(PLATEAU, says, gained)
        if gained < GAINED:
            says = (
                f"{name} no longer changes and is only {percent(gained)} better than at the start"
            )
            return _told(PLATEAU, says, gained)
        says = f"{name} has moved by {percent(part)} of its range over the last fifth of the steps"
        return _told(CONVERGED, says, part)
    turns = np.diff(tail)
    turns = np.sign(turns[turns != 0])
    swings = int((turns[1:] != turns[:-1]).sum())
    change = float(tail[-1] - tail[0])
    often = len(turns) >= 4 and swings >= 0.6 * (len(turns) - 1)
    if (often and abs(change) < np.ptp(tail) / 2) or abs(change) <= STILL * whole:
        low, high = (short(_plain(one, watched)) for one in (tail.min(), tail.max()))
        says = f"{name} goes up and down between {low} and {high} over the last fifth of the steps"
        return _told(OSCILLATING, says, float(np.ptp(tail)))
    way, change = "fallen" if change < 0 else "risen", abs(change) / whole
    says = f"{name} has {way} by {percent(change)} of its range over the last fifth of the steps"
    return _told(MOVING, says, change)


def _plain(value, watched) -> float:
    return 10.0**value if watched.log else value


def _stuck(steps, values, watched, whole) -> dict:
    """A search that stands still away from the best value, which is known."""
    last = values[-1]
    away = np.flatnonzero(np.abs(values - last) > STILL * whole)
    since = int(steps[away[-1] + 1]) if len(away) else int(steps[0])
    now = short(_plain(last, watched))
    best = f"{watched.best}" if watched.best else f"{watched.goal:g} is possible"
    says = f"{watched.name} has not improved since step {since}: {now}, and {best}"
    return _told(PLATEAU, says, _plain(last, watched))


def _gained(first, last, watched) -> float:
    """How much better the last value is, as a part of the first one."""
    if watched.log:
        return 1 - 10 ** (last - first) if watched.low else 10 ** (last - first) - 1
    better = first - last if watched.low else last - first
    return better / max(abs(first), 1e-12)


def diverged(step, says: str, by="at") -> dict:
    return _told(DIVERGED, says, None) | {"step": int(step), "title": f"Diverged {by} step {step}"}


def stopped(why: Diverged, last: int) -> dict:
    """The outcome of a run that could not go on. `last` is the last step that is shown."""
    size = f"is {short(why.value)}" if np.isfinite(why.value) else "is too large to be calculated"
    if why.step is None:
        return diverged(last, f"{why.what} {size}", "after")
    return diverged(why.step, f"{why.what} {size}")


def spread(points) -> float:
    """How far some points are from their mean, on average (root mean square)."""
    points = np.asarray(points, dtype=float).reshape(len(points), -1)
    return float(np.sqrt(((points - points.mean(axis=0)) ** 2).sum(axis=1).mean()))


def collapsed(first, last, what: str) -> dict | None:
    """Whether many points have become one: the spread at the start and at the end."""
    before, now = spread(first), spread(last)
    if len(last) < 2 or now > NARROW * before:
        return None
    return _told(
        COLLAPSED,
        f"all {len(last)} {what} are the same: spread {short(now)}, {short(before)} at the start",
        now,
    )


# ---- Limits of the theory


def limit(text: str, most: float, name: str, value: float, why: str, lead="Stable for") -> dict:
    """`text` is the formula of the largest value that is allowed, `value` the one of this run."""
    formula = text if text.endswith(f"< {most:g}") else f"{text} = {short(most)}"
    says = f"{lead} {formula}, here {name} = {short(value)}."
    return {
        "says": says,
        "why": why,
        "most": float(most),
        "value": float(value),
        "inside": bool(value < most),
    }


def stable_rate(hessian) -> float:
    """Gradient descent on a quadratic cost converges for rates below 2/λ_max."""
    top = float(np.linalg.eigvalsh(np.atleast_2d(hessian))[-1])
    return 2 / top if top > 0 else np.inf


def stable_leapfrog(hessian) -> float:
    """The leapfrog step is stable below 2/ω_max. ω_max² is the largest curvature of the energy."""
    top = float(np.linalg.eigvalsh(np.atleast_2d(hessian))[-1])
    return 2 / np.sqrt(top) if top > 0 else np.inf


def radius(matrix) -> float:
    """The spectral radius: x ← A x dies out if it is below 1 and grows if it is above."""
    return float(np.abs(np.linalg.eigvals(matrix)).max())


# ---- Words


TITLES = {
    CONVERGED: "Converged",
    MOVING: "Still moving",
    OSCILLATING: "Oscillating",
    PLATEAU: "Stuck",
    COLLAPSED: "Collapsed",
}


def _told(kind: str, says: str, value) -> dict:
    """`title` and `says` are for the page, `value` is the number that shows it."""
    title = TITLES.get(kind, "")
    value = None if value is None else float(value)
    return {"kind": kind, "title": title, "says": says, "value": value, "step": None}


def percent(part: float) -> str:
    return f"{100 * part:.2g} %" if part < 0.1 else f"{100 * part:.0f} %"


def short(value: float) -> str:
    text = f"{value:.3g}"
    if "e" in text:
        digits, power = text.split("e")
        text = (
            f"{digits}·10{''.join('⁻⁰¹²³⁴⁵⁶⁷⁸⁹'['-0123456789'.index(c)] for c in str(int(power)))}"
        )
    return text.replace("-", "−")
