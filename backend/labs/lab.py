"""What every lab is made of: methods that yield pictures, and settings with their limits.

A method is a generator. It gets its settings and yields a Frame for every step it wants to show. The page
draws the layers of a frame and knows nothing about the method, so a new method needs no new page.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from core.told import packed

SQUARE = (-2.0, -2.0, 2.0, 2.0)


@dataclass(frozen=True)
class Dial:
    """A number that can be set. The slider goes from `low` to `high`. What can be typed in goes from
    `least` to `most`, so that a method can also be run where it fails."""

    name: str
    label: str
    value: float
    low: float
    high: float
    whole: bool = False
    fine: bool = False  # small values get more room on the slider
    least: float | None = None
    most: float | None = None
    why: str = ""  # why not further than that

    @property
    def ends(self) -> tuple[float, float]:
        """The smallest and the largest value that is taken."""
        return (
            self.low if self.least is None else self.least,
            self.high if self.most is None else self.most,
        )

    @property
    def reason(self) -> str:
        """Why no value beyond the ends is taken."""
        if self.why:
            return self.why
        if self.name.endswith("seed"):
            return "other seeds would only be other random numbers"
        if self.whole:
            return "more would take too long or has no meaning here"
        return "the picture is only tested up to there"


@dataclass(frozen=True)
class Choice:
    """One of several names. The first one is usual."""

    name: str
    label: str
    options: dict[str, str]


@dataclass(frozen=True)
class Method:
    label: str
    about: str
    run: Callable[[SimpleNamespace], Iterator["Frame"]]
    settings: tuple[Dial | Choice, ...] = ()
    asks: str = ""  # what a place of the picture can be asked for, if its frames can be asked


@dataclass(frozen=True)
class Example:
    label: str
    text: str
    method: str
    settings: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Lab:
    title: str
    about: str
    methods: dict[str, Method]
    settings: tuple[Dial | Choice, ...]  # of the data, the same for all methods
    examples: tuple[Example, ...]
    clicks: str = ""  # what a click into the picture adds, if it adds something
    draws: tuple[float, float] | None = (
        None  # how low and high a curve may be drawn, if it takes one
    )
    table: str = ""  # what a table of one's own has to hold, if the lab takes one
    own: bool = False  # whether it can take the data from the desk of the playground
    equal: bool = True  # whether both directions of the picture have the same scale
    rules: bool = True  # whether numbers stand at its edges


@dataclass
class Asked:
    """How the value at a place of the picture is calculated, or why an object is where it is."""

    what: str  # "Point 12", or "x = 0.35"
    at: tuple[float, float]  # the place it is about, such as that of the nearest point
    math: list[dict]  # its equations: core/told.py
    layers: list[dict] = field(default_factory=list)  # what decides there, drawn over the frame


@dataclass
class Frame:
    step: int
    say: str
    layers: list[dict]  # from the lowest to the highest
    scores: list[tuple[str, str]]  # the large numbers: [value, what it is]
    # One chart for every name: a value, or several lines that share a unit.
    marks: dict[str, float | None | dict[str, float]]
    facts: dict[str, str] = field(default_factory=dict)
    box: tuple[float, float, float, float] = SQUARE  # left, bottom, right, top
    math: list[dict] = field(default_factory=list)  # the equations of the step: core/told.py
    # The same for a place that somebody chooses. It is asked long after the method has gone on, so it
    # holds the numbers of its own step: a `partial` of a function, and copies of what is changed in place.
    ask: Callable[[float, float], Asked] | None = None
    # How the run stands, if the method knows it: core/outcome.py
    ending: dict | None = field(default=None, kw_only=True)


def dots(places, color=0, **more) -> dict:
    """Points. `color` is a number of the palette, a name, or one number for each point."""
    return {"kind": "dots", "at": _short(places), "color": _plain(color), **_all(more)}


def lines(paths, color="ink", **more) -> dict:
    """Any number of paths. More: width, alpha, dash."""
    paths = [_short(path) for path in paths]
    return {"kind": "lines", "paths": paths, "color": _plain(color), **_all(more)}


def curve(x, y, color="ink", **more) -> dict:
    return lines([np.column_stack([x, y])], color, **more)


def within(x, paths, low, high) -> list:
    """The parts of some curves over `x` that lie between two heights, for `lines`."""
    parts = []
    for path in paths:
        fits = (path > low) & (path < high)
        cuts = np.flatnonzero(np.diff(fits.astype(int))) + 1
        for some in np.split(np.arange(len(x)), cuts):
            if fits[some[0]]:
                parts.append(np.column_stack([x[some], path[some]]))
    return parts


def band(x, low, high, color=0, **more) -> dict:
    x, low, high = _short(x), _short(low), _short(high)
    return {"kind": "band", "x": x, "low": low, "high": high, "color": color, **more}


def cells(values, box, **more) -> dict:
    """A table as colours, its first row on top. The values go from -1 to 1."""
    values = np.asarray(values)
    rows, columns = values.shape
    flat = _short(np.clip(values, -1, 1).ravel())
    return {"kind": "cells", "rows": rows, "columns": columns, "values": flat, "box": box, **more}


def words(places, texts, **more) -> dict:
    return {"kind": "words", "at": _short(places), "texts": list(texts), **_all(more)}


def of_desk(settings):
    """The data that the lab gives this page: services/data/given.py. None if it stands alone."""
    return getattr(settings, "given", None)


def shown(count: int, most: int = 80) -> set[int]:
    """Which of the steps 0 to `count` are shown: the first ones all, later ones with growing gaps."""
    if count <= most:
        return set(range(count + 1))
    return {0, *(int(k) for k in np.unique(np.geomspace(1, count, most).round()))}


def percent(part: float) -> str:
    return f"{100 * part:.1f} %"


def number(value: float) -> str:
    """Three digits that are easy to read."""
    return f"{0 if abs(value) < 1e-9 else value:.3g}".replace("-", "−")


def pack(frames: list[Frame], lab: Lab) -> dict:
    """The answer for the page. A layer that several frames share is sent once."""
    layers, places, told = [], {}, []
    for frame in frames:
        for layer in frame.layers:
            if id(layer) not in places:
                places[id(layer)] = len(layers)
                layers.append(layer)
        told.append(
            {
                "step": frame.step,
                "say": frame.say,
                "layers": [places[id(layer)] for layer in frame.layers],
                "scores": frame.scores,
                "marks": {name: _marks(value) for name, value in frame.marks.items()},
                "facts": list(frame.facts.items()),
                "box": frame.box,
                "math": packed(frame.math),
            }
            | ({"asks": True} if frame.ask else {})
        )
    return {"frames": told, "layers": layers, "equal": lab.equal, "rules": lab.rules}


def answered(asked: Asked) -> dict:
    """What the page gets about a place."""
    at = _short(asked.at)
    return {"what": asked.what, "at": at, "layers": asked.layers, "math": packed(asked.math)}


def nearest(places, x, y) -> int:
    """Which of some places somebody means who points at (x, y)."""
    return int(((np.asarray(places, float)[:, :2] - (x, y)) ** 2).sum(axis=1).argmin())


def numbers_of(frames: list[Frame], broke: Exception | None = None) -> dict:
    """The numbers that the charts of a run draw, as `pack` has them, and nothing else.

    None says that the run has no number there any more, as after it has diverged: `broke` is what
    ended it before its last step. What a method does not measure at a step is missing in its marks.
    """
    told = [
        {"step": one.step, "marks": {name: _marks(value) for name, value in one.marks.items()}}
        for one in frames
    ]
    if broke:
        told.append({"step": told[-1]["step"] + 1, "marks": _nothing(told[-1]["marks"])})
    return {"frames": told}


def _nothing(marks):
    """The same charts and lines without a number."""
    return {name: _nothing(one) for name, one in marks.items()} if isinstance(marks, dict) else None


def _marks(value):
    if isinstance(value, dict):
        return {name: _marks(one) for name, one in value.items()}
    return None if value is None or not np.isfinite(value) else float(value)


def _short(values) -> list:
    return np.asarray(values, dtype=float).round(4).tolist()


def _plain(value):
    return value.tolist() if isinstance(value, np.ndarray) else value


def _all(more: dict) -> dict:
    return {name: _plain(value) for name, value in more.items()}
