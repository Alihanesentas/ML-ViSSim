"""The labs: many methods that share one page."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from types import SimpleNamespace

from flask import Blueprint, Response, jsonify

from api import requests as read
from core.errors import InvalidInput
from core.kept import Kept
from labs import LABS
from labs.endings import ending, until
from labs.lab import Asked, Choice, Dial, Lab, answered, numbers_of, pack
from services.data.given import given_in
from services.data.table import number_columns

MOST_ADDED = 60
MOST_ROWS = 3000
KEPT_RUNS = 24  # the largest ones have 2 MB
KEPT_NUMBERS = 800  # of a few KB each: a sweep over one setting asks for about twenty runs


def create_labs_api() -> Blueprint:
    api = Blueprint("labs", __name__)
    runs: Kept[Run] = Kept(KEPT_RUNS, "run")
    numbers: Kept[bytes] = Kept(KEPT_NUMBERS, "run")

    @api.get("/lab_choices/<name>")
    def lab_choices(name: str):
        """What there is to set and to see in one lab."""
        lab = _lab(name)
        return jsonify(
            {
                "title": lab.title,
                "about": lab.about,
                "clicks": lab.clicks,
                "draws": lab.draws,
                "table": lab.table,
                "settings": [_told(one) for one in lab.settings],
                "methods": [
                    {
                        "name": key,
                        "label": method.label,
                        "about": method.about,
                        "asks": method.asks,
                        "settings": [_told(one) for one in method.settings],
                    }
                    for key, method in lab.methods.items()
                ],
                "examples": [asdict(one) for one in lab.examples],
            }
        )

    def run_of(name: str, body: dict) -> Run:
        """The same settings always give the same frames. So whoever goes back to a method, looks at
        all of them side by side, or asks for a place, does not wait for it again."""
        lab, method, settings, plan = _asked(name, body)

        def make(_plan) -> Run:
            frames, broke = until(lab.methods[method].run(settings))
            numbers.begin(plan, lambda _plan: jsonify(numbers_of(frames, broke)).data)
            more = {"outcome": ending(name, method, settings, frames, broke)}
            packed = (jsonify(pack(some, lab) | more).data for some in (frames, frames[-1:]))
            return Run(*packed, [frame.ask for frame in frames])

        return runs.begin(plan, make)

    @api.post("/run_lab/<name>")
    def run_lab(name: str):
        """All frames of one method. `last` asks only for how it ends."""
        body = read.json_body()
        last, run = read.flag(body, "last", False), run_of(name, body)
        return Response(run.end if last else run.whole, mimetype="application/json")

    @api.post("/lab_numbers/<name>")
    def lab_numbers(name: str):
        """What the charts of a run draw, without its pictures: for whoever compares many runs.

        A run that the page has shown already is not calculated again."""
        lab, method, settings, plan = _asked(name, read.json_body())

        def make(_plan) -> bytes:
            return jsonify(numbers_of(*until(lab.methods[method].run(settings)))).data

        return Response(numbers.begin(plan, make), mimetype="application/json")

    @api.post("/ask_lab/<name>")
    def ask_lab(name: str):
        """How the value at the place `at` is calculated in one `frame`, down to the rows."""
        body = read.json_body()
        run = run_of(name, body)
        ask = run.asks[read.whole_number(body, "frame", 0, 0, len(run.asks) - 1)]
        if not ask:
            raise InvalidInput("Nothing can be asked at this step")
        [place] = read.points({"at": [body.get("at")]}, "at", 1)
        return jsonify(answered(ask(*map(float, place))))

    return api


@dataclass(frozen=True)
class Run:
    """The answers about one run: all frames, only the last one, and whom to ask about a place."""

    whole: bytes
    end: bytes
    asks: list[Callable[[float, float], Asked] | None]  # for every frame


def _asked(name: str, body: dict) -> tuple:
    """The lab, its method, the settings of a run, and everything that the run depends on."""
    lab = _lab(name)
    method = read.one_of(body, "method", next(iter(lab.methods)), lab.methods)
    chosen = {one.name: _value(body, one) for one in (*lab.settings, *lab.methods[method].settings)}
    own = given_in(body)
    if own and not lab.own:
        raise InvalidInput(f"{lab.title} has no use for a table")
    added, table = _added(body, lab), _table(body, lab)
    settings = SimpleNamespace(added=added, table=table, given=own, **chosen)
    return (
        lab,
        method,
        settings,
        (name, method, chosen, added, body["table"] if table else None, own),
    )


def _lab(name: str) -> Lab:
    if name not in LABS:
        raise InvalidInput(f"The lab must be one of {', '.join(LABS)}")
    return LABS[name]


def _told(one: Dial | Choice) -> dict:
    """A setting for the page, with the values that can be typed in and why they end there."""
    if isinstance(one, Choice):
        return asdict(one)
    least, most = one.ends
    return asdict(one) | {"least": least, "most": most, "why": one.reason}


def _value(body: dict, one):
    if isinstance(one, Choice):
        return read.one_of(body, one.name, next(iter(one.options)), one.options)
    kind = read.whole_number if one.whole else read.number
    try:
        return kind(body, one.name, one.value, *one.ends)
    except InvalidInput as error:
        raise InvalidInput(f"{one.label}: {error}. {one.reason.capitalize()}.") from None


def _table(body: dict, lab: Lab):
    """The columns of a table of one's own, or nothing."""
    if not lab.table or not body.get("table"):
        return None
    return number_columns(read.text(body, "table"), MOST_ROWS)


def _added(body: dict, lab: Lab) -> list[list[float]]:
    if not lab.clicks or not body.get("added"):
        return []
    places = read.points(body, "added", MOST_ADDED)
    if abs(places).max() > 5:
        raise InvalidInput("added must lie between -5 and 5")
    return places.tolist()
