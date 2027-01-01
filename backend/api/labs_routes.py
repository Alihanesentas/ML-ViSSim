"""The labs: many methods that share one page."""

from dataclasses import asdict, dataclass
from types import SimpleNamespace

from flask import Blueprint, Response, jsonify

from api import requests as read
from core.errors import InvalidInput
from core.kept import Kept
from labs import LABS
from labs.lab import Choice, Lab, numbers_of, pack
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
                "settings": [asdict(one) for one in lab.settings],
                "methods": [
                    {
                        "name": key,
                        "label": method.label,
                        "about": method.about,
                        "settings": [asdict(one) for one in method.settings],
                    }
                    for key, method in lab.methods.items()
                ],
                "examples": [asdict(one) for one in lab.examples],
            }
        )

    @api.post("/run_lab/<name>")
    def run_lab(name: str):
        """All frames of one method. `last` asks only for how it ends.

        The same settings always give the same frames. So whoever goes back to a method, or looks at
        all of them side by side, does not wait for it again."""
        body = read.json_body()
        lab, plan, run = _asked(name, body)
        last = read.flag(body, "last", False)

        def make(_plan) -> Run:
            frames = list(run())
            numbers.begin(plan, lambda _plan: jsonify(numbers_of(frames)).data)
            return Run(*(jsonify(pack(some, lab)).data for some in (frames, frames[-1:])))

        found = runs.begin(plan, make)
        return Response(found.end if last else found.whole, mimetype="application/json")

    @api.post("/lab_numbers/<name>")
    def lab_numbers(name: str):
        """What the charts of a run draw, without its pictures: for whoever compares many runs.

        A run that the page has shown already is not calculated again."""
        _, plan, run = _asked(name, read.json_body())
        found = numbers.begin(plan, lambda _plan: jsonify(numbers_of(list(run()))).data)
        return Response(found, mimetype="application/json")

    return api


@dataclass(frozen=True)
class Run:
    """The answers about one run: all frames, and only the last one."""

    whole: bytes
    end: bytes


def _asked(name: str, body: dict) -> tuple:
    """The lab, everything that the run depends on, and a function that gives its frames."""
    lab = _lab(name)
    method = read.one_of(body, "method", next(iter(lab.methods)), lab.methods)
    chosen = {one.name: _value(body, one) for one in (*lab.settings, *lab.methods[method].settings)}
    own = given_in(body)
    if own and not lab.own:
        raise InvalidInput(f"{lab.title} has no use for a table")
    added, table = _added(body, lab), _table(body, lab)
    settings = SimpleNamespace(added=added, table=table, given=own, **chosen)
    plan = (name, method, chosen, added, body["table"] if table else None, own)
    return lab, plan, lambda: lab.methods[method].run(settings)


def _lab(name: str) -> Lab:
    if name not in LABS:
        raise InvalidInput(f"The lab must be one of {', '.join(LABS)}")
    return LABS[name]


def _value(body: dict, one):
    if isinstance(one, Choice):
        return read.one_of(body, one.name, next(iter(one.options)), one.options)
    if one.whole:
        return read.whole_number(body, one.name, one.value, one.low, one.high)
    return read.number(body, one.name, one.value, one.low, one.high)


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
