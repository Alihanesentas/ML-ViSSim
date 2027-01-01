"""The labs: many methods that share one page."""

from dataclasses import asdict, dataclass
from types import SimpleNamespace

from flask import Blueprint, Response, jsonify

from api import requests as read
from core.errors import InvalidInput
from core.kept import Kept
from labs import LABS
from labs.endings import ending, until
from labs.lab import Choice, Dial, Lab, pack
from services.data.given import given_in
from services.data.table import number_columns

MOST_ADDED = 60
MOST_ROWS = 3000
KEPT_RUNS = 24  # the largest ones have 2 MB


def create_labs_api() -> Blueprint:
    api = Blueprint("labs", __name__)
    runs: Kept[Run] = Kept(KEPT_RUNS, "run")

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
                        "settings": [_told(one) for one in method.settings],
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
        lab, body = _lab(name), read.json_body()
        method = read.one_of(body, "method", next(iter(lab.methods)), lab.methods)
        chosen = {
            one.name: _value(body, one) for one in (*lab.settings, *lab.methods[method].settings)
        }
        own = given_in(body)
        if own and not lab.own:
            raise InvalidInput(f"{lab.title} has no use for a table")
        last, added, table = read.flag(body, "last", False), _added(body, lab), _table(body, lab)

        def make(_plan) -> Run:
            settings = SimpleNamespace(added=added, table=table, given=own, **chosen)
            frames, broke = until(lab.methods[method].run(settings))
            more = {"outcome": ending(name, method, settings, frames, broke)}
            return Run(*(jsonify(pack(some, lab) | more).data for some in (frames, frames[-1:])))

        content = body["table"] if table else None
        run = runs.begin((name, method, chosen, added, content, own), make)
        return Response(run.end if last else run.whole, mimetype="application/json")

    return api


@dataclass(frozen=True)
class Run:
    """The answers about one run: all frames, and only the last one."""

    whole: bytes
    end: bytes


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
