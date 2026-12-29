"""The labs: many methods that share one page."""

from dataclasses import asdict
from types import SimpleNamespace

from flask import Blueprint, jsonify

from api import requests as read
from core.errors import InvalidInput
from labs import LABS
from labs.lab import Choice, Lab, pack
from services.data.table import number_columns

MOST_ADDED = 60
MOST_ROWS = 3000


def create_labs_api() -> Blueprint:
    api = Blueprint("labs", __name__)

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
        """All frames of one method. `last` asks only for how it ends."""
        lab, body = _lab(name), read.json_body()
        method = lab.methods[read.one_of(body, "method", next(iter(lab.methods)), lab.methods)]
        settings = SimpleNamespace(added=_added(body, lab), table=_table(body, lab))
        for one in (*lab.settings, *method.settings):
            setattr(settings, one.name, _value(body, one))
        frames = list(method.run(settings))
        if read.flag(body, "last", False):
            frames = frames[-1:]
        return jsonify(pack(frames, lab))

    return api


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
