"""What the lab asks about a whole table: ready models, groups, odd rows, and a formula."""

from flask import Blueprint, jsonify

from api import requests as read
from api.playground_routes import _given, _given_parts
from services.playground import methods
from services.playground.ready_models import READY


def _measured(body: dict):
    """The rows to learn from, and those that say how good a method is: for validation, if any."""
    seen, valid, new = _given_parts(body)
    return seen, valid or new


def create_table_api() -> Blueprint:
    api = Blueprint("table", __name__)

    @api.post("/ready_rows")
    def ready_rows():
        """A ready model on all columns, with the sum behind its answer at one place."""
        body = read.json_body()
        seen, new = _measured(body)
        at = read.table(body, "held")
        held = {name: read.number(at, name, 0, -1e13, 1e13) for name in seen.columns}
        return jsonify(methods.ready(read.one_of(body, "kind", "tree", READY), seen, new, held))

    @api.post("/odd_rows")
    def odd_rows():
        """How little each row belongs to the others. It never sees y."""
        body = read.json_body()
        seen, _new = _given(body)
        return jsonify(methods.odd(read.one_of(body, "kind", "forest", methods.ODD), seen))

    @api.post("/table_groups")
    def table_groups():
        body = read.json_body()
        seen, _new = _given(body)
        kind = read.one_of(body, "kind", "means", methods.GROUPS)
        return jsonify(methods.groups(kind, seen, read.whole_number(body, "count", 3, 1, 12)))

    @api.post("/find_formula")
    def find_formula():
        """A formula for y, put together term by term."""
        seen, new = _measured(read.json_body())
        return jsonify(methods.formula(seen, new))

    return api
