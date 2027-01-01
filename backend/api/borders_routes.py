"""Borders between two classes: every step of one method, and only the end for comparing."""

from flask import Blueprint, jsonify

from api import requests as read
from core.errors import InvalidInput
from services.borders.border_service import KINDS, Classes, Mix, judge, learn, make_classes
from services.borders.border_steps import KERNELS, METHODS, Learner
from services.data.given import given_in

MOST_ADDED = 200
FAR = 5.0  # added points lie between -FAR and FAR


def create_borders_api() -> Blueprint:
    api = Blueprint("borders", __name__)

    @api.get("/border_choices")
    def border_choices():
        def named(table):
            return [{"name": name, "label": label} for name, label in table.items()]

        return jsonify(
            {
                "kind": named(KINDS),
                "kernel": named(KERNELS),
                "method": named({name: label for name, (label, _) in METHODS.items()}),
            }
        )

    @api.post("/learn_border")
    def learn_border():
        """One method with its steps, each with its scores for the points and the plane."""
        body = read.json_body()
        return jsonify(learn(_classes(body), _learner(body)))

    @api.post("/judge_border")
    def judge_border():
        """Only how one method ends. The page asks for one after the other."""
        body = read.json_body()
        return jsonify(judge(_classes(body), _learner(body)))

    return api


def _classes(body: dict) -> Classes:
    return make_classes(
        Mix(
            kind=read.one_of(body, "kind", "moons", KINDS),
            rows=read.whole_number(body, "rows", 200, 10, 400),
            noise=read.number(body, "noise", 0.2, 0, 1),
            wrong=read.number(body, "wrong", 0, 0, 0.5),
            seed=read.whole_number(body, "data_seed", 0, 0, 2**31 - 1),
            apart=read.number(body, "apart", 0.3, 0, 0.8),
            added=_added(body),
            given=given_in(body),
        )
    )


def _learner(body: dict) -> Learner:
    return Learner(
        method=read.one_of(body, "method", "tree", METHODS),
        seed=read.whole_number(body, "seed", 0, 0, 2**31 - 1),
        rounds=read.whole_number(body, "rounds", 20, 1, 50),
        kernel=read.one_of(body, "kernel", "round", KERNELS),
        cost=read.number(body, "cost", 1, 0.001, 1000),
        narrow=read.number(body, "narrow", 1, 0.01, 100),
        degree=read.whole_number(body, "degree", 3, 2, 6),
        neighbours=read.whole_number(body, "neighbours", 5, 1, 100),
        depth=read.whole_number(body, "depth", 4, 1, 12),
        least=read.whole_number(body, "least", 1, 1, 50),
        trees=read.whole_number(body, "trees", 50, 1, 200),
        axes=read.whole_number(body, "axes", 1, 1, 2),
        rate=read.number(body, "rate", 0.3, 0.01, 1),
    )


def _added(body: dict) -> tuple[tuple[float, float, int], ...]:
    """Points of a person: [x, y, class]."""
    value = body.get("added", [])
    if not isinstance(value, list) or len(value) > MOST_ADDED:
        raise InvalidInput(f"added must be a list of at most {MOST_ADDED} points")
    added = []
    for one in value:
        if not isinstance(one, list) or len(one) != 3 or one[2] not in (0, 1):
            raise InvalidInput("Every added point must be a place and its class, 0 or 1")
        place = read.point({"added": one[:2]}, "added")
        if abs(place).max() > FAR:
            raise InvalidInput(f"added must lie between {-FAR:g} and {FAR:g}")
        added.append((*place.tolist(), int(one[2])))
    return tuple(added)
