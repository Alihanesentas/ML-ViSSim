"""Finding groups: every step of one search, the same search from many starts, and scores."""

from flask import Blueprint, jsonify

from api import requests as read
from core.errors import InvalidInput
from services.clusters.cluster_scores import score_count, starts_for, try_many_starts
from services.clusters.cluster_service import (
    METHODS,
    MOST_GROUPS,
    ClusterService,
    Search,
    enough_points,
)
from services.clusters.cluster_steps import SHAPES, STARTS
from services.data.cluster_data import KINDS, Cloud, Recipe, make_cloud
from services.data.given import given_in, spread

MOST_ADDED = 200
MOST_GIVEN = 600  # rows of a table, as many as the page can make by itself
TRIES = 10  # starts for the scores of one number of groups
FAR = 5.0  # added points and starting centres lie between -FAR and FAR


def create_clusters_api() -> Blueprint:
    api = Blueprint("clusters", __name__)
    service = ClusterService()

    @api.get("/group_choices")
    def group_choices():
        def named(table):
            return [{"name": name, "label": label} for name, label in table.items()]

        return jsonify(
            {
                "kind": named(KINDS),
                "method": named(METHODS),
                "start": named(STARTS | {"own": "Set by hand"}),
                "shape": named(SHAPES),
            }
        )

    @api.post("/find_groups")
    def find_groups():
        """One search with all its steps."""
        body = read.json_body()
        return jsonify(service.find(_cloud(body), _search(body)))

    @api.post("/try_group_starts")
    def try_group_starts():
        """The same search from many starts: how often it gets stuck, and in what."""
        body = read.json_body()
        cloud, search = _cloud(body), _search(body)
        if search.method == "density":
            raise InvalidInput("DBSCAN has no starting point: it always finds the same clusters")
        enough_points(cloud.x, search.groups)
        count = starts_for(len(cloud.x), search.groups, search.method)
        return jsonify(
            try_many_starts(
                cloud.x, search.groups, search.method, search.shape, search.narrowest, count
            )
        )

    @api.post("/score_groups")
    def score_groups():
        """Inertia, silhouette and BIC for one number of groups. The page asks for one at a time."""
        body = read.json_body()
        cloud, search = _cloud(body), _search(body)
        enough_points(cloud.x, search.groups)
        return jsonify(score_count(cloud.x, search.groups, search.shape, search.narrowest, TRIES))

    return api


def _cloud(body: dict) -> Cloud:
    return make_cloud(
        Recipe(
            kind=read.one_of(body, "kind", "blobs", KINDS),
            rows=read.whole_number(body, "rows", 300, 10, 600),
            noise=read.number(body, "noise", 0.08, 0, 1),
            groups=read.whole_number(body, "blobs", 4, 1, MOST_GROUPS),
            spread=read.number(body, "spread", 0.2, 0.01, 1),
            uneven=read.number(body, "uneven", 0, 0, 1),
            unlike=read.number(body, "unlike", 0, 0, 1),
            stretch=read.number(body, "stretch", 1, 1, 20),
            strays=read.number(body, "strays", 0, 0, 0.5),
            seed=read.whole_number(body, "data_seed", 0, 0, 2**31 - 1),
            added=_places(body, "added", MOST_ADDED),
            given=_given(body),
        )
    )


def _given(body: dict) -> tuple:
    own = given_in(body)
    if not own:
        return ()
    some = own.plane()[spread(len(own.rows), MOST_GIVEN)]
    return tuple(map(tuple, some.round(4).tolist()))


def _search(body: dict) -> Search:
    return Search(
        method=read.one_of(body, "method", "means", METHODS),
        groups=read.whole_number(body, "groups", 4, 1, MOST_GROUPS),
        start=read.one_of(body, "start", "spread", [*STARTS, "own"]),
        seed=read.whole_number(body, "seed", 0, 0, 2**31 - 1),
        centres=_places(body, "centres", MOST_GROUPS),
        shape=read.one_of(body, "shape", "full", SHAPES),
        narrowest=read.number(body, "narrowest", 0.03, 0.001, 1),
        near=read.number(body, "near", 0.2, 0.001, 5),
        enough=read.whole_number(body, "enough", 5, 1, 100),
        most=read.whole_number(body, "most", 100, 1, 200),
        surface=read.flag(body, "surface", False),
    )


def _places(body: dict, key: str, most: int) -> tuple[tuple[float, float], ...]:
    value = body.get(key, [])
    if not isinstance(value, list) or len(value) > most:
        raise InvalidInput(f"{key} must be a list of at most {most} places")
    places = [read.point({key: place}, key) for place in value]
    if any(abs(place).max() > FAR for place in places):
        raise InvalidInput(f"{key} must lie between {-FAR:g} and {FAR:g}")
    return tuple(tuple(place.tolist()) for place in places)
