"""The pages on the data of the desk: what they learn is in those data, not in their own."""

import json
import re
from base64 import b64decode
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from app import WEB_CLIENT
from core.errors import InvalidInput
from labs import LABS
from services.data.given import given_in


def own(names, rows, target="", y=None):
    table = np.asarray(rows, float).reshape(len(rows), -1)
    return {"names": names, "rows": table.tolist(), "target": target, "y": [*map(float, y or ())]}


N = 120
RNG = np.random.default_rng(0)
AT = np.sort(RNG.uniform(10, 50, N))
TIME = np.arange(N) * 0.1
SWING = 40 * np.exp(-0.2 * TIME) * np.cos(2 * TIME)
CLOUD = np.vstack(
    [RNG.normal([100, 5], [2, 0.1], (60, 2)), RNG.normal([130, 7], [2, 0.1], (60, 2))]
)
SIDES = [0] * 60 + [1] * 60
DATA = {
    "curve": own(["temperature"], AT, "yield", (3 * np.sin(AT / 6) + 20).tolist()),
    "plane": own(["a", "b"], CLOUD),
    "classes": own(["a", "b"], CLOUD, "sick", SIDES),
    "many": own([f"x{i}" for i in range(5)], RNG.normal(size=(N, 5)), "y", AT.tolist()),
    "series": own(["sales"], 50 + TIME + 5 * np.sin(TIME)),
    "motion": own(["t", "x", "v"], np.column_stack([TIME, SWING, np.gradient(SWING, TIME)])),
}
NEEDS = {
    "curves": "curve",
    "twice": "curve",
    "formula": "curve",
    "forecast": "series",
    "law": "motion",
    "nearness": "plane",
    "dimensions": "many",
    "unusual": "plane",
    "making": "plane",
    "asking": "classes",
    "flow": "classes",
}


def test_the_labs_that_can_take_data_are_those_that_say_so():
    assert {name for name, lab in LABS.items() if lab.own} == set(NEEDS)


@pytest.mark.parametrize("name", NEEDS)
def test_a_lab_answers_other_data_with_something_else(post, name):
    """The same settings on two tables: the answer comes from the table, or it would be the same."""
    first = DATA[NEEDS[name]]
    rows, y = np.array(first["rows"]), np.array(first["y"])
    bent = rows.copy()
    bent[:, -1] = bent[:, -1] + 0.4 * np.ptp(bent[:, -1]) * np.sin(7 * np.arange(len(rows)))
    other = first | {"rows": bent.tolist()}
    if NEEDS[name] == "curve":
        other = first | {"y": (y[::-1] ** 2).tolist()}
    answers = [
        json.dumps(post(f"/run_lab/{name}", given=one), sort_keys=True) for one in (first, other)
    ]
    assert answers[0] != answers[1]


@pytest.mark.parametrize("name", NEEDS)
def test_a_lab_says_what_it_needs(client, name):
    wrong = {"curve": "plane", "classes": "plane"}.get(NEEDS[name], "curve")
    if NEEDS[name] in ("many", "series"):
        pytest.skip("one column is enough for it, or the page asks for more by itself")
    answer = client.post(f"/run_lab/{name}", json={"given": DATA[wrong]})
    assert answer.status_code == 400 and "needs" in answer.get_json()["error"]


def test_clusters_are_found_in_the_rows(post):
    """The two clouds are far apart, so the two groups are the two clouds."""
    answer = post("/find_groups", given=DATA["plane"], method="means", groups=2)
    points = np.array(answer["points"])
    assert len(points) == N and np.corrcoef(points[:, 0], CLOUD[:, 0])[0, 1] > 0.999999
    labels = np.frombuffer(b64decode(answer["labels"]), np.uint8).reshape(-1, N)[-1]
    assert len(set(labels[:60].tolist())) == 1 and len(set(labels[60:].tolist())) == 1
    assert labels[0] != labels[-1]


def test_a_border_is_learned_from_the_classes(post):
    answer = post("/learn_border", given=DATA["classes"])
    points = np.array(answer["points"])
    assert len(points) == N and np.corrcoef(points[:, 0], CLOUD[:, 0])[0, 1] > 0.999999


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({"rows": [[1, 2]] * 3}, "5 to 3000 rows"),
        ({"rows": [[1, 2]] * 9}, "same value in every row"),
        ({"rows": [[1, float("nan")]] * 9}, "has to be a number"),
        ({"rows": [[1]] * 9}, "one number for each"),
        ({"y": [0] * 7}, "one y for every row"),
        ({"rows": "no"}, "one number for each"),
    ],
)
def test_wrong_data_are_refused(change, says):
    with pytest.raises(InvalidInput, match=says):
        given_in({"given": DATA["plane"] | change}).plane()


def test_no_data_are_no_data():
    assert given_in({}) is None


def test_every_column_fills_the_field_and_the_rows_keep_their_order():
    plane = given_in({"given": DATA["plane"]}).plane()
    assert np.allclose(plane.min(axis=0), -1.5) and np.allclose(plane.max(axis=0), 1.5)
    assert (np.argsort(plane[:, 0]) == np.argsort(CLOUD[:, 0])).all()


def test_rows_kept_back_hold_both_classes():
    given = given_in({"given": DATA["classes"]})
    held = given.held(0)
    assert held.sum() == 30 and set(given.answer[held]) == {0, 1}
    assert (held == given.held(0)).all()


def sorted_table(rows=1200):
    """Three groups below each other: whoever takes the first rows sees only one."""
    rng, side = np.random.default_rng(1), np.arange(rows) * 3 // rows
    x = np.array([[0, 0], [5, 0], [0, 5]])[side] + rng.normal(0, 0.3, (rows, 2))
    return {"names": ["u", "v"], "rows": x.tolist(), "target": "y", "y": (side > 0).tolist()}


@pytest.mark.parametrize("lab", ["nearness", "dimensions", "unusual", "flow"])
def test_a_sorted_table_is_used_from_its_first_to_its_last_row(lab):
    own = given_in({"given": sorted_table()})
    module = import_module(f"labs.{lab}")
    if lab == "flow":
        x = module.of_table(own, 0)[0]
    else:
        usual = {one.name: getattr(one, "value", None) for one in LABS[lab].settings}
        found = (module._cloud if lab == "nearness" else module.make)(
            SimpleNamespace(**usual, given=own, added=[], table=None)
        )
        x = np.asarray(found[0])
    assert len(x) == module.MOST_GIVEN
    # Every one of the three groups is there with about a third of the rows.
    left, low = x[:, 0] < x[:, 0].mean(), x[:, 1] < x[:, 1].mean()
    for share in (np.mean(~left), np.mean(~low), np.mean(left & low)):
        assert 0.25 < share < 0.42


def test_the_page_says_how_many_rows_are_used():
    """The numbers in uses.js are those of the backend."""
    told = (WEB_CLIENT / "js/screens/uses.js").read_text("utf-8")
    limits = dict(re.findall(r"(\w+): (\d+)", re.search(r"const LIMITS = \{(.*?)\}", told)[1]))
    modules = {name: f"labs.{name}" for name in limits} | {"clusters": "api.clusters_routes"}
    assert {name: import_module(at).MOST_GIVEN for name, at in modules.items()} == {
        name: int(most) for name, most in limits.items()
    }


def test_noise_moves_the_points_of_blobs_too(client):
    def last(**settings):
        return client.post("/run_lab/nearness", json={"last": True, **settings}).json

    assert last(kind="blobs", noise=0.08) != last(kind="blobs", noise=0.2)
