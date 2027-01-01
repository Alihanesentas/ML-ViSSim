"""The pages on the data of the desk: what they learn is in those data, not in their own."""

import json
from base64 import b64decode

import numpy as np
import pytest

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
    assert len(points) == N and (np.argsort(points[:, 0]) == np.argsort(CLOUD[:, 0])).all()
    labels = np.frombuffer(b64decode(answer["labels"]), np.uint8).reshape(-1, N)[-1]
    assert len(set(labels[:60].tolist())) == 1 and len(set(labels[60:].tolist())) == 1
    assert labels[0] != labels[-1]


def test_a_border_is_learned_from_the_classes(post):
    answer = post("/learn_border", given=DATA["classes"])
    points = np.array(answer["points"])
    assert len(points) == N and (np.argsort(points[:, 0]) == np.argsort(CLOUD[:, 0])).all()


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
