"""What holds for every method of every lab."""

import pytest

from app import create_app
from labs import LABS
from labs.lab import Choice, Dial, shown

ALL = [(lab, method) for lab, one in LABS.items() for method in one.methods]
KINDS = {"dots", "lines", "band", "cells", "words"}


@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


def run(client, lab, **body):
    answer = client.post(f"/run_lab/{lab}", json=body)
    assert answer.status_code == 200, answer.get_json()
    return answer


@pytest.mark.parametrize(("lab", "method"), ALL)
def test_a_method_shows_steps_that_can_be_drawn(client, lab, method):
    answer = run(client, lab, method=method)
    result = answer.get_json()
    frames, layers = result["frames"], result["layers"]
    steps = [frame["step"] for frame in frames]
    assert 2 <= len(frames) <= 130 and steps == sorted(set(steps))
    assert len(answer.data) < 3_000_000
    for frame in frames:
        left, bottom, right, top = frame["box"]
        assert left < right and bottom < top
        assert frame["say"].endswith((".", "?")) and len(frame["scores"]) == 2
        assert frame["layers"] and "nan" not in str(frame["scores"] + frame["facts"])
    for layer in layers:
        assert layer["kind"] in KINDS
        count = len(layer.get("at", layer.get("paths", [])))
        for name in ("color", "shade", "tone", "size", "alpha", "width", "texts"):
            if isinstance(layer.get(name), list):
                assert len(layer[name]) == count
        if layer["kind"] == "cells":
            assert len(layer["values"]) == layer["rows"] * layer["columns"]
    # The same settings give the same numbers, also for a backend that has kept nothing yet.
    assert run(create_app().test_client(), lab, method=method).data == answer.data
    end = run(client, lab, method=method, last=True).get_json()["frames"]
    assert len(end) == 1 and end[0]["scores"] == frames[-1]["scores"]


@pytest.mark.parametrize("lab", LABS)
def test_the_numbers_alone_are_those_of_the_run(lab):
    """Asked for before and after the run itself, which leaves them behind."""
    method = next(iter(LABS[lab].methods))
    for first in (True, False):
        client = create_app().test_client()
        whole = None if first else run(client, lab, method=method).get_json()
        answer = client.post(f"/lab_numbers/{lab}", json={"method": method})
        assert answer.status_code == 200 and len(answer.data) < 100_000
        whole = whole or run(client, lab, method=method).get_json()
        kept = [{"step": one["step"], "marks": one["marks"]} for one in whole["frames"]]
        assert answer.get_json()["frames"] == kept


@pytest.mark.parametrize(("lab", "method"), ALL)
@pytest.mark.parametrize("side", ["low", "high"])
def test_the_ends_of_all_sliders_work(client, lab, method, side):
    """Both ends for the method, with few points so that it is quick."""
    dials = [one for one in LABS[lab].methods[method].settings if isinstance(one, Dial)]
    ends = {one.name: getattr(one, side) for one in dials}
    few = [one for one in LABS[lab].settings if one.name == "rows"]
    ends |= {one.name: max(int(one.low), 12) for one in few}
    run(client, lab, method=method, **ends)


@pytest.mark.parametrize("lab", LABS)
def test_every_choice_works(client, lab):
    one = LABS[lab]
    for method, about in one.methods.items():
        for setting in (*one.settings, *about.settings):
            if isinstance(setting, Choice):
                for value in setting.options:
                    run(client, lab, method=method, last=True, **{setting.name: value})


@pytest.mark.parametrize("lab", LABS)
def test_a_lab_says_what_there_is_to_set(client, lab):
    told = client.get(f"/lab_choices/{lab}").get_json()
    assert [one["name"] for one in told["methods"]] == list(LABS[lab].methods)
    for example in told["examples"]:
        known = LABS[lab].methods[example["method"]].settings + LABS[lab].settings
        assert set(example["settings"]) <= {one.name for one in known}
        run(client, lab, method=example["method"], **example["settings"])
    names = [one["name"] for one in told["settings"]]
    for method in told["methods"]:
        own = names + [one["name"] for one in method["settings"]]
        assert len(own) == len(set(own))
        for one in method["settings"]:
            if "low" in one:
                assert one["low"] <= one["value"] <= one["high"]


def test_wrong_requests_are_refused(client):
    assert client.get("/lab_choices/nothing").status_code == 400
    for body in ({"method": "nothing"}, {"rows": 0.5}, {"added": [[9, 9]]}, {"rows": 0}):
        assert client.post("/run_lab/curves", json=body).status_code == 400
        assert client.post("/lab_numbers/curves", json=body).status_code == 400


def test_the_first_and_the_last_step_are_shown():
    assert shown(5) == {0, 1, 2, 3, 4, 5}
    assert {0, 1, 2, 5000} <= shown(5000) and len(shown(5000)) <= 81
