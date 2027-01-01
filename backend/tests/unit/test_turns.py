"""A page that asks for something else stops what it asked for before."""

import pytest

from core import turns


@pytest.fixture(autouse=True)
def forget():
    yield
    turns.begin(None)


def test_only_an_older_question_of_the_same_page_stops():
    turns.begin("one:5")
    turns.check()
    turns.begin("two:9")
    turns.check()
    turns.begin("one:4")
    with pytest.raises(turns.Outdated):
        turns.check()
    turns.begin("one:6")
    turns.check()


@pytest.mark.parametrize(
    "text", [None, "", "one", "one:", "one:x", ":3", "one:-2", "a" * 50 + ":1"]
)
def test_whoever_gives_no_number_is_never_stopped(text):
    turns.begin("one:7")
    turns.begin(text)
    turns.check()


def test_a_training_stops_when_the_page_asks_again(client):
    body = {"formula": "a + b*x", "loss": "(p - y)^2", "steps": 20}
    body["data"] = {"formula": "x", "rows": 30}
    body["walkers"] = [{"algorithm": "Adam", "settings": {}}]
    send = lambda n: client.post("/run_playground", json=body, headers={"X-Turn": f"p:{n}"})  # noqa: E731
    assert send(2).status_code == 200
    assert send(1).status_code == 409
    assert send(3).status_code == 200
    assert client.post("/run_playground", json=body).status_code == 200
