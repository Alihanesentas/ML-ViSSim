"""The examples that fail on purpose: what their texts say is what happens."""

from types import SimpleNamespace

import numpy as np
import pytest

from core.outcome import DIVERGED, PLATEAU, radius
from labs import LABS
from labs.endings import closed_loop, ending, moments, until
from labs.lab import Choice, Dial


def play(lab, label=None, method=None, **more):
    """The frames and the outcome of an example, or of a method with other settings."""
    one = LABS[lab]
    example = next((e for e in one.examples if e.label == label), None)
    method = method or example.method
    known = (*one.settings, *one.methods[method].settings)
    usual = {d.name: next(iter(d.options)) if isinstance(d, Choice) else d.value for d in known}
    given = (example.settings if example else {}) | more
    for dial in known:
        if isinstance(dial, Dial) and dial.name in given:
            least, most = dial.ends
            assert least <= given[dial.name] <= most
    settings = SimpleNamespace(added=[], table=None, given=None, **(usual | given))
    frames, broke = until(one.methods[method].run(settings))
    return frames, ending(lab, method, settings, frames, broke)


def marks(frames, chart, line=None):
    found = [one.marks[chart] for one in frames]
    return np.array([one[line] if line else one for one in found], dtype=float)


def test_boosting_above_two():
    frames, told = play("curves", "Learning rate above two")
    error = marks(frames, "distance", "to the points")
    assert told["kind"] == DIVERGED and (np.diff(error) > 0).all()
    assert (error[1:] / error[:-1]).max() <= 1.1 + 1e-9


def test_leapfrog_above_its_limit():
    frames, told = play("sampling", "Leapfrog step too large")
    assert frames[-1].scores[1][0] == "0.0 %" and told["limit"]["most"] == pytest.approx(0.4, 1e-3)
    frames, told = play("sampling", "Leapfrog step too large", size=0.35)
    assert told["limit"]["inside"] and float(frames[-1].scores[1][0][:-2]) > 66


def test_factors_that_overflow():
    frames, told = play("tables", "Learning rate too large")
    assert told["kind"] == DIVERGED and told["step"] == 24 and frames[-1].step == 23
    assert marks(frames, "error", "known entries (training)")[-1] < 0.3


def test_digits_with_steps_of_one():
    frames, _ = play("digits", "Learning rate a hundred times larger")
    assert marks(frames, "accuracy, in %", "test")[-1] < 15
    frames, _ = play("digits", method="straight", rate=1)
    assert marks(frames, "accuracy, in %", "test")[-1] > 90


def test_a_flow_that_gets_worse():
    frames, told = play("making", "Learning rate too high")
    likely = marks(frames, "log-likelihood", "training points")
    assert likely[-1] < likely[0] and told["kind"] == PLATEAU


def test_weight_decay_ends_at_guessing():
    frames, _ = play("ties", "Weight decay too strong")
    assert marks(frames, "loss")[-1] == pytest.approx(np.log(3), abs=0.01)


def test_word_vectors_with_large_steps():
    frames, _ = play("meaning", "Learning rate fifty times larger")
    usual, _ = play("meaning", method="skip")
    solved, all_ = (int(one[-1].scores[0][0].split(" of ")[0]) for one in (frames, usual))
    assert (solved, all_) == (9, 24)
    ends = [marks(one, "loss per example")[-1] for one in (frames, usual)]
    assert ends == pytest.approx([2.6, 1.5], abs=0.05)


def test_hopfield_finds_the_negative():
    frames, _ = play("patterns", "Three quarters of the pixels flipped")
    usual, _ = play("patterns", method="hopfield")
    assert frames[-1].scores[0][0] == "0.0 %" and usual[-1].scores[0][0] == "100.0 %"
    assert marks(frames, "energy")[-1] == marks(usual, "energy")[-1]


def test_a_policy_that_decides_too_early():
    frames, _ = play("bandits", "Learning rate too high")
    usual, _ = play("bandits", method="gradient")
    ends = [marks(one, "runs playing the best arm, in %")[-1] for one in (frames, usual)]
    assert ends[0] < 33 and ends[1] > 75


def test_one_mode_is_left():
    frames, _ = play("nearness", "Bandwidth too large")
    assert frames[-1].scores[0] == ("1", "clusters found")


def test_a_controller_that_sees_too_late():
    frames, told = play("balance", "LQR with a delay of 0.12 seconds")
    assert not told["limit"]["inside"] and radius(closed_loop(3, 0.1)) > 1
    assert float(frames[-1].scores[0][0].split()[0]) < 1
    assert radius(closed_loop(0, 0.1)) < 1


def test_a_swarm_without_damping():
    frames, told = play("swarms", "Inertia without damping")
    assert not told["limit"]["inside"] and radius(moments(1, 1.4962, 1.4962)) > 1
    speed = [
        float(one.facts["Velocity, median"]) for one in frames if "Velocity, median" in one.facts
    ]
    half = len(speed) // 2
    assert np.median(speed[half:]) > 2 * np.median(speed[:half])
    assert told["kind"] == PLATEAU


def test_a_filter_that_ignores_what_it_sees():
    frames, _ = play("tracking", "An overconfident filter")
    own, plain = (float(one[0]) for one in frames[-1].scores)
    assert own > 2 * plain


def test_values_that_never_settle():
    frames, told = play("world", "Learning rate above one")
    now, lines = marks(frames, "expected return", "now"), frames[-1].marks["expected return"]
    assert now[-1] < lines["random policy"] and not told["limit"]["inside"]
    assert told["limit"]["most"] == pytest.approx(2 / 1.95, rel=0.02)


def test_a_recurrent_network_that_learns_nothing():
    frames, _ = play("memory", "Learning rate fifty times larger")
    end = frames[-1].marks["error"]
    assert end["training"] > end["always answering 0"]
    frames, _ = play("memory", method="lstm", rate=1)
    assert frames[-1].marks["error"]["training"] < 0.05


def test_no_term_is_left():
    frames, _ = play("law", "Threshold above every coefficient")
    assert frames[-1].scores[0] == ("0 of 3", "correct terms, and 0 wrong")


def test_a_network_without_paths():
    frames, _ = play("pruning", "One weight in a thousand")
    assert float(frames[-1].scores[0][0][:-2]) < 12


BEYOND = [
    (lab, method, dial.name, value)
    for lab, one in LABS.items()
    for m, (method, about) in enumerate(one.methods.items())
    for dial in (*about.settings, *(one.settings if m == 0 else ()))
    if isinstance(dial, Dial)
    for value, end in zip(dial.ends, (dial.low, dial.high), strict=True)
    if value != end
]


@pytest.mark.parametrize(("lab", "method", "name", "value"), BEYOND)
def test_what_can_be_typed_in_gives_an_answer_with_numbers_only(client, lab, method, name, value):
    """Beyond the sliders a run may fail, but what the page gets can always be drawn."""
    answer = client.post(f"/run_lab/{lab}", json={"method": method, name: value})
    assert answer.status_code == 200, answer.get_json()
    assert b"NaN" not in answer.data and b"Infinity" not in answer.data
    told = answer.get_json()
    assert told["frames"] and "outcome" in told
    assert all(frame["layers"] and frame["scores"] for frame in told["frames"])


def test_a_refused_value_is_told_its_limit_and_why(client):
    answer = client.post("/run_lab/curves", json={"method": "boosting", "rate": 4})
    assert answer.status_code == 400
    assert answer.get_json()["error"].startswith(
        "Learning rate: rate must be a number between 0.01 and 3."
    )
    told = client.get("/lab_choices/curves").get_json()
    rate = next(
        one
        for method in told["methods"]
        if method["name"] == "boosting"
        for one in method["settings"]
        if one["name"] == "rate"
    )
    assert (rate["low"], rate["high"], rate["least"], rate["most"]) == (0.01, 1, 0.01, 3)
    assert rate["why"]
