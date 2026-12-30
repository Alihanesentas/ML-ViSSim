"""The lab "Which one to ask": the learner, a border on a line that can be found by halving, and
what the examples say."""

from types import SimpleNamespace

import numpy as np
import pytest

from labs import asking
from labs.asking import ISLAND, Hills, answers, chance, seen, wish

LAB = asking.ASKING


def test_the_learner_stands_at_the_lowest_place_and_knows_the_bend():
    rng = np.random.default_rng(0)
    x, y = asking.moons(rng, 40)
    model, table = Hills(x, y, 0), seen(x)

    def slope(w):
        return table.T @ (chance(table @ w) - y) + model.hold * w

    assert np.abs(slope(model.w)).max() < 1e-8
    h = 1e-6
    for k in range(0, 50, 7):
        step = h * np.eye(50)[k]
        bend = (slope(model.w + step) - slope(model.w - step)) / (2 * h)
        assert model.bend[k] == pytest.approx(bend, abs=1e-6)


def test_on_a_line_every_question_halves_what_is_left():
    """The known best case (Dasgupta): among 1023 places the border is found with 10 questions, and
    asking the least sure point does just that."""
    x = np.arange(1023.0)[:, None]
    for border in (0.5, 311.5, 700.5, 1022.5):
        low, high, asked = -1, 1023, []
        while high - low > 1:
            middle = SimpleNamespace(says=lambda x, m=(low + high) / 2: chance((x[:, 0] - m) / 50))
            k = int(wish("unsure", middle, x, asked, None).argmax())
            assert k == (low + high) // 2
            asked.append(k)
            low, high = (low, k) if k > border else (k, high)
        assert len(asked) == 10 and low < border < high


def test_voices_that_agree_have_nothing_to_gain():
    x = np.zeros((3, 2))
    each = np.array([[0.5, 0.5, 0.5], [0.0, 1.0, 0.5], [1.0, 1.0, 1.0]])
    crowd = SimpleNamespace(voices=lambda *_: each)
    gain = wish("voices", crowd, x, [], None)
    # All in doubt alike, two that contradict each other, all sure.
    assert gain == pytest.approx([0, 2 / 3, 0], abs=1e-9)


def test_the_furthest_point_is_the_furthest():
    x = np.array([[0, 0], [1, 0], [5, 5], [0, 4.0]])
    assert wish("far", None, x, [0, 1], None).argmax() == 2


@pytest.mark.parametrize("way", LAB.methods)
def test_no_point_is_asked_twice(way):
    asked = answers(way, "moons", "hills", 25, 1)[-1][0]
    assert len(set(asked)) == len(asked) == 27


def ends(way, ground, kind, seeds=10, count=25):
    return [answers(way, ground, kind, count, seed) for seed in range(seeds)]


def mean(runs, k=25):
    return np.mean([run[k][2] for run in runs])


def test_the_examples_say_how_many_questions_are_enough():
    assert mean(ends("unsure", "moons", "hills"), 13) == pytest.approx(0.99, abs=0.01)
    by_lot = ends("chance", "moons", "hills")
    assert mean(by_lot, 13) == pytest.approx(0.93, abs=0.04) and mean(by_lot) < 0.985


def test_the_examples_say_who_finds_the_island():
    def missed(way, kind):
        count = 0
        for seed, run in enumerate(ends(way, "island", kind)):
            x = asking.world("island", seed)[0][run[-1][0]]
            count += (np.linalg.norm(x - ISLAND, axis=1) > 0.8).all()
        return count

    assert missed("unsure", "net") >= 6
    assert missed("unsure", "hills") == missed("far", "net") == missed("chance", "net") == 0


def test_the_examples_say_who_gets_lost_in_the_fog():
    lost = [run[25][2] < 0.7 for run in ends("unsure", "fog", "net")]
    assert lost[4] and 1 <= sum(lost) <= 5
    voices = ends("voices", "fog", "net")
    assert all(run[25][2] > 0.85 for run in voices)
    assert mean(voices) > mean(ends("chance", "fog", "net")) + 0.03
