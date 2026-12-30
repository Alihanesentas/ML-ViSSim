"""The lab "Rules that fight": one step of learning by hand, what may never happen in a crowd of
rules, the detectors and the normal examples, and what the examples say."""

from types import SimpleNamespace

import numpy as np
import pytest

from labs import rules
from labs.lab import Choice
from labs.rules import ALL, TASKS, XCS, ZCS, Rules, truth

LAB = rules.RULES


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**(usual | other))


def some_rules():
    crowd = Rules()
    for low, high, says in (((0, 0), (0.5, 0.5), 1), ((0.2, 0.2), (0.9, 0.9), 0)):
        crowd.add(low, high, says, 500, 100, 0.5, 0, 2)
    crowd.add((0.1, 0.1), (0.4, 0.4), 1, 1000, 0, 0.2, 0, 1)
    return crowd


def test_one_step_of_learning_by_hand():
    """The formulas of Butz and Wilson: error first, then the worth, then the share of accuracy."""
    crowd = some_rules()
    crowd.age[:] = [9, 0, 0]
    rules.told(crowd, np.array([0, 2]), 1000.0)
    # The old rule moves by a fifth: 100 + 0.2 (|1000 - 500| - 100) and 500 + 0.2 (1000 - 500).
    assert crowd.error.tolist() == [180, 100, 0]
    assert crowd.worth.tolist() == [600, 500, 1000]
    assert crowd.size.tolist() == [2, 2, 2]
    exact = 0.1 * 18.0**-5
    share = exact / (exact + 1)
    assert crowd.fit[0] == pytest.approx(0.5 + 0.2 * (share - 0.5))
    assert crowd.fit[2] == pytest.approx(0.2 + 0.2 * (1 / (exact + 1) - 0.2))
    assert crowd.fit[1] == 0.5


def test_which_boxes_hold_a_place():
    crowd = some_rules()
    assert crowd.fits((0.3, 0.3)).tolist() == [[True, True, True]]
    assert crowd.fits([(0.05, 0.05), (0.95, 0.5)]).tolist() == [[True, False, False], [False] * 3]
    crowd.drop([0, 2])
    assert crowd.many == 1
    assert crowd.high.tolist() == [[0.9, 0.9]]


def test_only_an_old_and_accurate_rule_swallows_a_smaller_box():
    s = settings("xcs")
    one = XCS(s, np.random.default_rng(0))
    one.rules = some_rules()
    inside = np.array([0, 2])
    assert one.merge(inside).tolist() == [0, 2]
    one.rules.age[0], one.rules.error[0] = 30, 0
    assert one.merge(inside).tolist() == [0]
    assert one.rules.many == 2
    assert one.rules.count.tolist() == [2, 1]


@pytest.mark.parametrize("kind", [XCS, ZCS])
def test_a_crowd_never_gets_too_large(kind):
    s = settings("xcs", crowd=60)
    rng = np.random.default_rng(1)
    one = kind(s, rng)
    for at in rng.random((400, 2)):
        one.see(at, int(truth("squares", at[None])[0]))
        crowd = one.rules
        assert crowd.count.sum() <= 60
        assert (crowd.low <= crowd.high).all()
        assert (crowd.fit > 0).all()
        assert (crowd.count >= 1).all()


def test_the_first_rule_that_fits_decides():
    rng = np.random.default_rng(2)
    s = settings("lists", long=5)
    lists, at = rules._any_lists(s, rng, 6), rng.random((50, 2))
    said = rules.obeyed(lists, at)
    for one, row in zip(lists, said, strict=True):
        for place, says in zip(at, row, strict=True):
            fits = [r[4] for r in one if (r[:2] <= place).all() and (place <= r[2:4]).all()]
            assert says == (fits[0] if fits else 0)


@pytest.mark.parametrize("task", TASKS)
def test_no_detector_touches_a_normal_example(task):
    *_, last = rules.detectors(settings("detectors", task=task), 3)
    normal, middles, sizes = last.boxes[0]
    assert truth(task, normal).all()
    gap = np.linalg.norm(middles[:, None] - normal[None], axis=2).min(axis=1)
    assert gap == pytest.approx(sizes + 0.05)
    inside = (np.linalg.norm(ALL[:, None] - middles[None], axis=2) < sizes).any(axis=1)
    assert ((last.answers == 0) == inside).all()


def test_the_task_with_one_box():
    share = truth("corner", ALL).mean()
    assert share == pytest.approx(0.5 * 0.4, abs=0.01)


ENDS = [
    ("xcs", "squares", 0.95, 0.03),
    ("xcs", "corner", 0.99, 0.02),
    ("zcs", "corner", 0.80, 0.02),
    ("lists", "squares", 0.96, 0.03),
    ("detectors", "ring", 0.89, 0.02),
]


@pytest.mark.parametrize(("method", "task", "part", "about"), ENDS)
def test_the_examples_say_how_much_is_right(method, task, part, about):
    assert rules.ends(method, settings(method, task=task))[0] == pytest.approx(part, abs=about)
