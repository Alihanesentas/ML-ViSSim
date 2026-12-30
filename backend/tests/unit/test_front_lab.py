"""The lab "Many best answers": layers, room and area against their definitions, the known areas
of the tests, and what the examples say."""

from types import SimpleNamespace

import numpy as np
import pytest

from labs import front
from labs.front import CORNER, KINDS, Task
from labs.lab import Choice

LAB = front.FRONT


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**(usual | other))


def some(count, seed=0):
    # Rounded, so that some are equal in one goal or in both.
    return np.random.default_rng(seed).random((count, 2)).round(1)


def test_layers_are_those_of_the_definition():
    """Take away all that nobody beats, again and again."""
    for seed in range(20):
        goals, left, k = some(25, seed), set(range(25)), 0
        rank = front.ranks(goals)
        while left:
            free = {
                j
                for j in left
                if not any(all(goals[i] <= goals[j]) and any(goals[i] < goals[j]) for i in left)
            }
            assert {j for j in left if rank[j] == k} == free
            left, k = left - free, k + 1


def test_the_room_around_an_answer():
    goals = np.array([(0, 4), (1, 2), (2, 1), (4, 0)], dtype=float)
    # Both neighbours: 2 of 4 and 3 of 4, then 3 of 4 and 2 of 4.
    assert front.room(goals).tolist() == [np.inf, 1.25, 1.25, np.inf]


def test_the_area_is_that_of_many_random_places():
    goals = some(12, 3)
    dice = np.random.default_rng(4).random((200_000, 2)) * CORNER
    beaten = (goals[:, None] <= dice[None]).all(axis=2).any(axis=0).mean() * CORNER**2
    assert front.area(goals) == pytest.approx(beaten, abs=0.005)


def test_the_best_areas_are_the_known_ones():
    """The integrals of 1 - sqrt(x) and of 1 - x², cut out of the square up to 1.1."""
    for kind, wanted in (("in", CORNER**2 - 1 / 3), ("out", CORNER**2 - 2 / 3)):
        task = Task(settings("sorting", kind=kind), np.random.default_rng(0))
        assert task.full == pytest.approx(wanted, abs=3e-3)


@pytest.mark.parametrize("kind", KINDS)
def test_nothing_is_better_than_the_border(kind):
    task = Task(settings("sorting", kind=kind), np.random.default_rng(1))
    goals = task.ask(task.anywhere(4000))
    best = np.column_stack([np.linspace(0, 1, 50), np.zeros((50, 5))])
    on = task.ask(best)
    away = np.linalg.norm(on[front._free(on)][:, None] - task.border[None], axis=2)
    assert away.min(axis=1).max() < 0.02
    over = (goals[:, None] < task.border[None] - 1e-3).all(axis=2)
    assert not over.any()


def test_the_last_layer_when_only_the_newest_can_be_beaten():
    for seed in range(60):
        goals = some(40, seed)
        free = goals[front._free(goals)]
        with_ = np.concatenate([free, some(1, 100 + seed)])
        assert front._last(with_, True).tolist() == front._last(with_).tolist()


def test_who_adds_least_area():
    goals = np.array([(0.1, 0.9), (0.2, 0.5), (0.25, 0.45), (0.8, 0.1)])
    lost = front.loss(goals)
    all_ = front.area(goals, 5)
    for k in (1, 2):
        assert lost[k] == pytest.approx(all_ - front.area(np.delete(goals, k, axis=0), 5))
    assert np.argmin(lost) == 1 or np.argmin(lost) == 2


def test_the_store_loses_the_one_with_the_nearest_neighbour():
    at = np.array([0, 1, 1.1, 3, 4.5])
    gap = np.abs(at[:, None] - at[None])
    # 1 and 1.1 are equally near to each other, and then 1 has the nearer second neighbour.
    assert front._thinned(gap, np.arange(5), 4).tolist() == [0, 2, 3, 4]


ENDS = [
    ("sorting", "in", 98, 98),
    ("strength", "in", 99, 99),
    ("parts", "out", 98, 98),
    ("surface", "in", 99, 99),
    ("flock", "in", 97, 97),
    ("sorting", "broken", 99, 93),
    ("chance", "out", 0, 0),
]


@pytest.mark.parametrize(("method", "kind", "middle", "worst"), ENDS)
def test_the_examples_say_how_much_of_the_area_is_found(method, kind, middle, worst):
    found = front.ends(method, settings(method, kind=kind))
    assert 100 * found[0] == pytest.approx(middle, abs=1)
    assert 100 * found[1] == pytest.approx(worst, abs=1.5)


def test_a_sum_never_finds_what_lies_between_the_ends():
    s = settings("sums", kind="out")
    task, course = front._made("sums", s, 1)
    last = next(one for one in course if task.over)
    first = last.goals[:, 0]
    near = np.linalg.norm(last.goals[:, None] - task.border[None], axis=2).min(axis=1) < 0.03
    assert ((first[near] < 0.1) | (first[near] > 0.9)).all()
