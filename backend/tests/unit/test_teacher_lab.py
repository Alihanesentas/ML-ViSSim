"""The lab "Teacher and student": the slope of the lesson, what great heat comes to, and what the
examples say."""

import numpy as np
import pytest

from labs import teacher
from labs.flat import chances

LAB = teacher.TEACHER


def test_the_lesson_is_the_slope_of_the_cost():
    rng, h = np.random.default_rng(0), 1e-6
    said, wanted = rng.normal(size=(4, 10)), chances(rng.normal(size=(4, 10)))

    def cost(z, heat):
        return -(heat**2) * (wanted * np.log(chances(z / heat))).sum(axis=1).mean()

    for heat in (1, 5):
        found = teacher.lesson(said, wanted, heat)
        for place in ((0, 0), (2, 7), (3, 9)):
            step = np.zeros_like(said)
            step[place] = h
            real = (cost(said + step, heat) - cost(said - step, heat)) / (2 * h)
            assert found[place] == pytest.approx(real, abs=1e-7)


def test_great_heat_compares_the_numbers_themselves():
    """Hinton, Vinyals and Dean (2015): the slope becomes the difference of the numbers without
    their means, divided by how many answers there are."""
    rng = np.random.default_rng(1)
    one, two = rng.normal(size=(5, 10)), rng.normal(size=(5, 10))
    apart = one - two
    limit = (apart - apart.mean(axis=1, keepdims=True)) / 10 / 5
    off = [
        np.abs(teacher.lesson(one, chances(two / heat), heat) - limit).max()
        for heat in (10, 100, 1000)
    ]
    assert off[0] > 5 * off[1] > 25 * off[2]
    assert off[2] < 1e-4


def ends(way, seeds=6, count=60, hidden=-1, heat=8.0, lift=0.0):
    """How many new digits are right, and how many of the hidden ones."""
    *_, x, y = teacher.data()
    found = []
    for seed in range(seeds):
        heat = heat if way in ("answers", "more") else 1.0
        net, steps = teacher.student(way, 10, count, 500, hidden, seed, heat)
        said = net(x, steps[-1][1])
        if hidden >= 0:
            said[:, hidden] += lift
        right = said.argmax(axis=1) == y
        found.append([right.mean(), right[y == hidden].mean() if hidden >= 0 else 0])
    return np.median(found, axis=0)


def test_the_examples_say_what_the_teacher_is_worth():
    assert ends("answers")[0] == pytest.approx(0.87, abs=0.03)
    assert ends("names")[0] == pytest.approx(0.81, abs=0.03)
    assert ends("answers")[0] > ends("names")[0] + 0.02
    assert ends("more")[0] == pytest.approx(0.96, abs=0.015)
    assert ends("names", count=1300)[0] == pytest.approx(0.97, abs=0.015)
    assert ends("numbers")[0] > 0.84


def test_the_examples_say_how_well_it_reads_what_it_has_never_seen():
    threes = {"count": 1300, "hidden": 3}
    assert ends("answers", heat=20.0, **threes)[1] == pytest.approx(0.81, abs=0.12)
    assert ends("answers", heat=20.0, lift=3.0, **threes)[1] == pytest.approx(0.94, abs=0.05)
    assert ends("answers", heat=3.0, **threes)[1] < 0.15
    assert ends("names", **threes)[1] == 0


def test_a_hidden_digit_is_never_shown():
    """Whatever the pictures of the hidden digit look like, the student ends the same."""
    before = teacher.student("answers", 10, 200, 60, 3, 0, 8.0)[1][-1][1]
    x, y, new, new_y = teacher.data()
    changed = x.copy()
    changed[y == 3] = 1 - changed[y == 3]
    # The teacher is the same one: it is kept.
    usual, teacher.data = teacher.data, lambda: (changed, y, new, new_y)
    try:
        teacher.student.cache_clear()
        after = teacher.student("answers", 10, 200, 60, 3, 0, 8.0)[1][-1][1]
    finally:
        teacher.data = usual
        teacher.student.cache_clear()
    assert (before == after).all()
