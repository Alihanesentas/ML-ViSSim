"""The lab "Draw it, solved at once": the right answers, the slopes, and what each method can do."""

from types import SimpleNamespace

import numpy as np
import pytest

from labs import operator


def test_a_weak_push_moves_the_spring_as_the_formula_says():
    """If it hardly moves it stays soft. Then every moment of the push adds a fading wave."""
    push = 1e-3 * operator.usual(3, np.random.default_rng(0))
    turn, fine = np.sqrt(2 - 0.15**2), np.linspace(0, operator.FAR, 4001)
    dense = np.array([np.interp(fine, operator.EYES, one) for one in push])
    wave = np.exp(-0.15 * fine) * np.sin(turn * fine) / turn
    right = np.array([np.convolve(one, wave)[:4001] * fine[1] for one in dense])[:, ::80]
    assert operator.TASKS["spring"].solve(push) == pytest.approx(right, abs=3e-6)


def test_smaller_steps_change_nothing(monkeypatch):
    push = operator.usual(5, np.random.default_rng(1))
    found = operator.TASKS["spring"].solve(push)
    monkeypatch.setattr(operator, "FINE", 16)
    assert operator.TASKS["spring"].solve(push) == pytest.approx(found, abs=1e-4)


def test_the_rod_agrees_with_a_known_solution():
    wave = np.pi / operator.FAR
    push = np.sin(wave * operator.EYES)[None]
    right = np.sin(wave * operator.T) / (1 + wave**2)
    assert operator.TASKS["rod"].solve(push)[0] == pytest.approx(right, abs=1e-3)


def test_the_slopes_agree_with_small_differences():
    rng = np.random.default_rng(2)
    net, pushes = operator.DeepONet(rng, 1.0), operator.usual(4, rng)

    def lost():
        found = net(pushes)
        return (found * found).mean()

    lost().back()
    for w in net.weights:
        slope, at = w.slope.copy(), tuple(rng.integers(size) for size in w.data.shape)
        w.data[at] += 1e-6
        up = lost().data
        w.data[at] -= 2e-6
        down = lost().data
        w.data[at] += 1e-6
        assert slope[at] == pytest.approx((up - down) / 2e-6, rel=1e-4, abs=1e-7)


def off(way, push="smooth", task="spring", rows=1000, seed=0):
    """For the shown push, and for fresh ones in the middle."""
    dials = {"task": task, "rows": rows, "seed": seed, "steps": 3000, "strong": 1.0, "added": []}
    settings = SimpleNamespace(push=push, **dials)
    here, (fresh, right) = operator._push(settings), operator._fresh(task)
    *_, (_step, answer, answers, *_more) = getattr(operator, way)(settings, here, fresh)
    truth = operator.TASKS[task].solve(here[None])
    lost = operator._lost(answers, right)
    return float(operator._lost(answer[None], truth)[0]), float(np.median(lost))


def test_the_network_learns_what_no_table_can():
    assert off("_deep")[1] < 0.12
    assert off("_matrix")[1] > 0.25 and off("_nearest")[1] > 0.25
    assert off("_deep", rows=50)[1] > 0.25


def test_a_linear_law_needs_only_a_table():
    assert off("_matrix", task="rod")[1] < 0.001 < off("_deep", task="rod")[1]


def test_nobody_knows_an_answer_to_a_push_unlike_all_others():
    assert off("_deep", push="shaking")[0] > 0.8
    dials = SimpleNamespace(added=[], strong=1, task="spring", push="shaking")
    assert operator.unlike(operator._push(dials)) > 5
    usual = [operator.unlike(one) for one in operator._fresh("spring")[0]]
    assert 0.3 < np.median(usual) < 1.2


def test_a_drawn_push_is_taken_as_it_was_drawn():
    drawn = [[2.0, 1.0], [1.0, -2.0], [3.0, 5.0]]
    push = operator._push(SimpleNamespace(added=drawn))
    assert push[8] == -2 and push[16] == 1 and push[24] == operator.HIGH
    assert push[0] == push[-1] == 0  # nobody pushes where nothing was drawn
