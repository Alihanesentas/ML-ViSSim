"""The lab "Looking for the new": the maze and the robot by hand, how newness is counted, and what
the examples say."""

from types import SimpleNamespace

import numpy as np
import pytest

from labs import newness
from labs.lab import Choice
from labs.newness import BOX, FIELDS, HIDDEN, INPUTS, MAZES, SIZE

LAB = newness.NEWNESS


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**(usual | other))


def walls(maze):
    return np.array(BOX + MAZES[maze][3], dtype=float)


def cross(a, b, c, d):
    """Whether the ways from a to b and from c to d cross, by the sides on which the ends lie."""

    def side(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    return side(a, b, c) != side(a, b, d) and side(c, d, a) != side(c, d, b)


def test_the_eyes_see_the_walls_of_an_empty_room():
    at = np.array([[0.3, 0.4]])
    look = np.radians([[0, 90, 180, 270, 45]])
    far = newness.free_way(at, look, np.array(BOX, dtype=float))
    assert far[0] == pytest.approx([0.7, 0.6, 0.3, 0.4, 0.6 * np.sqrt(2)])


@pytest.mark.parametrize("maze", MAZES)
def test_the_free_way_ends_at_the_first_wall(maze):
    rng = np.random.default_rng(0)
    at, look = rng.uniform(0.02, 0.98, (60, 2)), rng.uniform(-np.pi, np.pi, (60, 1))
    far = newness.free_way(at, look, walls(maze))[:, 0]
    along = np.column_stack([np.cos(look[:, 0]), np.sin(look[:, 0])])
    for a, way, length in zip(at, along, far, strict=True):
        all_ = [(w[:2], w[2:]) for w in walls(maze)]
        assert not any(cross(a, a + way * (length - 1e-3), *w) for w in all_)
        assert any(cross(a, a + way * (length + 1e-3), *w) for w in all_)


@pytest.mark.parametrize("maze", MAZES)
def test_what_was_worked_out_before_is_nearly_what_an_eye_sees(maze):
    """Rather far from the ends of a wall, where a small turn changes everything."""
    rng = np.random.default_rng(4)
    at, look = rng.uniform(0.02, 0.98, (400, 2)), rng.uniform(-np.pi, np.pi, (400, 5))
    quick = newness.seen_from(newness.sights(maze), at, look)
    gap = np.abs(quick - np.minimum(newness.free_way(at, look, walls(maze)), newness.SEES))
    assert np.median(gap) < 0.01
    assert np.mean(gap < 0.05) > 0.93


@pytest.mark.parametrize("maze", MAZES)
def test_nobody_goes_through_a_wall(maze):
    genes = np.random.default_rng(1).normal(0, 1, (80, SIZE))
    ways = newness.drive(maze, genes)
    for step in range(len(ways) - 1):
        for k in range(0, 80, 4):
            a, b = ways[step, k], ways[step + 1, k]
            if np.any(a != b):
                assert not any(cross(a, b, w[:2], w[2:]) for w in walls(maze))


def test_a_robot_by_hand():
    """Only the speed gets a number: it goes straight up, and stops before the wall."""
    genes = np.zeros((1, SIZE))
    genes[0, -1] = 0.5
    way = newness.drive("open", genes)[:, 0]
    step = 0.022 * (1 + np.tanh(0.5))
    assert way[:, 0] == pytest.approx(np.full(len(way), 0.1))
    assert np.diff(way[:5, 1]) == pytest.approx(np.full(4, step))
    assert 0.98 < way[-1, 1] < 1
    assert SIZE == HIDDEN * INPUTS + 2 * (HIDDEN + 1)


def test_newness_is_the_mean_distance_to_the_nearest():
    rng = np.random.default_rng(2)
    known = rng.random((40, 2))
    new = newness.fresh(known[:10], known)
    for k in range(10):
        gaps = np.sort(np.linalg.norm(known - known[k], axis=1))
        assert new[k] == pytest.approx(gaps[1 : newness.NEAR + 1].mean())


def test_every_field_keeps_the_shortest_way():
    s = settings("elites", maze="bowl", members=30)
    course, best = newness.elites(np.random.default_rng(3), s), {}
    group, _ = next(course)
    for _ in range(15):
        seen = newness.judged("bowl", newness.drive("bowl", group))
        for where, long, end in zip(newness.field(seen.ends), seen.long, seen.ends, strict=True):
            if long < best.get(where, (np.inf,))[0]:
                best[where] = (long, tuple(end))
        group, store = course.send(seen)
        assert {tuple(one) for one in store} == {end for _long, end in best.values()}
        assert len(store) <= FIELDS**2


def test_side_by_side_is_the_same_as_one_after_the_other():
    s = settings("new", tries=300)
    both = next(all_ for all_, *_ in newness.searches("new", s, [4, 5]) if all_[0].tries >= 300)
    for one, seed in zip(both, (4, 5), strict=True):
        alone = next(a for a, *_ in newness.searches("new", s, [seed]) if a[0].tries >= 300)[0]
        assert one.fields == alone.fields
        assert one.near == pytest.approx(alone.near)


ENDS = [("goal", "corners", 0), ("new", "corners", 5), ("new", "bowl", 5), ("goal", "open", 5)]


@pytest.mark.parametrize(("method", "maze", "there"), ENDS)
def test_the_examples_say_how_many_seeds_get_there(method, maze, there):
    assert newness.ends(method, settings(method, maze=maze))[0] == there
