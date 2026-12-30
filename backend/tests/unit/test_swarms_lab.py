"""The lab "Swarms": the published rules, step by step, and what its examples say."""

import math
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest

from labs import swarms
from labs.grounds import Ground, Search
from labs.lab import Choice

LAB = swarms.SWARMS


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    usual = {
        one.name: next(iter(one.options)) if isinstance(one, Choice) else one.value for one in dials
    }
    return SimpleNamespace(**(usual | other))


def moves(method, seed=0, **other):
    s = settings(method, **other)
    search = Search(Ground(s.ground, s.pairs), np.random.default_rng(seed), s.tries)
    return search, swarms.WAYS[method](search, s)


def test_the_pulls_are_those_of_clerc_and_kennedy():
    """With both pulls 2.05 the brake is 2 / |2 - φ - sqrt(φ² - 4φ)|, φ = 4.1."""
    both = 4.1
    brake = 2 / abs(2 - both - math.sqrt(both**2 - 4 * both))
    s = settings("flock")
    assert s.inertia == pytest.approx(brake, abs=1e-4)
    assert s.own == s.others == pytest.approx(brake * 2.05, abs=1e-3)


@pytest.mark.parametrize(("method", "ears"), [("flock", 20), ("ring", 1)])
def test_a_particle_flies_as_published(method, ears):
    """Without inertia and own memory a step ends between the place and what it has heard of."""
    search, course = moves(method, ground="four", inertia=0, own=0, others=1)
    move = next(course)
    before, after = move.before, move.after
    heights = search.ground.heights(before)
    count = len(before)
    for k in range(count):
        heard = [j for j in range(count) if min((j - k) % count, (k - j) % count) <= ears]
        best = before[min(heard, key=lambda j: heights[j])]
        share = (after[k] - before[k]) / np.where(best == before[k], 1, best - before[k])
        assert (share >= 0).all() and (share <= 1).all()


def test_ants_without_ways_choose_and_throw_as_published():
    """Socha and Dorigo 2008: the chance of place l is a bell over its rank, and the width is
    ξ times the average distance to all others."""
    chance = np.exp(-(np.arange(5) ** 2) / (2 * (0.5 * 5) ** 2))
    chance /= chance.sum()
    counts, away = np.zeros(5), []
    for seed in range(400):
        search, course = moves(
            "archive", seed, ants=40, archive=5, greed=0.5, spread=0.4, ground="bowls"
        )
        move, ground = next(course), search.ground
        good = Search(ground, np.random.default_rng(seed), 10).anywhere(5)
        good = good[np.argsort(ground.heights(good), kind="stable")]
        rank = np.linalg.norm(move.before[:, None] - good[None], axis=2).argmin(axis=1)
        counts += np.bincount(rank, minlength=5)
        width = 0.4 * np.abs(good[rank][:, None] - good[None]).sum(axis=1) / 4
        middle = np.abs(move.before).max(axis=1) < 1
        away.append(((move.after - move.before) / width)[middle])
    assert counts / counts.sum() == pytest.approx(chance, abs=0.02)
    assert np.concatenate(away).std() == pytest.approx(1, abs=0.1)


def test_a_bee_changes_one_number_at_a_time():
    """Karaboga: v = x + φ (x - x of another), for one number, and only what is lower stays."""
    search, course = moves("flowers", ground="bowls", pairs=3, members=10, patience=200)
    for move in islice(course, 30):
        visits = 1 + np.round((np.array(move.sizes) - 0.7) / 0.35)
        assert ((move.after != move.before).sum(axis=1) <= visits).all()
        assert (search.ground.heights(move.after) <= search.ground.heights(move.before)).all()
    search, course = moves("flowers", ground="bowls", members=10, patience=0)
    assert next(course).facts["Flowers given up so far"] == "1"


def test_patches_shrink_and_are_given_up():
    search, course = moves("patches", ground="trap", tries=5000)
    smallest = [float(move.facts["Smallest patch"]) for move in islice(course, 40)]
    # From 0.6 by a fifth each time, and given up after more than ten times without luck.
    assert smallest[0] in (0.6, pytest.approx(0.48)) and min(smallest) < 0.1
    assert max(np.diff(smallest)) > 0


def test_bacteria_swim_on_only_while_it_gets_better():
    """Passino 2002: a stroke of a set length, in one direction, four at most."""
    search, course = moves("bacteria", ground="four", step=0.05)
    for k, move in enumerate(islice(course, 11)):
        far = np.linalg.norm(move.after - move.before, axis=1)
        inside = np.abs(move.after).max(axis=1) < 2
        strokes = far[inside] / 0.05
        assert strokes == pytest.approx(np.round(strokes)) and strokes.max() < 4.1, k
        assert (strokes >= 1 - 1e-9).all()
        # Who made more than one stroke is lower than before, at least after the last but one.
        swam = np.flatnonzero(inside)[strokes > 2.5]
        way = move.after[swam] - move.before[swam]
        half = move.before[swam] + way * (1 - 1 / np.round(strokes[strokes > 2.5]))[:, None]
        heights = search.ground.heights
        assert (heights(half) < heights(move.before[swam])).all()


def test_glowworms_follow_a_brighter_one_in_sight():
    """The light is 0.6 of the old one and 0.6 of what the place is worth. All begin with 5."""
    search, course = moves("lights", ground="four", sight=1.0, step=0.06)
    move = next(course)
    heights = search.ground.heights(move.before)
    for k, (a, b) in enumerate(zip(move.before, move.after, strict=True)):
        far = np.linalg.norm(move.before - a, axis=1)
        brighter = (far < 1.0) & (heights < heights[k])
        if not brighter.any():
            assert (a == b).all()
            continue
        assert np.linalg.norm(b - a) == pytest.approx(0.06)
        ways = (move.before[brighter] - a) / far[brighter][:, None]
        assert (ways @ (b - a)).max() == pytest.approx(0.06)


def test_who_is_content_stays_and_the_rumour_grows():
    search, course = moves("rumour", ground="trap", blur=0)
    content = [
        int(move.facts["Content with their place"].split()[0]) for move in islice(course, 40)
    ]
    # Without blur only copies are made, and new places by chance. With the group about half
    # full of equals nobody is "lower" than a copy of itself, so not all can be content.
    assert 0 < min(content) and max(content) < 40


def test_a_school_draws_together_when_it_has_eaten():
    search, course = moves("school", ground="ditch", tries=3000)
    places = [move.after for move in islice(course, 60)]
    spread = [np.linalg.norm(one - one.mean(axis=0), axis=1).mean() for one in places]
    assert spread[-1] < 0.2 * spread[0]


ENDS = [
    ("flock", {"ground": "valley"}, 16),
    ("ring", {"ground": "valley"}, 8),
    ("flock", {"ground": "trap"}, 3),
    ("chance", {"ground": "trap"}, 7),
    ("rumour", {"ground": "trap"}, 18),
    ("flowers", {"ground": "bowls"}, 20),
    ("flowers", {"ground": "ditch"}, 10),
]


@pytest.mark.parametrize(("method", "other", "there"), ENDS)
def test_the_examples_say_how_often_it_arrives(method, other, there):
    # Another computer may round differently, and one seed may then end elsewhere.
    assert abs(swarms.ends(method, settings(method, **other))[0] - there) <= 1


def test_only_some_swarms_find_several_valleys():
    def valleys(method):
        return swarms.ends(method, settings(method, ground="four"))[2]

    assert valleys("flock") == 1
    assert valleys("ring") == pytest.approx(2.8, abs=0.2)
    assert valleys("lights") == pytest.approx(3.1, abs=0.2)
