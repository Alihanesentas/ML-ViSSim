"""The lab "No one in charge": balances that must hold, known ends, and what its examples say."""

import heapq
import math
from types import SimpleNamespace

import numpy as np
import pytest

from labs import together
from labs.together import Bridges, Trail, Tubes

LAB = together.TOGETHER


def settings(method, **other):
    dials = (*LAB.settings, *LAB.methods[method].settings)
    return SimpleNamespace(**({one.name: one.value for one in dials} | other))


def test_ants_choose_with_the_measured_chance():
    """Deneubourg and others 1990: ((20 + A) / ((20 + A) + (20 + B)))², made to sum to one."""
    assert together.smells(0, 0) == 0.5
    assert together.smells(100, 0) == pytest.approx(120**2 / (120**2 + 20**2))
    for a, b in [(3, 50), (10, 11)]:
        assert together.smells(a, b) + together.smells(b, a) == pytest.approx(1)


def test_every_ant_leaves_scent_where_it_leaves_and_where_it_arrives():
    s = settings("bridges", ratio=2)
    run = Bridges(s, 3)
    for _ in range(600):
        run.step()
    # One for every choice, one for every way that is finished.
    going = run.out.sum()
    assert run.scent.sum() == len(run.took) + len(run.took) - going
    assert run.out.all()


def _ends(count=20, **other):
    s, ends = settings("bridges", **other), []
    for seed in range(count):
        run = Bridges(s, 1001 + seed)
        while run.time < s.time:
            run.step()
        ends.append(run.share())
    return np.array(ends)


def test_the_examples_with_the_bridges():
    free = _ends()
    assert ((free > 0.8).sum(), (free < 0.2).sum()) == (13, 6)
    assert (_ends(late=500) < 0.2).all()
    same = _ends(ratio=1)
    assert ((same > 0.8).sum(), (same < 0.2).sum()) == (9, 9)


def test_the_long_bridge_is_as_long_as_it_says():
    for ratio in (1, 1.7, 3):
        short, long = (
            np.linalg.norm(np.diff(path, axis=0), axis=1).sum() for path in together._arc(ratio)
        )
        assert long / short == pytest.approx(ratio, abs=1e-3)


def test_nothing_is_lost_on_the_way_through_the_tubes():
    """Kirchhoff: what flows into a place flows out again, but for the source and the end."""
    run = Tubes(settings("slime", side=6), 2)
    run.step()
    into = np.zeros(36)
    a, b = run.links.T
    np.add.at(into, a, -run.flow)
    np.add.at(into, b, run.flow)
    start, end = run.food
    assert into[start] == pytest.approx(-1) and into[end] == pytest.approx(1)
    assert np.delete(into, [start, end]) == pytest.approx(0, abs=1e-9)


def _dijkstra(run, start, end):
    near = {k: [] for k in range(len(run.at))}
    for (a, b), far in zip(run.links.tolist(), run.long, strict=True):
        near[a].append((b, far))
        near[b].append((a, far))
    queue, done = [(0.0, start)], set()
    while True:
        far, k = heapq.heappop(queue)
        if k == end:
            return far
        if k not in done:
            done.add(k)
            for j, more in near[k]:
                heapq.heappush(queue, (far + more, j))


@pytest.mark.parametrize("seed", range(4))
def test_the_slime_mould_finds_the_shortest_way(seed):
    """Bonifaci, Mehlhorn and Varma 2012 proved it for a growth as fast as the flow."""
    run = Tubes(settings("slime", side=6), seed)
    best = _dijkstra(run, *run.food)
    assert together.shortest(run.at, run.links, run.long, *run.food) == pytest.approx(best)
    for _ in range(4000):
        run.step()
    assert (np.abs(run.flow) * run.long).sum() == pytest.approx(best, rel=1e-6)


def test_the_net_joins_all_places():
    s = settings("slime", food=7, stream=3, power=1.4, side=11)
    run = Tubes(s, 1)
    for _ in range(s.time):
        run.step()
    alive = run.wide > 0.02 * run.wide.max()
    joined, more = {int(run.food[0])}, True
    while more:
        new = {k for link in run.links[alive].tolist() if joined & set(link) for k in link}
        more, joined = not new <= joined, joined | new
    assert joined.issuperset(run.food.tolist())
    assert run.long[alive].sum() > together._tree(run)


def test_traces_fade_as_fast_as_they_are_laid():
    """Every step 5 for each particle, then a tenth is gone: the sum ends at 45 for each."""
    run = Trail(settings("trails"), 1)
    for _ in range(120):
        run.step()
    assert run.trace.sum() / len(run.at) == pytest.approx(45, rel=1e-4)


def _flight(noise, birds=300, sight=0.6, steps=200):
    s = settings("noisy", noise=noise, birds=birds, sight=sight)
    rng = np.random.default_rng(4)
    at, turn, seen = rng.uniform(-2, 2, (birds, 2)), rng.random(birds) * 2 * np.pi, []
    for _ in range(steps):
        at, turn = together.noisy_step(rng, at, turn, s)
        seen.append(together.order(np.column_stack([np.cos(turn), np.sin(turn)])))
    return np.mean(seen[steps // 2 :])


def test_order_melts_with_noise():
    """Vicsek and others 1995. With full noise only chance is left: sqrt(π / N) / 2 on average."""
    calm, some, much, full = (_flight(noise) for noise in (0, 0.15, 0.6, 1))
    assert calm > 0.999 > some > 0.9 > 0.7 > much > full
    assert full == pytest.approx(math.sqrt(math.pi / 300) / 2, rel=0.2)


def test_birds_become_a_flock():
    s = settings("boids")
    frames = list(LAB.methods["boids"].run(s))
    first, last = frames[0], frames[-1]
    assert first.marks["order"] < 0.2 and last.marks["order"] > 0.9
    assert last.marks["flocks"] < 5 < first.marks["flocks"]


def test_flocks_are_counted_around_the_edge():
    at = np.array([[-1.95, 0], [1.95, 0], [0, 0], [0.1, 0], [0, 1]])
    name = together.groups(at, 0.2)
    assert name[0] == name[1] and name[2] == name[3] and len(set(name.tolist())) == 3
