"""Algorithms that never ask for the slope. They compare the costs of places."""

import math
from itertools import count

import numpy as np


def brute_force(w, cost, resolution, bound):
    axis = np.linspace(-bound, bound, resolution)
    for t in count(0):
        row, column = divmod(t % resolution**2, resolution)
        w = np.array([axis[row], axis[column]])
        yield w


def random_search(w, cost, reach, seed):
    for t in count(1):
        rng = np.random.default_rng([seed, t - 1])
        there = w + reach * rng.normal(size=2)  # a random place near by
        if cost(there) < cost(w):
            w = there  # it is lower, so it goes there
        yield w


def simulated_annealing(w, cost, reach, heat, cooling, seed):
    usual = None
    for t in count(1):
        rng = np.random.default_rng([seed, t - 1])
        if usual is None:
            # What a jump from the start usually changes.
            tries = w + reach * rng.normal(size=(20, 2))
            changes = [abs(cost(there) - cost(w)) for there in tries]
            usual = np.mean([change for change in changes if np.isfinite(change)] or [0.0])
        cool = cooling ** (t - 1)
        there = w + reach * max(cool ** (1 / 3), 0.01) * rng.normal(size=2)
        rise = cost(there) - cost(w)
        warmth = heat * cool * usual
        if rise <= 0 or (warmth > 0 and rng.random() < math.exp(-rise / warmth)):
            w = there  # it is lower, or it is still hot enough to climb
        yield w


def nelder_mead(w, cost, reach):
    corners = w + reach * np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    for _t in count(1):
        corners = sorted(corners, key=cost)  # the lowest first
        middle = (corners[0] + corners[1]) / 2
        away = corners[2] - middle
        mirrored = middle - away
        if cost(mirrored) < cost(corners[0]):
            corners[2] = min(middle - 2 * away, mirrored, key=cost)
        elif cost(mirrored) < cost(corners[1]):
            corners[2] = mirrored
        else:
            nearer = middle - away / 2 if cost(mirrored) < cost(corners[2]) else middle + away / 2
            if cost(nearer) < min(cost(mirrored), cost(corners[2])):
                corners[2] = nearer
            else:
                corners[1:] = [(corner + corners[0]) / 2 for corner in corners[1:]]
        w = min(corners, key=cost)
        yield w


def particle_swarm(w, cost, birds, reach, inertia, own, all, seed):
    for t in count(1):
        rng = np.random.default_rng([seed, t - 1])
        if t == 1:
            place = w + reach * rng.uniform(-1, 1, (birds, 2))
            place[0] = w
            v, best = 0.3 * reach * rng.uniform(-1, 1, (birds, 2)), place
            lowest = np.array([cost(p) for p in best])
        leader = best[np.argmin(lowest)]
        to_own, to_all = rng.random((2, birds, 2))
        v = inertia * v + own * to_own * (best - place) + all * to_all * (leader - place)
        place = place + v
        costs = np.array([cost(p) for p in place])
        best = np.where((costs < lowest)[:, None], place, best)
        lowest = np.minimum(costs, lowest)
        w = best[np.argmin(lowest)]
        yield w


def differential_evolution(w, cost, members, reach, force, mix, seed):
    for t in count(1):
        rng = np.random.default_rng([seed, t - 1])
        if t == 1:
            group = w + reach * rng.uniform(-1, 1, (members, 2))
            group[0] = w
            costs = np.array([cost(p) for p in group])
        order = rng.random((members, members))
        np.fill_diagonal(order, 2.0)  # nobody is its own partner
        a, b, c = (group[k] for k in np.argsort(order, axis=1)[:, :3].T)
        taken = rng.random((members, 2)) < mix
        taken[np.arange(members), rng.integers(2, size=members)] = True
        tried = np.where(taken, a + force * (b - c), group)
        new = np.array([cost(p) for p in tried])
        group = np.where((new <= costs)[:, None], tried, group)
        costs = np.minimum(new, costs)
        w = group[np.argmin(costs)]
        yield w


def genetic_algorithm(w, cost, members, reach, change, calm, seed):
    for t in count(1):
        rng = np.random.default_rng([seed, t - 1])
        if t == 1:
            group = w + reach * rng.uniform(-1, 1, (members, 2))
            group[0] = w
            costs = np.array([cost(p) for p in group])
        best = group[np.argmin(costs)]
        rivals = rng.integers(members, size=(2, members, 2))
        one, other = rivals[..., 0], rivals[..., 1]
        winners = np.where(costs[one] <= costs[other], one, other)
        share = rng.random((members, 2))
        group = share * group[winners[0]] + (1 - share) * group[winners[1]]
        group = group + change * calm ** (t - 1) * rng.normal(size=(members, 2))
        group[0] = best  # the best one always survives
        costs = np.array([cost(p) for p in group])
        w = group[np.argmin(costs)]
        yield w


def cma_es(w, cost, throws, reach, seed):
    # The usual constants of Hansen's tutorial, for two numbers.
    n, half = 2, throws // 2
    weights = math.log((throws + 1) / 2) - np.log(np.arange(1, half + 1))
    weights = weights / weights.sum()
    useful = 1 / (weights**2).sum()
    c_path = (4 + useful / n) / (n + 4 + 2 * useful / n)
    c_size = (useful + 2) / (n + useful + 5)
    c_one = 2 / ((n + 1.3) ** 2 + useful)
    c_many = min(1 - c_one, 2 * (useful - 2 + 1 / useful) / ((n + 2) ** 2 + useful))
    c_many = max(c_many, 0.0)
    damping = 1 + 2 * max(0.0, math.sqrt((useful - 1) / (n + 1)) - 1) + c_size
    usual = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))
    width, C, path, trend = reach, np.eye(2), np.zeros(2), np.zeros(2)
    for t in count(1):
        rng = np.random.default_rng([seed, t - 1])
        spread, ways = np.linalg.eigh(C)
        spread = np.sqrt(np.maximum(spread, 1e-20))
        thrown = (rng.normal(size=(throws, 2)) * spread) @ ways.T
        costs = [cost(w + width * throw) for throw in thrown]
        good = thrown[np.argsort(costs, kind="stable")[:half]]
        moved = weights @ good
        w = w + width * moved
        even = ways @ ((ways.T @ moved) / spread)
        trend = (1 - c_size) * trend + math.sqrt(c_size * (2 - c_size) * useful) * even
        long = np.linalg.norm(trend)
        calm = long / math.sqrt(1 - (1 - c_size) ** (2 * t)) < (1.4 + 2 / (n + 1)) * usual
        path = (1 - c_path) * path + calm * math.sqrt(c_path * (2 - c_path) * useful) * moved
        lost = 0.0 if calm else c_path * (2 - c_path)
        C = (
            (1 - c_one - c_many + c_one * lost) * C
            + c_one * np.outer(path, path)
            + c_many * (good.T * weights) @ good
        )
        C = (C + C.T) / 2
        width = width * math.exp(min(c_size / damping * (long / usual - 1), 1.0))
        yield w


def bayesian_search(w, cost, center, half, tries, curious, seed):
    places = [w]
    line = (np.arange(20) + 0.5) / 10 - 1
    everywhere = np.stack(np.meshgrid(line, line), axis=-1).reshape(-1, 2)
    for t in range(1, tries + 1):
        rng = np.random.default_rng([seed, t - 1])
        known = (np.array(places) - center) / half
        costs = np.array([cost(p) for p in places])
        costs = np.where(np.isfinite(costs), costs, max(costs[np.isfinite(costs)], default=0.0))
        heights = np.log(costs - costs.min() + 1e-3 * max(np.ptp(costs), 1e-300))
        heights = (heights - heights.mean()) / max(heights.std(), 1e-12)
        near = np.repeat([[0.1], [0.02]], 50, axis=0) * rng.normal(size=(100, 2))
        around = np.clip(known[np.argmin(costs)] + near, -1, 1)
        wanted = np.concatenate([everywhere, around])
        guess, doubt = gaussian_process(known, heights, wanted)
        gain = heights.min() - curious - guess
        below = np.array([0.5 * math.erfc(-p / math.sqrt(2)) for p in gain / doubt])
        bell = np.exp(-((gain / doubt) ** 2) / 2) / math.sqrt(2 * math.pi)
        expected = gain * below + doubt * bell
        w = center + half * wanted[np.argmax(expected)]
        places.append(w)
        yield w


def gaussian_process(places, heights, wanted):
    """What to expect at other places, and how unsure that is."""

    def alike(a, b):
        far = np.sqrt(5 * ((a[:, None] - b[None]) ** 2).sum(axis=2)) / 0.35
        return (1 + far + far**2 / 3) * np.exp(-far)

    among = alike(places, places) + 1e-6 * np.eye(len(places))
    towards = alike(wanted, places)
    solved = np.linalg.solve(among, np.column_stack([heights, towards.T]))
    doubt = np.sqrt(np.maximum(1 - (towards * solved[:, 1:].T).sum(axis=1), 1e-12))
    return towards @ solved[:, 0], doubt
