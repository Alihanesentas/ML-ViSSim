"""How good groups are, how much depends on the start, and how many groups there should be."""

import numpy as np

from services.clusters import cluster_steps as steps

PATIENCE = 200  # steps for each of many starts
SAME = 0.95  # two results with at least this agreement count as the same groups
WORSE_MEANS = 1.05  # a start is stuck when its inertia is more than 5 % above the best one
WORSE_MIXTURE = 0.02  # or its log-likelihood per point this much below the best one
MOST_RESULTS = 6
MIXTURE_WORK = 48_000  # points times groups times starts
TOGETHER = 10  # starts calculated at once: more no longer fit into the fast memory


def agreement(made: np.ndarray, labels: np.ndarray) -> float | None:
    """The adjusted Rand index: 1 for the same groups, about 0 for chance.

    Only points with a known group count. Points that a method left over are a group of their own.
    """
    known = made >= 0
    if not known.any() or np.ptp(made[known]) == 0:
        return None
    return rand_index(made[known], labels[known])


def rand_index(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.min(), b - b.min()
    wide = int(b.max()) + 1
    table = np.bincount(a * wide + b, minlength=(int(a.max()) + 1) * wide).reshape(-1, wide)

    def pairs(counts):
        return float((counts * (counts - 1) / 2).sum())

    both, in_a, in_b = pairs(table), pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    chance = in_a * in_b / max(pairs(np.array([len(a)])), 1)
    most = (in_a + in_b) / 2
    return 1.0 if most == chance else (both - chance) / (most - chance)


def silhouette(x: np.ndarray, labels: np.ndarray) -> float | None:
    """How much closer the points are to their own group than to the next one, from -1 to 1."""
    names, labels = np.unique(labels, return_inverse=True)
    if not 2 <= len(names) < len(x):
        return None
    away = np.sqrt(steps.squares_to(x, x))
    member = (labels[:, None] == np.arange(len(names))).astype(float)
    size, sums = member.sum(axis=0), away @ member
    rows = np.arange(len(x))
    alone = size[labels] == 1
    own = sums[rows, labels] / np.maximum(size[labels] - 1, 1)
    others = sums / size
    others[rows, labels] = np.inf
    other = others.min(axis=1)
    longest = np.maximum(own, other)
    value = np.where(alone | (longest == 0), 0, (other - own) / np.where(longest == 0, 1, longest))
    return float(value.mean())


def _ends(x, centres, method: str, shape: str, narrowest: float):
    """The end of a search from each of many starts: scores, labels, centres, steps."""
    ends = []
    for i in range(0, len(centres), TOGETHER):
        some = centres[i : i + TOGETHER]
        if method == "means":
            ends.append(steps.k_means(x, some, PATIENCE))
        else:
            ends.append(steps.mix(x, some, shape, narrowest, PATIENCE))
    return [np.concatenate(part) for part in zip(*ends, strict=True)]


def starts_for(points: int, groups: int, method: str) -> int:
    """How many starts of each kind take a few seconds at most, also without a server."""
    if method == "means":
        return 100
    return min(max(MIXTURE_WORK // (points * groups), 10), 40)


def try_many_starts(x, groups, method, shape, narrowest, count: int) -> dict:
    """The same search from `count` random starts and as many by k-means++, with seeds from 0."""
    seeds = list(range(count))
    runs = [(start, s) for start in steps.STARTS for s in seeds]
    begin = np.array([steps.first_centres(x, groups, start, s) for start, s in runs])
    scores, labels, centres, taken = _ends(x, begin, method, shape, narrowest)
    down = method == "means"
    order = np.argsort(scores if down else -scores, kind="stable")
    best = scores[order[0]]
    stuck = scores > WORSE_MEANS * best + 1e-12 if down else scores < best - WORSE_MIXTURE
    results = []
    for run in order.tolist():
        same = (r for r in results if rand_index(labels[r["run"]], labels[run]) >= SAME)
        found = next(same, None)
        if found is None:
            found = {"run": run, "counts": dict.fromkeys(steps.STARTS, 0)}
            results.append(found)
        found["counts"][runs[run][0]] += 1
    shown = results[:MOST_RESULTS]
    return {
        "best": float(best),
        "down": down,
        "count": count,
        "starts": {
            start: {
                "seeds": seeds,
                "scores": scores[k * count : (k + 1) * count].tolist(),
                "steps": taken[k * count : (k + 1) * count].tolist(),
                "stuck": float(stuck[k * count : (k + 1) * count].mean()),
            }
            for k, start in enumerate(steps.STARTS)
        },
        "different": len(results),
        "results": [
            {
                "start": runs[r["run"]][0],
                "seed": runs[r["run"]][1],
                "score": float(scores[r["run"]]),
                "stuck": bool(stuck[r["run"]]),
                "counts": r["counts"],
                "labels": labels[r["run"]].tolist(),
                "centres": centres[r["run"]].tolist(),
            }
            for r in shown
        ],
    }


def score_count(x, groups: int, shape: str, narrowest: float, tries: int) -> dict:
    """Three scores for a number of groups, each from the best of some starts by k-means++."""
    begin = np.array([steps.first_centres(x, groups, "spread", seed) for seed in range(tries)])
    inertia, labels, *_ = _ends(x, begin, "means", shape, narrowest)
    likelihood, *_ = _ends(x, begin, "mixture", shape, narrowest)
    return {
        "groups": groups,
        "tries": tries,
        "inertia": float(inertia.min()),
        "silhouette": silhouette(x, labels[inertia.argmin()]),
        "bic": steps.bic(len(x), groups, shape, likelihood.max()),
    }
