"""The three ways to find groups: k-means, a mixture of Gaussians, and DBSCAN.

The steps of the first two also take many starts at once: every array may have more axes in front.
"""

from collections import deque

import numpy as np

STARTS = {"random": "Random points", "spread": "k-means++"}
SHAPES = {"full": "Full covariance", "diagonal": "Diagonal covariance", "round": "Spherical"}
# A mixture has settled when a step adds less than this to the log-likelihood per point.
SETTLED = 1e-7


# ---- Starting centres


def first_centres(x: np.ndarray, count: int, start: str, seed: int) -> np.ndarray:
    """Points of the data as the first centres."""
    rng = np.random.default_rng(seed)
    if start == "random":
        return x[rng.choice(len(x), count, replace=False)].copy()
    # k-means++: a point is chosen the more likely, the further it is from those chosen before.
    chosen = [rng.integers(len(x))]
    far = squares_to(x, x[chosen])[:, 0]
    while len(chosen) < count:
        total = far.sum()
        chosen.append(rng.choice(len(x), p=far / total if total > 0 else None))
        far = np.minimum(far, squares_to(x, x[chosen[-1:]])[:, 0])
    return x[chosen].copy()


# ---- k-means


def squares_to(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """The squared distance of every point to every centre: (..., points, centres)."""
    return ((x[:, None, :] - centres[..., None, :, :]) ** 2).sum(axis=-1)


def join(x: np.ndarray, centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The nearest centre of every point, and the squared distance to it."""
    squares = squares_to(x, centres)
    return squares.argmin(axis=-1), squares.min(axis=-1)


def move(x: np.ndarray, labels: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Every centre goes to the mean of its points. One without points stays where it is."""
    member = (labels[..., None] == np.arange(centres.shape[-2])).astype(float)
    size = member.sum(axis=-2)[..., None]
    sums = np.swapaxes(member, -1, -2) @ x
    return np.where(size > 0, sums / np.maximum(size, 1), centres)


def k_means(x: np.ndarray, centres: np.ndarray, most: int):
    """Lloyd's algorithm from many starts (starts, groups, 2): scores, labels, centres and steps."""
    labels, squares = join(x, centres)
    steps = np.zeros(len(centres), dtype=int)
    for _ in range(most):
        centres = move(x, labels, centres)
        new, squares = join(x, centres)
        going = (new != labels).any(axis=-1)
        steps += going
        labels = new
        if not going.any():
            break
    return squares.sum(axis=-1), labels, centres, steps


# ---- A mixture of Gaussians


def first_mixture(x: np.ndarray, centres: np.ndarray, narrowest: float):
    """Equal shares, and round groups that together are about as wide as all the points."""
    count = centres.shape[-2]
    variance = max(x.var(axis=0).mean() / count, narrowest**2)
    shares = np.full(centres.shape[:-1], 1 / count)
    spreads = np.broadcast_to(np.eye(2) * variance, (*centres.shape, 2)).copy()
    return shares, centres, spreads


def _away(x: np.ndarray, centres: np.ndarray):
    """How far every point is from every centre, along both axes."""
    return [x[:, i, None] - centres[..., None, :, i] for i in (0, 1)]


def densities(x: np.ndarray, shares, centres, spreads) -> np.ndarray:
    """The logarithm of share times density, for every point and group: (..., points, groups)."""
    u, v = _away(x, centres)
    a, b, c = (spreads[..., None, :, i, j] for i, j in ((0, 0), (0, 1), (1, 1)))
    det = a * c - b * b
    square = (c / det) * u * u - (2 * b / det) * u * v + (a / det) * v * v
    with np.errstate(divide="ignore"):  # a group that has lost all its points has the share 0
        share = np.log(shares)[..., None, :]
    return share - np.log(2 * np.pi) - 0.5 * np.log(det) - 0.5 * square


def expect(x: np.ndarray, mixture) -> tuple[np.ndarray, np.ndarray]:
    """How much of every point belongs to each group, and the log-density of every point."""
    logs = densities(x, *mixture)
    # The largest part is taken out first, so that nothing far away becomes a sum of zeros.
    most = logs.max(axis=-1, keepdims=True)
    parts = np.exp(logs - most)
    total = parts.sum(axis=-1, keepdims=True)
    return parts / total, (most + np.log(total))[..., 0]


def maximize(x: np.ndarray, parts: np.ndarray, before, shape: str, narrowest: float):
    """The most likely mixture for these memberships.

    No group may become narrower than `narrowest` in any direction. A spread below it is raised
    to it along its own axes, which is the most likely one among those allowed. Adding something
    to every spread instead, as is often done, can make the likelihood fall.
    """
    size = parts.sum(axis=-2)
    alive = size > 0
    safe = np.where(alive, size, 1)[..., None]
    centres = np.swapaxes(parts, -1, -2) @ x / safe
    centres = np.where(alive[..., None], centres, before[1])
    u, v = _away(x, centres)
    a, b, c = (
        (parts * one * two).sum(axis=-2) / safe[..., 0] for one, two in ((u, u), (u, v), (v, v))
    )
    spreads = np.stack([np.stack([a, b], axis=-1), np.stack([b, c], axis=-1)], axis=-2)
    floor = narrowest**2
    if shape == "full":
        lengths, axes = np.linalg.eigh(spreads)
        raised = (axes * np.maximum(lengths, floor)[..., None, :]) @ np.swapaxes(axes, -1, -2)
        spreads = np.where((lengths[..., :1] < floor)[..., None], raised, spreads)
    else:
        lengths = np.diagonal(spreads, axis1=-2, axis2=-1)
        if shape == "round":
            lengths = np.broadcast_to(lengths.mean(axis=-1, keepdims=True), lengths.shape)
        spreads = np.maximum(lengths, floor)[..., None] * np.eye(2)
    spreads = np.where(alive[..., None, None], spreads, before[2])
    return size / len(x), centres, spreads


def mix(x: np.ndarray, centres: np.ndarray, shape: str, narrowest: float, most: int):
    """EM from many starts (starts, groups, 2): scores, labels, centres and steps of each."""
    mixture = first_mixture(x, centres, narrowest)
    parts, logs = expect(x, mixture)
    score = logs.mean(axis=-1)
    labels, ends, steps = parts.argmax(axis=-1), centres.copy(), np.zeros(len(centres), dtype=int)
    going = np.arange(len(centres))  # those that have settled are left out of the next steps
    for _ in range(most):
        mixture = maximize(x, parts, mixture, shape, narrowest)
        parts, logs = expect(x, mixture)
        new = logs.mean(axis=-1)
        steps[going] += 1
        on = new - score[going] > SETTLED
        score[going], ends[going], labels[going] = new, mixture[1], parts.argmax(axis=-1)
        going, parts, mixture = going[on], parts[on], tuple(part[on] for part in mixture)
        if not len(going):
            break
    return score, labels, ends, steps


def free_numbers(groups: int, shape: str) -> int:
    """How many numbers a mixture on a plane can choose freely."""
    return groups * (2 + {"full": 3, "diagonal": 2, "round": 1}[shape]) + groups - 1


def bic(points: int, groups: int, shape: str, score: float) -> float:
    """The Bayesian information criterion for a log-likelihood per point. Low is good."""
    return float(free_numbers(groups, shape) * np.log(points) - 2 * points * score)


# ---- DBSCAN


def density_groups(x: np.ndarray, near: float, enough: int):
    """DBSCAN, with everything it does in the order in which it does it.

    Every event is [point, reached from, group, what]. What a point turned out to be: "first" of a
    group, "core" (enough neighbours, the group goes on from it), "edge" (reached, but too few
    neighbours), or "stray" (too few neighbours; a group can still pick it up later).
    """
    close = np.sqrt(squares_to(x, x)) <= near  # a point is its own neighbour
    counts = close.sum(axis=1)
    core = counts >= enough
    labels = np.full(len(x), -1)
    events, group = [], -1
    for first in range(len(x)):
        if labels[first] >= 0:
            continue
        if not core[first]:
            events.append([first, -1, -1, "stray"])
            continue
        group += 1
        labels[first] = group
        events.append([first, -1, group, "first"])
        waiting = deque([first])
        while waiting:
            at = waiting.popleft()
            for reached in np.flatnonzero(close[at] & (labels < 0)).tolist():
                labels[reached] = group
                events.append([reached, at, group, "core" if core[reached] else "edge"])
                if core[reached]:
                    waiting.append(reached)
    return labels, counts, events
