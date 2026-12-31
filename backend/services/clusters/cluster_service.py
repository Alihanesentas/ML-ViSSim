"""Finds groups in points and keeps every step on the way, with pictures of the plane."""

from dataclasses import dataclass

import numpy as np

from core.errors import InvalidInput
from core.packing import packed_bytes
from core.told import packed as short_math
from services.clusters import cluster_equations as math
from services.clusters import cluster_steps as steps
from services.clusters.cluster_scores import agreement
from services.data.cluster_data import Cloud

METHODS = {"means": "k-means", "mixture": "Gaussian mixture", "density": "DBSCAN"}
SIDE = 65  # places along each side of the pictures of the plane
AROUND = 1.15  # how much further than the points these pictures go
MOST_GROUPS = 8


@dataclass(frozen=True)
class Search:
    """How the groups are searched. The same search in the same points gives the same steps."""

    method: str = "means"
    groups: int = 4
    start: str = "spread"
    seed: int = 0
    centres: tuple[tuple[float, float], ...] = ()  # for the start "own"
    shape: str = "full"
    narrowest: float = 0.03
    near: float = 0.2
    enough: int = 5
    most: int = 100
    surface: bool = False  # whether the answer holds pictures of the plane, for the view in space


class ClusterService:
    def find(self, cloud: Cloud, search: Search) -> dict:
        """Every step, each with its score and everything needed to draw it."""
        field = _field(cloud.reach * AROUND) if search.surface else np.empty((0, 2))
        if search.method == "density":
            found = _density(cloud, search, field)
        else:
            centres = _start(cloud.x, search)
            found = (_means if search.method == "means" else _mixture)(
                cloud, search, centres, field
            )
        return found | {
            "points": cloud.x.tolist(),
            "made": cloud.made.tolist(),
            "reach": cloud.reach,
            "field_reach": cloud.reach * AROUND,
            "side": SIDE,
        }


def _start(x: np.ndarray, search: Search) -> np.ndarray:
    if search.start == "own":
        if len(search.centres) != search.groups:
            raise InvalidInput("There must be one initial centre for every cluster")
        return np.array(search.centres, dtype=float)
    enough_points(x, search.groups)
    return steps.first_centres(x, search.groups, search.start, search.seed)


def enough_points(x: np.ndarray, groups: int):
    if len(x) < groups:
        raise InvalidInput("There must be at least as many points as clusters")


def _means(cloud: Cloud, search: Search, centres: np.ndarray, field: np.ndarray) -> dict:
    x = cloud.x
    labels, squares = steps.join(x, centres)
    frames, all_labels, heights, grounds, owners = [], [], [], [], []

    def keep(did: str, moved: float, changed: int, told: list):
        # After a move, the points still belong to the centre they have chosen before.
        own = ((x - centres[labels]) ** 2).sum(axis=1)
        owner, ground = steps.join(field, centres)
        sizes = np.bincount(labels, minlength=len(centres))
        frames.append(
            {
                "did": did,
                "centres": centres.tolist(),
                "shares": (sizes / len(x)).tolist(),
                "score": float(own.sum()),
                "agreement": agreement(cloud.made, labels),
                "moved": moved,
                "changed": changed,
                "math": short_math([*told, math.inertia(x, centres, labels, float(own.sum()))]),
            }
        )
        all_labels.append(labels)
        heights.append(own)
        grounds.append(ground)
        owners.append(owner)

    keep("start", 0, 0, [math.joined(x, centres, labels, 0)])
    settled = False
    for _ in range(search.most):
        old = centres
        centres = steps.move(x, labels, centres)
        told = math.moved(x, centres, old, labels)
        keep("move", float(np.linalg.norm(centres - old, axis=1).max()), 0, told)
        new, squares = steps.join(x, centres)
        changed = int((new != labels).sum())
        if not changed:
            settled = True
            break
        # The first point that has changed its cluster.
        one, labels = int((new != labels).argmax()), new
        keep("join", 0, changed, [math.joined(x, centres, labels, one)])
    return {
        "frames": frames,
        "settled": settled,
        "labels": packed(all_labels, np.uint8),
        "heights": packed(heights, np.float32),
        "field": packed(grounds, np.float32),
        "owners": packed(owners, np.uint8),
    }


def _mixture(cloud: Cloud, search: Search, centres: np.ndarray, field: np.ndarray) -> dict:
    x, narrowest = cloud.x, search.narrowest
    mixture, parts = steps.first_mixture(x, centres, narrowest), None
    frames, memberships, heights, grounds, owners = [], [], [], [], []
    settled = False
    for step in range(search.most + 1):
        told = []
        if step:
            mixture = steps.maximize(x, parts, mixture, search.shape, narrowest)
            told = math.fitted(x, parts, mixture, centres)
        parts, logs = steps.expect(x, mixture)
        told += [*math.belongs(x, mixture, parts, logs, 0), math.likely(logs, float(logs.mean()))]
        shares, middles, spreads = mixture
        moved = float(np.linalg.norm(middles - centres, axis=1).max()) if step else 0.0
        centres = middles
        ground_parts, ground = steps.expect(field, mixture)
        frames.append(
            {
                "did": "fit" if step else "start",
                "centres": middles.tolist(),
                "shares": shares.tolist(),
                "spreads": spreads.tolist(),
                "peaks": np.exp(steps.expect(middles, mixture)[1]).tolist(),
                "score": float(logs.mean()),
                "agreement": agreement(cloud.made, parts.argmax(axis=1)),
                "moved": moved,
                "math": short_math(told),
            }
        )
        memberships.append(parts)
        heights.append(np.exp(logs))
        grounds.append(np.exp(ground))
        owners.append(np.round(ground_parts * 255))
        if step and frames[-1]["score"] - frames[-2]["score"] <= steps.SETTLED:
            settled = True
            break
    return {
        "frames": frames,
        "settled": settled,
        "bic": steps.bic(len(x), search.groups, search.shape, frames[-1]["score"]),
        "parts": packed(memberships, np.float32),
        "heights": packed(heights, np.float32),
        "field": packed(grounds, np.float32),
        "owners": packed(owners, np.uint8),
    }


def _density(cloud: Cloud, search: Search, field: np.ndarray) -> dict:
    x = cloud.x
    labels, counts, events = steps.density_groups(x, search.near, search.enough)
    now = np.full(len(x), -1)
    agreements = [agreement(cloud.made, now)]
    for point, _from, group, _what in events:
        now[point] = group
        agreements.append(agreement(cloud.made, now))
    away = np.sqrt(steps.squares_to(x, x))
    order = np.argsort(away, axis=1, kind="stable")
    told = [math.visited(x, one, counts, search.near, search.enough, order) for one in events]
    around = np.sqrt(steps.squares_to(field, x)) <= search.near
    # Of all core points close to a place, the nearest one says to which group it would belong.
    core = np.flatnonzero(counts >= search.enough)
    owner = np.full(len(field), 255)
    if len(core) and len(field):
        nearest, square = steps.join(field, x[core])
        owner = np.where(np.sqrt(square) <= search.near, labels[core][nearest] % 255, 255)
    return {
        "events": events,
        "math": [short_math(one) for one in told],
        "agreements": agreements,
        "settled": True,
        "counts": counts.tolist(),
        "groups": int(labels.max() + 1),
        # How far the neighbour is that would make each point a core point, sorted.
        "distances": np.sort(np.sort(away, axis=1)[:, min(search.enough, len(x)) - 1]).tolist(),
        "heights": packed([counts], np.float32),
        "field": packed([around.sum(axis=1)], np.float32),
        "owners": packed([owner], np.uint8),
    }


def _field(reach: float) -> np.ndarray:
    """Places from the top left to the bottom right, as a picture is drawn, edges included."""
    line = np.linspace(-reach, reach, SIDE)
    a, b = np.meshgrid(line, -line)
    return np.stack([a.ravel(), b.ravel()], axis=1)


def packed(parts, kind) -> str:
    """Numbers as bytes. Single precision keeps seven digits and is a tenth of the text."""
    return packed_bytes(np.asarray(parts).astype(np.dtype(kind).newbyteorder("<")))
