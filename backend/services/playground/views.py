"""Pictures of a model with many weights and of rows with many columns, each on a plane of two."""

from dataclasses import replace

import numpy as np

from core.errors import InvalidInput
from labs import dimensions
from services.clusters import cluster_steps
from services.playground.own_data import Rows
from services.playground.own_model import OwnModel

SIDE = 45
# UMAP compares every row with every other one, so it gets no more rows than the page shows.
MOST_MAPPED = 600
MAPS = {"pca": "PCA", "umap": "UMAP", "tsne": "t-SNE"}
NEIGHBOURS, LEAST, STEPS, PERPLEXITY = 15, 0.1, 300, 30


def along_the_way(model: OwnModel, data: Rows, paths: list[np.ndarray], end: np.ndarray) -> dict:
    """The cost over the plane in which most of the training happened.

    The plane goes through `end`, along the two directions in which the weights moved most on their
    way there (Li et al. 2018). Every path counts the same, however long it is. All weights change
    at once from place to place, so no axis belongs to one of them.
    """
    ways = [path - end for path in paths]
    sizes = [np.linalg.norm(way) for way in ways]
    if not any(size > 0 for size in sizes):
        raise InvalidInput("The weights have not moved, so there is no way to show")
    told = np.concatenate([way / size for way, size in zip(ways, sizes, strict=True) if size > 0])
    _, _, directions = np.linalg.svd(told, full_matrices=False)
    # The same picture on every computer: the largest part of a direction points forward.
    directions = dimensions.upright(directions[:2].T)
    if directions.shape[1] < 2:
        # A single step has one direction. Any other one across it does for the second.
        across = np.eye(len(end))[np.abs(directions[:, 0]).argmin()]
        across = across - directions[:, 0] * (across @ directions[:, 0])
        directions = np.column_stack([directions[:, 0], across / np.linalg.norm(across)])
    places = [way @ directions for way in ways]
    low = np.min([one.min(axis=0) for one in places], axis=0)
    high = np.max([one.max(axis=0) for one in places], axis=0)
    room = np.maximum(0.25 * (high - low), 0.15 * (high - low).max())
    # One place of the grid is the end itself, so that the last ball lies on the drawn surface.
    steps = (high - low + 2 * room) / (SIDE - 1)
    before = np.round((room - low) / steps)
    axes = [step * (np.arange(SIDE) - k) for step, k in zip(steps, before, strict=True)]
    first, second = np.meshgrid(*axes)
    flat = np.stack([first.ravel(), second.ravel()], axis=1)
    cost = model.costs_at(data, end + flat @ directions.T)
    good = np.isfinite(cost)
    if not good.any():
        raise InvalidInput("The cost is no number anywhere around the way")
    return {
        "w0": axes[0].tolist(),
        "w1": axes[1].tolist(),
        "cost": np.where(good, cost, cost[good].max()).reshape(SIDE, SIDE).tolist(),
        "without_value": int((~good).sum()),
        "ways": [{"w0": one[:, 0].tolist(), "w1": one[:, 1].tolist()} for one in places],
        # The share of the squared way of every path that lies in this plane.
        "held": [
            float((one**2).sum() / size**2) if size > 0 else 1.0
            for one, size in zip(places, sizes, strict=True)
        ],
        "directions": directions.T.tolist(),
    }


def even(columns: dict[str, np.ndarray]) -> np.ndarray:
    """All columns around 0 and equally wide, or the one with the largest numbers would decide."""
    x = np.column_stack(list(columns.values()))
    wide = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(wide > 0, wide, 1)


def map_rows(rows: Rows, kind: str, neighbours: int = NEIGHBOURS, least: float = LEAST) -> dict:
    """A place on a plane for each of the first rows. It never sees y."""
    if len(rows.columns) < 2:
        raise InvalidInput("One column needs no map: there is nothing to lay out")
    x = even(rows.columns)
    told = {}
    if kind == "pca":
        # The two directions come from all rows, also from those that are not drawn.
        size, ways = np.linalg.eigh(x.T @ x)
        ways = dimensions.upright(ways[:, ::-1][:, :2])
        places = x[:MOST_MAPPED] @ ways
        told = {
            "spread": (size[::-1][:2] / size.sum()).tolist(),
            "ways": dict(zip(rows.columns, ways.tolist(), strict=True)),
        }
    elif kind == "tsne":
        x = x[:MOST_MAPPED]
        *_, (places, _near, _pull) = dimensions.repel(x, PERPLEXITY, STEPS)
        places = places - places.mean(axis=0)
    else:
        x = x[:MOST_MAPPED]
        a, b = dimensions.fall(least)
        tied = dimensions.ties(x, neighbours)
        for _k, y, _near, _push in dimensions.settle(tied, dimensions.begin(x) * 1e5, a, b, STEPS):
            places = y
        places = places - places.mean(axis=0)
    x = x[:MOST_MAPPED]
    near = dimensions.nearest(x)
    kept = float((near & dimensions.nearest(places)).sum() / near.sum())
    return {"kind": kind, "places": places.tolist(), "kept": kept, "rows": len(x)} | told


def with_groups(seen: Rows, new: Rows, count: int) -> tuple[Rows, Rows]:
    """A column for every group but the first: 1 for the rows that belong to it, and 0 for others.

    The groups come from the rows to learn from alone. A new row joins the nearest one, and y is
    never looked at. The first group has no column, or together they would say what a constant does.
    """
    x = even(seen.columns)
    centres = np.array(groups(seen, count)["centres"][-1])
    middle = np.array([one.mean() for one in seen.columns.values()])
    wide = np.array([one.std() or 1.0 for one in seen.columns.values()])
    told = []
    for rows, places in (
        (seen, x),
        (new, (np.column_stack([*new.columns.values()]) - middle) / wide),
    ):
        labels, _squares = cluster_steps.join(places, centres)
        more = {f"g{k + 1}": (labels == k).astype(float) for k in range(1, len(centres))}
        if taken := more.keys() & rows.columns.keys():
            raise InvalidInput(f"The table has a column {min(taken)} already")
        told.append(replace(rows, columns=rows.columns | more))
    return told[0], told[1]


def groups(rows: Rows, count: int) -> dict:
    """k-means on all columns and all rows: after every step the groups of the first rows, all
    centres, how many rows belong to each, and what all squared distances add up to."""
    x = even(rows.columns)
    centres = cluster_steps.first_centres(x, min(count, len(x)), "spread", 0)
    labels, squares = cluster_steps.join(x, centres)
    told = [(labels, centres, squares.sum())]
    for _ in range(100):
        centres = cluster_steps.move(x, labels, centres)
        labels, squares = cluster_steps.join(x, centres)
        told.append((labels, centres, squares.sum()))
        if (labels == told[-2][0]).all():
            break
    return {
        "labels": [one[:MOST_MAPPED].tolist() for one, _centres, _all in told],
        "centres": [one.tolist() for _labels, one, _all in told],
        "sizes": [
            np.bincount(one, minlength=len(centres)).tolist() for one, _centres, _all in told
        ],
        "squares": [float(one) for _labels, _centres, one in told],
    }
