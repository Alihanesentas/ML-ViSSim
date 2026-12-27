"""The ground that every step sees when it looks at a few rows only."""

from base64 import b64encode

import numpy as np

from algorithms import BaseAlgorithm
from errors import InvalidInput
from models import BaseModel
from services.dataset import Dataset

SIDE = 25
# The rows of a small batch are worth marking in the data. Those of a large one are everywhere.
MOST_ROWS = 64


def batch_grounds(
    model: BaseModel, algorithm: BaseAlgorithm, data: Dataset, first: int, count: int
) -> dict:
    """The surfaces of `count` steps, beginning with step `first`, over the range of the whole one.

    Each has `side` x `side` costs, row by row, w0 changing first. A cost that is no number is so
    in the answer as well.
    """
    view = model.view(data)
    w0, w1 = np.meshgrid(
        *(np.linspace(c - h, c + h, SIDE) for c, h in zip(view.center, view.half, strict=True))
    )
    costs, points = [], []
    for step in range(first, first + count):
        rows = algorithm.rows(data, step)
        if rows is None:
            raise InvalidInput(f"{algorithm.label} looks at every row in every step")
        few = data.take(rows)
        with np.errstate(all="ignore"):
            costs.append(model.cost_map(few, w0, w1))
        points.append(np.stack([few.x, few.y], axis=1).tolist() if rows.size <= MOST_ROWS else [])
    return {
        "first": first,
        "side": SIDE,
        "costs": b64encode(np.array(costs).astype("<f4").tobytes()).decode(),
        "points": points,
    }
