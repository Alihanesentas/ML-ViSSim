"""The cost as plain curves along one number, and the loss of single rows."""

from base64 import b64encode

import numpy as np

from models import BaseModel
from models.base_model import CHANCE
from services.dataset import Dataset
from services.simulation_service import finite

SIDE, FEWEST = 161, 41
# So many rows are drawn as dots on the loss curve.
MOST_ROWS = 150


def slices(model: BaseModel, data: Dataset, places: np.ndarray) -> dict:
    """Two cuts through the surface for every place, over the range of the whole surface.

    `along0` changes w0 and keeps the w1 of the place, `along1` the other way round. Each has
    `side` costs for a place.
    """
    view = model.view(data)
    # Where the surface takes long, the curves have fewer points, and every one is still exact.
    side = int(np.clip(model.finest_grid(data) ** 2 / (2 * len(places)), FEWEST, SIDE))
    w0, w1 = (np.linspace(c - h, c + h, side) for c, h in zip(view.center, view.half, strict=True))
    with np.errstate(all="ignore"):
        along0 = model.cost_map(data, *np.broadcast_arrays(w0, places[:, 1:2]))
        along1 = model.cost_map(data, *np.broadcast_arrays(places[:, 0:1], w1))
        loss = losses(model, data, places) if model.loss_axis else None
    return {
        "w0": w0.tolist(),
        "w1": w1.tolist(),
        "along0": pack(along0),
        "along1": pack(along1),
        "loss": loss,
    }


def losses(model: BaseModel, data: Dataset, places: np.ndarray) -> dict:
    """What single rows add to the cost at every place, without any penalty.

    `rows` has the errors of `count` rows and then their losses, place by place. The curves are
    those the rows lie on, over the range of the first place.
    """
    few = data
    if data.size > MOST_ROWS:
        few = data.take(np.linspace(0, data.size - 1, MOST_ROWS).astype(int))
    rows = np.array([model.row_losses(few, w) for w in places])
    if model.loss_axis == CHANCE:
        x = np.linspace(max(float(rows[0, 0].min()), 1e-6), 1.0, SIDE)
    else:
        # Close together around 0, where the errors gather while a model learns.
        x = np.linspace(-1, 1, SIDE) ** 3 * max(float(np.abs(rows[0, 0]).max()), 1e-9)
    curves = [finite(curve) for curve in model.loss_curves(x)]
    return {
        "axis": model.loss_axis,
        "count": few.size,
        "rows": pack(rows),
        "x": x.tolist(),
        "curves": curves,
    }


def pack(values: np.ndarray) -> str:
    return b64encode(np.asarray(values).astype("<f4").tobytes()).decode()
