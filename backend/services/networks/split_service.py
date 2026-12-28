"""Points parted into train, validation and test, and what the three scores are worth.

Sixteen networks learn next to each other. Either each one gets a split of its own, which shows how
much a score depends on the points that happen to lie in a part, or all get the same split and begin
with other numbers, which shows what happens to the score that one chooses by.
"""

from dataclasses import replace

import numpy as np

from core.errors import InvalidInput
from core.packing import packed_bytes
from models.activations import sigmoid
from models.own_activation import activation_of
from services.data.plane_data import Points
from services.networks.many_networks import MANY, MOST_WORK, SIDE, walk_many
from services.networks.training_service import Net, Plan, _bytes, _frames, _grid

PARTS = ("train", "validation", "test")
VARY = ("split", "start")


def divide(rows: int, validation: float, test: float, seed: int) -> list[np.ndarray]:
    """The rows of the three parts. Another share for validation leaves the test as it is."""
    order = np.random.default_rng([seed, 1]).permutation(rows)
    tested = max(1, round(test * rows))
    chosen = tested + max(1, round(validation * rows))
    return [order[chosen:], order[tested:chosen], order[:tested]]


def train_splits(
    plan: Plan,
    points: Points,
    world: Points,
    validation: float,
    test: float,
    seed: int,
    vary: str = "split",
) -> dict:
    """`world` holds many more points of the same kind: the score on them is the one to guess."""
    net = Net(plan.layers, activation_of(plan.activation), plan.features)
    rows = points.y.size
    if net.count * rows * plan.epochs * MANY > MOST_WORK:
        raise InvalidInput("Sixteen such trainings take too long: use fewer epochs or neurons")
    first = (seed if vary == "split" else plan.seed) // MANY * MANY
    seeds = list(range(first, first + MANY))
    plans = [replace(plan, seed=one) if vary == "start" else plan for one in seeds]
    splits = [divide(rows, validation, test, one if vary == "split" else seed) for one in seeds]
    parts = {name: np.stack([split[k] for split in splits]) for k, name in enumerate(PARTS)}
    frames, grid = _frames(plan.epochs + 1, plan.epochs), _grid(SIDE)
    pictures, hits = [], []
    right, loss = ({name: [] for name in (*PARTS, "world")} for _ in range(2))
    ended = [None] * MANY
    for epoch, w, alive in walk_many(net, plans, points, parts["train"]):
        for k in np.flatnonzero(~alive):
            ended[k] = epoch if ended[k] is None else ended[k]
        if epoch not in frames:
            continue
        pictures.append(_bytes(sigmoid(net.outputs(w, grid)[-1][..., 0])))
        good, costs = _marks(net, w, points)
        hits.append(packed_bytes(np.packbits(good, axis=-1)))
        for name, own in parts.items():
            right[name].append(np.take_along_axis(good, own, axis=1).mean(axis=1).tolist())
            loss[name].append(np.take_along_axis(costs, own, axis=1).mean(axis=1).tolist())
        good, costs = _marks(net, w, world)
        right["world"].append(good.mean(axis=1).tolist())
        loss["world"].append(costs.mean(axis=1).tolist())
    member = np.empty((MANY, rows), np.uint8)
    for k, own in enumerate(parts.values()):
        np.put_along_axis(member, own, k, axis=1)
    return {
        "vary": vary,
        "seeds": seeds,
        "epochs": frames,
        "side": SIDE,
        "points": {"x": points.x.tolist(), "y": points.y.tolist()},
        "sizes": {name: own.shape[1] for name, own in parts.items()} | {"world": world.y.size},
        # For every network the part of every point, as a number: the place in PARTS.
        "parts": packed_bytes(member),
        "pictures": pictures,
        # For every frame and network one bit per point: whether its answer is right.
        "hits": hits,
        "right": right,
        "loss": loss,
        # The frame with the lowest loss on the validation points: there one would stop.
        "best": np.argmin(loss["validation"], axis=0).tolist(),
        "ended": ended,
    }


def _marks(net: Net, w: np.ndarray, points: Points) -> tuple[np.ndarray, np.ndarray]:
    """For every network and point: whether its answer is right, and its cross-entropy."""
    z, one = net.outputs(w, points.x)[-1][..., 0], points.y == 1
    return (z > 0) == one, np.logaddexp(0, np.where(one, -z, z))
