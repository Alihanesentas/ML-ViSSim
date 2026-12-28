"""The same training from many beginnings, to see how much of its success was luck.

Only the first weights and the order of the points differ. All networks take their steps together,
in one calculation, so sixteen of them take only a few times as long as one.
"""

from dataclasses import replace
from functools import partial

import numpy as np

from core.errors import InvalidInput
from models.activations import sigmoid
from models.own_activation import activation_of
from services.data.plane_data import Points
from services.networks.optimizers import OPTIMIZERS, Steps, points_per_step
from services.networks.training_service import Net, Plan, _bytes, _frames, _grid, walk

MANY = 16
SIDE = 28
MOST_FRAMES = 60
MOST_WORK = 4e9
TOO_LARGE = 1e8


def train_many(plan: Plan, seen: Points, unseen: Points) -> dict:
    """Sixteen networks. Their seeds are the block of sixteen that the seed of the plan lies in."""
    net = Net(plan.layers, activation_of(plan.activation), plan.features)
    if net.count * seen.y.size * plan.epochs * MANY > MOST_WORK:
        raise InvalidInput("Sixteen such trainings take too long: use fewer epochs or neurons")
    first = plan.seed // MANY * MANY
    plans = [replace(plan, seed=first + k) for k in range(MANY)]
    frames = _frames(plan.epochs + 1, plan.epochs, MOST_FRAMES)
    grid = _grid(SIDE)
    pictures, right = [], {"right_seen": [], "right_unseen": []}
    ended = [None] * MANY
    for epoch, w, alive in walk_many(net, plans, seen):
        for k in np.flatnonzero(~alive):
            ended[k] = epoch if ended[k] is None else ended[k]
        if epoch not in frames:
            continue
        pictures.append(_bytes(sigmoid(net.outputs(w, grid)[-1][..., 0])))
        for name, points in (("right_seen", seen), ("right_unseen", unseen)):
            says = net.outputs(w, points.x)[-1][..., 0] > 0
            right[name].append((says == (points.y == 1)).mean(axis=-1).tolist())
    return {
        "seeds": [p.seed for p in plans],
        "epochs": frames,
        "side": SIDE,
        "pictures": pictures,
        **right,
        # The epoch in which the numbers of a network became too large, or None.
        "ended": ended,
    }


def train_algorithms(plan: Plan, seen: Points, unseen: Points) -> dict:
    """The same network once with every algorithm, each at the learning rate that suits it.

    All of them begin with the same numbers and read the points in the same order.
    """
    net = Net(plan.layers, activation_of(plan.activation), plan.features)
    if net.count * seen.y.size * plan.epochs * len(OPTIMIZERS) > MOST_WORK:
        raise InvalidInput("So many trainings take too long: use fewer epochs or neurons")
    frames = _frames(plan.epochs + 1, plan.epochs, MOST_FRAMES)
    grid, pictures, right, ended = _grid(SIDE), [], {"right_seen": [], "right_unseen": []}, []
    for name, optimizer in OPTIMIZERS.items():
        path, _ = walk(net, replace(plan, optimizer=name, rate=optimizer.rate), seen)
        ended.append(len(path) if len(path) <= plan.epochs else None)
        # A training whose numbers became too large stays as it was one epoch before.
        w = path[[min(epoch, len(path) - 1) for epoch in frames]]
        pictures.append(sigmoid(net.outputs(w, grid)[-1][..., 0]))
        for part, points in (("right_seen", seen), ("right_unseen", unseen)):
            says = net.outputs(w, points.x)[-1][..., 0] > 0
            right[part].append((says == (points.y == 1)).mean(axis=-1))
    return {
        "algorithms": list(OPTIMIZERS),
        "epochs": frames,
        "side": SIDE,
        "pictures": [_bytes(picture) for picture in np.stack(pictures, axis=1)],
        **{name: np.stack(shares, axis=1).tolist() for name, shares in right.items()},
        "ended": ended,
    }


def walk_many(net: Net, plans: list[Plan], seen: Points, own: np.ndarray | None = None):
    """After every epoch: its number, all numbers of all networks, and which of them still learn.

    `own` holds the rows that each network learns from, shape (networks, rows). Without it all of
    them learn from all rows. A network whose numbers become too large stays as it was one epoch
    before.
    """
    if own is None:
        own = np.tile(np.arange(seen.y.size), (len(plans), 1))
    plan, rows = plans[0], own.shape[1]
    rngs = [np.random.default_rng(p.seed) for p in plans]
    w = np.stack([net.begin(plan.beginning, rng) for rng in rngs])
    net.check(w)
    alive = np.ones(len(plans), bool)
    batch = points_per_step(plan, rows)
    move = Steps(plan, net, plan.epochs * -(-rows // batch))
    yield 0, w, alive
    for epoch in range(1, plan.epochs + 1):
        before, order = (
            w,
            np.stack([mine[rng.permutation(rows)] for mine, rng in zip(own, rngs, strict=True)]),
        )
        with np.errstate(all="ignore"):
            for i in range(0, rows, batch):
                part = order[:, i : i + batch]
                w = move(w, partial(net.slope, x=seen.x[part], y=seen.y[part]))
        small = np.isfinite(w).all(axis=1) & (np.abs(w).max(axis=1) <= TOO_LARGE)
        alive = alive & small & net.sound(w)
        w = np.where(alive[:, None], w, before)
        yield epoch, w, alive
