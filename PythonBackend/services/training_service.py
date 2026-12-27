"""Trains a whole neural network, with every weight, and keeps what it was after every epoch."""

from base64 import b64encode
from dataclasses import dataclass

import numpy as np

from errors import InvalidInput
from models.activations import ACTIVATIONS, Activation, sigmoid
from services import folding
from services.features import PLANE
from services.features import seen as features_of
from services.plane_data import Points

REACH = 1.8  # the pictures show both features from -REACH to REACH
MOST_FRAMES = 100
MOST_WORK = 4e9
OPTIMIZERS = {
    "adam": "Adam",
    "momentum": "Momentum",
    "sgd": "Gradient descent",
}
BEGINNINGS = {
    "xavier": ("Xavier", lambda into, out: np.sqrt(2 / (into + out))),
    "he": ("He", lambda into, out: np.sqrt(2 / into)),
    "small": ("Too small (0.01)", lambda into, out: 0.01),
    "large": ("Too large (3)", lambda into, out: 3.0),
}


@dataclass(frozen=True)
class Plan:
    """Everything that decides how a training goes. The same plan gives the same numbers."""

    layers: tuple[int, ...] = (8, 8)
    activation: str = "tanh"
    beginning: str = "xavier"
    optimizer: str = "adam"
    rate: float = 0.01
    batch: int = 32
    penalty: float = 0.0
    epochs: int = 200
    seed: int = 0
    features: tuple[str, ...] = PLANE


class Net:
    """All weights and shifts lie in one long list: a training is a path through one space.

    Points are always given as places on the plane. The first layer sees the features of them.
    """

    def __init__(self, layers: tuple[int, ...], activation: Activation, features=PLANE):
        self.features = tuple(features)
        self.sizes = (len(self.features), *layers, 1)
        self.activation = activation
        self._cuts, at = [], 0
        for into, out in zip(self.sizes, self.sizes[1:], strict=False):
            middle, end = at + into * out, at + into * out + out
            self._cuts.append((slice(at, middle), slice(middle, end)))
            at = end
        self.count = at

    def parts(self, numbers: np.ndarray):
        """The weights (into, out) and shifts of every layer, as views into the list."""
        shapes = zip(self._cuts, self.sizes, self.sizes[1:], strict=False)
        lead = numbers.shape[:-1]
        return [
            (numbers[..., w].reshape(*lead, into, out), numbers[..., b])
            for (w, b), into, out in shapes
        ]

    def begin(self, kind: str, rng) -> np.ndarray:
        numbers = np.zeros(self.count)
        for weights, _shifts in self.parts(numbers):
            weights[:] = rng.normal(size=weights.shape) * BEGINNINGS[kind][1](*weights.shape)
        return numbers

    def outputs(self, numbers: np.ndarray, x: np.ndarray) -> list[np.ndarray]:
        """What every layer gives. The last one is the logit: above 0 means class 1."""
        given, out = features_of(x, self.features), []
        layers = self.parts(numbers)
        for k, (weights, shifts) in enumerate(layers):
            z = given @ weights + shifts[..., None, :]
            given = z if k == len(layers) - 1 else self.activation.bend(z)
            out.append(given)
        return out

    def loss(self, numbers: np.ndarray, points: Points) -> np.ndarray:
        """Mean cross-entropy. `numbers` can hold many networks: shape (..., count)."""
        z = self.outputs(numbers, points.x)[-1][..., 0]
        return np.logaddexp(0, np.where(points.y == 1, -z, z)).mean(axis=-1)

    def slope(self, numbers: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The slope of the loss in every direction, by backpropagation.

        With many networks, `numbers` has the shape (..., count), and each one has points of
        its own: x (..., rows, 2) and y (..., rows).
        """
        layers, given = self.parts(numbers), [features_of(x, self.features)]
        inputs = []
        for k, (weights, shifts) in enumerate(layers):
            inputs.append(given[-1] @ weights + shifts[..., None, :])
            given.append(inputs[-1] if k == len(layers) - 1 else self.activation.bend(inputs[-1]))
        lead = numbers.shape[:-1]
        slope = np.empty((*lead, self.count))
        back = (sigmoid(given[-1][..., 0]) - y)[..., None] / y.shape[-1]
        for k in reversed(range(len(layers))):
            into_weights, into_shifts = self._cuts[k]
            slope[..., into_weights] = (given[k].swapaxes(-1, -2) @ back).reshape(*lead, -1)
            slope[..., into_shifts] = back.sum(axis=-2)
            if k:
                back = (back @ layers[k][0].swapaxes(-1, -2)) * self.activation.slope(
                    inputs[k - 1], given[k]
                )
        return slope

    @property
    def is_weight(self) -> np.ndarray:
        mask = np.zeros(self.count)
        for weights, _shifts in self._cuts:
            mask[weights] = 1.0
        return mask


class TrainingService:
    def train(self, plan: Plan, seen: Points, unseen: Points, resolution: int = 41) -> dict:
        net = Net(plan.layers, ACTIVATIONS[plan.activation], plan.features)
        if net.count * seen.y.size * plan.epochs > MOST_WORK:
            raise InvalidInput("This training is too long: use fewer epochs, points or neurons")
        path, stopped = walk(net, plan, seen)
        with np.errstate(all="ignore"):
            history = _history(net, plan, path, seen, unseen)
        frames = _frames(len(path), history["best_epoch"])
        return {
            "numbers": net.count,
            "stopped": stopped,
            "history": history,
            "frames": [_picture(net, path, epoch) for epoch in frames],
            "reach": REACH,
            "folds": _folds(net, path[-1]),
            "surface": _surface(net, path, frames, seen, resolution),
        }


class Steps:
    """The steps of one training, or of many that go side by side."""

    def __init__(self, plan: Plan):
        self.plan, self.taken, self.speed, self.size = plan, 0, 0.0, 0.0

    def __call__(self, w: np.ndarray, slope: np.ndarray) -> np.ndarray:
        rate = self.plan.rate
        self.taken += 1
        if self.plan.optimizer == "sgd":
            return w - rate * slope
        if self.plan.optimizer == "momentum":
            self.speed = 0.9 * self.speed + slope
            return w - rate * self.speed
        self.speed = 0.9 * self.speed + 0.1 * slope
        self.size = 0.999 * self.size + 0.001 * slope**2
        even = np.sqrt(self.size / (1 - 0.999**self.taken)) + 1e-8
        return w - rate * self.speed / (1 - 0.9**self.taken) / even


def walk(net: Net, plan: Plan, seen: Points) -> tuple[np.ndarray, str]:
    """All numbers of the network after every epoch, the beginning first."""
    rng = np.random.default_rng(plan.seed)
    w = net.begin(plan.beginning, rng)
    decay = plan.penalty * net.is_weight
    move, path = Steps(plan), [w.copy()]
    rows = seen.y.size
    batch = min(plan.batch, rows)
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(plan.epochs):
            order = rng.permutation(rows)
            for i in range(0, rows, batch):
                part = order[i : i + batch]
                w = move(w, net.slope(w, seen.x[part], seen.y[part]) + decay * w)
            if not np.isfinite(w).all() or np.abs(w).max() > 1e8:
                return np.array(path), "diverged"
            path.append(w.copy())
    return np.array(path), "finished"


def _history(net: Net, plan: Plan, path: np.ndarray, seen: Points, unseen: Points) -> dict:
    """What every epoch ended with. The losses are those of all rows, without the penalty."""
    losses = {"loss_seen": [], "loss_unseen": [], "right_seen": [], "right_unseen": []}
    slopes = []
    for w in path:
        for name, points in (("seen", seen), ("unseen", unseen)):
            z = net.outputs(w, points.x)[-1][:, 0]
            losses[f"loss_{name}"].append(
                float(np.logaddexp(0, np.where(points.y == 1, -z, z)).mean())
            )
            losses[f"right_{name}"].append(float(((z > 0) == (points.y == 1)).mean()))
        slope = net.slope(w, seen.x, seen.y)
        slopes.append([float(np.linalg.norm(weights)) for weights, _shifts in net.parts(slope)])
    return {
        **losses,
        # The length of the slope of the weights of every layer, the first layer first.
        "slopes": np.array(slopes).T.tolist(),
        "best_epoch": int(np.argmin(losses["loss_unseen"])),
    }


def _frames(count: int, best: int, most: int = MOST_FRAMES) -> list[int]:
    """The epochs to show. Most happens early, so the first ones are not left out."""
    if count <= most:
        return list(range(count))
    early = np.geomspace(1, count, most // 2) - 1
    even = np.linspace(0, count - 1, most // 2 - 1)
    return sorted({best, *np.concatenate([early, even]).round().astype(int).tolist()})


def _grid(side: int) -> np.ndarray:
    """Places from the top left to the bottom right, as a picture is drawn."""
    line = (np.arange(side) + 0.5) / side * 2 * REACH - REACH
    a, b = np.meshgrid(line, -line)
    return np.stack([a.ravel(), b.ravel()], axis=1)


OUTPUT_SIDE, NEURON_SIDE = 64, 20


def _picture(net: Net, path: np.ndarray, epoch: int) -> dict:
    """What the network and each of its neurons say about every place, one byte per place."""
    w = path[epoch]
    chance = sigmoid(net.outputs(w, _grid(OUTPUT_SIDE))[-1][:, 0])
    hidden = np.concatenate(net.outputs(w, _grid(NEURON_SIDE))[:-1], axis=1).T
    # Every neuron is shown from its own lowest to its own highest answer, around 0.
    most = np.maximum(np.abs(hidden).max(axis=1, keepdims=True), 1e-300)
    # A sigmoid lies between 0 and 1 already, with its middle at 0.5.
    shown = hidden if net.activation is ACTIVATIONS["sigmoid"] else (hidden / most + 1) / 2
    layers = net.parts(w)
    return {
        "epoch": epoch,
        "output": _bytes(chance),
        "neurons": _bytes(shown),
        "weights": [weights.round(4).tolist() for weights, _shifts in layers],
        "shifts": [shifts.round(4).tolist() for _weights, shifts in layers],
    }


def _bytes(parts: np.ndarray) -> str:
    return b64encode(np.round(parts * 255).astype(np.uint8).tobytes()).decode()


def _folds(net: Net, last: np.ndarray) -> list[dict]:
    places = _grid(folding.SIDE)
    return folding.views(net.outputs(last, places)[:-1], net.parts(last)[-1][0][:, 0], places)


def _surface(net: Net, path: np.ndarray, frames: list[int], seen: Points, side: int) -> dict:
    """The loss over the plane in which most of the training happened.

    The plane goes through the last result, along the two main directions of the way there. The
    training also moved in all the others, so its real loss can lie above or below this surface.
    """
    last = path[-1]
    away = path[frames] - last
    if len(frames) < 3 or not np.abs(away).max() > 0:
        raise InvalidInput("The training diverged at once: try a smaller learning rate")
    _, strength, directions = np.linalg.svd(away, full_matrices=False)
    directions = directions[:2]
    places = away @ directions.T
    low, high = places.min(axis=0), places.max(axis=0)
    room = np.maximum(0.25 * (high - low), 0.15 * (high - low).max())
    axes = [np.linspace(a, b, side) for a, b in zip(low - room, high + room, strict=True)]
    w0, w1 = np.meshgrid(*axes)
    flat = last + np.stack([w0.ravel(), w1.ravel()], axis=1) @ directions
    size = max(1, int(3e6 / seen.y.size / max(net.sizes)))
    with np.errstate(over="ignore", invalid="ignore"):
        cost = np.concatenate(
            [net.loss(flat[i : i + size], seen) for i in range(0, len(flat), size)]
        )
        real = (
            net.loss(path[frames], seen)
            if len(frames) * net.count < 1e6
            else np.array([net.loss(path[k], seen) for k in frames])
        )
        on_plane = net.loss(last + places @ directions, seen)
    return {
        "w0": axes[0].tolist(),
        "w1": axes[1].tolist(),
        "cost": cost.reshape(side, side).tolist(),
        "path0": places[:, 0].tolist(),
        "path1": places[:, 1].tolist(),
        "path_cost": real.tolist(),
        "plane_cost": on_plane.tolist(),
        # The share of the squared way that lies in this plane.
        "explained": float((strength[:2] ** 2).sum() / (strength**2).sum()),
    }
