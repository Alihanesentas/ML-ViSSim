"""From where to look at a layer, so that one can see how the network folds the plane of the data.

A layer with n neurons moves every point of the data to a place in n directions. Only three of them
fit into a picture. The ones that hold most of the last network are taken for the whole training, so
that nothing jumps while it learns.
"""

import numpy as np

SIDE = 25


def views(layers: list[np.ndarray], asks: np.ndarray, places: np.ndarray) -> list[dict]:
    """For every hidden layer the directions to look along, shape (3, neurons), and what they hold.

    The second direction points up in the picture.

    layers: what the neurons of every layer answer to the places, shape (places, neurons)
    asks: the weights with which the last neuron looks at the last hidden layer. There, up is
        the direction in which its answer grows, so a level plane parts what it separates.
    """
    before = np.zeros((len(places), 3))
    before[:, [0, 2]] = places
    found = []
    for k, answers in enumerate(layers):
        away = answers - answers.mean(axis=0)
        view = np.zeros((3, answers.shape[1]))
        if k < len(layers) - 1:
            view = _turned(_main(away, 3), away, before)
        else:
            view[1] = asks / (np.linalg.norm(asks) or 1)
            rest = away - np.outer(away @ view[1], view[1])
            view[[0, 2]] = _turned(_main(rest, 2), rest, before[:, [0, 2]])
        before = away @ view.T
        whole = (away**2).sum()
        shown = float((before**2).sum() / whole) if whole > 0 else 1.0
        found.append({"directions": view.round(4).tolist(), "shown": min(shown, 1.0)})
    return found


def _main(away: np.ndarray, count: int) -> np.ndarray:
    """The directions in which the places differ most. Those without any difference are 0."""
    _, strength, directions = np.linalg.svd(away, full_matrices=False)
    real = strength[:count] > 1e-9 * max(strength[0], 1e-300)
    view = np.zeros((count, away.shape[1]))
    view[: len(real)][real] = directions[:count][real]
    return view


def _turned(view: np.ndarray, away: np.ndarray, before: np.ndarray) -> np.ndarray:
    """Any turn of these directions shows as much. The one that is nearest to the picture of the
    layer before lets the eye follow every point."""
    u, _, v = np.linalg.svd((away @ view.T).T @ before)
    return (u @ v).T @ view
