"""One group at one moment, for which mealpy and the app say where everybody goes next."""

import numpy as np

HERD = np.array([[0.3, -1.2], [1.5, 0.4], [-0.8, 0.9], [0.1, 0.7], [-1.6, -0.5], [1.1, -1.7]])
HEIGHTS = np.array([2.0, 0.5, 3.0, 1.0, 4.0, 2.5])
SHARE = 0.2  # of the time that is over


def averages(places):
    """The mean of every number and of its square, over all draws."""
    return np.stack([places.mean(axis=0), (places**2).mean(axis=0)])
