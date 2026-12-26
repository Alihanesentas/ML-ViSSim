import numpy as np

from algorithms.base_algorithm import BaseAlgorithm


class BruteForce(BaseAlgorithm):
    """Try the points of a grid one after another, wherever the walk stands."""

    name = "BruteForce"
    bound = 10.0

    def __init__(self, hyperparameters: dict):
        super().__init__(hyperparameters)
        # The Unity client always sends this field, as 0 when nobody chose a value.
        if hyperparameters.get("resolution") == 0:
            hyperparameters = self.hyperparameters = {**hyperparameters, "resolution": 20}
        self.resolution = int(self.number("resolution", 20, 2, 200))

    def step(self, model, data, current_w, iteration):
        row, column = divmod(iteration % self.resolution**2, self.resolution)
        axis = np.linspace(-self.bound, self.bound, self.resolution)
        return np.array([axis[row], axis[column]])
