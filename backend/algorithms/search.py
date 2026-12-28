"""Ways to look for the lowest point without using the slope. Slow, and good for comparing."""

import numpy as np

from algorithms.base_algorithm import BLIND, SEED, BaseAlgorithm, Hyperparameter

BOUND = Hyperparameter("bound", "Search from −b to b", 10, 0.001, 1000)


class BruteForce(BaseAlgorithm):
    name = "BruteForce"
    label = "Brute force"
    formula = "w ← next point of the grid"
    description = "Tries the points of a grid one after another, wherever the walk stands."
    family = BLIND
    any_count = False
    hyperparameters = (
        Hyperparameter("resolution", "Points per side", 20, 2, 200, whole=True),
        BOUND,
    )

    def __init__(self, given: dict):
        # Some clients always send this field, as 0 when nobody chose a value.
        if given.get("resolution") == 0:
            given = {key: value for key, value in given.items() if key != "resolution"}
        super().__init__(given)

    def step(self, model, data, current_w, iteration, memory):
        n, bound = self.settings["resolution"], self.settings["bound"]
        row, column = divmod(iteration % n**2, n)
        axis = np.linspace(-bound, bound, n)
        return np.array([axis[row], axis[column]])

    def finished(self, iteration):
        return iteration >= self.settings["resolution"] ** 2


class RandomSearch(BaseAlgorithm):
    name = "RandomSearch"
    label = "Random search"
    formula = "w ← w + a random step, if the cost is lower there"
    description = "Jumps to a random place near by and stays there only if it is lower."
    family = BLIND
    hyperparameters = (Hyperparameter("reach", "Length of a jump", 1.0, 1e-6, 1000), SEED)

    def step(self, model, data, current_w, iteration, memory):
        rng = np.random.default_rng([self.settings["seed"], iteration])
        new_w = current_w + self.settings["reach"] * rng.normal(size=current_w.size)
        lower = model.calculate_cost(data, new_w) < model.calculate_cost(data, current_w)
        return new_w if lower else current_w
