"""Ways to look for the lowest point without using the slope. Slow, and good for comparing."""

import numpy as np

from algorithms.base_algorithm import BLIND, SEED, BaseAlgorithm, Hyperparameter
from core.told import equation, line

BOUND = Hyperparameter("bound", "Search from −b to b", 10, 0.001, 1000)


class BruteForce(BaseAlgorithm):
    name = "BruteForce"
    label = "Grid search"
    formula = "w ← next point of the grid"
    description = "Evaluates the points of a grid one after another."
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
        self.tell(
            lambda: [
                equation(
                    f"Grid point {iteration % n**2 + 1} of {n**2}",
                    line("w0 = 2*b*i/(n - 1) - b", axis[row], b=bound, i=row, n=n),
                    line("w1 = 2*b*j/(n - 1) - b", axis[column], b=bound, j=column, n=n),
                )
            ]
        )
        return np.array([axis[row], axis[column]])

    def finished(self, iteration):
        return iteration >= self.settings["resolution"] ** 2


class RandomSearch(BaseAlgorithm):
    name = "RandomSearch"
    label = "Random search"
    formula = "w ← w + random step, if the cost is lower there"
    description = "Proposes a random step and accepts it only if the cost is lower."
    family = BLIND
    hyperparameters = (Hyperparameter("reach", "Step size", 1.0, 1e-6, 1000), SEED)

    def step(self, model, data, current_w, iteration, memory):
        rng = np.random.default_rng([self.settings["seed"], iteration])
        new_w = current_w + self.settings["reach"] * rng.normal(size=current_w.size)
        lower = model.calculate_cost(data, new_w) < model.calculate_cost(data, current_w)
        return new_w if lower else current_w
