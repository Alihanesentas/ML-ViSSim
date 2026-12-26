"""Plain gradient descent and the versions that remember where they were going."""

import numpy as np

from algorithms.base_algorithm import SEED, BaseAlgorithm, Hyperparameter, learning_rate

NOTHING = np.zeros(2)


class GradientDescent(BaseAlgorithm):
    name = "GradientDescent"
    label = "Gradient descent"
    formula = "w ← w − rate · slope"
    description = "Walks against the slope. The steeper the ground, the longer the step."
    follows_slope = True
    hyperparameters = (learning_rate(0.1),)

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        return current_w - self.settings["learning_rate"] * slope


class StochasticGradientDescent(BaseAlgorithm):
    name = "StochasticGradientDescent"
    label = "Stochastic gradient descent"
    formula = "w ← w − rate · slope of a few rows"
    description = "Looks at a few random rows per step. Cheap, but the path trembles."
    follows_slope = True
    hyperparameters = (
        learning_rate(0.05),
        Hyperparameter("batch_size", "Rows per step", 16, 1, 100_000, whole=True),
        SEED,
    )
    needs_data = True

    def step(self, model, data, current_w, iteration, memory):
        # The seed and the step number choose the rows, so a run can be repeated exactly.
        rng = np.random.default_rng([self.settings["seed"], iteration])
        rows = rng.choice(data.size, min(self.settings["batch_size"], data.size), replace=False)
        slope = model.calculate_gradient_at_point(data.take(rows), current_w)
        return current_w - self.settings["learning_rate"] * slope


class Momentum(BaseAlgorithm):
    name = "Momentum"
    label = "Momentum"
    formula = "v ← momentum · v − rate · slope\nw ← w + v"
    description = "Rolls like a ball: earlier steps carry on. Fast in long valleys, may overshoot."
    follows_slope = True
    hyperparameters = (
        learning_rate(0.05),
        Hyperparameter("momentum", "Momentum", 0.9, 0, 0.999),
    )

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        kept = self.settings["momentum"] * memory.get("velocity", NOTHING)
        memory["velocity"] = kept - self.settings["learning_rate"] * slope
        return current_w + memory["velocity"]


class Nesterov(BaseAlgorithm):
    name = "Nesterov"
    label = "Nesterov momentum"
    formula = "v ← momentum · v − rate · slope at (w + momentum · v)\nw ← w + v"
    description = "Momentum that measures the slope where it is about to be. Overshoots less."
    follows_slope = True
    hyperparameters = Momentum.hyperparameters

    def step(self, model, data, current_w, iteration, memory):
        kept = self.settings["momentum"] * memory.get("velocity", NOTHING)
        slope = model.calculate_gradient_at_point(data, current_w + kept)
        memory["velocity"] = kept - self.settings["learning_rate"] * slope
        return current_w + memory["velocity"]
