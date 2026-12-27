"""Algorithms that choose the length of the step for each variable on its own."""

import numpy as np

from algorithms.base_algorithm import BaseAlgorithm, Hyperparameter, learning_rate

NOTHING = 0.0
TINY = 1e-8


class RMSProp(BaseAlgorithm):
    name = "RMSProp"
    label = "RMSProp"
    formula = "s ← decay · s + (1 − decay) · slope²\nw ← w − rate · slope / √s"
    description = "Divides each step by the usual slope, so steep and flat directions move alike."
    side_by_side = True
    hyperparameters = (
        learning_rate(0.05),
        Hyperparameter("decay", "Decay", 0.9, 0, 0.9999),
    )

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        decay = self.settings["decay"]
        squares = decay * memory.get("squares", NOTHING) + (1 - decay) * slope**2
        memory["squares"] = squares
        return current_w - self.settings["learning_rate"] * slope / (np.sqrt(squares) + TINY)

    def bowl(self, model, data, w, slope, after):
        # As wide in every direction as the usual slopes there allow.
        step = after - w
        return np.diag(-slope / step) if step.all() and slope.all() else None


class Adam(BaseAlgorithm):
    name = "Adam"
    label = "Adam"
    formula = "m, s ← running means of slope and slope²\nw ← w − rate · m / √s"
    description = "Momentum and RMSProp together. The usual choice for neural networks."
    side_by_side = True
    hyperparameters = (
        learning_rate(0.2),
        Hyperparameter("beta1", "Memory of the slope", 0.9, 0, 0.9999),
        Hyperparameter("beta2", "Memory of its size", 0.999, 0, 0.99999),
    )

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        beta1, beta2 = self.settings["beta1"], self.settings["beta2"]
        mean = beta1 * memory.get("mean", NOTHING) + (1 - beta1) * slope
        squares = beta2 * memory.get("squares", NOTHING) + (1 - beta2) * slope**2
        # Counted from the first step with an empty memory, not from the start of the run.
        taken = memory.get("taken", np.zeros(1)) + 1
        memory.update(mean=mean, squares=squares, taken=taken)
        # Both averages start at 0 and are too small at first. This makes up for it.
        mean = mean / (1 - beta1 ** taken[0])
        squares = squares / (1 - beta2 ** taken[0])
        return current_w - self.settings["learning_rate"] * mean / (np.sqrt(squares) + TINY)
