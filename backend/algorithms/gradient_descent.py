"""Plain gradient descent and the versions that remember where they were going."""

from functools import lru_cache

import numpy as np

from algorithms.base_algorithm import SEED, BaseAlgorithm, Hyperparameter, rated

NOTHING = 0.0


class GradientDescent(BaseAlgorithm):
    name = "GradientDescent"
    label = "Gradient descent"
    formula = "w ← w − rate · slope"
    description = "Walks against the slope. The steeper the ground, the longer the step."
    follows_slope = True
    side_by_side = True
    hyperparameters = rated(0.1)

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        return current_w - self.rate(iteration) * slope

    def bowl(self, model, data, w, slope, after, iteration):
        # Equally steep in all directions. A small rate believes in a narrow one.
        rate = self.rate(iteration)
        return np.eye(2) / rate if rate else None


class StochasticGradientDescent(BaseAlgorithm):
    name = "StochasticGradientDescent"
    label = "Stochastic gradient descent"
    formula = "w ← w − rate · slope of a few rows"
    description = (
        "Looks at a few rows per step, and at every row once per epoch. "
        "Cheap, but the path trembles."
    )
    follows_slope = True
    hyperparameters = rated(
        0.05,
        Hyperparameter("batch_size", "Rows per step", 16, 1, 100_000, whole=True),
        SEED,
    )
    needs_data = True

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data.take(self.rows(data, iteration)), current_w)
        return current_w - self.rate(iteration) * slope

    def rows(self, data, iteration):
        epoch, part = divmod(iteration, self._steps_per_epoch(data))
        size = self.settings["batch_size"]
        return _shuffled(self.settings["seed"], epoch, data.size)[part * size : (part + 1) * size]

    def _steps_per_epoch(self, data):
        return -(-data.size // self.settings["batch_size"])

    def epochs(self, iteration, data):
        full, part = divmod(iteration, self._steps_per_epoch(data))
        return full + part * self.settings["batch_size"] / data.size


@lru_cache(maxsize=4)
def _shuffled(seed: int, epoch: int, rows: int) -> np.ndarray:
    """Every epoch reads each row once, in an order of its own.

    The seed and the epoch decide the order, so a run can be repeated exactly.
    """
    return np.random.default_rng([seed, epoch]).permutation(rows)


class Momentum(BaseAlgorithm):
    name = "Momentum"
    label = "Momentum"
    formula = "v ← momentum · v − rate · slope\nw ← w + v"
    description = "Rolls like a ball: earlier steps carry on. Fast in long valleys, may overshoot."
    follows_slope = True
    side_by_side = True
    hyperparameters = rated(
        0.05,
        Hyperparameter("momentum", "Momentum", 0.9, 0, 0.999),
    )

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        kept = self.settings["momentum"] * memory.get("velocity", NOTHING)
        memory["velocity"] = kept - self.rate(iteration) * slope
        return current_w + memory["velocity"]


class Nesterov(BaseAlgorithm):
    name = "Nesterov"
    label = "Nesterov momentum"
    formula = "v ← momentum · v − rate · slope at (w + momentum · v)\nw ← w + v"
    description = "Momentum that measures the slope where it is about to be. Overshoots less."
    follows_slope = True
    side_by_side = True
    hyperparameters = Momentum.hyperparameters

    def step(self, model, data, current_w, iteration, memory):
        kept = self.settings["momentum"] * memory.get("velocity", NOTHING)
        slope = model.calculate_gradient_at_point(data, current_w + kept)
        memory["velocity"] = kept - self.rate(iteration) * slope
        return current_w + memory["velocity"]


class AveragedSGD(StochasticGradientDescent):
    name = "AveragedSGD"
    label = "SGD with an average"
    formula = "v ← v − rate · slope of a few rows at v\nw ← mean of all v"
    description = (
        "The small ball trembles as stochastic gradient descent does. The large one stands at the "
        "mean of all its places, where the trembling cancels out."
    )
    hyperparameters = (
        *StochasticGradientDescent.hyperparameters[:2],
        Hyperparameter("begin", "Steps before the mean", 20, 0, 100_000, whole=True),
        *StochasticGradientDescent.hyperparameters[2:],
    )
    company_shape = "points"

    def step(self, model, data, current_w, iteration, memory):
        walker = super().step(model, data, memory.get("walker", current_w), iteration, memory)
        taken = memory.get("taken", np.zeros(1)) + 1
        memory.update(walker=walker, taken=taken)
        inside = taken[0] - self.settings["begin"]
        return walker if inside <= 1 else current_w + (walker - current_w) / inside

    def company(self, memory):
        return memory["walker"][None] if "walker" in memory else None


class SharpnessAware(BaseAlgorithm):
    name = "SharpnessAware"
    label = "Sharpness-aware (SAM)"
    formula = "u = w + reach · slope / |slope|\nw ← w − rate · slope at u"
    description = (
        "First looks a little uphill, at the small ball, and uses the slope from there. Narrow "
        "valleys push it out, wide ones keep it."
    )
    follows_slope = True
    hyperparameters = rated(0.05, Hyperparameter("reach", "Reach uphill", 0.1, 0, 100))
    company_shape = "points"

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        length = np.linalg.norm(slope, axis=0)
        up = current_w + self.settings["reach"] * slope / np.where(length > 0, length, 1.0)
        memory["up"] = up
        return current_w - self.rate(iteration) * model.calculate_gradient_at_point(data, up)

    def company(self, memory):
        return memory["up"][None] if "up" in memory else None
