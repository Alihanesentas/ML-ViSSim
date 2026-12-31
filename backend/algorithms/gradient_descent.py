"""Plain gradient descent and the versions that remember where they were going."""

from functools import lru_cache

import numpy as np

from algorithms.base_algorithm import SEED, BaseAlgorithm, Hyperparameter, rated

NOTHING = 0.0


class GradientDescent(BaseAlgorithm):
    name = "GradientDescent"
    label = "Gradient descent"
    formula = "w ← w − η · g"
    description = (
        "Moves against the gradient. The step length is proportional to the size of the gradient."
    )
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
    formula = "w ← w − η · g of a batch"
    description = (
        "Uses a small batch per step and every row once per epoch. Cheap steps, but a noisy path."
    )
    follows_slope = True
    hyperparameters = rated(
        0.05,
        Hyperparameter("batch_size", "Batch size", 16, 1, 100_000, whole=True),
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
    formula = "v ← μ · v − η · g\nw ← w + v"
    description = (
        "Accumulates past gradients in a velocity. Fast in long valleys, but it can overshoot."
    )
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
    formula = "v ← μ · v − η · g at (w + μ · v)\nw ← w + v"
    description = (
        "Momentum with the gradient taken at the predicted next position. Overshoots less."
    )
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
    label = "Averaged SGD"
    formula = "v ← v − η · g of a batch at v\nw ← mean of all v"
    description = (
        "The small marker is ordinary SGD. The large marker is the mean of all its positions, in "
        "which the noise cancels out."
    )
    hyperparameters = (
        *StochasticGradientDescent.hyperparameters[:2],
        Hyperparameter("begin", "Steps before averaging starts", 20, 0, 100_000, whole=True),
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
    formula = "u = w + ρ · g / |g|\nw ← w − η · g at u"
    description = (
        "Takes the gradient at a point slightly uphill (small ball). This favours flat "
        "minima over sharp ones."
    )
    follows_slope = True
    hyperparameters = rated(0.05, Hyperparameter("reach", "Radius ρ", 0.1, 0, 100))
    company_shape = "points"

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        length = np.linalg.norm(slope, axis=0)
        up = current_w + self.settings["reach"] * slope / np.where(length > 0, length, 1.0)
        memory["up"] = up
        return current_w - self.rate(iteration) * model.calculate_gradient_at_point(data, up)

    def company(self, memory):
        return memory["up"][None] if "up" in memory else None
