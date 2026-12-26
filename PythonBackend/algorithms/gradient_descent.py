
from algorithms.base_algorithm import BaseAlgorithm


class GradientDescent(BaseAlgorithm):
    """Walk against the slope, as far as the learning rate says."""

    name = "GradientDescent"

    def __init__(self, hyperparameters: dict):
        super().__init__(hyperparameters)
        # 0 is allowed: the Unity client uses it to ask for the cost of a point without moving.
        self.learning_rate = self.number("learning_rate", 0.01, 0, 1e6)

    def step(self, model, data, current_w, iteration):
        return current_w - self.learning_rate * model.calculate_gradient_at_point(data, current_w)
