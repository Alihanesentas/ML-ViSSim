from algorithms.base_algorithm import BaseAlgorithm, Hyperparameter
from models.base_model import newton_step


class Newton(BaseAlgorithm):
    name = "Newton"
    label = "Newton's method"
    formula = "w ← w − step length · slope / curvature"
    description = "Uses the curvature as well. One step is enough for a perfect bowl."
    hyperparameters = (Hyperparameter("damping", "Step length", 1.0, 0, 1),)

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        step, _curvature = newton_step(slope, model.calculate_hessian(data, current_w))
        return current_w + self.settings["damping"] * step
