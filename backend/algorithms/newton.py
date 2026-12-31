import numpy as np

from algorithms.base_algorithm import CURVED, BaseAlgorithm, Hyperparameter
from models.base_model import newton_step


class Newton(BaseAlgorithm):
    name = "Newton"
    label = "Newton's method"
    formula = "w ← w − length · H⁻¹ · g"
    description = (
        "Uses the second derivatives (Hessian). On a quadratic surface one step is enough."
    )
    family = CURVED
    hyperparameters = (Hyperparameter("damping", "Step length", 1.0, 0, 1),)

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        step, _curvature = newton_step(slope, model.calculate_hessian(data, current_w))
        return current_w + self.settings["damping"] * step

    def bowl(self, model, data, w, slope, after, iteration):
        # The curvature of the ground itself. Where it bends down, the step takes it for a bowl
        # all the same, or it would walk uphill.
        hessian = model.calculate_hessian(data, w)
        if not np.isfinite(hessian).all():
            return None
        curvature, directions = np.linalg.eigh(hessian)
        return directions @ np.diag(np.abs(curvature)) @ directions.T
