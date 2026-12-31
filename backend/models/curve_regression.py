"""A curve through the origin. Its two terms overlap, which makes the valley long and narrow."""

import numpy as np

from core.hyperparameters import Hyperparameter
from models.two_terms import SETTINGS, TwoTerms


class CurveRegression(TwoTerms):
    """prediction = w0 * x + w1 * x^3, cost = sum((prediction - y)^2) / (2 n)"""

    name = "curve_regression"
    label = "Polynomial regression"
    hyperparameters = (Hyperparameter("power", "Power of x", 3, 2, 6, whole=True), *SETTINGS)

    def describe(self) -> None:
        super().describe()
        self.formula = f"y = w0 x + w1 x{'⁰¹²³⁴⁵⁶'[self.settings['power']]}"

    def columns(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return x, x ** self.settings["power"]
