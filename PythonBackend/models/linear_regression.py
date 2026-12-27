"""Straight line through one feature, with half the mean squared error as cost."""

import numpy as np

from models.two_terms import TwoTerms


class LinearRegression(TwoTerms):
    """prediction = w0 + w1 * x, cost = sum((prediction - y)^2) / (2 n)"""

    name = "linear_regression"
    label = "Linear regression"
    formula = "y = w0 + w1 x"

    def columns(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.ones(np.shape(x)), x
