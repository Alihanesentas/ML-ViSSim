"""Facts about a cost surface that a walk can be measured against."""

import numpy as np

from models import BaseModel
from services.dataset import Dataset


def analyze(model: BaseModel, data: Dataset) -> dict:
    """The lowest point, the shape of the valley around it, and what that allows."""
    lowest = model.minimum(data)
    flattest, steepest = np.linalg.eigvalsh(model.calculate_hessian(data, lowest)).tolist()
    # Less curvature than rounding makes is none: the valley has a flat floor.
    flat = flattest <= steepest * data.size * np.finfo(float).eps
    limit = 2 / steepest if steepest > 0 else None
    return {
        "minimum": {
            "w": lowest.tolist(),
            "cost": model.calculate_cost(data, lowest),
            "places": [w.tolist() for w in model.lowest_places(data)],
        },
        "curvature": [0.0 if flat else flattest, steepest],
        "condition_number": None if flat else steepest / flattest,
        "learning_rate": {
            # Above this, plain gradient descent moves away from the lowest point.
            "largest_stable": limit,
            "fastest": 2 / (steepest + flattest) if steepest > 0 else None,
            "suggested": model.learning_rate or suggested_learning_rate(limit),
        },
        "gradient_error": gradient_error(model, data),
    }


def suggested_learning_rate(limit: float | None) -> float:
    """0.1, or half of the limit if that is less, rounded down to one digit."""
    if limit is None or limit >= 0.2:
        return 0.1
    digit = 10 ** np.floor(np.log10(limit / 2))
    return float(np.floor(limit / 2 / digit) * digit)


def gradient_error(model: BaseModel, data: Dataset, points: int = 32, bound: float = 10.0) -> float:
    """Largest relative difference between the slope formula and the slope of the cost itself."""
    worst = 0.0
    for w in np.random.default_rng(0).uniform(-bound, bound, (points, 2)):
        formula = model.calculate_gradient_at_point(data, w)
        measured = np.zeros(2)
        for i in range(2):
            h = np.zeros(2)
            h[i] = np.cbrt(np.finfo(float).eps) * max(1.0, abs(w[i]))
            up, down = w + h, w - h
            rise = model.calculate_cost(data, up) - model.calculate_cost(data, down)
            measured[i] = rise / (up[i] - down[i])
        scale = max(np.linalg.norm(formula), np.linalg.norm(measured), 1e-12)
        worst = max(worst, float(np.linalg.norm(formula - measured) / scale))
    return worst
