"""Facts about a cost surface that a walk can be measured against."""

import numpy as np

from models import BaseModel
from services.data.dataset import Dataset


def analyze(model: BaseModel, data: Dataset) -> dict:
    """The lowest point, the shape of the valley around it, and what that allows."""
    lowest = model.minimum(data)
    hessian = model.calculate_hessian(data, lowest)
    if not np.isfinite(hessian).all():
        hessian = np.zeros((2, 2))
    flattest, steepest = np.linalg.eigvalsh(hessian).tolist()
    if not np.isfinite([flattest, steepest]).all():
        flattest = steepest = 0.0
    # Less curvature than rounding makes is none: the valley has a flat floor.
    flat = flattest <= steepest * data.size * np.finfo(float).eps
    limit = 2 / steepest if steepest > 1e-300 else None
    return {
        "minimum": {
            "w": lowest.tolist(),
            "cost": model.calculate_cost(data, lowest),
            "is_bottom": model.has_lowest_point(data),
            "places": [w.tolist() for w in model.lowest_places(data)],
        },
        "curvature": [0.0 if flat else flattest, steepest],
        "condition_number": None if flat else steepest / flattest,
        "learning_rate": {
            # Above this, plain gradient descent moves away from the lowest point.
            "largest_stable": limit,
            "fastest": 2 / (steepest + max(flattest, 0)) if steepest > 1e-300 else None,
            "suggested": model.suggested_rate(data) or suggested_learning_rate(limit),
        },
        "gradient_error": gradient_error(model, data),
        "uncertainty": None if flat else uncertainty(model, data),
    }


def uncertainty(model: BaseModel, data: Dataset) -> dict | None:
    """How far the lowest point could lie elsewhere if the data had been collected again.

    This is the "sandwich" estimate: how much the slopes of the single rows scatter, seen through
    the curvature of the valley. It holds for outliers and uneven noise as well, and is an
    approximation that gets better with more rows.
    """
    lowest = model.minimum(data)
    slopes = model.row_slopes(data, lowest)
    if slopes is None or data.size < 10:
        return None
    slopes = slopes - slopes.mean(axis=0)
    hessian = model.calculate_hessian(data, lowest)
    through = np.linalg.solve(hessian, slopes.T)
    covariance = through @ through.T / (data.size * (data.size - 2))
    if not np.isfinite(covariance).all():
        return None
    spread, directions = np.linalg.eigh(covariance)
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    circle = np.stack([np.cos(angles), np.sin(angles)])
    # Of all points around the lowest one, 95 % lie within this many standard deviations.
    reach = np.sqrt(-2 * np.log(0.05))
    ring = directions @ (np.sqrt(np.maximum(spread, 0))[:, None] * circle) * reach
    return {
        "standard_error": np.sqrt(np.diag(covariance)).tolist(),
        # The 95 % region as steps away from the lowest point.
        "ring": ring.T.tolist(),
        # The true lowest point lies about this high in the valley, so going lower than this
        # fits the noise and not the rule behind the data.
        "cost": float(np.trace(hessian @ covariance)) / 2,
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
    center, half = model.where_to_check(data, bound)
    for part in np.random.default_rng(0).uniform(-1, 1, (points, 2)):
        w = center + half * part
        formula = model.calculate_gradient_at_point(data, w)
        measured = np.zeros(2)
        for i in range(2):
            h = np.zeros(2)
            h[i] = np.cbrt(np.finfo(float).eps) * max(1.0, abs(w[i]))
            up, down = w + h, w - h
            rise = model.calculate_cost(data, up) - model.calculate_cost(data, down)
            measured[i] = rise / (up[i] - down[i])
        if not (np.isfinite(formula).all() and np.isfinite(measured).all()):
            continue
        scale = max(np.linalg.norm(formula), np.linalg.norm(measured), 1e-12)
        worst = max(worst, float(np.linalg.norm(formula - measured) / scale))
    return worst
