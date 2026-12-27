"""What a network can be given of a point: the two numbers themselves, or something made of them."""

import numpy as np

# frontend/js/network/features.js calculates the same for the pictures.
FEATURES = {
    "x1": ("x₁", lambda a, b: a),
    "x2": ("x₂", lambda a, b: b),
    "x1_squared": ("x₁²", lambda a, b: a * a),
    "x2_squared": ("x₂²", lambda a, b: b * b),
    "product": ("x₁x₂", lambda a, b: a * b),
    "sin_x1": ("sin 3x₁", lambda a, b: np.sin(3 * a)),
    "sin_x2": ("sin 3x₂", lambda a, b: np.sin(3 * b)),
}
PLANE = ("x1", "x2")


def seen(points: np.ndarray, features: tuple[str, ...]) -> np.ndarray:
    """The features of points with the shape (..., 2), one after the other in the last axis."""
    if features == PLANE:
        return points
    a, b = points[..., 0], points[..., 1]
    return np.stack([FEATURES[name][1](a, b) for name in features], axis=-1)
