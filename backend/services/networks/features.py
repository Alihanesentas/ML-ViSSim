"""What a network can be given of a point: the two numbers themselves, or something made of them."""

from functools import lru_cache

import numpy as np

from core.errors import InvalidInput
from core.expressions import Expression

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
REACH = 1.8  # the pictures show both numbers from -REACH to REACH
MOST = 32  # features of one network
LARGEST = 1000


@lru_cache(maxsize=256)
def own_feature(formula: str) -> Expression:
    """A feature somebody typed in, such as `sin(x1) * x2`. It needs a value on the whole plane."""
    read = Expression(formula, "feature", {"x_1": "x1", "x_2": "x2"})
    if others := [name for name in read.names if name not in PLANE]:
        raise InvalidInput(f"A feature can only use x1 and x2, not {', '.join(others)}")
    if not read.names:
        raise InvalidInput("A feature needs x1 or x2, or it is the same for every point")
    a, b = np.meshgrid(*[np.linspace(-REACH, REACH, 41)] * 2)
    check(formula, _value(read, a, b), a, b)
    return read


def _value(read: Expression, a, b) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.asarray(read({"x1": a, "x2": b}), dtype=float)


def check(name: str, values: np.ndarray, a: np.ndarray, b: np.ndarray) -> None:
    good = np.abs(values) <= LARGEST
    if not good.all():
        at = f"x1 = {a[~good][0]:.3g}, x2 = {b[~good][0]:.3g}"
        raise InvalidInput(f"The feature {name} has no value, or one above {LARGEST}, at {at}")


def check_points(points: np.ndarray, features: tuple[str, ...]) -> None:
    """A point can lie where the plane was not tried."""
    for name in features:
        if name not in FEATURES:
            a, b = points[..., 0], points[..., 1]
            check(name, _value(own_feature(name), a, b), a, b)


def seen(points: np.ndarray, features: tuple[str, ...]) -> np.ndarray:
    """The features of points with the shape (..., 2), one after the other in the last axis."""
    if features == PLANE:
        return points
    a, b = points[..., 0], points[..., 1]
    return np.stack(
        [FEATURES[n][1](a, b) if n in FEATURES else _value(own_feature(n), a, b) for n in features],
        axis=-1,
    )
