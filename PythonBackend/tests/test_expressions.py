"""Formulas typed by a person: read safely, and calculated with exact slopes."""

import numpy as np
import pytest

from errors import InvalidInput
from expressions import FUNCTIONS, Expression, Jet, variable


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("1 + 2 * 3", 7),
        ("(1 + 2) * 3", 9),
        ("2 - 3 - 4", -5),
        ("8 / 4 / 2", 1),
        ("-2^2", -4),
        ("2^3^2", 512),
        ("2^-1", 0.5),
        ("2**3", 8),
        ("2x", 6),
        ("2x^2", 18),
        ("3 (x + 1)", 12),
        ("x sin(0) + 1.5e1", 15),
        ("w0² − 1", 24),
        ("max(x, w0) - min(x, w0)", 2),
        ("e^0 + cos(pi)", 0),
        ("--1", 1),
    ],
)
def test_reading(text, value):
    assert Expression(text)({"x": 3.0, "w0": 5.0}) == pytest.approx(value, abs=1e-15)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty"),
        ("1 +", "ends too early"),
        ("(1 + 2", "')' is missing"),
        ("1 + 2)", "')' is not expected"),
        ("sin x", "needs brackets"),
        ("max(1)", "takes 2 values"),
        ("sin(1, 2)", "takes 1 value"),
        ("x = 2", "'=' is not allowed"),
        ("__import__('os')", "not allowed"),
        ("x.real", "'.' is not allowed"),
        ("x[0]", "'[' is not allowed"),
        ("1" * 401, "longer"),
    ],
)
def test_what_cannot_be_read_is_explained(text, message):
    with pytest.raises(InvalidInput, match=".*" + message.replace(")", r"\)").replace("[", r"\[")):
        Expression(text)


def test_names_are_found_in_order():
    assert Expression("b * sin(a * x) + w0 + b + pi").names == ("b", "a", "x", "w0")


@pytest.mark.parametrize(
    "text",
    [
        *(f"{name}(0.3 + w0 * w1 + w1^2)" for name in FUNCTIONS),
        "w0 * w1 / (1 + w0^2)",
        "(2 + w0)^w1",
        "(2 + w0)^2.5 - w1^3",
        "max(w0^2, w1) * min(w0, w1^2)",
        "w1^0 + w0^1 + (w0 * w1)^2",
        "3 / w1 - 2",
    ],
)
def test_slopes_and_curvatures(text):
    """Compared with small steps in both directions."""
    formula = Expression(text)
    w = np.array([0.7, 0.4])

    def at(a, b):
        return formula({"w0": variable(a, 0), "w1": variable(b, 1)})

    jet = at(*w)
    assert isinstance(jet, Jet)
    assert jet.value == pytest.approx(formula({"w0": w[0], "w1": w[1]}), rel=1e-15)
    h = 1e-5
    value = lambda a, b: formula({"w0": a, "w1": b})  # noqa: E731
    slopes = [
        (value(w[0] + h, w[1]) - value(w[0] - h, w[1])) / (2 * h),
        (value(w[0], w[1] + h) - value(w[0], w[1] - h)) / (2 * h),
    ]
    assert jet.slope == pytest.approx(slopes, rel=1e-7, abs=1e-8)
    up0, down0 = at(w[0] + h, w[1]), at(w[0] - h, w[1])
    up1, down1 = at(w[0], w[1] + h), at(w[0], w[1] - h)
    bends = [
        (up0.slope[0] - down0.slope[0]) / (2 * h),
        (up0.slope[1] - down0.slope[1]) / (2 * h),
        (up1.slope[1] - down1.slope[1]) / (2 * h),
    ]
    assert jet.bend == pytest.approx(bends, rel=1e-7, abs=1e-8)


def test_no_slope_is_lost_at_zero():
    jet = Expression("w0^2 + w1^3")({"w0": variable(0.0, 0), "w1": variable(0.0, 1)})
    assert jet.slope == (0, 0)
    assert jet.bend == (2, 0, 0)
