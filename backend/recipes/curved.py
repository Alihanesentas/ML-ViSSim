"""Algorithms that use the curvature, or that look for a good place along a line."""

from itertools import count

import numpy as np


def newton(w, slope, bend, damping):
    for _t in count(1):
        g = slope(w)
        H = bend(w)  # the curvature: how the slope changes
        step = to_the_bottom(g, H)
        w = w + damping * step
        yield w


def steepest_descent(w, cost, slope):
    fall = 0.0
    for _t in count(1):
        g = slope(w)
        length = how_far(cost, slope, w, g, -g, 1e-3, fall)  # as far as it goes down
        fall = length * (g @ g)
        w = w - length * g
        yield w


def coordinate_descent(w, cost, slope):
    falls = [0.0, 0.0]
    for t in count(1):
        i = (t - 1) % 2  # w0 and w1 take turns
        g = slope(w)
        turn = np.eye(2)[i]  # 1 for the one that moves, 0 for the other
        d = -g * turn
        length = how_far(cost, slope, w, g, d, 1e-3, falls[i])
        falls[i] = -length * (g @ d)
        w = w + length * d
        yield w


def conjugate_gradient(w, cost, slope, kind):
    fall, before, d = 0.0, None, np.zeros(2)
    for _t in count(1):
        g = slope(w)
        beta = 0.0 if before is None else share_kept(kind, g, before)
        d = -g + beta * d  # a part of the last direction stays
        if not g @ d < 0:
            d = -g  # uphill is worth nothing: begin again
        length = how_far(cost, slope, w, g, d, 1e-3, fall)
        fall = -length * (g @ d)
        before = g
        w = w + length * d
        yield w


def bfgs(w, cost, slope):
    fall, inverse = 0.0, None
    for _t in count(1):
        g = slope(w)
        d = -g if inverse is None else -inverse @ g
        if inverse is not None:
            fall = -(g @ d)  # with a good guess the full step is nearly always right
        if not g @ d < 0:
            d, fall = -g, 0.0
        length = how_far(cost, slope, w, g, d, 0.9, fall)
        fall = -length * (g @ d)
        step = length * d
        change = slope(w + step) - g  # what the step tells about the curvature
        inverse = learned(inverse, step, change)
        w = w + step
        yield w


def lbfgs(w, cost, slope, memory):
    fall, pairs = 0.0, []
    for _t in count(1):
        g = slope(w)
        d = -from_the_last_steps(g, pairs)  # what BFGS would say, from a few steps alone
        if pairs:
            fall = -(g @ d)
        if not g @ d < 0:
            d, fall = -g, 0.0
        length = how_far(cost, slope, w, g, d, 0.9, fall)
        fall = -length * (g @ d)
        step = length * d
        change = slope(w + step) - g
        if step @ change > 1e-300:
            pairs = [*pairs, (step, change)][-memory:]
        w = w + step
        yield w


def trust_region(w, cost, slope, bend, radius):
    for _t in count(1):
        g = slope(w)
        H = bend(w)
        step = lowest_inside(g, H, radius)  # the lowest place of the parabola in the circle
        foretold = -(g @ step + step @ H @ step / 2)
        fallen = cost(w) - cost(w + step)
        blind = foretold <= 1e-14 * max(abs(cost(w)), 1e-300)  # no digits left to compare
        good = 1.0 if blind else fallen / foretold  # 1: the ground was as foretold
        length = np.linalg.norm(step)
        if not good >= 0.25:
            radius = length / 4 if length > 0 else radius / 4
        elif good > 0.75 and length > 0.99 * radius:
            radius = 2 * radius
        if good > 0.05:
            w = w + step
        yield w


# ---- What they need


def to_the_bottom(g, H):
    """The step to the bottom of the bowl. Where the ground bends down it still goes downhill."""
    bends, ways = np.linalg.eigh(H)
    size = np.abs(bends)
    along = ways.T @ g
    usable = size > size.max() * 1e-14
    return -ways @ np.where(usable, along / np.where(usable, size, 1.0), 0.0)


def how_far(cost, slope, w, g, d, flat, fall):
    """How far to go along d: until the ground is nearly flat (the strong Wolfe conditions)."""
    steep = g @ d
    if not steep < 0:
        return 0.0
    # The first guess would lower the cost as much as the last step did.
    length = fall / -steep if fall > 0 else 0.1 / np.linalg.norm(d)
    here = cost(w)
    low, falls, high, rises = 0.0, steep, np.inf, None
    for _ in range(60):
        there = w + length * d
        now = slope(there) @ d
        fallen = cost(there) <= here + 1e-4 * length * steep + 1e-15 * abs(here)
        if not np.isfinite(now) or not fallen or now > -flat * steep:
            high, rises = length, now if now > 0 else None
        elif now < flat * steep:
            low, falls = length, now
        else:
            return length
        if high - low <= 1e-14 * length:
            break
        if not np.isfinite(high):
            length = 2 * length
        else:
            part = 0.5 if rises is None else falls / (falls - rises)
            length = low + min(max(part, 0.05), 0.95) * (high - low)
    return low


def share_kept(kind, g, before):
    """How much of the last direction conjugate gradient keeps."""
    change = g - before if kind == "polak" else g
    size = before @ before
    return max(g @ change / size, 0.0) if size > 0 else 0.0


def learned(inverse, step, change):
    """The guess of 1 / curvature, corrected so that it explains the last step."""
    along = step @ change
    if not along > 1e-300:
        return inverse
    if inverse is None:
        inverse = np.eye(2) * along / (change @ change)
    turn = np.eye(2) - np.outer(step, change) / along
    return turn @ inverse @ turn.T + np.outer(step, step) / along


def from_the_last_steps(g, pairs):
    """1 / curvature times the slope, from the steps in `pairs` alone."""
    if not pairs:
        return g
    parts = []
    for step, change in reversed(pairs):
        parts.append(step @ g / (step @ change))
        g = g - parts[-1] * change
    step, change = pairs[-1]
    g = g * (step @ change) / (change @ change)
    for (step, change), part in zip(pairs, reversed(parts), strict=True):
        g = g + step * (part - change @ g / (step @ change))
    return g


def lowest_inside(g, H, radius):
    """The lowest point of the parabola with slope g and curvature H, inside a circle."""
    bends, ways = np.linalg.eigh(H)
    along = ways.T @ g
    if bends[0] > 0 and np.linalg.norm(along / bends) <= radius:
        return -ways @ (along / bends)
    # On the edge: bend the parabola up until its lowest point lies there.
    low = max(-bends[0], 0.0)
    high = low + np.linalg.norm(along) / radius + 1e-300
    for _ in range(100):
        middle = (low + high) / 2
        length = np.linalg.norm(along / np.maximum(bends + middle, 1e-300))
        low, high = (middle, high) if length > radius else (low, middle)
        if high - low <= 1e-14 * high:
            break
    step = -along / np.maximum(bends + high, 1e-300)
    length = np.linalg.norm(step)
    if bends[0] < 0 and length < 0.999 * radius:
        step[0] += np.sqrt(radius**2 - length**2)
    return ways @ step
