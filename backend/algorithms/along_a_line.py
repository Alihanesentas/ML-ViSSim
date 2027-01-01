"""Algorithms that choose a direction and then look for a good place along it."""

import numpy as np

from algorithms.base_algorithm import CURVED, BaseAlgorithm, Hyperparameter
from core.hyperparameters import Choice

NOTHING = 0.0
MOST_LOOKS = 60


def place_along(model, data, w, slope, way, flat: float, first: float) -> float:
    """How far to go along `way`: far enough down, and to where the ground is nearly flat.

    `flat` is the part of the present steepness that may be left (the strong Wolfe conditions).
    The search begins with the length `first`, doubles it until it has gone too far, and then
    looks where a straight line between both slopes would be 0.
    """
    steep = float(slope @ way)
    if not steep < 0:
        return 0.0
    cost = model.calculate_cost(data, w)
    # Next to the lowest point the costs agree in all digits, and only the slope still tells.
    blind = 1e-15 * abs(cost)
    low, falls, high, rises, length = 0.0, steep, np.inf, None, first
    for _ in range(MOST_LOOKS):
        there = w + length * way
        now = float(model.calculate_gradient_at_point(data, there) @ way)
        fallen = model.calculate_cost(data, there) <= cost + 1e-4 * length * steep + blind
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


class LineSearch(BaseAlgorithm):
    """Shared by all of them: the length of the last step is where the next search begins."""

    family = CURVED
    flat = 0.1

    def go(self, model, data, w, slope, way, memory) -> np.ndarray:
        steep = -float(slope @ way)
        # A guess that would lower the cost as much as the last step did.
        first = float(memory["fall"][0]) / steep if "fall" in memory and steep > 0 else 0.0
        if not (np.isfinite(first) and first > 0):
            first = 0.1 / max(float(np.linalg.norm(way)), 1e-300)
        length = place_along(model, data, w, slope, way, self.flat, first)
        memory["fall"] = np.array([max(length * steep, 0.0)])
        return w + length * way


class SteepestDescent(LineSearch):
    name = "SteepestDescent"
    label = "Steepest descent"
    formula = "w ← minimum along −g"
    description = (
        "Follows the negative gradient to the minimum along that line. Consecutive steps are "
        "orthogonal, which gives the well-known zigzag."
    )
    flat = 1e-3

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        return self.go(model, data, current_w, slope, -slope, memory)


class CoordinateDescent(LineSearch):
    name = "CoordinateDescent"
    label = "Coordinate descent"
    formula = "w0 ← minimum along w0\nw1 ← minimum along w1, and so on"
    description = "Minimizes over one coordinate at a time. The path consists of right angles."
    flat = 1e-3

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        way, one = np.zeros(slope.size), iteration % slope.size
        way[one] = -slope[one]
        kept = {"fall": memory[f"fall{one}"]} if f"fall{one}" in memory else {}
        w = self.go(model, data, current_w, slope, way, kept)
        memory[f"fall{one}"] = kept["fall"]
        return w


class ConjugateGradient(LineSearch):
    name = "ConjugateGradient"
    label = "Conjugate gradient"
    formula = "d ← −g + β · d\nw ← minimum along d"
    description = (
        "Combines the new gradient with the previous direction, so that a step does not undo "
        "the last one. On a quadratic surface with two parameters it needs exactly two steps."
    )
    flat = 1e-3
    hyperparameters = (
        Choice(
            "kind",
            "Choice of β",
            "polak",
            (("polak", "Polak–Ribière"), ("fletcher", "Fletcher–Reeves")),
        ),
    )

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        way = -slope
        if "way" in memory:
            before = memory["slope"]
            size = float(before @ before)
            change = slope - before if self.settings["kind"] == "polak" else slope
            beta = max(float(slope @ change) / size, 0.0) if size > 0 else 0.0
            way = way + beta * memory["way"]
            # A direction that leads uphill is worth nothing: begin again with the slope.
            if not slope @ way < 0:
                way = -slope
        memory.update(slope=slope, way=way)
        return self.go(model, data, current_w, slope, way, memory)


def _table(memory, name: str, rows: int) -> np.ndarray:
    return np.array([memory[f"{name}{k}"] for k in range(rows)])


class BFGS(LineSearch):
    name = "BFGS"
    label = "BFGS"
    formula = "H ← estimate of the Hessian from all steps so far\nw ← w − length · H⁻¹ · g"
    description = (
        "Quasi-Newton method: estimates the curvature from changes of the gradient, without "
        "computing second derivatives."
    )
    flat = 0.9

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        way, known = self.way(slope, memory)
        if not slope @ way < 0:
            way, known = -slope, False
        if known:
            # With a good guess of the curvature the full step is nearly always right.
            memory["fall"] = np.array([-float(slope @ way)])
        w = self.go(model, data, current_w, slope, way, memory)
        self.learn(w - current_w, model.calculate_gradient_at_point(data, w) - slope, memory)
        return w

    def way(self, slope, memory):
        if "h0" not in memory:
            return -slope, False
        return -_table(memory, "h", slope.size) @ slope, True

    def learn(self, moved, change, memory):
        along = float(moved @ change)
        if not along > 1e-300 or not np.isfinite(along):
            return
        if "h0" in memory:
            inverse = _table(memory, "h", moved.size)
        else:
            inverse = np.eye(moved.size) * along / float(change @ change)
        turn = np.eye(moved.size) - np.outer(moved, change) / along
        inverse = turn @ inverse @ turn.T + np.outer(moved, moved) / along
        if np.isfinite(inverse).all():
            memory.update({f"h{k}": row for k, row in enumerate(inverse)})


class LBFGS(BFGS):
    name = "LBFGS"
    label = "L-BFGS"
    formula = "H⁻¹ · g from the last few steps only\nw ← w − length · H⁻¹ · g"
    description = (
        "BFGS with limited memory. It stores a few steps instead of a full matrix, so it "
        "scales to millions of parameters."
    )
    hyperparameters = (Hyperparameter("memory", "Stored steps", 5, 1, 20, whole=True),)

    def pairs(self, memory):
        """The steps it remembers and how the slope changed on each, the oldest first."""
        count = self.settings["memory"]
        kept = [(memory.get(f"moved{k}"), memory.get(f"change{k}")) for k in range(count)]
        return [pair for pair in kept if pair[0] is not None]

    def way(self, slope, memory):
        pairs, rest, parts = self.pairs(memory), slope.copy(), []
        if not pairs:
            return -slope, False
        for moved, change in reversed(pairs):
            part = moved @ rest / (moved @ change)
            rest = rest - part * change
            parts.append(part)
        moved, change = pairs[-1]
        rest = rest * (moved @ change) / (change @ change)
        for (moved, change), part in zip(pairs, reversed(parts), strict=True):
            rest = rest + moved * (part - change @ rest / (moved @ change))
        return -rest, True

    def learn(self, moved, change, memory):
        if not float(moved @ change) > 1e-300:
            return
        pairs = [*self.pairs(memory), (moved, change)][-self.settings["memory"] :]
        for k, (moved, change) in enumerate(pairs):
            memory.update({f"moved{k}": moved, f"change{k}": change})


class TrustRegion(BaseAlgorithm):
    name = "TrustRegion"
    label = "Trust region"
    formula = "w ← minimum of the quadratic model inside a circle\ngood step: larger circle"
    description = (
        "Newton's method with a limit on the step. The radius grows if the cost falls as "
        "predicted. Otherwise it shrinks and the step is rejected."
    )
    family = CURVED
    hyperparameters = (Hyperparameter("radius", "Initial radius", 1.0, 1e-6, 1e6),)
    company_shape = "ring"

    def step(self, model, data, current_w, iteration, memory):
        radius = float(memory.get("radius", np.array([self.settings["radius"]]))[0])
        slope = model.calculate_gradient_at_point(data, current_w)
        hessian = model.calculate_hessian(data, current_w)
        memory["middle"] = current_w
        memory["shown"] = np.array([radius])
        if not (np.isfinite(hessian).all() and np.isfinite(slope).all()):
            return current_w
        step = _lowest_inside(slope, hessian, radius)
        foretold = -(slope @ step + step @ hessian @ step / 2)
        fallen = model.calculate_cost(data, current_w) - model.calculate_cost(
            data, current_w + step
        )
        # Where the cost has no digits left for such a small change, the slope decides.
        blind = foretold <= 1e-14 * max(abs(model.calculate_cost(data, current_w)), 1e-300)
        good = 1.0 if blind else fallen / foretold if foretold > 0 else 0.0
        length = float(np.linalg.norm(step))
        if not good >= 0.25:
            radius = length / 4 if length > 0 else radius / 4
        elif good > 0.75 and length > 0.99 * radius:
            radius *= 2
        memory["radius"] = np.array([radius])
        return current_w + step if good > 0.05 else current_w

    def company(self, memory):
        # With more than two weights the region is no circle that could be drawn.
        if "middle" not in memory or memory["middle"].size != 2:
            return None
        return memory["middle"] + memory["shown"][0] * CIRCLE


ANGLES = np.linspace(0, 2 * np.pi, 48, endpoint=False)
CIRCLE = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=1)


def _lowest_inside(slope, hessian, radius) -> np.ndarray:
    """The lowest point of a parabola inside a circle around the present place."""
    bends, ways = np.linalg.eigh(hessian)
    along = ways.T @ slope
    lowest = float(bends[0])
    if lowest > 0:
        step = -along / bends
        if np.linalg.norm(step) <= radius:
            return ways @ step
    # On the edge: bend the parabola up until its lowest point lies there.
    low = max(-lowest, 0.0)
    high = low + float(np.linalg.norm(along)) / radius + 1e-300
    for _ in range(100):
        middle = (low + high) / 2
        bent = bends + middle
        length = np.linalg.norm(along / np.where(bent > 0, bent, 1e-300))
        low, high = (middle, high) if length > radius else (low, middle)
        if high - low <= 1e-14 * high:
            break
    step = -along / np.maximum(bends + high, 1e-300)
    length = np.linalg.norm(step)
    if lowest < 0 and length < 0.999 * radius:
        # On a ridge the slope says nothing about the way that leads down. Either side will do.
        step[0] += np.sqrt(radius**2 - length**2)
    return ways @ step
