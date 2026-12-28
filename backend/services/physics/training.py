"""Trains many networks side by side. Every one goes its own way, as if it were alone.

`Loss` gives the loss and its slope for all of them at once. Each step is one step of every
network, so that those that are compared always have had the same number of them.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from services.physics.loss import Loss

MEMORY = 20
# How often a step of L-BFGS may be made shorter before the network stays where it is.
TRIES = 14
ENOUGH = 1e-4
LARGEST = 1e30
FIRST_HOLD = 1e-2


@dataclass
class Trained:
    theta: np.ndarray
    value: np.ndarray
    # The networks whose loss was no number any more, or that found no way down.
    stuck: np.ndarray
    kept: list = field(default_factory=list)


def adam(loss: Loss, theta, steps: int, rate: float, onstep: Callable) -> Trained:
    theta = theta.copy()
    first, second = np.zeros_like(theta), np.zeros_like(theta)
    lost = np.zeros(len(theta), bool)
    for step in range(steps):
        value, slope = loss.value_and_slope(theta)
        lost |= ~(np.isfinite(slope).all(axis=1) & (value < LARGEST))
        slope[lost] = 0
        first += 0.1 * (slope - first)
        second += 0.001 * (slope * slope - second)
        size = np.sqrt(second / (1 - 0.999 ** (step + 1))) + 1e-8
        move = rate * first / (1 - 0.9 ** (step + 1)) / size
        move[lost] = 0
        theta -= move
        onstep(step + 1, theta)
    return Trained(theta, loss.value(theta), lost)


def lbfgs(loss: Loss, theta, steps: int, _rate: float, onstep: Callable) -> Trained:
    """L-BFGS with a step length that is halved, or better, until the loss has fallen enough."""
    theta = theta.copy()
    count = len(theta)
    value, slope = loss.value_and_slope(theta)
    moves, turns, over = [], [], []
    alive = np.isfinite(slope).all(axis=1) & (value < LARGEST)
    slope[~alive] = 0
    for step in range(steps):
        way = -_curved(slope, moves, turns, over)
        falls = np.einsum("ij,ij->i", way, slope)
        # Without a way down the memory misleads. Then the slope itself is the way.
        plain = falls >= 0
        way[plain], falls[plain] = -slope[plain], -(slope[plain] ** 2).sum(axis=1)
        length = np.ones(count)
        if not moves:
            length = np.minimum(1, 1 / np.maximum(np.abs(slope).sum(axis=1), 1e-300))
        open_ = np.flatnonzero(alive & (falls < 0))
        new, new_value, new_slope = theta.copy(), value.copy(), slope.copy()
        for _ in range(TRIES):
            if not open_.size:
                break
            tried = theta[open_] + length[open_, None] * way[open_]
            some = loss if open_.size == count else loss.take(open_)
            found, down = some.value_and_slope(tried)
            fits = np.isfinite(found) & np.isfinite(down).all(axis=1)
            goal = value[open_] + ENOUGH * length[open_] * falls[open_]
            good = fits & (found <= goal)
            done = open_[good]
            new[done], new_value[done], new_slope[done] = tried[good], found[good], down[good]
            # The lowest point of the parabola through what is known, but no wild jump.
            left = open_[~good]
            rise = np.where(fits[~good], found[~good], np.inf) - value[left]
            bent = 2 * (rise - length[left] * falls[left])
            with np.errstate(all="ignore"):
                best = -falls[left] * length[left] / bent
            share = np.where(np.isfinite(rise) & np.isfinite(best), best, 0.1)
            length[left] *= np.clip(share, 0.1, 0.5)
            open_ = left
        # Whoever has found nothing better begins anew with the slope, and then gives up.
        if open_.size:
            fresh = [k for k in open_ if not moves or plain[k]]
            alive[fresh] = False
            for one in over:
                one[open_] = 0
        move, turn = new - theta, new_slope - slope
        both = np.einsum("ij,ij->i", move, turn)
        size = np.einsum("ij,ij->i", turn, turn)
        usable = both > 1e-10 * np.maximum(size, 1e-300)
        moves.append(move)
        turns.append(turn)
        with np.errstate(all="ignore"):
            over.append(np.where(usable, 1 / both, 0.0))
        if len(moves) > MEMORY:
            del moves[0], turns[0], over[0]
        theta, value, slope = new, new_value, new_slope
        onstep(step + 1, theta)
        if not alive.any():
            for later in range(step + 2, steps + 1):
                onstep(later, theta)
            break
    return Trained(theta, value, ~alive)


def _curved(slope, moves, turns, over) -> np.ndarray:
    """The slope times the inverse curvature that the last steps have shown."""
    way, sizes = slope.copy(), []
    for move, turn, one in zip(reversed(moves), reversed(turns), reversed(over), strict=True):
        much = one * np.einsum("ij,ij->i", move, way)
        sizes.append(much)
        way -= much[:, None] * turn
    scale, open_ = np.ones(len(slope)), np.ones(len(slope), bool)
    for turn, one in zip(reversed(turns), reversed(over), strict=True):
        fits = open_ & (one > 0)
        scale[fits] = 1 / (one[fits] * (turn[fits] ** 2).sum(axis=1))
        open_ &= ~fits
    way *= scale[:, None]
    for move, turn, one, much in zip(moves, turns, over, reversed(sizes), strict=True):
        back = one * np.einsum("ij,ij->i", turn, way)
        way += (much - back)[:, None] * move
    return way


def gauss_newton(loss: Loss, theta, steps: int, _rate: float, onstep: Callable) -> Trained:
    """The step of Gauss and Newton, held back as much as needed (Levenberg and Marquardt).

    The loss is a sum of squares. How every difference moves with the weights gives its curvature
    nearly for free, and with it terms of very different sizes can be made small at once.
    """
    theta = theta.copy()
    count, size = theta.shape
    held = np.full(count, FIRST_HOLD)
    off, moves = loss.differences(theta)
    value = (off**2).sum(axis=1)
    alive = np.isfinite(moves).all(axis=(1, 2)) & (value < LARGEST)
    curved, slope = np.zeros((count, size, size)), np.zeros((count, size))

    def bend(which, off, moves):
        turned = np.swapaxes(moves, 1, 2)
        curved[which], slope[which] = turned @ moves, (turned @ off[..., None])[..., 0]

    bend(alive, off[alive], moves[alive])
    line = np.arange(size)
    for step in range(steps):
        open_ = np.flatnonzero(alive)
        for _ in range(TRIES):
            if not open_.size:
                break
            matrix = curved[open_].copy()
            along = matrix[:, line, line]
            hold = along + 1e-6 * along.max(axis=1, keepdims=True) + 1e-300
            matrix[:, line, line] += held[open_, None] * hold
            tried = theta[open_] - np.linalg.solve(matrix, slope[open_][..., None])[..., 0]
            some = loss if open_.size == count else loss.take(open_)
            found = some.value(tried)
            good = found < value[open_]
            done, left = open_[good], open_[~good]
            theta[done], value[done] = tried[good], found[good]
            held[done] = np.maximum(held[done] / 5, 1e-12)
            held[left] = np.minimum(held[left] * 4, 1e12)
            if done.size:
                off, moves = (loss if done.size == count else loss.take(done)).differences(
                    theta[done]
                )
                bend(done, off, moves)
            open_ = left
        # Nothing better anywhere near: this network is at the ground of its valley.
        alive[open_] = False
        onstep(step + 1, theta)
        if not alive.any():
            for later in range(step + 2, steps + 1):
                onstep(later, theta)
            break
    return Trained(theta, value, ~alive)


ALGORITHMS = {"Gauss-Newton": gauss_newton, "L-BFGS": lbfgs, "Adam": adam}


def train(loss: Loss, theta, steps: int, algorithm="L-BFGS", rate=0.01, onstep=None) -> Trained:
    """`onstep` gets the number of the step and all vectors, also those before the first step."""
    onstep = onstep or (lambda _step, _theta: None)
    onstep(0, theta)
    with np.errstate(all="ignore"):
        return ALGORITHMS[algorithm](loss, theta, steps, rate, onstep)
