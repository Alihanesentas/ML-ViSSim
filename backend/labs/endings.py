"""How the runs of the labs end: which number tells it, and the limits that theory knows for a setting.

A lab that is not listed shows something else than a search or a training, such as a movement in time.
Nothing is said about the end of such a run, unless the method itself says it with its last frame.
"""

import json
from collections.abc import Callable, Iterator
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from core.errors import InvalidInput
from core.outcome import (
    DIVERGED,
    Diverged,
    Watched,
    judged,
    limit,
    radius,
    stable_leapfrog,
    stable_rate,
    stopped,
)
from labs.lab import Frame

LOSS = "the loss"
SEARCH = Watched(
    "cost above the minimum (log)",
    "best so far",
    "the best cost above the minimum",
    log=True,
    goal=-12,
    near=6,
    best="0 is the minimum",
)
ACCURACY = Watched("accuracy, in %", "training", "the training accuracy", low=False)
TESTED = Watched("test accuracy, in %", "this method", "the test accuracy", low=False)
FAILS = Watched("test cases the best network fails", None, "the number of failed tests", goal=0)
RETURN = Watched("expected return", "now", "the expected return", low=False)
TUBES = Watched("tubes left", None, "the number of tubes")

# The number that is judged, by the name of the lab, or of the lab and one of its methods.
WATCHED = {
    "astray": Watched("loss (log10)", "at the collocation points", "the residual loss", log=True),
    "family": Watched("residual at this k (log10)", None, "the residual", log=True),
    "operator/deep": Watched("error, in %", "this input", "the error"),
    "curves/boosting": Watched("distance", "to the points", "the training error"),
    "nearness/uphill": Watched("largest shift", None, "the largest shift", goal=0, near=1e-2),
    "dimensions/tsne": Watched("KL divergence", None, "the KL divergence"),
    "dimensions/umap": Watched("cross-entropy per point", None, "the cross-entropy"),
    "dimensions/som": Watched("quantization error", None, "the quantization error"),
    "dimensions/auto": Watched("reconstruction error", "this network", "the reconstruction error"),
    "memory": Watched("error", "training", "the training error"),
    "making/flow": Watched("log-likelihood", "training points", "the log-likelihood", low=False),
    "making/vae": Watched("loss per point (ELBO)", "together", LOSS),
    "patterns/hopfield": Watched("energy", None, "the energy", low=False),
    "patterns/boltzmann": Watched("reconstruction error", None, "the reconstruction error"),
    "tables": Watched("error", "known entries (training)", "the training error"),
    "genes": Watched(
        "percent of the optimum", "best so far", "the best fitness", low=False, goal=100
    ),
    "formula": Watched(
        "error (log)",
        "best",
        "the best error",
        log=True,
        goal=-4,
        near=0.01,
        best="an exact formula exists",
    ),
    "growing": Watched(
        "fitness (1 = perfect)", "best", "the best fitness", low=False, goal=1, near=0.02
    ),
    "front": Watched("hypervolume, in % of the maximum", None, "the hypervolume", low=False),
    "newness": Watched(
        "smallest distance to the goal so far", None, "the smallest distance", goal=0, near=0.03
    ),
    "arms/foes": FAILS,
    "arms/store": FAILS,
    "arms/sample": FAILS,
    "arms/all": FAILS,
    "arms/chance": FAILS,
    "rules": Watched("accuracy over the plane, in %", None, "the accuracy", low=False),
    "ants": Watched(
        "above the best known, in %", "best so far", "the best tour", goal=0, near=0.01
    ),
    "ants/system": Watched(
        "above the best known, in %", "best ant so far", "the best tour", goal=0, near=0.01
    ),
    "ants/colony": Watched(
        "above the best known, in %", "best ant so far", "the best tour", goal=0, near=0.01
    ),
    "ants/limits": Watched(
        "above the best known, in %", "best ant so far", "the best tour", goal=0, near=0.01
    ),
    "offspring": SEARCH,
    "swarms": SEARCH,
    "zoo": SEARCH,
    "together/slime": TUBES,
    "world": RETURN,
    "ties/convolution": Watched("loss", None, LOSS),
    "ties/spreading": Watched("largest change", None, "the largest change", goal=0, near=1e-3),
    "ties/importance": Watched("change per step", None, "the change per step", goal=0, near=1e-3),
    "sampling": Watched("misplaced samples, in %", None, "the share of misplaced samples"),
    "alike": Watched("cost", None, "the cost"),
    "teacher": TESTED,
    "digits": ACCURACY,
    "meaning": Watched("loss per example", None, LOSS),
}


def until(run: Iterator[Frame]) -> tuple[list[Frame], Diverged | None]:
    """The frames of a run up to where its numbers became too large, and what has ended it."""
    frames = []
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            frames.extend(run)
    except Diverged as why:
        broke = why
    else:
        broke = None
    good = len(frames)
    if (
        b"NaN" in (text := json.dumps([one.layers for one in frames]).encode())
        or b"Infinity" in text
    ):
        good = next(k for k, one in enumerate(frames) if not _sound(one))
        broke = Diverged(frames[good].step, "a number of the picture", np.inf)
    if not good:
        raise InvalidInput(
            "With these settings the numbers are too large to be calculated from the first step on"
        )
    return frames[:good], broke


def _sound(frame: Frame) -> bool:
    text = json.dumps(frame.layers)
    return "NaN" not in text and "Infinity" not in text


WORDS = {
    "converged": "Converged",
    "moving": "Still moving",
    "oscillating": "Oscillating",
    "plateau": "Stuck",
    "collapsed": "Collapsed",
}


def ending(
    lab: str, method: str, settings, frames: list[Frame], broke: Diverged | None
) -> dict | None:
    """What the page says about the end of a run: {kind, title, says, step, value, limit}."""
    if broke:
        end = stopped(broke, frames[-1].step)
    else:
        end = frames[-1].ending or _judged(lab, method, frames)
    find = LIMITS.get(f"{lab}/{method}")
    edge = find(settings) if find else None
    if not end and not edge:
        return None
    if end:
        title = f"Diverged at step {end['step']}" if end["kind"] == DIVERGED else WORDS[end["kind"]]
        end = end | {"title": title, "says": f"{end['says'][0].upper()}{end['says'][1:]}."}
    return (end or {"kind": None}) | {"limit": edge}


def _judged(lab, method, frames) -> dict | None:
    watched = WATCHED.get(f"{lab}/{method}") or WATCHED.get(lab)
    if not watched:
        return None
    marks = [one.marks.get(watched.chart) for one in frames]
    if watched.line is not None:
        marks = [one.get(watched.line) if isinstance(one, dict) else None for one in marks]
    marks = [None if isinstance(one, dict) else one for one in marks]
    return judged([one.step for one in frames], marks, watched)


# ---- Limits


def _boosting(s):
    return limit(
        "ν < 2",
        2,
        "ν",
        s.rate,
        "A tree leaves (1 − ν) times the part of the residual that it explains.",
    )


@lru_cache(maxsize=4)
def _bend(name) -> float:
    """The largest curvature of −log π in the region that holds 99 % of the probability."""
    from labs.sampling import (
        HILLS,
    )  # only when it is asked for: every page without a server starts anew

    hill, small = HILLS[name], 1e-4
    at = np.stack(np.meshgrid(np.linspace(-4, 4, 161), np.linspace(-4, 10, 281)), axis=-1).reshape(
        -1, 2
    )
    share = np.exp(hill.height(at))
    order = np.argsort(-share)
    held = order[: int(np.searchsorted(np.cumsum(share[order]) / share.sum(), 0.99)) + 1]
    at = at[held]
    bend = [
        (hill.slope(at - small * e) - hill.slope(at + small * e)) / (2 * small) for e in np.eye(2)
    ]
    return float(np.linalg.eigvalsh(np.stack(bend, axis=-1))[:, -1].max())


def _langevin(s):
    top = _bend(s.hill)
    # One step is gradient ascent with the rate ε²/2.
    most = np.sqrt(2 * stable_rate([[top]]))
    return limit(
        "ε < 2/√λ_max",
        most,
        "ε",
        s.size,
        f"λ_max = {top:.3g} is the largest curvature of −log π where 99 % of the probability lies.",
    )


def _leapfrog(s):
    top = _bend(s.hill)
    return limit(
        "ε < 2/√λ_max",
        stable_leapfrog([[top]]),
        "ε",
        s.size,
        f"λ_max = {top:.3g} is the largest curvature of −log π where 99 % of the probability lies.",
    )


def moments(inertia, own, others) -> np.ndarray:
    """How the second moments of a particle go from one step to the next while the best places stand still:
    of x², x·x_old and x_old² (Poli 2009)."""
    mean = 1 + inertia - (own + others) / 2
    square = mean**2 + (own**2 + others**2) / 12
    return np.array([[square, -2 * inertia * mean, inertia**2], [mean, -inertia, 0], [1, 0, 0]])


def _swarm(s):
    return limit(
        "ρ(M) < 1",
        1,
        "ρ",
        radius(moments(s.inertia, s.own, s.others)),
        "M carries the second moments of a particle from one step to the next (order-2 stability).",
    )


def closed_loop(late: int, tip: float) -> np.ndarray:
    """One step of cart, pole and controller around the upright pole, as a matrix. The controller sees
    what was `late` steps ago, so the states since then belong to the state."""
    from labs.balance import gains, moved

    small, size = 1e-6, 4 * (late + 1)

    def slope(way, push=0.0):
        return (np.array(moved(way, push, tip)) - np.array(moved(-way, -push, tip))) / (2 * small)

    whole = np.eye(size, k=-4)
    whole[:4, :4] = np.stack([slope(one) for one in small * np.eye(4)], axis=1)
    whole[:4, -4:] -= np.outer(slope(np.zeros(4), small), gains())
    return whole


def _standing(s):
    return limit(
        "ρ(A) < 1",
        1,
        "ρ",
        radius(closed_loop(s.late, s.tip)),
        "A is the linearized step of cart, pole and controller around the upright position, with the delay.",
    )


def _table(s):
    from labs.world import LATER

    return limit(
        "α < 2/(1 + γ)",
        2 / (1 + LATER),
        "α",
        s.rate,
        f"Up to there an update never makes the largest error larger, γ = {LATER:g}.",
        "Contraction for",
    )


def _lorenz(s):
    return limit(
        "ρ < σ(σ + β + 3)/(σ − β − 1)",
        10 * (10 + 8 / 3 + 3) / (10 - 8 / 3 - 1),
        "ρ",
        s.heat,
        "Below it the movement comes to rest at one of two points, above it these points repel it.",
        "Fixed points stable for",
    )


LIMITS: dict[str, Callable[[SimpleNamespace], dict]] = {
    "curves/boosting": _boosting,
    "sampling/langevin": _langevin,
    "sampling/downhill": _langevin,
    "sampling/rolling": _leapfrog,
    "swarms/flock": _swarm,
    "swarms/ring": _swarm,
    "balance/formula": _standing,
    "world/double_q": _table,
    "world/dyna": _table,
    "chaos/law": _lorenz,
    "chaos/echo": _lorenz,
    "chaos/powers": _lorenz,
}
