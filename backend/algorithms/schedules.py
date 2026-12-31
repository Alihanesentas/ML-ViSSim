"""Learning rates that change while a walk goes on."""

import numpy as np

from core.hyperparameters import Choice, Hyperparameter

CONSTANT = "constant"
LEAST = 0.01  # the part of the rate that is left at the end of most plans


def _cosine(part):
    return LEAST + (1 - LEAST) * (1 + np.cos(np.pi * min(part, 1.0))) / 2


def _one_cycle(part):
    if part < 0.3:
        return 0.04 + 0.96 * (1 - np.cos(np.pi * part / 0.3)) / 2
    return LEAST + (1 - LEAST) * (1 + np.cos(np.pi * min((part - 0.3) / 0.7, 1.0))) / 2


def _warm(part):
    """The first tenth is a climb from almost nothing."""
    return min(1.0, LEAST + (1 - LEAST) * part / 0.1)


# The part of the learning rate that is used, after a part of the steps in the plan.
PLANS = {
    CONSTANT: ("Constant", lambda part: 1.0),
    "steps": ("Step decay (halved four times)", lambda part: 0.5 ** np.floor(4 * part + 1e-9)),
    "linear": ("Linear decay", lambda part: max(1 - (1 - LEAST) * part, LEAST)),
    "exponential": ("Exponential decay", lambda part: LEAST**part),
    "inverse": ("1 / t decay", lambda part: 1 / (1 + 9 * part)),
    "cosine": ("Cosine", _cosine),
    "restarts": ("Cosine with warm restarts", lambda part: _cosine(4 * part % 1)),
    "triangle": ("Cyclical", lambda part: 0.1 + 0.9 * (1 - abs((4 * part) % 1 * 2 - 1))),
    "warmup": ("Warm-up", _warm),
    "warmup_cosine": ("Warm-up, then cosine",
                      lambda part: _warm(part) if part < 0.1 else _cosine((part - 0.1) / 0.9)),
    "one_cycle": ("One cycle", _one_cycle),
}  # fmt: skip

SCHEDULE = Choice(
    "schedule",
    "Learning rate schedule",
    CONSTANT,
    tuple((name, label) for name, (label, _plan) in PLANS.items()),
)
SPAN = Hyperparameter(
    "span",
    "Length of the schedule in steps",
    300,
    1,
    100_000,
    whole=True,
    unless=("schedule", CONSTANT),
)


def share(name: str, step: int, span: int) -> float:
    """The part of the learning rate for the step after `step` others."""
    return float(PLANS[name][1](step / span))
