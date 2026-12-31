"""The contract every algorithm follows (Strategy pattern)."""

from abc import ABC, abstractmethod

import numpy as np

from algorithms.schedules import CONSTANT, SCHEDULE, SPAN, share
from core.hyperparameters import Choice, Hyperparameter
from models import BaseModel
from services.data.dataset import Dataset


# 0 is allowed: a client can ask that way for the cost of a point without moving.
def learning_rate(default: float) -> Hyperparameter:
    return Hyperparameter("learning_rate", "Learning rate", default, 0, 1e6)


def rated(default: float, *more: Hyperparameter | Choice) -> tuple:
    """The settings of an algorithm with a learning rate, which can change with the steps."""
    return (learning_rate(default), *more, SCHEDULE, SPAN)


SEED = Hyperparameter("seed", "Random seed", 0, 0, 2**31 - 1, whole=True)


# How the list of algorithms is parted, in this order.
ALONG, EACH, CURVED, BLIND, OWN = (
    "Gradient descent family",
    "Adaptive learning rates",
    "Second-order and line search",
    "Gradient-free",
    "Custom",
)


class BaseAlgorithm(ABC):
    """One way to walk over the cost surface.

    What an algorithm has to remember between two steps is in `memory`: named lists of numbers
    that start empty. It is handed over with every step, because requests do not know each other.
    """

    name: str
    label: str
    formula: str
    description: str
    family: str = ALONG
    hyperparameters: tuple[Hyperparameter | Choice, ...] = ()
    needs_data = False
    # Whether it can look for any number of weights, not only for two.
    any_count = True
    # Whether the step grows with the slope, so that a steep surface needs a small learning rate.
    follows_slope = False
    # Whether a step asks for one slope and then calculates number by number. Then many walks can
    # take their steps together, with one column for each in `current_w` and in the memory.
    side_by_side = False
    # How the places in `company` belong together: "points", or the corners of a "ring".
    company_shape: str | None = None
    # For algorithms that work with many places at once: whether they say the equations of a step,
    # and those of the last one. See core/told.py.
    telling = False
    told: tuple | list = ()

    def tell(self, make) -> None:
        """`make` gives the equations of the step. It is only asked if somebody wants to read them."""
        if self.telling:
            self.told = make()

    def __init__(self, given: dict):
        self.settings = {h.name: h.read(given) for h in self.hyperparameters}

    def rate(self, iteration: int) -> float:
        """The learning rate of the step after `iteration` others."""
        rate, plan = self.settings["learning_rate"], self.settings.get("schedule", CONSTANT)
        return rate if plan == CONSTANT else rate * share(plan, iteration, self.settings["span"])

    def company(self, memory: dict[str, np.ndarray]) -> np.ndarray | None:
        """Other places the algorithm keeps in mind besides its position, shape (places, 2)."""
        return None

    @abstractmethod
    def step(
        self,
        model: BaseModel,
        data: Dataset,
        current_w: np.ndarray,
        iteration: int,
        memory: dict[str, np.ndarray],
    ) -> np.ndarray:
        """The position after one step. `iteration` counts the steps taken before this one."""

    def bowl(
        self,
        model: BaseModel,
        data: Dataset,
        w: np.ndarray,
        slope: np.ndarray,
        after: np.ndarray,
        iteration: int,
    ) -> np.ndarray | None:
        """What the step takes the ground for: a bowl that touches it at `w` with the same slope.

        The answer is the curvature of that bowl, a symmetric 2x2 matrix, and the step leads to its
        bottom. None for algorithms whose steps are not made of the ground at one place alone.
        """
        return None

    def rows(self, data: Dataset, iteration: int) -> np.ndarray | None:
        """The rows that the step after `iteration` others looks at, or None if it asks them all."""
        return None

    def finished(self, iteration: int) -> bool:
        """Whether there is nothing left to try after this many steps."""
        return False

    def epochs(self, iteration: int, data: Dataset) -> float:
        """Rounds through all the data after this many steps. Most steps are a full one."""
        return float(iteration)

    @classmethod
    def works_with(cls, model: BaseModel) -> bool:
        return model.task is not None or not cls.needs_data
