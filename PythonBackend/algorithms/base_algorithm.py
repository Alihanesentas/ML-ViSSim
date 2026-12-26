"""The contract every algorithm follows (Strategy pattern)."""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass

import numpy as np

from errors import InvalidInput
from models import BaseModel
from services.dataset import Dataset


@dataclass(frozen=True)
class Hyperparameter:
    """One setting of an algorithm. Clients build their controls from this."""

    name: str
    label: str
    default: float
    low: float
    high: float
    whole: bool = False

    def read(self, given: dict) -> float:
        value = given.get(self.name, self.default)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise InvalidInput(f"{self.name} must be a number, not {value!r}")
        if not self.low <= value <= self.high:
            raise InvalidInput(
                f"{self.name} must be between {self.low:g} and {self.high:g}, not {value!r}"
            )
        if self.whole and value != int(value):
            raise InvalidInput(f"{self.name} must be a whole number, not {value!r}")
        return int(value) if self.whole else float(value)

    def as_dict(self) -> dict:
        return asdict(self)


# 0 is allowed: the Unity client uses it to ask for the cost of a point without moving.
def learning_rate(default: float) -> Hyperparameter:
    return Hyperparameter("learning_rate", "Learning rate", default, 0, 1e6)


SEED = Hyperparameter("seed", "Random seed", 0, 0, 2**31 - 1, whole=True)


class BaseAlgorithm(ABC):
    """One way to walk over the cost surface.

    What an algorithm has to remember between two steps is in `memory`: named lists of numbers
    that start empty. It is handed over with every step, because requests do not know each other.
    """

    name: str
    label: str
    formula: str
    description: str
    hyperparameters: tuple[Hyperparameter, ...] = ()
    needs_data = False
    # Whether the step grows with the slope, so that a steep surface needs a small learning rate.
    follows_slope = False

    def __init__(self, given: dict):
        self.settings = {h.name: h.read(given) for h in self.hyperparameters}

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

    def finished(self, iteration: int) -> bool:
        """Whether there is nothing left to try after this many steps."""
        return False

    def epochs(self, iteration: int, data: Dataset) -> float:
        """Rounds through all the data after this many steps. Most steps are a full one."""
        return float(iteration)

    @classmethod
    def works_with(cls, model: BaseModel) -> bool:
        return model.task is not None or not cls.needs_data
