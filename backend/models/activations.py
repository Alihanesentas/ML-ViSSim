"""What a neuron does with its input, and the slope of that."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from core.hyperparameters import Choice


@dataclass(frozen=True)
class Activation:
    label: str
    text: str
    bend: Callable[[np.ndarray], np.ndarray]
    # The slope, given the input and what `bend` made of it.
    slope: Callable[[np.ndarray, np.ndarray], np.ndarray]
    # Whether bend(-z) = -bend(z), so that every valley has a twin.
    odd: bool = False
    smooth: bool = True
    # Typed in by a person: it may grow without end where nobody looked.
    own: bool = False


def sigmoid(z: np.ndarray) -> np.ndarray:
    # exp only ever sees numbers below 0, so it cannot overflow.
    small = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + small), small / (1 + small))


ACTIVATIONS = {
    "tanh": Activation("tanh", "tanh", np.tanh, lambda z, out: 1 - out**2, odd=True),
    "sigmoid": Activation("Sigmoid", "sigmoid", sigmoid, lambda z, out: out * (1 - out)),
    "relu": Activation(
        "ReLU", "relu", lambda z: np.maximum(z, 0), lambda z, out: (z > 0) * 1.0, smooth=False
    ),
    "softplus": Activation(
        "Softplus", "softplus", lambda z: np.logaddexp(0, z), lambda z, out: sigmoid(z)
    ),
    "sine": Activation("Sine", "sin", np.sin, lambda z, out: np.cos(z), odd=True),
}

ACTIVATION = Choice(
    "activation", "Activation", "tanh", tuple((name, a.label) for name, a in ACTIVATIONS.items())
)
