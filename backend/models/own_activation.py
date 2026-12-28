"""A bend somebody typed in, such as `z * sigmoid(z)`, with its exact slope."""

from functools import lru_cache

import numpy as np

from core.backward import value_and_slopes
from core.errors import InvalidInput
from core.expressions import Expression
from models.activations import ACTIVATIONS, Activation

REACH = 20  # it needs a value for every input from -REACH to REACH


@lru_cache(maxsize=256)
def read_activation(formula: str) -> tuple[Expression, Activation]:
    read = Expression(formula, "activation")
    if others := [name for name in read.names if name != "z"]:
        raise InvalidInput(f"An activation can only use z, not {', '.join(others)}")
    if not read.names:
        raise InvalidInput("An activation needs z, the input of the neuron")

    def bend(z):
        with np.errstate(all="ignore"):
            return np.asarray(read({"z": z}), dtype=float)

    def slope(z, _out):
        with np.errstate(all="ignore"):
            _value, slopes = value_and_slopes(read, {"z": z}, ("z",))
            return np.broadcast_to(slopes["z"], np.shape(z))

    # An odd number of places, so that 0 is one of them.
    tried = np.linspace(-REACH, REACH, 801)
    for what, values in (("value", bend(tried)), ("slope", slope(tried, None))):
        if not (good := np.isfinite(values)).all():
            raise InvalidInput(f"This activation has no {what} at z = {tried[~good][0]:.3g}")
    return read, Activation(read.written(), formula, bend, slope, smooth=False, own=True)


def activation_of(name: str) -> Activation:
    """One of the known activations, or a typed-in formula of z."""
    return ACTIVATIONS[name] if name in ACTIVATIONS else read_activation(name)[1]
