"""Errors that a client can act on. The API layer turns them into JSON answers."""


class SimulationError(Exception):
    """Base class. `status` is the HTTP status the API answers with."""

    status = 400


class InvalidInput(SimulationError):
    """The request holds a value that cannot be used."""


class NotFound(SimulationError):
    """The request names a model, algorithm or dataset that does not exist."""

    status = 404
