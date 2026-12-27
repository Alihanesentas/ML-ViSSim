"""Finds a model by its name, also one whose settings somebody has changed."""

from core.errors import NotFound
from models import MODELS, BaseModel, configure
from models.base_model import CHANGED

MOST_MODELS = 200


class ModelService:
    def __init__(self):
        self._store: dict[str, BaseModel] = {}

    def get(self, name: str) -> BaseModel:
        if CHANGED not in name:
            return MODELS.get(name)
        if name not in self._store:
            raise NotFound(f"Unknown model settings {name!r}")
        return self._store[name]

    def configure(self, name: str, given: dict) -> BaseModel:
        """A built-in model with these settings. The same settings give the same name."""
        model = configure(type(MODELS.get(name)), given)
        if model.changed:
            # Taken out and put back, so that the settings used last are kept.
            self._store.pop(model.name, None)
            while len(self._store) >= MOST_MODELS:
                del self._store[next(iter(self._store))]
            self._store[model.name] = model
        return model
