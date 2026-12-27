"""Name to class tables, so that a new model or algorithm needs one line and no new endpoint."""

from core.errors import NotFound


class Registry[T]:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, T] = {}

    def register(self, item: T) -> T:
        """Add `item` under its `name`. Can be used as a class decorator."""
        name = item.name
        if name in self._items:
            raise ValueError(f"{self.kind} {name!r} is registered twice")
        self._items[name] = item
        return item

    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except (KeyError, TypeError):
            known = ", ".join(self._items)
            raise NotFound(f"Unknown {self.kind} {name!r}. Known: {known}") from None

    def __iter__(self):
        return iter(self._items.values())
