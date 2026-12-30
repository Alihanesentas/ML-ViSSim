"""All labs. A new one is one more name here and one line in frontend/js/core/pages.js."""

from collections.abc import Iterator, Mapping
from importlib import import_module

from labs.lab import Lab

# The file of a lab has its name, and holds the Lab under the same name in capital letters.
NAMES = (
    "astray",
    "family",
    "doubt",
    "operator",
    "law",
    "energy",
    "curves",
    "twice",
    "nearness",
    "dimensions",
    "memory",
    "making",
    "patterns",
    "tables",
    "tracking",
    "balance",
    "bandits",
    "offspring",
    "genes",
    "formula",
    "growing",
    "front",
    "newness",
    "arms",
    "rules",
    "ants",
    "swarms",
    "zoo",
    "together",
    "world",
    "ties",
    "forgetting",
    "fooled",
    "pruning",
    "sampling",
    "quick",
    "asking",
    "alike",
    "teacher",
    "digits",
    "flow",
    "unusual",
    "meaning",
    "forecast",
    "chaos",
)


class Labs(Mapping):
    """The labs by their names. A file is read when its lab is asked for: without a server every page
    starts Python anew, and it should not wait for the labs of all the others."""

    def __getitem__(self, name: str) -> Lab:
        if name not in NAMES:
            raise KeyError(name)
        return getattr(import_module(f"labs.{name}"), name.upper())

    def __contains__(self, name: object) -> bool:
        return name in NAMES

    def __iter__(self) -> Iterator[str]:
        return iter(NAMES)

    def __len__(self) -> int:
        return len(NAMES)


LABS = Labs()
