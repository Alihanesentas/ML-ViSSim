"""What a person chooses about an algorithm or a model. Clients build their controls from it."""

from dataclasses import asdict, dataclass

from core.errors import InvalidInput


@dataclass(frozen=True)
class Hyperparameter:
    """A number between two others."""

    name: str
    label: str
    default: float
    low: float
    high: float
    whole: bool = False
    # Whether small values need more room on a slider than large ones.
    fine: bool = False
    # Another setting and the value it must have for this one to matter.
    only: tuple[str, str] | None = None
    # Another setting and the value with which this one does not matter.
    unless: tuple[str, str] | None = None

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


@dataclass(frozen=True)
class Choice:
    """One of a few named possibilities, given as (name, label)."""

    name: str
    label: str
    default: str
    options: tuple[tuple[str, str], ...]

    def read(self, given: dict) -> str:
        value = given.get(self.name, self.default)
        known = [name for name, _label in self.options]
        if value not in known:
            raise InvalidInput(f"{self.name} must be one of {', '.join(known)}, not {value!r}")
        return value

    def as_dict(self) -> dict:
        options = [{"name": name, "label": label} for name, label in self.options]
        return {"name": self.name, "label": self.label, "default": self.default, "options": options}
