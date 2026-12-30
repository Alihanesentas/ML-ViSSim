"""Trainings that go on in short parts, one part per request, and are kept in between.

Nothing runs in the background: the page asks for the next part as long as it wants to go on. So it
works the same way inside a browser, where no thread can be started, and stopping needs no request.
"""

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from hashlib import sha256

from core.errors import NotFound

PART = 0.25  # seconds of training in one request


class InParts:
    """Something that learns step by step. Whoever builds on it sets `_steps` and `losses`, with one
    entry for every step that was made, and says in `_take` what to keep of a step."""

    state = "learning"
    losses: list
    _steps: Iterator[tuple]

    def __init__(self, plan):
        self.plan, self.id = plan, name_of(plan)
        self._lock = threading.Lock()  # two windows may ask for the same training

    def _take(self, step: tuple) -> None:
        raise NotImplementedError

    def go_on(self, seconds: float = PART) -> None:
        """Learn for a while. How the steps are cut into parts does not change a number."""
        end = time.monotonic() + seconds
        with self._lock:
            while self.state == "learning":
                step = next(self._steps, None)
                if step:
                    self._take(step)
                if len(self.losses) == self.plan.steps:
                    self.state = "done"
                elif not step:
                    self.state = "diverged"
                elif time.monotonic() >= end:
                    break


class Kept[T]:
    """The newest `most` things that were made for a plan, by the name of their plan."""

    def __init__(self, most: int, what: str):
        self.most, self.what = most, what
        self._all: OrderedDict[str, T] = OrderedDict()
        self._lock = threading.Lock()

    def begin(self, plan, make: Callable[..., T]) -> T:
        """What belongs to this plan, as far as it is. An earlier one goes on where it stopped."""
        name = name_of(plan)
        # Others do not have to wait while it is made. If two make the same one, the first is kept.
        one = self._all.get(name) or make(plan)
        with self._lock:
            one = self._all.setdefault(name, one)
            self._all.move_to_end(name)
            while len(self._all) > self.most:
                self._all.popitem(last=False)
        return one

    def get(self, name: str) -> T:
        one = self._all.get(name)
        if not one:
            raise NotFound(f"This {self.what} is not known, or not kept any more: start it again")
        return one


def name_of(plan) -> str:
    """The same settings always have the same name."""
    return sha256(repr(plan).encode()).hexdigest()[:16]
