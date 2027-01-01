"""A page that asks for something else meanwhile needs no answer to its last question any more.

It numbers its questions. Whoever calculates for long asks now and then whether a newer one has
come, and stops. Without that the old calculation would take its time from the new one.
"""

from collections import OrderedDict
from contextvars import ContextVar
from threading import Lock

from core.errors import SimulationError

HEADER = "X-Turn"
MOST = 200  # pages that are remembered

_latest: OrderedDict[str, int] = OrderedDict()
_lock = Lock()
_mine: ContextVar[tuple[str, int] | None] = ContextVar("turn", default=None)


class Outdated(SimulationError):
    """Somebody has asked for something else since."""

    status = 409


def begin(text: str | None) -> None:
    """`text` is the name of a page and the number of its question, as in `k3f9:12`."""
    page, _, number = (text or "").partition(":")
    if not page or len(page) > 40 or not number.isdecimal() or len(number) > 12:
        return _mine.set(None)
    turn = int(number)
    with _lock:
        _latest[page] = max(turn, _latest.get(page, 0))
        _latest.move_to_end(page)
        while len(_latest) > MOST:
            _latest.popitem(last=False)
    _mine.set((page, turn))


def check() -> None:
    mine = _mine.get()
    if mine and _latest.get(mine[0], mine[1]) > mine[1]:
        raise Outdated("The page has asked for something else since")
