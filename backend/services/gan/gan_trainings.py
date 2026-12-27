"""Games between two networks that go on in short parts, one part per request.

As with the diffusion model nothing runs in the background, so it works without threads as well.
"""

import threading
import time
from collections import OrderedDict
from hashlib import sha256

from core.errors import InvalidInput, NotFound
from services.gan.gan_service import Plan, Witness, moments, play

MOST_WORK = 4e11  # about a minute on a laptop
PART = 0.25  # seconds of training in one request
KEPT_GAMES = 6


class Game:
    """Two networks, as far as they have learned until now."""

    def __init__(self, plan: Plan):
        self.plan, self.id = plan, name_of(plan)
        self.state = "learning"
        self.losses: list[tuple[float, float]] = []
        self.frames: list[dict] = []
        self.witness = Witness(plan)
        self._moments = moments(plan.steps)
        self._steps = play(plan)
        self._lock = threading.Lock()
        self._take(next(self._steps))

    def _take(self, step: tuple) -> None:
        losses, generator, discriminator = step
        if losses:
            self.losses.append(losses)
        number = len(self.losses)
        if number in self._moments:
            self.frames.append({"step": number} | self.witness.look(generator, discriminator))

    def go_on(self, seconds: float = PART) -> None:
        """Play for a while. How the steps are cut into parts does not change a number."""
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


class Games:
    def __init__(self):
        self._games: OrderedDict[str, Game] = OrderedDict()
        self._lock = threading.Lock()

    def begin(self, plan: Plan) -> Game:
        """The game of this plan, as far as it is. An earlier one goes on where it stopped."""
        if plan.work > MOST_WORK:
            raise InvalidInput("This game is too long: use fewer steps, points or neurons")
        with self._lock:
            game = self._games.get(name_of(plan)) or Game(plan)
            self._games[game.id] = game
            self._games.move_to_end(game.id)
            while len(self._games) > KEPT_GAMES:
                self._games.popitem(last=False)
        return game

    def get(self, name: str) -> Game:
        game = self._games.get(name)
        if not game:
            raise NotFound("This game is not known, or not kept any more: start it again")
        return game


def name_of(plan: Plan) -> str:
    return sha256(repr(plan).encode()).hexdigest()[:16]
