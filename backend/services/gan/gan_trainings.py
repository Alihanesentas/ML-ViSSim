"""Games between two networks that go on in short parts, one part per request."""

from core.errors import InvalidInput
from core.kept import InParts, Kept
from services.gan.gan_service import Plan, Witness, moments, play

MOST_WORK = 4e11  # about a minute on a laptop
KEPT_GAMES = 6


class Game(InParts):
    """Two networks, as far as they have learned until now."""

    def __init__(self, plan: Plan):
        super().__init__(plan)
        self.losses: list[tuple[float, float]] = []
        self.frames: list[dict] = []
        self.witness = Witness(plan)
        self._moments = moments(plan.steps)
        self._steps = play(plan)
        self._take(next(self._steps))

    def _take(self, step: tuple) -> None:
        losses, generator, discriminator = step
        if losses:
            self.losses.append(losses)
        number = len(self.losses)
        if number in self._moments:
            self.frames.append({"step": number} | self.witness.look(generator, discriminator))


class Games:
    def __init__(self):
        self._games: Kept[Game] = Kept(KEPT_GAMES, "game")
        self.get = self._games.get

    def begin(self, plan: Plan) -> Game:
        if plan.work > MOST_WORK:
            raise InvalidInput("This training is too long: use fewer steps, points or neurons")
        return self._games.begin(plan, Game)
