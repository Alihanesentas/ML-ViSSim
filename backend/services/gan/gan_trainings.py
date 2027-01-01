"""Games between two networks that go on in short parts, one part per request."""

from core.errors import InvalidInput
from core.kept import InParts, Kept
from core.told import packed as short_math
from services.gan import gan_equations as math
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
        self._last: dict = {}  # what the newest step was calculated with
        self._steps = play(plan, self._last)
        self._take(next(self._steps))

    def _take(self, step: tuple) -> None:
        losses, generator, discriminator = step
        if losses:
            self.losses.append(losses)
        number = len(self.losses)
        if number in self._moments:
            seen = {"step": number} | self.witness.look(generator, discriminator)
            self.frames.append(seen | {"math": short_math(self._told(generator, discriminator))})

    def _told(self, g, d) -> list[dict]:
        answers, noise = self.plan.discriminator.answers, self.witness.noise
        said = answers(d, self.plan.generator.ends(g, noise[:1]))[0]
        found = math.one_point(self.plan, g, noise, said)
        if not self.losses:
            return found
        return [
            *math.played(self.plan, self._last | {"against": answers(d, self._last["new"])}),
            *found,
        ]


class Games:
    def __init__(self):
        self._games: Kept[Game] = Kept(KEPT_GAMES, "game")
        self.get = self._games.get

    def begin(self, plan: Plan) -> Game:
        if plan.work > MOST_WORK:
            raise InvalidInput("This training is too long: use fewer steps, points or neurons")
        return self._games.begin(plan, Game)
