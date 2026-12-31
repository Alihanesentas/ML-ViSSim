"""Two networks that play against each other (Goodfellow et al. 2014), on points in the plane.

The generator turns noise into points. The discriminator learns to tell them from real points, and
the generator learns to be taken for real.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from models.layers import Adam
from models.rivals import Discriminator, Generator
from services.data.distance_service import Judge
from services.data.shapes import Shape

FRAMES = 120  # moments of the training that are kept
SHOWN = 1000  # points in every one of them
PUSHED = 300  # of these also tell where they are pushed
GROUND = (67, 47)
REACH = (5.2, 3.6)  # of the ground
SHEET = 33  # lines of the sheet of noise in each direction
PARTS = 20  # of a shape made of lines


@dataclass(frozen=True)
class Plan:
    """Everything that decides how a game goes. The same plan gives the same numbers."""

    shape: Shape = Shape("heart", noise=0.03)
    loss: str = "classic"
    noise: int = 2
    g_layers: int = 3
    g_neurons: int = 48
    g_rate: float = 0.001
    d_layers: int = 3
    d_neurons: int = 48
    d_waves: int = 1
    d_rate: float = 0.001
    d_steps: int = 1
    penalty: float = 1.0
    momentum: float = 0.5
    steps: int = 2000
    batch: int = 64
    seed: int = 0

    @property
    def generator(self) -> Generator:
        return Generator(self.noise, (self.g_neurons,) * self.g_layers)

    @property
    def discriminator(self) -> Discriminator:
        return Discriminator((self.d_neurons,) * self.d_layers, self.d_waves)

    @property
    def work(self) -> float:
        """About how many numbers are multiplied for all steps and all kept moments."""
        learns = self.d_steps * (5 if self.loss == "wgan" else 2) + 1
        g, d = self.generator.count, self.discriminator.count
        seen = FRAMES * (GROUND[0] * GROUND[1] * d + SHOWN * (g + d))
        return float((learns * d + (self.d_steps + 1) * g) * self.batch * self.steps + seen)


def chance(answer: np.ndarray) -> np.ndarray:
    """An answer as the chance that the point is real."""
    return 1 / (1 + np.exp(-np.clip(answer, -80, 80)))


def surprise(answer: np.ndarray) -> np.ndarray:
    """-log(chance(answer)), without leaving the range of its numbers."""
    return np.logaddexp(0, -answer)


def _sorting(real, made):
    return (surprise(real), -chance(-real)), (surprise(-made), chance(made))


# What the discriminator loses in every real and every made point, with the slope of that in its
# answer, and what the generator loses in every made one.
RULES = {
    "classic": (_sorting, lambda made: (surprise(made), -chance(-made))),
    "saturating": (_sorting, lambda made: (-surprise(-made), -chance(made))),
    "wgan": (
        lambda real, made: ((-real, -np.ones_like(real)), (made, np.ones_like(made))),
        lambda made: (-made, -np.ones_like(made)),
    ),
}
LOSSES = {
    "classic": "Non-saturating",
    "saturating": "Minimax (original)",
    "wgan": "WGAN-GP",
}


def play(
    plan: Plan, last: dict | None = None
) -> Iterator[tuple[tuple[float, float] | None, np.ndarray, np.ndarray]]:
    """The game, step by step: the losses of discriminator and generator, and their numbers.

    The first answer is the one before any step, without losses. The generator's numbers come before
    the discriminator's. Both go on learning, so copy them to keep them. A game whose numbers become
    too large ends early. `last` gets what the equations of the newest step need.
    """
    last = {} if last is None else last
    generator, discriminator = plan.generator, plan.discriminator
    rng, n = np.random.default_rng([plan.seed, 0]), plan.batch
    g, d = (Adam(net.begin(rng), plan.momentum, 0.99) for net in (generator, discriminator))
    lose, lose_against = RULES[plan.loss]
    yield None, g.numbers, d.numbers
    for _ in range(plan.steps):
        # Never kept over a yield: the next step may be asked for by another thread.
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(plan.d_steps):
                real = plan.shape.points(n, rng).astype(np.float32)
                made = generator.ends(g.numbers, noise(plan, n, rng))
                seen = discriminator.look(np.concatenate([real, made]))
                out = discriminator.run(d.numbers, seen)
                answers = out[-1][0][:, 0]
                parts = lose(answers[:n], answers[n:])
                pull = np.concatenate([slope for _loss, slope in parts])[:, None] / n
                slope = discriminator.back(d.numbers, out, pull.astype(np.float32))
                d_loss = sum(float(loss.mean()) for loss, _slope in parts)
                last |= {"real": answers[:n], "made": answers[n:]}
                if plan.loss == "wgan":
                    part = rng.random((n, 1), dtype=np.float32)
                    between = part * real + (1 - part) * made
                    steep, more = discriminator.penalty(d.numbers, between)
                    d_loss += plan.penalty * steep
                    last["steep"] = steep
                    slope += plan.penalty * more
                d.step(slope, plan.d_rate)
            out = generator.run(g.numbers, noise(plan, n, rng))
            loss, push = pushes(plan, d.numbers, out[-1][0])
            g.step(generator.back(g.numbers, out, -push / n), plan.g_rate)
            g_loss = float(loss.mean())
            last["new"] = out[-1][0]
        known = np.isfinite(g.numbers).all() and np.isfinite(d.numbers).all()
        if not (known and abs(d_loss) < 1e6 and abs(g_loss) < 1e6):
            return
        yield (d_loss, g_loss), g.numbers, d.numbers


def noise(plan: Plan, count: int, rng) -> np.ndarray:
    """What the generator is given: numbers spread evenly between -1 and 1."""
    return rng.uniform(-1, 1, (count, plan.noise)).astype(np.float32)


def pushes(plan: Plan, numbers: np.ndarray, made: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The generator's loss in made points, and where the discriminator pushes each: downhill."""
    net = plan.discriminator
    out = net.run(numbers, net.look(made))
    loss, slope = RULES[plan.loss][1](out[-1][0][:, 0])
    return loss, -net.way_back(numbers, made, out, slope[:, None].astype(np.float32))


def ground() -> np.ndarray:
    """The places at which the discriminator is asked, row by row from below."""
    a, b = np.meshgrid(*(np.linspace(-r, r, n) for r, n in zip(REACH, GROUND, strict=True)))
    return np.stack([a.ravel(), b.ravel()], axis=1).astype(np.float32)


def sheet(plan: Plan) -> np.ndarray:
    """A regular grid of noise. With more than two numbers it is a cut: all others are 0."""
    a, b = np.meshgrid(*[np.linspace(-1, 1, SHEET)] * 2)
    grid = np.zeros((a.size, plan.noise), np.float32)
    grid[:, 0], grid[:, 1] = a.ravel(), b.ravel()
    return grid


class Cover:
    """Which parts of a shape get points. That shows when the generator leaves some of them out.

    A shape of dots has one part for every dot, any other is cut into 20 parts of the same length.
    A part is covered when it gets at least a quarter of its fair share of points close to it.
    """

    def __init__(self, shape: Shape):
        self.shape, self.parts = shape, shape.dots or PARTS
        self.near = max(4 * shape.noise, 0.1)

    def count(self, points: np.ndarray) -> np.ndarray:
        """How many points lie close to every part."""
        away, place = self.shape.nearest(points)
        part = np.minimum((place * self.parts).astype(int), self.parts - 1)
        return np.bincount(part[away <= self.near], minlength=self.parts)

    def covered(self, counts: np.ndarray, points: int) -> int:
        return int((counts >= points / self.parts / 4).sum())


class Witness:
    """Looks at both networks in one moment of the game, always with the same noise."""

    def __init__(self, plan: Plan):
        self.plan, self.cover = plan, Cover(plan.shape)
        rng = np.random.default_rng([plan.seed, 1])
        self.noise = noise(plan, SHOWN, rng)
        self.real = plan.shape.points(SHOWN, rng).astype(np.float32)
        self.judge = Judge(plan.shape, SHOWN, plan.seed)
        self._ground, self._sheet = ground(), sheet(plan)

    def look(self, g: np.ndarray, d: np.ndarray) -> dict:
        """What can be seen. An opinion goes from -1, surely made, to 1, surely real."""
        generator, answers = self.plan.generator, self.plan.discriminator.answers
        made, bent = (generator.ends(g, z) for z in (self.noise, self._sheet))
        real_answers, made_answers = answers(d, self.real), answers(d, made)
        opinion = self._opinion((real_answers.mean() + made_answers.mean()) / 2)
        counts = self.cover.count(made.astype(float))
        score = (lambda answers: answers) if self.plan.loss == "wgan" else chance
        push = pushes(self.plan, d, made)[1]
        return {
            "made": made,
            "middle": made.mean(axis=0).tolist(),
            "made_opinion": opinion(made_answers),
            "real_opinion": opinion(real_answers),
            "push": push[:PUSHED],
            "sheet": bent,
            "sheet_opinion": opinion(answers(d, bent)),
            "ground": opinion(answers(d, self._ground)),
            "counts": counts.tolist(),
            "covered": self.cover.covered(counts, SHOWN),
            "distance": self.judge.distance(made),
            "answer_real": float(score(real_answers).mean()),
            "answer_made": float(score(made_answers).mean()),
            "pushed": float(np.hypot(*push.T).mean()),
        }

    def _opinion(self, middle: float):
        if self.plan.loss == "wgan":
            # Only differences between its scores mean something, so they count from the middle of
            # both clouds. The penalty holds the slope near 1, so 1 is a good measure.
            return lambda answers: np.tanh(answers - middle)
        return lambda answers: 2 * chance(answers) - 1


def moments(steps: int) -> set[int]:
    """The steps after which both networks are looked at, evenly spread."""
    return set(np.linspace(0, steps, min(steps, FRAMES) + 1).round().astype(int).tolist())
