"""Trainings of transformers, kept between the requests that carry them on."""

from threading import Lock
from time import perf_counter

import numpy as np

from core.errors import InvalidInput
from core.kept import Kept, name_of
from core.told import packed as short_math
from services.attention import attention_equations
from services.attention.attention_service import Course, Plan, moments_of

MOST_WORK = 2.5e11  # about a minute on a laptop
KEPT_JOBS = 6
PATIENCE = 0.15  # seconds of training in one request


class Job:
    """One training. How many steps a request takes changes nothing about its numbers."""

    def __init__(self, course: Course):
        self.course = course
        self.id = name_of(course.plan)
        self.state = "running"
        self.losses: list[float] = []
        self.networks: list[np.ndarray] = []
        self.moments: list[dict] = []
        self._heads: dict[int, list] = {}
        self._steps = course.train()
        self._kept = set(moments_of(course.plan.steps))
        self._lock = Lock()  # two windows may ask for the same training

    def go_on(self, patience: float = PATIENCE) -> None:
        """Take steps for so many seconds, and at least one."""
        with self._lock:
            end = perf_counter() + patience
            while self.state == "running":
                self._step()
                if perf_counter() > end:
                    break

    def _step(self) -> None:
        loss, numbers = next(self._steps, (None, None))
        if numbers is None:
            self.state = "diverged"
            return
        if self.networks:  # the first ones are those it begins with, before any step
            self.losses.append(loss)
        step = len(self.losses)
        if step in self._kept:
            exam = self.course.exam(numbers)
            self.networks.append(numbers)
            self.moments.append({"step": step} | exam)
        if step == self.course.plan.steps:
            self.state = "done"

    def describe(self, since: int = 0) -> dict:
        """How far it is. `loss` holds the loss of every step after the first `since` ones."""
        course = self.course
        kept_back = course.lessons.kept_back
        return {
            "id": self.id,
            "state": self.state,
            "step": len(self.losses),
            "steps": course.plan.steps,
            "numbers": course.net.count,
            "alphabet": course.task.alphabet,
            "tests": len(kept_back.tokens),
            "examples": course.task.examples(kept_back),
            "moments": list(self.moments),
            "since": since,
            "loss": self.losses[since:],
        }

    def read(self, text: str, on: np.ndarray, since: int) -> dict:
        """What every kept network writes behind a typed-in sequence, from moment `since` on."""
        course, moments = self.course, list(self.moments)
        given, right = course.task.read(text)
        frames = []
        for numbers, moment in zip(self.networks[since:], moments[since:], strict=False):
            frame = course.write(numbers, given, on)
            exam = moment if on.all() else course.exam(numbers, on)
            frames.append(frame | {"exam": exam, "step": moment["step"]})
        return {
            "given": given.tolist(),
            "right": None if right is None else right.tolist(),
            "since": since,
            "frames": frames,
        }

    def heads(self, moment: int) -> list:
        if moment not in self._heads:
            self._heads[moment] = self.course.heads(self._network(moment))
        return self._heads[moment]

    def told(self, moment: int, tokens: list[int], on: np.ndarray) -> list[dict]:
        """The equations behind what one kept network says after these symbols."""
        numbers = self._network(moment)
        return short_math(attention_equations.told(self.course, numbers, tokens, on))

    def _network(self, moment: int) -> np.ndarray:
        if moment >= len(self.moments):
            raise InvalidInput(f"This training has {len(self.moments)} snapshots so far")
        return self.networks[moment]


class AttentionJobs:
    def __init__(self):
        self._jobs: Kept[Job] = Kept(KEPT_JOBS, "training")
        self.get = self._jobs.get

    def start(self, plan: Plan) -> Job:
        return self._jobs.begin(plan, _new)


def _new(plan: Plan) -> Job:
    course = Course(plan)
    if course.work > MOST_WORK:
        raise InvalidInput("This training is too long: use fewer steps, layers or symbols")
    _ = course.lessons  # says now what is wrong with the sequences, if anything is
    return Job(course)
