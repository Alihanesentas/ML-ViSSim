"""Trainings of transformers, kept between the requests that carry them on.

Nothing runs in the background: every request trains for a moment and answers how far it came. So a
training works the same way where no thread can be started, such as inside a browser, and it stops
when nobody asks for more.
"""

from collections import OrderedDict
from hashlib import sha256
from threading import Lock
from time import perf_counter

import numpy as np

from core.errors import InvalidInput, NotFound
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
        if moment >= len(self.moments):
            raise InvalidInput(f"This training has {len(self.moments)} moments so far")
        if moment not in self._heads:
            self._heads[moment] = self.course.heads(self.networks[moment])
        return self._heads[moment]


class AttentionJobs:
    def __init__(self):
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = Lock()

    def start(self, plan: Plan) -> Job:
        """The training of this plan. One that is known already goes on where it is."""
        with self._lock:
            job = self._jobs.get(name_of(plan)) or self._new(plan)
            self._jobs[job.id] = job
            self._jobs.move_to_end(job.id)
            while len(self._jobs) > KEPT_JOBS:
                self._jobs.popitem(last=False)
            return job

    def _new(self, plan: Plan) -> Job:
        course = Course(plan)
        if course.work > MOST_WORK:
            raise InvalidInput("This training is too long: use fewer steps, layers or symbols")
        _ = course.lessons  # says now what is wrong with the sequences, if anything is
        return Job(course)

    def get(self, name: str) -> Job:
        job = self._jobs.get(name)
        if not job:
            raise NotFound("This training is not kept any more: start it again")
        return job


def name_of(plan: Plan) -> str:
    return sha256(repr(plan).encode()).hexdigest()[:16]
