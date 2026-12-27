"""Trainings of transformers in the background: started, watched, stopped and kept.

Where no thread can be started, as in a browser, the request that starts one waits for its end.
"""

import threading
from collections import OrderedDict
from hashlib import sha256

import numpy as np

from errors import InvalidInput, NotFound, SimulationError
from services.attention_service import Course, Plan

MOST_WORK = 2.5e11  # about a minute on a laptop
AT_ONCE = 2
KEPT_JOBS = 6


class Busy(SimulationError):
    status = 429


class Job:
    """One training. Its thread writes into it, requests read from it."""

    def __init__(self, course: Course):
        self.course = course
        self.id = name_of(course.plan)
        self.state = "running"
        self.losses: list[float] = []
        self.networks: list[np.ndarray] = []
        self.moments: list[dict] = []
        self._heads: dict[int, list] = {}
        self._stop = threading.Event()

    def run(self) -> None:
        try:

            def keep(step: int, numbers: np.ndarray) -> None:
                self.networks.append(numbers)
                self.moments.append({"step": step} | self.course.exam(numbers))

            def go_on(loss: float) -> bool:
                self.losses.append(loss)
                return not self._stop.is_set()

            fine = self.course.train(go_on, keep)
            if self.state == "running":
                self.state = "done" if fine else "diverged"
        except Exception:
            self.state = "failed"
            raise

    def cancel(self) -> None:
        self._stop.set()
        if self.state == "running":
            self.state = "cancelled"

    def describe(self, since: int = 0) -> dict:
        """How far it is. `loss` holds the loss of every step after the first `since` ones."""
        course, state = self.course, self.state
        kept_back = course.lessons.kept_back
        return {
            "id": self.id,
            "state": state,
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
        self._lock = threading.Lock()

    def start(self, plan: Plan) -> Job:
        """The training of this plan. One that is running or finished already is not repeated."""
        with self._lock:
            job = self._jobs.get(name_of(plan))
            if job and job.state not in ("cancelled", "failed"):
                self._jobs.move_to_end(job.id)
                return job
            course = Course(plan)
            if course.work > MOST_WORK:
                raise InvalidInput("This training is too long: use fewer steps, layers or symbols")
            job = Job(course)
            _ = course.lessons  # says now what is wrong with the sequences, if anything is
            if sum(other.state == "running" for other in self._jobs.values()) >= AT_ONCE:
                raise Busy(f"{AT_ONCE} trainings are running already: wait for one or cancel it")
            self._jobs[job.id] = job
            self._jobs.move_to_end(job.id)
            for old in [j for j in self._jobs.values() if j.state != "running"][: -KEPT_JOBS + 1]:
                del self._jobs[old.id]
            try:
                threading.Thread(target=job.run, daemon=True).start()
                return job
            except RuntimeError:
                pass
        job.run()
        return job

    def get(self, name: str) -> Job:
        job = self._jobs.get(name)
        if not job:
            raise NotFound("This training is not known, or not kept any more: start it again")
        return job


def name_of(plan: Plan) -> str:
    return sha256(repr(plan).encode()).hexdigest()[:16]
