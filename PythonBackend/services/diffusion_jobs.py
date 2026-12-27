"""Trainings of diffusion models in the background: started, watched, stopped and kept."""

import threading
from collections import OrderedDict
from hashlib import sha256

import numpy as np

from errors import InvalidInput, NotFound, SimulationError
from services.diffusion_service import (
    Exam,
    Plan,
    Walk,
    arrows,
    kept,
    levels,
    seen_by,
    take_noise_away,
    train,
)
from services.distance_service import Judge

MOST_WORK = 4e11  # half a minute on a laptop
AT_ONCE = 2
KEPT_JOBS = 8
KEPT_WALKS = 30


class Busy(SimulationError):
    status = 429


class Job:
    """One training. Its thread writes into it, requests read from it."""

    def __init__(self, plan: Plan):
        self.plan = plan
        self.id = name_of(plan)
        self.state = "running"
        self.losses: list[float] = []
        self.networks: list[np.ndarray] = []
        self.moments: list[dict] = []
        self.lowest = None
        self._stop = threading.Event()
        self._judges: dict[int, Judge] = {}

    def run(self) -> None:
        try:
            exam = Exam(self.plan)
            self.lowest = exam.lowest

            def keep(step: int, numbers: np.ndarray) -> None:
                own, new = exam.losses(numbers)
                self.networks.append(numbers)
                self.moments.append({"step": step, "loss_own": own, "loss_new": new})

            def go_on(_step: int, loss: float) -> bool:
                self.losses.append(loss)
                return not self._stop.is_set()

            fine = train(self.plan, go_on, keep)
            if self.state == "running":
                self.state = "done" if fine else "diverged"
        except Exception:
            self.state = "failed"
            raise

    def cancel(self) -> None:
        self._stop.set()
        if self.state == "running":
            self.state = "cancelled"

    def judge(self, points: int) -> Judge:
        if points not in self._judges:
            self._judges[points] = Judge(self.plan.shape, points, self.plan.data_seed)
        return self._judges[points]

    def network(self, moment: int) -> np.ndarray:
        if moment >= len(self.moments):
            raise InvalidInput(f"This training has {len(self.moments)} moments so far")
        return self.networks[moment]

    def describe(self, since: int = 0) -> dict:
        """How far it is. `loss` holds the loss of every step after the first `since` ones."""
        state = self.state
        return {
            "id": self.id,
            "state": state,
            "step": len(self.losses),
            "steps": self.plan.steps,
            "numbers": self.plan.net().count,
            "lowest_loss": self.lowest,
            "moments": list(self.moments),
            "since": since,
            "loss": self.losses[since:],
        }


class DiffusionJobs:
    def __init__(self):
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._walks: OrderedDict[tuple, dict] = OrderedDict()
        self._lock = threading.Lock()

    def start(self, plan: Plan) -> Job:
        """The training of this plan. One that is running or finished already is not repeated."""
        if plan.work > MOST_WORK:
            raise InvalidInput("This training is too long: use fewer steps, points or neurons")
        with self._lock:
            job = self._jobs.get(name_of(plan))
            if job and job.state not in ("cancelled", "failed"):
                self._jobs.move_to_end(job.id)
                return job
            if sum(other.state == "running" for other in self._jobs.values()) >= AT_ONCE:
                raise Busy(f"{AT_ONCE} trainings are running already: wait for one or cancel it")
            job = Job(plan)
            self._jobs[job.id] = job
            self._jobs.move_to_end(job.id)
            for old in [j for j in self._jobs.values() if j.state != "running"][: -KEPT_JOBS + 1]:
                del self._jobs[old.id]
        try:
            threading.Thread(target=job.run, daemon=True).start()
        except RuntimeError:
            # Inside a browser there are no threads. The request then waits for the whole training.
            job.run()
        return job

    def get(self, name: str) -> Job:
        job = self._jobs.get(name)
        if not job:
            raise NotFound("This training is not known, or not kept any more: start it again")
        return job

    def walk(self, job: Job, moment: int, walk: Walk) -> dict:
        """Points on their way from noise to the shape, led by the network of one moment."""
        numbers = job.network(moment)
        key = (job.id, moment, walk)
        with self._lock:
            if key in self._walks:
                self._walks.move_to_end(key)
                return self._walks[key]
        plan = job.plan
        left = kept(plan.schedule, plan.noise_steps)
        most = float(np.abs(plan.points()).max())
        path = take_noise_away(seen_by(plan, numbers), left, walk, most)
        judge, stands = job.judge(walk.points), levels(plan.noise_steps, walk.steps)
        result = {
            "step": job.moments[moment]["step"],
            "levels": stands,
            "kept": left[stands],
            "path": path,
            "distance": [judge.distance(cloud) for cloud in path],
            "off": judge.off(path[-1]),
            # What real points of the same number reach: the mean of 20 clouds and the worst one.
            "floor": {"mean": float(judge.floor.mean()), "worst": float(judge.floor.max())},
            "floor_off": float(judge.floor_off.mean()),
        }
        with self._lock:
            self._walks[key] = result
            while len(self._walks) > KEPT_WALKS:
                self._walks.popitem(last=False)
        return result

    def arrows(self, job: Job, moment: int, steps: int) -> np.ndarray:
        stands = levels(job.plan.noise_steps, steps)
        return arrows(job.plan, job.network(moment), stands)


def name_of(plan: Plan) -> str:
    return sha256(repr(plan).encode()).hexdigest()[:16]
