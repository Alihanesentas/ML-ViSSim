"""Trainings of diffusion models that go on in short parts, one part per request.

Nothing runs in the background: the page asks for the next part as long as it wants to go on. So it
works the same way inside a browser, where no thread can be started, and stopping needs no request.
"""

import threading
import time
from collections import OrderedDict
from hashlib import sha256

import numpy as np

from core.errors import InvalidInput, NotFound
from services.data.distance_service import Judge
from services.diffusion.diffusion_service import (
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

MOST_WORK = 4e11  # half a minute on a laptop
PART = 0.25  # seconds of training in one request
KEPT_TRAININGS = 8
KEPT_WALKS = 30


class Training:
    """One network, as far as it has learned until now."""

    def __init__(self, plan: Plan):
        self.plan, self.id = plan, name_of(plan)
        self.state = "learning"
        self.losses: list[float] = []
        self.moments: list[dict] = []
        self._networks: list[np.ndarray] = []
        self._judges: dict[int, Judge] = {}
        self._exam = Exam(plan)
        self._steps = train(plan)
        self._lock = threading.Lock()
        self._take(next(self._steps))

    def _take(self, step: tuple) -> None:
        number, loss, network = step
        if loss is not None:
            self.losses.append(loss)
        if network is not None:
            own, new = self._exam.losses(network)
            self._networks.append(network)
            self.moments.append({"step": number, "loss_own": own, "loss_new": new})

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

    def judge(self, points: int) -> Judge:
        if points not in self._judges:
            self._judges[points] = Judge(self.plan.shape, points, self.plan.data_seed)
        return self._judges[points]

    def network(self, moment: int) -> np.ndarray:
        if moment >= len(self.moments):
            raise InvalidInput(f"This training has {len(self.moments)} moments so far")
        return self._networks[moment]

    def describe(self, since: int = 0) -> dict:
        """How far it is. `loss` holds the loss of every step after the first `since` ones."""
        step = len(self.losses)
        return {
            "id": self.id,
            "state": self.state,
            "step": step,
            "steps": self.plan.steps,
            "numbers": self.plan.net().count,
            "lowest_loss": self._exam.lowest,
            "moments": list(self.moments),
            "since": since,
            "loss": self.losses[since:step],
        }


class DiffusionTrainings:
    def __init__(self):
        self._trainings: OrderedDict[str, Training] = OrderedDict()
        self._walks: OrderedDict[tuple, dict] = OrderedDict()
        self._lock = threading.Lock()

    def begin(self, plan: Plan) -> Training:
        """The training of this plan, as far as it is. An earlier one goes on where it stopped."""
        if plan.work > MOST_WORK:
            raise InvalidInput("This training is too long: use fewer steps, points or neurons")
        with self._lock:
            training = self._trainings.get(name_of(plan)) or Training(plan)
            self._trainings[training.id] = training
            self._trainings.move_to_end(training.id)
            while len(self._trainings) > KEPT_TRAININGS:
                self._trainings.popitem(last=False)
        return training

    def get(self, name: str) -> Training:
        training = self._trainings.get(name)
        if not training:
            raise NotFound("This training is not known, or not kept any more: start it again")
        return training

    def walk(self, training: Training, moment: int, walk: Walk) -> dict:
        """Points on their way from noise to the shape, led by the network of one moment."""
        numbers, plan = training.network(moment), training.plan
        key = (training.id, moment, walk)
        with self._lock:
            if key in self._walks:
                self._walks.move_to_end(key)
                return self._walks[key]
        left = kept(plan.schedule, plan.noise_steps)
        most = float(np.abs(plan.points()).max())
        path = take_noise_away(seen_by(plan, numbers), left, walk, most)
        judge, stands = training.judge(walk.points), levels(plan.noise_steps, walk.steps)
        result = {
            "step": training.moments[moment]["step"],
            "levels": stands,
            "kept": left[stands],
            "path": path,
            "distance": [judge.distance(cloud) for cloud in path],
            "off": judge.off(path[-1]),
            # What real points of the same number reach: the mean of 20 clouds and the worst one.
            "floor": {"mean": float(judge.floor.mean()), "worst": float(judge.floor.max())},
            "floor_off": judge.floor_off,
        }
        with self._lock:
            self._walks[key] = result
            while len(self._walks) > KEPT_WALKS:
                self._walks.popitem(last=False)
        return result

    def arrows(self, training: Training, moment: int, steps: int) -> np.ndarray:
        stands = levels(training.plan.noise_steps, steps)
        return arrows(training.plan, training.network(moment), stands)


def name_of(plan: Plan) -> str:
    return sha256(repr(plan).encode()).hexdigest()[:16]
