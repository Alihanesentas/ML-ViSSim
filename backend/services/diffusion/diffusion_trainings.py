"""Trainings of diffusion models that go on in short parts, one part per request."""

import threading
from collections import OrderedDict

import numpy as np

from core.errors import InvalidInput
from core.kept import InParts, Kept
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
KEPT_TRAININGS = 8
KEPT_WALKS = 30


class Training(InParts):
    """One network, as far as it has learned until now."""

    def __init__(self, plan: Plan):
        super().__init__(plan)
        self.losses: list[float] = []
        self.moments: list[dict] = []
        self._networks: list[np.ndarray] = []
        self._judges: dict[int, Judge] = {}
        self._exam = Exam(plan)
        self._steps = train(plan)
        self._take(next(self._steps))

    def _take(self, step: tuple) -> None:
        number, loss, network = step
        if loss is not None:
            self.losses.append(loss)
        if network is not None:
            own, new = self._exam.losses(network)
            self._networks.append(network)
            self.moments.append({"step": number, "loss_own": own, "loss_new": new})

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
        self._trainings: Kept[Training] = Kept(KEPT_TRAININGS, "training")
        self.get = self._trainings.get
        self._walks: OrderedDict[tuple, dict] = OrderedDict()
        self._lock = threading.Lock()

    def begin(self, plan: Plan) -> Training:
        if plan.work > MOST_WORK:
            raise InvalidInput("This training is too long: use fewer steps, points or neurons")
        return self._trainings.begin(plan, Training)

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
