"""Trainings of diffusion models that go on in short parts, one part per request."""

import threading
from collections import OrderedDict
from collections.abc import Iterator
from itertools import islice

import numpy as np

from core.errors import InvalidInput
from core.kept import InParts, Kept
from core.told import packed as short_math
from services.data.distance_service import Judge
from services.diffusion.diffusion_service import (
    Exam,
    Lesson,
    Plan,
    Walk,
    arrows,
    kept,
    levels,
    moments,
    prepare,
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
        self._exam, self._count = Exam(plan), plan.net().count
        self._shown: tuple[int, np.ndarray, Iterator[Lesson]] | None = None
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

    def lessons(self, since: int, count: int) -> tuple[np.ndarray, list[Lesson]]:
        """For a graphics card that trains instead of `go_on`: the first numbers of the network,
        and what it is shown in the next steps. Asked in turn, nothing is drawn twice."""
        with self._lock:
            if self._shown is None or self._shown[0] != since:
                begin, lessons = prepare(self.plan)
                self._shown = since, begin, islice(lessons, since, None)
            _since, begin, lessons = self._shown
            some = list(islice(lessons, count))
            self._shown = since + len(some), begin, lessons
        return begin, some

    def take_over(self, losses: np.ndarray, networks: np.ndarray) -> None:
        """What the graphics card has learned: the loss of every step, and the network at every
        moment after the first."""
        steps = moments(self.plan.steps)[1:]
        if losses.shape != (self.plan.steps,) or networks.size != len(steps) * self._count:
            raise InvalidInput("This does not belong to the training")
        if not (np.isfinite(losses).all() and np.isfinite(networks).all()):
            raise InvalidInput("The numbers became too large")
        with self._lock:
            if self.losses:
                return  # another window was faster
            parts = dict(zip(steps, networks.reshape(len(steps), -1), strict=True))
            for step, loss in enumerate(losses.tolist(), 1):
                self._take((step, loss, parts.get(step)))
            self.state = "done"

    def hand_over(self) -> tuple[np.ndarray, np.ndarray]:
        """What `take_over` needs to have this training again, in another program."""
        with self._lock:
            return np.array(self.losses), np.concatenate(self._networks[1:])

    def judge(self, points: int) -> Judge:
        if points not in self._judges:
            self._judges[points] = Judge(self.plan.shape, points, self.plan.data_seed)
        return self._judges[points]

    def network(self, moment: int) -> np.ndarray:
        if moment >= len(self.moments):
            raise InvalidInput(f"This training has {len(self.moments)} snapshots so far")
        return self._networks[moment]

    def describe(self, since: int = 0) -> dict:
        """How far it is. `loss` holds the loss of every step after the first `since` ones."""
        step = len(self.losses)
        return {
            "id": self.id,
            "state": self.state,
            "step": step,
            "steps": self.plan.steps,
            "numbers": self._count,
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
        math: list = []
        path = take_noise_away(seen_by(plan, numbers), left, walk, most, math)
        judge, stands = training.judge(walk.points), levels(plan.noise_steps, walk.steps)
        result = {
            "step": training.moments[moment]["step"],
            "levels": stands,
            "kept": left[stands],
            "path": path,
            "math": [short_math(one) for one in math],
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
