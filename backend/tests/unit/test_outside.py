"""Methods next to the programs of others, with the same draws of chance where there are any.

The numbers of those programs are recorded here, because the app does not need them for anything
else. `python -m tests.unit.record_references` calculates them again, and says what to install.
"""

import numpy as np
import pytest

from algorithms import ALGORITHMS
from labs.dimensions import pulled, squares

STEPS, THROWS, BIRDS = 30, 10, 12
START, WIDTH = np.array([-1.0, 2.0, 0.5]), 0.5
WIDTHS = np.geomspace(2, 0.4, 8)  # how far a point is heard in the net, step by step


def draws(step):
    """The old generator of NumPy: its numbers will stay the same for ever."""
    return np.random.RandomState([7, step])


def rosenbrock(x):
    return (100 * (x[..., 1:] - x[..., :-1] ** 2) ** 2 + (1 - x[..., :-1]) ** 2).sum(axis=-1)


def himmelblau(x):
    return (x[..., 0] ** 2 + x[..., 1] - 11) ** 2 + (x[..., 0] + x[..., 1] ** 2 - 7) ** 2


def points():
    """Two groups in three directions, and a net of 4 × 4 neurons that lies anywhere."""
    rng = draws(0)
    x = rng.normal(size=(40, 3)) + 3 * (np.arange(40) % 2)[:, None]
    return x, rng.normal(size=(16, 3))


class Hill:
    def __init__(self, height):
        self.height = height

    def costs_at(self, _data, places):
        return self.height(places)


# CMA-ES on Rosenbrock's valley in three directions, from the program of its author (`purecma` of
# pycma 4.6.0, Hansen), with the width by the formula of his tutorial, arXiv:1604.00772.
HANSEN = {
    "middle": [
        -0.019624289924650998,
        -0.0038919192209989567,
        0.0075042858193571,
    ],
    "width": 0.15905519766699258,
    "shape": [
        0.2867780269491163,
        -0.11995160056086245,
        0.007573254001390928,
        0.078424367270064,
        0.007105528371338249,
        0.03442635922182357,
    ],
}

# The best place of a swarm of 12 on Himmelblau's surface and the middle of the swarm, after 10 and
# 30 steps of scikit-opt 0.6.6.
SWARM = {
    10: [-2.797687086507624, 3.2092351958058205, -2.657889133651613, 3.1239496788575827],
    30: [-2.8054457744084127, 3.1300388448907785, -2.8109750149764174, 3.0855286023101116],
}

# The genetic algorithm of DEAP 1.4.4 on Himmelblau's surface: the mean logarithm of the lowest cost
# after 20 generations, and its standard error.
BREEDING = (-4.25760140056402, 0.010308972882997891)

# The corners of the net after the batch steps of SuSi 1.4.3.
CORNERS = [
    [1.1679924673797135, 1.7824212203625456, 3.51370198354087],
    [4.435503539562939, 2.505023155462413, 3.9367787402745953],
    [0.37635033089281933, -1.908577583114534, -0.6536522048306443],
    [0.5464263893179638, 1.97419653662929, 0.9883526694989445],
]


def cloud_of_hansen():
    """The cloud of the app after the same steps, for `reference_checks.py`."""
    memory, w = {}, START
    algorithm = ALGORITHMS.get("CMAES")({"throws": THROWS, "reach": WIDTH})

    class Turned:
        """The same cloud, whichever way round the directions of its shape are listed."""

        def __init__(self, step):
            self.step = step

        def normal(self, size):
            shape = [memory[f"shape{k}"] for k in range(3)] if memory else np.eye(3)
            return draws(self.step).normal(size=size) @ np.linalg.eigh(shape)[1]

    algorithm.chance = Turned
    for step in range(STEPS):
        w = algorithm.step(Hill(rosenbrock), None, w, step, memory)
    shape = np.array([memory[f"shape{k}"] for k in range(3)])
    return {"middle": w, "width": memory["width"], "shape": shape[np.triu_indices(3)]}


def flight():
    """The swarm of the app after 10 and 30 steps, for `reference_checks.py`."""

    class Old:
        def __init__(self, step):
            self.uniform, self.random = draws(step).uniform, draws(step).random_sample

    memory, w, found = {}, START[:2], {}
    algorithm = ALGORITHMS.get("ParticleSwarm")({"birds": BIRDS})
    algorithm.chance = Old
    for step in range(STEPS):
        w = algorithm.step(Hill(himmelblau), None, w, step, memory)
        if step + 1 in SWARM:
            birds = np.array([memory[f"bird{k}"] for k in range(BIRDS)])
            found[step + 1] = [*w, *birds.mean(axis=0)]
    return found


def test_the_net_of_neurons_moves_like_that_of_susi():
    x, net = points()
    far = squares(np.array([[i, j] for i in range(4) for j in range(4)], dtype=float))
    for wide in WIDTHS:
        winner = ((x[:, None] - net) ** 2).sum(axis=2).argmin(axis=1)
        net = pulled(net, x, far[winner], wide)
    assert net[[0, 3, 12, 15]].ravel() == pytest.approx(np.ravel(CORNERS), rel=1e-11)


def test_a_neuron_that_hears_of_no_point_stays():
    net, x = np.array([[1.0], [5.0]]), np.array([[2.0]])
    assert pulled(net, x, np.array([[0.0, 1e6]]), 0.4).ravel().tolist() == [2.0, 5.0]
