"""Calculates the recorded numbers of `test_outside.py` with the programs of others.

pip install cma==4.6.0 scikit-opt==0.6.6 susi==1.4.3
cd backend && python -m tests.unit.record_references
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from test_outside import (
    BIRDS,
    START,
    STEPS,
    THROWS,
    WIDTH,
    WIDTHS,
    draws,
    himmelblau,
    points,
    rosenbrock,
)


def hansen():
    from cma.more_algorithms.purecma import CMAES

    n = START.size
    es = CMAES(START.tolist(), WIDTH, popsize=THROWS)
    es.params.lazy_gap_evals = 0
    damping = 1 + 2 * max(0, math.sqrt((es.params.mueff - 1) / (n + 1)) - 1) + es.params.cs
    for step in range(STEPS):
        # Drawn through the root of the shape, which does not depend on the sign of a direction.
        long, ways = np.linalg.eigh(np.array(es.C))
        cloud = draws(step).normal(size=(THROWS, n)) @ (ways * np.sqrt(long)) @ ways.T
        width, places = es.sigma, np.array(es.xmean) + es.sigma * cloud
        es.C.update_eigensystem(es.counteval + 10**9, 0)
        es.tell(places.tolist(), rosenbrock(places).tolist())
        # purecma itself takes the square of the length here. This is the rule of the tutorial.
        far = np.linalg.norm(es.ps) / es.params.chiN
        es.sigma = width * math.exp(min(1, es.params.cs / damping * (far - 1)))
    shape = np.array(es.C)[np.triu_indices(n)]
    print("HANSEN", {"middle": list(es.xmean), "width": es.sigma, "shape": shape.tolist()})


def swarm():
    from sko.PSO import PSO

    first, reach = draws(0), 2.0
    birds = START[:2] + reach * first.uniform(-1, 1, (BIRDS, 2))
    birds[0] = START[:2]
    flock = PSO(
        func=lambda x: float(himmelblau(np.asarray(x))),
        n_dim=2, pop=BIRDS, max_iter=1, lb=[-1e9] * 2, ub=[1e9] * 2, w=0.72, c1=1.5, c2=1.5,
    )  # fmt: skip
    flock.X, flock.V = birds.copy(), 0.3 * reach * first.uniform(-1, 1, (BIRDS, 2))
    flock.pbest_x, flock.pbest_y = birds.copy(), np.full((BIRDS, 1), np.inf)
    flock.gbest_y = np.inf
    flock.cal_y()
    flock.update_pbest()
    flock.update_gbest()
    for step in range(STEPS):
        both = iter(draws(step).random_sample((2, BIRDS, 2)))
        np.random.rand = lambda *_, both=both: next(both)
        flock.update_V()
        flock.update_X()
        flock.cal_y()
        flock.update_pbest()
        flock.update_gbest()
        if step + 1 in (10, STEPS):
            print("SWARM", step + 1, [*flock.gbest_x.tolist(), *flock.X.mean(axis=0).tolist()])


def neurons():
    from susi import SOMClustering

    x, net = points()
    som = SOMClustering(4, 4, n_jobs=1)
    som.node_list_ = np.array([[i, j] for i in range(4) for j in range(4)])
    net = net.reshape(4, 4, 3)
    for wide in WIDTHS:
        near = som._get_nbh_distance_weight_block(wide, som.get_bmus(x, net))
        net = som._modify_weight_matrix_batch(net, near, x)
    print("CORNERS", net[[0, 0, 3, 3], [0, 3, 0, 3]].tolist())


if __name__ == "__main__":
    hansen()
    swarm()
    neurons()
