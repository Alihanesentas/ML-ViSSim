"""Asks the program mealpy where a group goes, and writes the averages into `mealpy_numbers.py`.

pip install mealpy==3.1.0
cd backend && python -m tests.unit.record_mealpy && ruff format tests/unit/mealpy_numbers.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mealpy.swarm_based.JA import OriginalJA
from mealpy.swarm_based.SSO import OriginalSSO

sys.path.insert(0, str(Path(__file__).parent))

from mealpy_cases import HEIGHTS, HERD, SHARE, averages

HERE = Path(__file__).parent
MANY = 200_000


def goes(kind):
    """Where its rule puts everybody, before anyone is asked whether that is better."""
    rng = np.random.default_rng(1)
    herd = [SimpleNamespace(solution=np.array(one)) for one in HERD]
    order = np.argsort(HEIGHTS)
    size = HERD.shape[1]
    self = SimpleNamespace(
        generator=rng, pop_size=len(herd), epoch=1000, mode="single", AVAILABLE_MODES=(),
        problem=SimpleNamespace(
            n_dims=size, minmax="min", lb=np.full(size, -2.0), ub=np.full(size, 2.0)
        ),
        g_best=herd[order[0]],
        get_special_agents=lambda *_, **__: (None, (herd[order[0]],), (herd[order[-1]],)),
        correct_solution=lambda place: place,
        generate_empty_agent=lambda place: SimpleNamespace(solution=place),
        get_target=lambda _place: None,
        get_better_agent=lambda new, _old, _: new,
    )  # fmt: skip
    for _ in range(MANY):
        self.pop = list(herd)
        kind.evolve(self, int(SHARE * self.epoch))
        yield [one.solution for one in self.pop]


if __name__ == "__main__":
    found = {
        name: averages(np.array(list(goes(kind)))).round(9).tolist()
        for name, kind in (("jaya", OriginalJA), ("salps", OriginalSSO))
    }
    lines = [f'    "{name}": {numbers},' for name, numbers in found.items()]
    text = (
        '"""Written by `record_mealpy.py`: mealpy 3.1.0, averages of 200,000 draws."""\n\n'
        "MEALPY_NUMBERS = {\n" + "\n".join(lines) + "\n}\n"
    )
    (HERE / "mealpy_numbers.py").write_text(text, encoding="utf-8")
