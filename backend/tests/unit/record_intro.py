"""Records what the introduction shows: one example, calculated by the backend of the lab.

cd backend && python -m tests.unit.record_intro

`test_intro_example.py` calculates all of it again. The page only draws it.
"""

import json
import sys
from base64 import b64encode
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2]))

from algorithms.populations import ParticleSwarm
from services.playground import fair_test, own_data, walks
from services.playground.own_model import Formulas, OwnModel
from services.playground.ready_models import READY

FILE = Path(__file__).parents[3] / "frontend" / "assets" / "intro" / "sine.json"

ROWS, NOISE, STEPS, MORE_STEPS = 120, 0.25, 60, 120
VALIDATION, TEST = 0.2, 0.2
MODELS = {"sine": "a * sin(b * x)", "shifted": "a * sin(b * x) + c", "line": "a * x + b"}
COSTS = {"squared": "(p - y)^2 / 2", "absolute": "abs(p - y)"}
START = {"a": 1.0, "b": 0.5, "c": 0.0}
ADAM, SWARM = ("Adam", {"learning_rate": 0.05}), ("ParticleSwarm", {})
# 2.89 is 1.7 squared, as in the rule the rows are made with.
EQUATION, WEIGHT = "p'' + 2.89 p = 0", 0.2
RIVALS = ["vectors", "forest", "neighbours", "network", "tree", "polynomial", "linear", "guess"]


def tables() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Measurements of a sine with noise, and the same ones with twelve that are far too high."""
    made, _ = own_data.make("2 sin(1.7 x)", 1, ROWS, NOISE, 0, 3, 0)
    x, y = made.columns["x"].round(2), made.y.round(2)
    wrong, rng = y.copy(), np.random.default_rng(3)
    wrong[rng.permutation(ROWS)[:12]] += rng.uniform(3, 4, 12)
    return {"clean": (x, y), "outliers": (x, wrong.round(2))}


def split(x, y) -> tuple:
    """Training, validation and test rows, as the lab shares out a table."""
    lines = [f"{a},{b}" for a, b in zip(x.tolist(), y.tolist(), strict=True)]
    content = "\n".join(["x,target", *lines])
    return own_data.parts_of_table(content, "target", False, TEST, VALIDATION, 0)


def model_of(formula: str, loss: str, equations=()) -> tuple[OwnModel, np.ndarray]:
    formulas = Formulas(formula, loss, ("x",), 0, 0, equations)
    model = OwnModel(formulas, formulas.weights, {})
    return model, np.array([START[name] for name in model.learned])


def fitted(sample: str, formula: str, loss: str, start, rate: float = 0.05) -> dict:
    """What the slide "Your formula" calculates: Adam on the rows to learn from."""
    seen, valid, _ = split(*tables()[sample])
    model, _ = model_of(MODELS[formula], COSTS[loss])
    asked, first = ("Adam", {"learning_rate": rate}), np.array(start, float)
    return walks.run(model, seen, seen, [asked], first, STEPS, valid=valid)[0]


def rounded(values, digits=4) -> list:
    return np.asarray(values, float).round(digits).tolist()


def told(run: dict) -> dict:
    return {
        "path": rounded(run["path"]),
        "cost": rounded(run["cost"], 5),
        "valid": rounded(run["valid"], 5),
    }


def particles(model, rows, start, steps: int) -> str:
    """Where every particle is after every step. Before the first one there are none."""
    swarm, memory, w, found = ParticleSwarm({}), {}, start, []
    for step in range(steps):
        w = np.asarray(swarm.step(model, rows, w, step, memory), float)
        found.append(np.array(swarm.company(memory)))
    places = np.array([np.full_like(found[0], np.nan), *found], dtype="<f4")
    return b64encode(places.tobytes()).decode()


def on_one_cost(seen, valid, new) -> dict:
    model, start = model_of(MODELS["sine"], COSTS["squared"])
    runs = walks.run(model, seen, new, [ADAM, SWARM], start, MORE_STEPS, valid=valid)
    slopes = [
        rounded([model.calculate_gradient_at_point(seen, np.array(w)) for w in run["path"]])
        for run in runs
    ]
    found = [told(run) | {"slope": slope} for run, slope in zip(runs, slopes, strict=True)]
    return {
        "runs": found,
        "particles": particles(model, seen, start, MORE_STEPS),
    }


def terms(seen, valid, new, weight: float) -> dict:
    """The terms of the cost at the start and after the swarm, and the gradient in two ways."""
    # The same as the squared error with the equation as one more term.
    equations = (("p = y", 0.5), (EQUATION, weight))
    model, start = model_of(MODELS["sine"], "", equations)
    run = walks.run(model, seen, new, [SWARM], start, STEPS, valid=valid)[0]
    end, small = np.array(run["path"][-1]), 1e-5
    found = {"weight": weight}
    for name, w in (("start", start), ("end", end)):
        cost, (data, law) = model.calculate_parts(seen, w)
        found[name] = {"w": rounded(w), "data": data, "equation": law or 0.0, "cost": cost}
    found["gradient"] = rounded(model.calculate_gradient_at_point(seen, start), 6)
    found["differences"] = rounded(
        [
            (model.calculate_cost(seen, start + d) - model.calculate_cost(seen, start - d))
            / (2 * small)
            for d in small * np.eye(start.size)
        ],
        6,
    )
    return found


def compared(x, y, rivals) -> dict:
    """Five folds of the training and validation rows. The test rows are for the chosen one."""
    rows = own_data.Rows({"x": x}, y)
    held, rest = held_back(ROWS, TEST, 0)
    known, unseen = rows.take(np.sort(rest)), rows.take(np.sort(held))
    test = fair_test.Test(folds=5, rounds=1, scaled=False)
    cuts = fair_test.splits(known.y, test)
    model, start = model_of(MODELS["sine"], COSTS["squared"])

    def own(rows, cut, k):
        return fair_test.own(model, lambda: ParticleSwarm({}), start, STEPS, 0, rows, cut, k, test)

    found = {"own": [own(known, cut, k)["error"] for k, cut in enumerate(cuts)]}
    for name in rivals:
        errors = [fair_test.ready(name, known, cut, k, test)["error"] for k, cut in enumerate(cuts)]
        found[name] = errors
    both = own_data.Rows(
        {"x": np.concatenate([known.columns["x"], unseen.columns["x"]])},
        np.concatenate([known.y, unseen.y]),
    )
    last = (np.arange(known.size), np.arange(known.size, ROWS))
    return {
        "folds": [
            {"name": name, "label": READY[name].label if name in READY else "", "errors": one}
            for name, one in found.items()
        ],
        "known": known.size,
        "unseen": unseen.size,
        "test": own(both, last, 0)["error"],
    }


def held_back(count: int, share: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The same test rows as in `split`, and all others."""
    order, held = np.random.default_rng(seed).permutation(count), max(1, round(share * count))
    return order[:held], order[held:]


def example(rivals=RIVALS) -> dict:
    given = tables()
    parts = {name: split(*table) for name, table in given.items()}
    place = np.full(ROWS, "")
    for letter, rows in zip("tvh", parts["clean"], strict=True):
        place[rows.places] = letter
    bench = {}
    for data, rows in parts.items():
        seen, valid, new = rows
        for shape, formula in MODELS.items():
            for cost, loss in COSTS.items():
                model, start = model_of(formula, loss)
                run = walks.run(model, seen, new, [SWARM], start, STEPS, valid=valid)[0]
                bench[f"{data} {shape} {cost}"] = told(run)
    return {
        "x": given["clean"][0].tolist(),
        "y": {name: y.tolist() for name, (_x, y) in given.items()},
        "parts": "".join(place),
        "bench": bench,
        "surface": on_one_cost(*parts["clean"]),
        "terms": [terms(*parts["clean"], weight) for weight in (0, WEIGHT)],
        "compared": compared(*given["clean"], rivals),
    }


if __name__ == "__main__":
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(example(), separators=(",", ":")) + "\n")
    print(FILE.stat().st_size, "bytes")
