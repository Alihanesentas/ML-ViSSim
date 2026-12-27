"""Writes what the page shows as a notebook for Jupyter or Google Colab.

It holds the data, the surface and the algorithms as plain NumPy, without anything of the app, and
at its end it checks itself: against the numbers of the page and, where there is one, against the
same algorithm of PyTorch.
"""

import ast
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import algorithms.schedules as schedules
from algorithms import BaseAlgorithm
from algorithms.own_rule import OwnRule
from algorithms.schedules import CONSTANT, PLANS
from models import BaseModel
from recipes import RECIPES
from recipes.own import safe
from recipes.surfaces import data_text, surface_text
from recipes.worked import recipe_text
from services.data.dataset import Dataset
from services.surfaces.simulation_service import walk

HOME = "https://github.com/Alihanesentas/ML-ViSSim"
# The same algorithm in PyTorch, with the names of its settings there.
TORCH = {
    "GradientDescent": "SGD([w], lr={learning_rate})",
    "Momentum": "SGD([w], lr={learning_rate}, momentum={momentum})",
    "AdaGrad": "Adagrad([w], lr={learning_rate}, eps=1e-8)",
    "RMSProp": "RMSprop([w], lr={learning_rate}, alpha={decay}, eps=1e-8)",
    "Adadelta": "Adadelta([w], lr={learning_rate}, rho={decay}, eps={first})",
    "RProp": "Rprop([w], lr={first}, etas=({shrink}, {grow}), step_sizes=(0, {longest}))",
    "Adam": "Adam([w], lr={learning_rate}, betas=({beta1}, {beta2}))",
    "AdamW": "AdamW([w], lr={learning_rate}, betas=({beta1}, {beta2}), weight_decay={weight_decay})",
    "Nadam": "NAdam([w], lr={learning_rate}, betas=({beta1}, {beta2}))",
    "AMSGrad": "Adam([w], lr={learning_rate}, betas=({beta1}, {beta2}), amsgrad=True)",
    "Adamax": "Adamax([w], lr={learning_rate}, betas=({beta1}, {beta2}))",
    "RAdam": "RAdam([w], lr={learning_rate}, betas=({beta1}, {beta2}))",
}
ROWS = '''def rows_of(seed, size):
    """Every epoch reads each row once, in an order of its own."""
    parts = -(-len(x) // size)

    def rows(t):
        epoch, part = divmod(t - 1, parts)
        order = np.random.default_rng([seed, epoch]).permutation(len(x))
        return order[part * size : (part + 1) * size]

    return rows'''
PICTURE = """import matplotlib.pyplot as plt

every = np.concatenate(list(walks.values()))
low, high = every.min(axis=0), every.max(axis=0)
room = 0.25 * np.maximum(high - low, 1e-3 + 0.1 * np.abs(high))
w0, w1 = (np.linspace(low[i] - room[i], high[i] + room[i], 80) for i in (0, 1))
height = np.array([[cost(np.array([a, b])) for a in w0] for b in w1])

left, right = plt.subplots(1, 2, figsize=(13, 5))[1]
levels = height.min() + np.ptp(height) * np.linspace(0, 1, 25) ** 2.5
left.contourf(w0, w1, height, levels=np.unique(levels), cmap="viridis")
for name, path in walks.items():
    left.plot(*path.T, ".-", label=name)
    right.plot([cost(w) for w in path], label=name)
left.set(xlabel="w0", ylabel="w1", title="The walk over the cost surface")
right.set(xlabel="Step", ylabel="Cost", title="The cost after every step")
right.legend()
plt.show()"""


@dataclass(frozen=True)
class Walker:
    """An algorithm with its settings, and what the page calls it."""

    name: str
    algorithm: BaseAlgorithm


def notebook(
    model: BaseModel, data: Dataset, start: np.ndarray, max_steps: int, walkers: list[Walker]
) -> dict:
    cells = [
        _text(
            f"# {', '.join(w.name for w in walkers)}\n\nMade with [ML-ViSSim]({HOME}). "
            "Everything here is plain NumPy: change a number, run the cells again and see what "
            "happens.\n\n**Google Colab:** File → Upload notebook. **Jupyter:** open the file."
        ),
        _code("from itertools import count, islice\nimport math\n\nimport numpy as np"),
    ]
    if model.task is not None:
        cells += [_text(f"## The data\n\n{data.size} rows with a feature x and a target y."),
                  _code(data_text(data))]  # fmt: skip
    formula = "\n".join(line for line in (model.formula, model.cost_formula) if line)
    cells += [
        _text(f"## The cost surface\n\n```\n{formula}\n```\n\n`w` holds the two numbers that are "
              "learned. `cost` is the height of the surface, and `slope` says where it rises."),
        _code(surface_text(model)),
    ]  # fmt: skip
    cells += _algorithms(walkers)
    cells += _walks(model, data, start, max_steps, walkers)
    cells += [_text("## The picture"), _code(PICTURE)]
    cells += _torch(walkers)
    return {
        "cells": [{"id": f"cell-{k}", **cell} for k, cell in enumerate(cells)],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _algorithms(walkers: list[Walker]) -> list[dict]:
    cells, done = [], set()
    for one in walkers:
        name, text = recipe_text(one.algorithm)
        if text in done:
            continue
        done.add(text)
        if "TINY" in text and not isinstance(one.algorithm, OwnRule):
            text = text.replace("TINY = 1e-8", "TINY = 1e-8  # so that nothing is divided by 0", 1)
        if isinstance(one.algorithm, OwnRule):
            text = text.replace("def own_rule(", f"def {_function(one, walkers)}(")
        about = f"## {one.algorithm.label}\n\n{one.algorithm.description}"
        cells += [_text(about), _code(text)]
    return cells


def _function(one: Walker, walkers: list[Walker]) -> str:
    """The name of its function. Two typed-in rules need two names."""
    if not isinstance(one.algorithm, OwnRule):
        return RECIPES[one.algorithm.name].__name__
    rules = list(dict.fromkeys(recipe_text(w.algorithm)[1] for w in walkers
                               if isinstance(w.algorithm, OwnRule)))  # fmt: skip
    number = rules.index(recipe_text(one.algorithm)[1])
    return "own_rule" if not number else f"own_rule_{number + 1}"


def _walks(model, data, start, max_steps, walkers) -> list[dict]:
    lines, before, ends = [], [], []
    for one in walkers:
        path, costs, _why = walk(model, one.algorithm, data, start, max_steps)
        given, needed = _arguments(one.algorithm, model, data)
        before += [text for text in needed if text not in before]
        steps = len(path) - 1
        lines.append(f"walks[{one.name!r}] = [start, *islice(\n"
                     f"    {_function(one, walkers)}({', '.join(['start', *given])}), {steps})]")  # fmt: skip
        ends.append(f"    {one.name!r}: ({path[-1].tolist()}, {float(costs[-1])!r}),")
    run = "\n".join([
        f"start = np.array({start.tolist()})", "walks = {}", *lines,
        "walks = {name: np.array(path) for name, path in walks.items()}", "",
        "for name, path in walks.items():",
        '    print(f"{name}: {len(path) - 1} steps, w = {path[-1]}, cost = {cost(path[-1]):.6g}")',
    ])  # fmt: skip
    check = "\n".join([
        "page = {", *ends, "}", "for name, (w, height) in page.items():",
        "    away = np.abs(walks[name][-1] - w).max()",
        '    print(f"{name}: the page stands at {np.array(w)}, {away:.1e} away from here")',
    ])  # fmt: skip
    return [
        _text("## The walk\n\nThe steps the page has shown, calculated again."),
        *([_code("\n\n\n".join(before))] if before else []),
        _code(run),
        _text("## The same as on the page?\n\nThe last place of every walk there, with all digits. "
              "Differences this small come from rounding."),
        _code(check),
    ]  # fmt: skip


def _arguments(algorithm: BaseAlgorithm, model, data) -> tuple[list[str], list[str]]:
    """What the function is called with, and the lines that must stand before."""
    needed, given = [], []
    if isinstance(algorithm, OwnRule):
        values = [f"{safe(name)}={value!r}" for name, value in algorithm.settings.items()]
        return ["slope", *values], []
    code = RECIPES[algorithm.name].__code__
    for name in code.co_varnames[1 : code.co_argcount]:
        if name in ("slope", "cost", "bend", "slope_of"):
            given.append(name)
        elif name == "rate":
            rate, plan = algorithm.settings["learning_rate"], algorithm.settings["schedule"]
            if plan == CONSTANT:
                given.append(f"rate=lambda t: {rate!r}")
            else:
                needed.append(_plan(plan))
                span = algorithm.settings["span"]
                given.append(f"rate=lambda t: {rate!r} * plan_{plan}((t - 1) / {span})")
        elif name == "rows":
            needed.append(ROWS)
            size = algorithm.settings["batch_size"]
            given.append(f"rows=rows_of({algorithm.settings['seed']}, {size})")
        elif name in ("center", "half"):
            given.append(f"{name}=np.array({list(getattr(model.view(data), name))})")
        else:
            given.append(f"{name}={algorithm.settings[name]!r}")
    return given, needed


def _plan(name: str) -> str:
    """A learning rate over time as a function of its own, taken from the file of the app."""
    text = Path(schedules.__file__).read_text("utf-8")
    known, table = {}, None
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef):
            known[node.name] = ast.get_source_segment(text, node)
        elif isinstance(node, ast.Assign) and node.targets[0].id == "PLANS":
            table = node.value
    keys = [CONSTANT if isinstance(key, ast.Name) else key.value for key in table.keys]
    value = table.values[keys.index(name)].elts[1]
    body = ast.unparse(value.body) if isinstance(value, ast.Lambda) else f"{value.id}(part)"
    parts = [known[one] for one in ("_cosine", "_warm", "_one_cycle") if f"{one}(" in body]
    about = f'"""{PLANS[name][0]}: the part of the rate that is used after a part of the steps."""'
    parts.append(f"def plan_{name}(part):\n    {about}\n    return {body}")
    whole = "\n\n\n".join(parts)
    return f"LEAST = {schedules.LEAST}\n\n\n{whole}" if "LEAST" in whole else whole


def _torch(walkers: list[Walker]) -> list[dict]:
    """The same walk with the algorithm of PyTorch, which Colab has installed."""
    lines = []
    for one in walkers:
        settings = one.algorithm.settings
        if one.algorithm.name in TORCH and settings.get("schedule", CONSTANT) == CONSTANT:
            made = TORCH[one.algorithm.name].format(**{k: repr(v) for k, v in settings.items()})
            lines.append(f"    {one.name!r}: lambda w: torch.optim.{made},")
    if not lines:
        return []
    code = "\n".join([
        "import torch", "", "same = {", *lines, "}", "for name, make in same.items():",
        "    w = torch.tensor(start, requires_grad=True)",
        "    optimizer = make(w)",
        "    for _ in range(len(walks[name]) - 1):",
        "        w.grad = torch.tensor(slope(w.detach().numpy()))",
        "        optimizer.step()",
        "    away = np.abs(w.detach().numpy() - walks[name][-1]).max()",
        '    print(f"{name}: PyTorch stands at {w.detach().numpy()}, {away:.1e} away from here")',
    ])  # fmt: skip
    return [
        _text("## The same as PyTorch?\n\nPyTorch gets the same slopes and takes the steps with its "
              "own code. Colab has it installed. Elsewhere: `pip install torch`."),
        _code(code),
    ]  # fmt: skip


def _text(content: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": content.splitlines(keepends=True)}


def _code(content: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": content.splitlines(keepends=True),
    }


def as_file(content: dict) -> str:
    return json.dumps(content, ensure_ascii=False, indent=1) + "\n"
