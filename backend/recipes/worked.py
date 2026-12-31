"""The steps of a recipe line by line, every formula with the numbers it is calculated with.

Nothing is worked out for the page alone: the lines are those of the recipe, they are run one
after the other, and the numbers are what stood in their names at that moment.
"""

import ast
import math
from copy import deepcopy
from itertools import count
from types import CodeType

import numpy as np

from algorithms import BaseAlgorithm
from algorithms.own_rule import OwnRule
from core.told import packed
from models import BaseModel
from recipes import RECIPES
from recipes.own import rule_recipe, safe
from recipes.source import with_helpers
from services.data.dataset import Dataset

# These work with many places at once, and their numbers would fill pages.
TOO_MANY = {
    "NelderMead", "ParticleSwarm", "DifferentialEvolution", "GeneticAlgorithm", "CMAES",
    "BayesianSearch", "BruteForce",
}  # fmt: skip
GREEK = {"beta": "β", "beta1": "β₁", "beta2": "β₂", "m_hat": "m̂", "s_hat": "ŝ", "TINY": "ε"}
SIGNS = {ast.Add: ("+", 1), ast.Sub: ("−", 1), ast.Mult: ("·", 2), ast.MatMult: ("·", 2),
         ast.Div: ("/", 2), ast.Mod: ("mod", 2), ast.Pow: ("^", 4)}  # fmt: skip
COMPARED = {ast.Lt: "<", ast.LtE: "≤", ast.Gt: ">", ast.GtE: "≥"}
RAISED = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
# What a helper answers, in words.
WORDS = {
    "how_far": "line search along the direction",
    "to_the_bottom": "minimum of the quadratic model with this gradient and Hessian",
    "lowest_inside": "minimum of the quadratic model inside the trust region",
    "learned": "estimated inverse Hessian, updated by this step",
    "from_the_last_steps": "quasi-Newton direction from the last steps",
    "share_kept": "momentum coefficient of the last direction",
}


def can_show(algorithm: BaseAlgorithm) -> bool:
    return algorithm.name not in TOO_MANY


def told_steps(
    model: BaseModel,
    algorithm: BaseAlgorithm,
    data: Dataset,
    start: np.ndarray,
    first: int,
    many: int,
) -> list[list[dict]]:
    """For algorithms that work with many places at once: the equations that each step says itself."""
    algorithm.telling, w, memory, steps = True, np.array(start, dtype=float), {}, []
    with np.errstate(all="ignore"):
        for t in range(first + many):
            if algorithm.finished(t):
                break
            w = algorithm.step(model, data, w, t, memory)
            if t >= first:
                steps.append(packed(list(algorithm.told)))
    return steps


def recipe_text(algorithm: BaseAlgorithm) -> tuple[str, str]:
    """The name of the function that walks as the algorithm does, and its text with all it needs."""
    if isinstance(algorithm, OwnRule):
        return "own_rule", rule_recipe(algorithm.rule)
    recipe = RECIPES[algorithm.name]
    return recipe.__name__, with_helpers(recipe.__module__.split(".")[-1], recipe.__name__)


def surroundings(model: BaseModel, algorithm: BaseAlgorithm, data: Dataset) -> dict:
    """What a recipe can ask for."""

    def cost(w):
        value = model.calculate_cost(data, w)
        return value if np.isfinite(value) else np.inf

    def slope_of(rows, w):
        return model.calculate_gradient_at_point(data.take(rows), w)

    return {
        "np": np,
        "math": math,
        "count": count,
        "cost": cost,
        "slope": lambda w: model.calculate_gradient_at_point(data, w),
        "bend": lambda w: model.calculate_hessian(data, w),
        "rate": lambda t: algorithm.rate(t - 1),
        "rows": lambda t: algorithm.rows(data, t - 1),
        "slope_of": slope_of,
    }


def worked_steps(
    model: BaseModel,
    algorithm: BaseAlgorithm,
    data: Dataset,
    start: np.ndarray,
    first: int,
    many: int,
) -> list[list[dict]]:
    """The lines of the steps `first` + 1, `first` + 2 and so on, with their numbers."""
    name, text = recipe_text(algorithm)
    comments = _comments(text)
    names = surroundings(model, algorithm, data)
    tree = ast.parse(text)
    function = tree.body.pop()
    exec(compile(tree, name, "exec"), names)  # noqa: S102, the recipes are files of this app
    names |= {safe(key): value for key, value in algorithm.settings.items()}
    names["w"] = np.array(start, dtype=float)
    *before, loop = function.body
    for line in before:
        exec(_ready(line), names)  # noqa: S102
    ready: dict[int, CodeType] = {}
    steps = []
    with np.errstate(all="ignore"):
        for t in range(1, first + many + 1):
            names[loop.target.id] = t
            shown = [] if t > first else None
            _run(loop.body, names, shown, comments, ready)
            if shown is not None:
                steps.append(shown)
            if not np.isfinite(names["w"]).all():
                break
    return steps


def _ready(line: ast.stmt) -> CodeType:
    return compile(ast.Module([line], []), "recipe", "exec")


def _run(lines, names, shown, comments, ready) -> None:
    for line in lines:
        if isinstance(line, ast.Expr):  # the yield at the end of a step
            continue
        if isinstance(line, ast.If):
            test = eval(compile(ast.Expression(line.test), "recipe", "eval"), names)  # noqa: S307
            _run(line.body if test else line.orelse, names, shown, comments, ready)
            continue
        entry = _written(line, names, comments) if shown is not None else None
        code = ready.get(id(line)) or ready.setdefault(id(line), _ready(line))
        exec(code, names)  # noqa: S102
        if entry:
            value = _value(names.get(entry["name"]))
            if value is not None:
                name = entry["name"]
                parts = np.ravel(names[name]).astype(float)
                shown.append(
                    entry
                    | {"name": GREEK.get(name, name), "value": value}
                    # The same as numbers, for the equations of the lab.
                    | {
                        "parts": parts.tolist()
                        if parts.size < 3 and np.isfinite(parts).all()
                        else []
                    }
                )


def _comments(text: str) -> dict[int, str]:
    parts = (line.partition("  # ") for line in text.split("\n"))
    return {number: comment for number, (_, _, comment) in enumerate(parts, 1) if comment}


def _written(line, names, comments) -> dict | None:
    """A line as a formula, and the same with numbers: once, or for w0 and for w1."""
    if not isinstance(line, ast.Assign) or not isinstance(line.targets[0], ast.Name):
        return None
    right = line.value
    entry = {
        "name": line.targets[0].id,
        "formula": _formula(right, None)[0],
        "note": comments.get(line.lineno, ""),
    }
    try:
        result = _evaluate(right, names)
    except Exception:  # noqa: BLE001, a line that cannot be asked twice is shown without numbers
        return entry | {"numbers": []}
    whole = isinstance(right, ast.Call | ast.UnaryOp) and _asks(right)
    whole = whole or any(isinstance(node, ast.MatMult) for node in ast.walk(right))
    if isinstance(right, ast.Name):
        return entry | {"numbers": []}
    pair = isinstance(result, np.ndarray) and result.shape == (2,)
    parts = [0, 1] if pair and not whole else [None]
    numbers = [_formula(right, (names, part))[0] for part in parts]
    # Where the answer comes from a helper there is nothing to write out.
    return entry | {"numbers": [] if numbers == [_value(result)] else numbers}


def _asks(node) -> bool:
    """Whether the line is a question to the surface or to a helper, such as slope(w)."""
    if isinstance(node, ast.UnaryOp):
        return _asks(node.operand)
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id != "rate"


def _evaluate(node, names):
    """The value of a part, without taking a random number away from the walk itself."""
    if "rng" in names:
        names = names | {"rng": deepcopy(names["rng"])}
    return eval(compile(ast.Expression(node), "recipe", "eval"), names)  # noqa: S307


# ---- Writing. `at` holds the names and the part of a pair, or is None for the formula alone.


def _formula(node, at) -> tuple[str, int]:
    """The text, and how tightly it holds together: sums 1, products 2, powers 4, the rest 9."""
    if isinstance(node, ast.Constant):
        return _plain(node.value), 9
    if isinstance(node, ast.Name):
        return _name(node, at)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _least(node.operand, 2, at)
        return f"−({inner})" if inner.startswith("−") else f"−{inner}", 3
    if isinstance(node, ast.BinOp):
        return _two(node, at)
    if isinstance(node, ast.Call):
        return _call(node, at)
    if isinstance(node, ast.IfExp):
        if at:
            return _formula(node.body if _evaluate(node.test, at[0]) else node.orelse, at)
        return _formula(node.body if _is_plain(node.orelse) else node.orelse, None)
    if isinstance(node, ast.BoolOp):
        return _formula(node.values[0], at)
    if isinstance(node, ast.Compare):
        sign = COMPARED[type(node.ops[0])]
        return f"{_formula(node.left, at)[0]} {sign} {_formula(node.comparators[0], at)[0]}", 0
    if at:
        return _number(_evaluate(node, at[0]), at[1], ast.unparse(node))
    return ast.unparse(node).replace("**", "^").replace("np.", ""), 9


def _is_plain(node) -> bool:
    return isinstance(node, ast.Constant)


def _name(node, at) -> tuple[str, int]:
    label = GREEK.get(node.id, node.id)
    return _number(at[0][node.id], at[1], label) if at else (label, 9)


def _two(node, at) -> tuple[str, int]:
    sign, binds = SIGNS[type(node.op)]
    if sign == "^":
        base, power = _least(node.left, 9, at), _formula(node.right, at)[0]
        whole = power.replace("−", "-")
        if whole.lstrip("-").isdigit():
            return base + whole.translate(RAISED), 4
        return f"{base}^{_least(node.right, 9, at)}", 4
    left = _least(node.left, binds, at)
    right = _least(node.right, binds + (sign in "−/"), at)
    if right.startswith("−"):
        right = f"({right})"
    return f"{left} {sign} {right}", binds


def _least(node, wanted: int, at) -> str:
    text, binds = _formula(node, at)
    return text if binds >= wanted else f"({text})"


def _call(node, at) -> tuple[str, int]:
    name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
    whole = (at[0], None) if at else None
    if name == "rate":
        return _number(at[0]["rate"](at[0]["t"]), None, "rate") if at else ("rate", 9)
    if name == "sqrt":
        return f"√{_least(node.args[0], 9, at)}", 4
    if name == "abs":
        return f"|{_formula(node.args[0], at)[0]}|", 9
    if name == "norm":
        return f"|{_formula(node.args[0], whole)[0]}|", 9
    if name == "sign":
        return f"sign({_formula(node.args[0], at)[0]})", 9
    if name == "where" and at:
        test, yes, no = node.args
        met = np.broadcast_to(_evaluate(test, at[0]), 2)[at[1] or 0]
        return _formula(yes if met else no, at)
    if name in ("maximum", "minimum", "max", "min"):
        word = "larger" if name.startswith("max") else "smaller"
        return f"{word} of ({', '.join(_formula(a, at)[0] for a in node.args)})", 9
    if name == "slope_of":
        return f"gradient of a mini-batch at {_place(node.args[1], whole)}", 9
    if name in ("slope", "cost", "bend"):
        word = "curvature" if name == "bend" else name
        if at and at[1] is not None:  # inside a longer formula only the answer is of interest
            return _number(_evaluate(node, at[0]), at[1], word)
        return f"{word} at {_place(node.args[0], whole)}", 9
    if at:
        return _number(_evaluate(node, at[0]), at[1], name.replace("_", " "))
    if name in WORDS:
        return WORDS[name], 9
    return f"{name.replace('_', ' ')}({', '.join(_formula(a, None)[0] for a in node.args)})", 9


def _place(node, at) -> str:
    if at:
        return _number(_evaluate(node, at[0]), None, "w")[0]
    return _least(node, 9, at)


def _number(value, part: int | None, otherwise: str) -> tuple[str, int]:
    """The number in a name. One without a short form keeps its name."""
    if part is not None and isinstance(value, np.ndarray) and value.shape == (2,):
        value = value[part]
    text = _value(value)
    if text is None:
        return otherwise, 9
    # −2² and (−2)² are not the same.
    return text, 3 if text.startswith("−") else 3 if "·10" in text else 9


def _value(value) -> str | None:
    if isinstance(value, bool | str) or value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.shape == (2,):
            return f"({', '.join(digits(v) for v in value)})"
        if value.shape == (2, 2):
            return f"[{'; '.join(', '.join(digits(v) for v in row) for row in value)}]"
        return digits(float(value)) if value.shape == () else None
    return digits(float(value)) if isinstance(value, int | float | np.number) else None


def _plain(value) -> str:
    return digits(value, 15) if isinstance(value, int | float) else str(value)


def digits(value: float, many: int = 5) -> str:
    """Five digits are shown. The calculation goes on with all sixteen."""
    if not math.isfinite(value):
        return "∞" if value > 0 else "−∞" if value < 0 else "no number"
    if value == 0:
        return "0"
    if not 1e-4 <= abs(value) < 99999.5:
        front, power = f"{value:.{min(many, 5) - 1}e}".split("e")
        front = front.rstrip("0").rstrip(".") if "." in front else front
        raised = str(int(power)).translate(RAISED)
        return f"{front}·10{raised}".replace("-", "−")
    return f"{value:.{many}g}".replace("-", "−")
