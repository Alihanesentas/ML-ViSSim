"""Describes what there is to choose from, so that no client needs a list of its own."""

from algorithms import ALGORITHMS, BaseAlgorithm
from algorithms.own_rule import EXAMPLES as RULES
from algorithms.own_rule import GIVEN
from core.expressions import MEANINGS
from models import MODELS, BaseModel
from models.base_model import CHANGED
from services.data.data_service import PATTERNS, DataService
from services.data.dataset import Dataset
from services.surfaces.function_service import EXAMPLES, LOSSES
from services.surfaces.reading_service import FORMULA_WORDS
from services.surfaces.settings_service import TUNABLES, describe_tunable


def catalog(data_service: DataService) -> dict:
    return {
        "models": [describe_model(model) for model in MODELS],
        "algorithms": [describe_algorithm(algorithm) for algorithm in ALGORITHMS],
        "datasets": [describe_dataset(data) for data in data_service],
        "patterns": [{"name": name, "label": label} for name, (label, _rule) in PATTERNS.items()],
        "functions": [
            {
                "label": label,
                "formula": formula,
                "loss": LOSSES[0][1],
                "parameters": parameters,
                "window": {"w0": window, "w1": window},
            }
            for label, formula, parameters, window in EXAMPLES
        ],
        "losses": [{"label": label, "formula": formula} for label, formula in LOSSES],
        "rules": [
            {"label": label, "rule": rule, "parameters": parameters}
            for label, rule, parameters in RULES
        ],
        "words": {
            "rule": _words(GIVEN),
            "function": _words(FORMULA_WORDS),
        },
        "tunables": [describe_tunable(tunable) for tunable in TUNABLES.values()],
    }


def _words(names: dict[str, str]) -> list[dict]:
    """What can be typed in: names, and functions that need brackets."""
    return [
        {"word": word, "means": means, "call": call}
        for table, call in ((names, False), (MEANINGS, True))
        for word, means in table.items()
    ]


def describe_model(model: BaseModel) -> dict:
    return {
        "name": model.name,
        "kind": model.name.split(CHANGED)[0],
        "label": model.label,
        "formula": model.formula,
        "cost_formula": model.cost_formula,
        "task": model.task,
        "algorithms": [a.name for a in ALGORITHMS if a.works_with(model)],
        "hyperparameters": [h.as_dict() for h in model.hyperparameters],
        "settings": model.settings,
    }


def describe_algorithm(algorithm: type[BaseAlgorithm]) -> dict:
    return {
        "name": algorithm.name,
        "label": algorithm.label,
        "formula": algorithm.formula,
        "description": algorithm.description,
        "family": algorithm.family,
        "follows_slope": algorithm.follows_slope,
        "any_count": algorithm.any_count,
        "needs_data": algorithm.needs_data,
        "hyperparameters": [h.as_dict() for h in algorithm.hyperparameters],
    }


def describe_dataset(data: Dataset) -> dict:
    return {"id": data.id, "name": data.name, "size": data.size, "task": data.task}
