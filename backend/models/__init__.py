from core.registry import Registry
from models.base_model import BaseModel, configure
from models.curve_regression import CurveRegression
from models.landscapes import Himmelblau, Rosenbrock, StyblinskiTang
from models.linear_regression import LinearRegression
from models.logistic_regression import LogisticRegression
from models.network import Network
from models.neuron import Neuron

MODELS: Registry[BaseModel] = Registry("model")
for model in (
    LinearRegression,
    CurveRegression,
    LogisticRegression,
    Neuron,
    Network,
    Rosenbrock,
    Himmelblau,
    StyblinskiTang,
):
    MODELS.register(configure(model, {}))

__all__ = ["MODELS", "BaseModel", "LinearRegression", "configure"]
