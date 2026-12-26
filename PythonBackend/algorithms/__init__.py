from algorithms.adaptive import Adam, RMSProp
from algorithms.base_algorithm import BaseAlgorithm
from algorithms.gradient_descent import (
    GradientDescent,
    Momentum,
    Nesterov,
    StochasticGradientDescent,
)
from algorithms.newton import Newton
from algorithms.own_rule import OwnRule
from algorithms.search import BruteForce, RandomSearch
from registry import Registry

ALGORITHMS: Registry[type[BaseAlgorithm]] = Registry("algorithm")
for algorithm in (
    GradientDescent,
    StochasticGradientDescent,
    Momentum,
    Nesterov,
    RMSProp,
    Adam,
    Newton,
    BruteForce,
    RandomSearch,
    OwnRule,
):
    ALGORITHMS.register(algorithm)

__all__ = ["ALGORITHMS", "BaseAlgorithm"]
