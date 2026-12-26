from algorithms.base_algorithm import BaseAlgorithm
from algorithms.brute_force import BruteForce
from algorithms.gradient_descent import GradientDescent
from registry import Registry

ALGORITHMS: Registry[type[BaseAlgorithm]] = Registry("algorithm")
ALGORITHMS.register(GradientDescent)
ALGORITHMS.register(BruteForce)

__all__ = ["ALGORITHMS", "BaseAlgorithm", "BruteForce", "GradientDescent"]
