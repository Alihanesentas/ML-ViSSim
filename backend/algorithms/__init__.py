from algorithms.adaptive import (
    FTRL,
    LAMB,
    AdaBelief,
    Adadelta,
    AdaGrad,
    Adam,
    Adamax,
    AdamW,
    AMSGrad,
    Lion,
    Nadam,
    RAdam,
    RMSProp,
    RProp,
)
from algorithms.along_a_line import (
    BFGS,
    LBFGS,
    ConjugateGradient,
    CoordinateDescent,
    SteepestDescent,
    TrustRegion,
)
from algorithms.base_algorithm import BaseAlgorithm
from algorithms.gradient_descent import (
    AveragedSGD,
    GradientDescent,
    Momentum,
    Nesterov,
    SharpnessAware,
    StochasticGradientDescent,
)
from algorithms.newton import Newton
from algorithms.own_rule import OwnRule
from algorithms.populations import (
    CMAES,
    BayesianSearch,
    DifferentialEvolution,
    GeneticAlgorithm,
    NelderMead,
    ParticleSwarm,
    SimulatedAnnealing,
)
from algorithms.search import BruteForce, RandomSearch
from core.registry import Registry

ALGORITHMS: Registry[type[BaseAlgorithm]] = Registry("algorithm")
for algorithm in (
    # Along the slope
    GradientDescent,
    StochasticGradientDescent,
    AveragedSGD,
    Momentum,
    Nesterov,
    SharpnessAware,
    # A rate for every direction
    AdaGrad,
    RMSProp,
    Adadelta,
    RProp,
    Adam,
    AdamW,
    Nadam,
    AMSGrad,
    Adamax,
    RAdam,
    AdaBelief,
    Lion,
    LAMB,
    FTRL,
    # With the curvature
    SteepestDescent,
    CoordinateDescent,
    ConjugateGradient,
    BFGS,
    LBFGS,
    Newton,
    TrustRegion,
    # Without the slope
    BruteForce,
    RandomSearch,
    SimulatedAnnealing,
    NelderMead,
    ParticleSwarm,
    DifferentialEvolution,
    GeneticAlgorithm,
    CMAES,
    BayesianSearch,
    # Your own
    OwnRule,
):
    ALGORITHMS.register(algorithm)

__all__ = ["ALGORITHMS", "BaseAlgorithm"]
