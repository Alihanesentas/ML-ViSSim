"""Every algorithm a second time, as a short function that needs nothing of the app."""

from recipes import blind, curved, slopes

RECIPES = {
    "GradientDescent": slopes.gradient_descent,
    "StochasticGradientDescent": slopes.stochastic_gradient_descent,
    "AveragedSGD": slopes.averaged_sgd,
    "Momentum": slopes.momentum_descent,
    "Nesterov": slopes.nesterov,
    "SharpnessAware": slopes.sharpness_aware,
    "AdaGrad": slopes.adagrad,
    "RMSProp": slopes.rmsprop,
    "Adadelta": slopes.adadelta,
    "RProp": slopes.rprop,
    "Adam": slopes.adam,
    "AdamW": slopes.adamw,
    "Nadam": slopes.nadam,
    "AMSGrad": slopes.amsgrad,
    "Adamax": slopes.adamax,
    "RAdam": slopes.radam,
    "AdaBelief": slopes.adabelief,
    "Lion": slopes.lion,
    "LAMB": slopes.lamb,
    "FTRL": slopes.ftrl,
    "SteepestDescent": curved.steepest_descent,
    "CoordinateDescent": curved.coordinate_descent,
    "ConjugateGradient": curved.conjugate_gradient,
    "BFGS": curved.bfgs,
    "LBFGS": curved.lbfgs,
    "Newton": curved.newton,
    "TrustRegion": curved.trust_region,
    "BruteForce": blind.brute_force,
    "RandomSearch": blind.random_search,
    "SimulatedAnnealing": blind.simulated_annealing,
    "NelderMead": blind.nelder_mead,
    "ParticleSwarm": blind.particle_swarm,
    "DifferentialEvolution": blind.differential_evolution,
    "GeneticAlgorithm": blind.genetic_algorithm,
    "CMAES": blind.cma_es,
    "BayesianSearch": blind.bayesian_search,
}

__all__ = ["RECIPES"]
