"""Writes `docs/validation.md`: what is compared with what, how far it is off, and what is open.
And `frontend/js/core/references.js`, from which the page of the app says it in one line.

cd backend && python -m tests.unit.validation_page
"""

import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))

from reference_checks import CHANCE, CHECKS, METHOD, ROUNDING

from services.networks.optimizers import OPTIMIZERS

PAGE = Path(__file__).parents[3] / "docs" / "validation.md"
LINES = Path(__file__).parents[3] / "frontend" / "js" / "core" / "references.js"

# Comparisons with something outside the app that have a test of their own: what, with what, where.
ELSEWHERE = [
    ("Cost, slope and curvature of the models with data", "60 digits (`decimal`), fractions",
     "test_exact.py::test_every_step_is_measured_exactly", ("model neuron", "model curve_regression")),
    ("Lowest point of the neuron", "scan and Nelder–Mead of SciPy",
     "test_lowest_point.py::test_one_neuron", ("model neuron",)),
    ("Lowest point of two terms, also with a robust error or an L1 penalty",
     "`least_squares` of SciPy, KKT conditions, `ElasticNet`",
     "test_lowest_point.py::test_two_terms", ("model curve_regression",)),
    ("Self-organizing map: 8 steps of the net", "recorded batch steps of SuSi 1.4.3",
     "test_outside.py::test_the_net_of_neurons_moves_like_that_of_susi", ("lab dimensions som",)),
    ("Standard errors and 95 % regions", "600 collections of data",
     "test_uncertainty.py::test_the_region_holds_the_truth_95_times_in_100", ()),
    ("Differential equations", "solutions known as a formula, and the order of the error",
     "test_reference.py::test_the_error_shrinks_as_the_theory_says", ()),
    ("Networks that go wrong with an equation: the solutions they are measured against", "Runge–Kutta",
     "test_law_labs.py::test_the_solutions_are_those_of_runge_kutta",
     ("lab astray at_once", "lab astray longer", "lab astray moving")),
    ("Parametric PINN: the solutions it is measured against", "Runge–Kutta",
     "test_law_labs.py::test_the_solutions_for_every_k_are_those_of_runge_kutta",
     ("lab family together", "lab family alone", "lab family copied")),
    ("Equation discovery (SINDy): which terms, and their numbers", "the law the measurements were made with",
     "test_law_labs.py::test_the_law_behind_the_measurements_is_found",
     ("lab law slopes", "lab law weak")),
    ("Equation discovery (SINDy) of hares and lynx", "a published Bayesian fit (case study of Stan)",
     "test_law_labs.py::test_hares_and_lynx_agree_with_a_published_fit", ("lab law weak",)),
    ("Hamiltonian neural network: the right movement", "the time of a swing as an elliptic integral, and its energy",
     "test_law_labs.py::test_the_right_pendulum_has_the_right_period",
     ("lab energy ordinary", "lab energy keeper")),
    ("Neural ODE and ResNet: how a small piece grows", "the formula of Liouville, from the divergence along the way",
     "test_flow_lab.py::test_a_small_piece_grows_as_liouville_says",
     ("lab flow flow", "lab flow jumps")),
    ("PINN uncertainty: how unsure it is",
     "the doubt in the two unknown numbers of the law, without a network",
     "test_doubt_lab.py::test_the_doubt_is_that_of_the_two_unknown_numbers",
     ("lab doubt bayes", "lab doubt many", "lab doubt free")),
    ("Operator learning (DeepONet): the spring under a weak push",
     "the formula for a spring that does not get stiffer",
     "test_operator_lab.py::test_a_weak_push_moves_the_spring_as_the_formula_says",
     ("lab operator deep", "lab operator nearest")),
    ("Operator learning (DeepONet): warmth along a rod", "a solution known as a formula",
     "test_operator_lab.py::test_the_rod_agrees_with_a_known_solution",
     ("lab operator matrix",)),
    ("Forecasting chaos (Lorenz): how fast a tiny distance grows", "the published value 0.9056 (Viswanath)",
     "test_chaos_lab.py::test_a_tiny_distance_grows_as_fast_as_published",
     ("lab chaos law", "lab chaos echo", "lab chaos powers")),
    ("Double descent: the last weights",
     "`lstsq` of NumPy, the equations of ridge, and gradient descent step by step",
     "test_twice_lab.py::test_the_weights_agree_with_other_ways_to_them",
     ("lab twice smallest", "lab twice penalty", "lab twice descent", "lab twice whole")),
    ("Evolutionary algorithms: crossing",
     "the published chances of the spread factor",
     "test_offspring_lab.py::test_children_of_the_binary_crossover_are_spread_as_published",
     ("lab offspring genetic", "lab offspring sharing", "lab offspring islands", "lab zoo genetic")),
    ("Evolutionary algorithms: differential evolution",
     "SciPy, over 20 seeds",
     "test_offspring_lab.py::test_differential_evolution_gets_as_low_as_that_of_scipy",
     ("lab offspring differential", "lab zoo differential")),
    ("Evolutionary algorithms: SHADE and L-SHADE", "the published averages, and how fast the group shrinks",
     "test_offspring_lab.py::test_the_memory_keeps_what_brought_most",
     ("lab offspring shade", "lab offspring lshade")),
    ("Evolutionary algorithms: natural evolution strategy",
     "one step of the paper by hand",
     "test_offspring_lab.py::test_the_cloud_of_natural_evolution_moves_as_the_paper_says",
     ("lab offspring natural", "lab offspring matrix")),
    ("Swarm optimization: the constants of the particles",
     "the formula of Clerc and Kennedy",
     "test_swarms_lab.py::test_the_pulls_are_those_of_clerc_and_kennedy",
     ("lab swarms flock", "lab swarms ring", "lab zoo flock")),
    ("Swarm optimization: ants without ways",
     "the published chances and widths, over 16 000 throws",
     "test_swarms_lab.py::test_ants_without_ways_choose_and_throw_as_published",
     ("lab swarms archive",)),
    ("Nature-inspired metaheuristics: who is drawn to the middle",
     "the list of Kudela (2023)",
     "test_zoo_lab.py::test_the_same_ones_are_drawn_to_the_middle_as_published",
     ("lab zoo wolves", "lab zoo whales", "lab zoo waves", "lab zoo hawks", "lab zoo arithmetic", "lab zoo slime", "lab zoo balance", "lab zoo predators", "lab zoo sparrows", "lab zoo butterflies", "lab zoo lessons", "lab zoo elephants", "lab zoo fireflies", "lab zoo bats", "lab zoo moths", "lab zoo grasshoppers", "lab zoo harmony", "lab zoo cuckoos", "lab zoo antlions", "lab zoo lands", "lab zoo pollen", "lab zoo weeds", "lab zoo cats", "lab zoo universes", "lab zoo storm")),
    ("Nature-inspired metaheuristics: long flights",
     "how often a step of Lévy is longer than another",
     "test_zoo_lab.py::test_flights_are_as_long_as_those_of_levy",
     ("lab zoo cuckoos", "lab zoo pollen", "lab zoo hawks", "lab zoo predators")),
    ("Symbolic regression: every way to write a formula",
     "Python, which calculates the text that is shown",
     "test_formula_lab.py::test_the_text_of_a_formula_is_what_is_calculated",
     ("lab formula trees", "lab formula wires", "lab formula lists", "lab formula rows", "lab formula grammar")),
    ("Symbolic regression: reading a row of signs",
     "the published example",
     "test_formula_lab.py::test_a_row_is_read_level_by_level",
     ("lab formula rows",)),
    ("Symbolic regression: reading a row of numbers",
     "a row that was read by hand",
     "test_formula_lab.py::test_numbers_choose_the_rules",
     ("lab formula grammar",)),
    ("Neuroevolution: NEAT",
     "the published number of networks for the four corners",
     "test_growing_lab.py::test_neat_solves_the_four_corners_about_as_fast_as_published",
     ("lab growing growing",)),
    ("Neuroevolution: the slope",
     "small steps in every weight",
     "test_growing_lab.py::test_the_slope_is_that_of_small_steps",
     ("lab growing slope", "lab growing aging")),
    ("Multi-objective optimization: layers",
     "the definition, one layer after the other",
     "test_front_lab.py::test_layers_are_those_of_the_definition",
     ("lab front sorting", "lab front strength")),
    ("Multi-objective optimization: area",
     "a count of 200 000 random places",
     "test_front_lab.py::test_the_area_is_that_of_many_random_places",
     ("lab front surface",)),
    ("Multi-objective optimization: the best area",
     "the integrals of the known borders",
     "test_front_lab.py::test_the_best_areas_are_the_known_ones",
     ("lab front parts", "lab front flock")),
    ("Catastrophic forgetting: the slopes",
     "another program for slopes, value by value",
     "test_forgetting_lab.py::test_the_slopes_are_those_of_the_other_program",
     ("lab forgetting plain", "lab forgetting same", "lab forgetting path")),
    ("Catastrophic forgetting: springs",
     "learning everything at once, for a model without hidden neurons",
     "test_forgetting_lab.py::test_without_hidden_neurons_the_whole_table_forgets_nothing",
     ("lab forgetting important", "lab forgetting table")),
    ("Catastrophic forgetting: ten digits in pairs",
     "the finding of van de Ven and Tolias (2019) that only what is shown again helps",
     "test_forgetting_lab.py::test_springs_do_not_help_to_tell_all_digits_apart",
     ("lab forgetting kept",)),
    ("Adversarial examples: the smallest change",
     "the formula for a network without hidden neurons",
     "test_fooled_lab.py::test_without_hidden_neurons_the_smallest_change_is_known",
     ("lab fooled border",)),
    ("Adversarial examples: the dot that hurts the most",
     "every picture with one changed dot",
     "test_fooled_lab.py::test_the_dot_that_hurts_the_most",
     ("lab fooled dots",)),
    ("Network pruning: the harm",
     "the bend of the cost, measured",
     "test_pruning_lab.py::test_the_harm_is_the_bend_of_the_cost",
     ("lab pruning harm",)),
    ("MCMC sampling: the shares",
     "the normal distribution",
     "test_sampling_lab.py::test_how_often_each_place_should_be_visited",
     ()),
    ("MCMC sampling: how far the walkers spread",
     "the spread of the hill, 20,000 walkers",
     "test_sampling_lab.py::test_who_is_already_right_stays_right",
     ("lab sampling metropolis", "lab sampling corrected", "lab sampling rolling", "lab sampling gibbs", "lab sampling swapping")),
    ("MCMC sampling: the error of Langevin's steps",
     "the formula for a bell-shaped hill",
     "test_sampling_lab.py::test_without_the_question_the_hill_gets_too_wide",
     ("lab sampling langevin",)),
    ("MCMC sampling: the slopes",
     "measured differences",
     "test_sampling_lab.py::test_the_slope_is_that_of_the_hill",
     ("lab sampling downhill",)),
    ("Meta-learning (MAML): the slope through a step",
     "differences of the cost after the step",
     "test_quick_lab.py::test_the_slope_through_a_step",
     ("lab quick maml", "lab quick first")),
    ("Active learning: the learner",
     "the slope of its cost is 0, and its bend is that of differences",
     "test_asking_lab.py::test_the_learner_stands_at_the_lowest_place_and_knows_the_bend",
     ()),
    ("Active learning: a border on a line",
     "halving: 10 questions for 1023 places",
     "test_asking_lab.py::test_on_a_line_every_question_halves_what_is_left",
     ("lab asking unsure",)),
    ("Self-supervised learning: the slopes",
     "measured differences",
     "test_alike_lab.py::test_the_slope_is_that_of_the_cost",
     ("lab alike plane", "lab alike spread", "lab alike together")),
    ("Self-supervised learning: the best places on a circle",
     "partners together and all pairs evenly spread (Wang and Isola)",
     "test_alike_lab.py::test_on_a_circle_the_best_is_known",
     ("lab alike circle",)),
    ("Knowledge distillation: the lesson",
     "differences of the cost",
     "test_teacher_lab.py::test_the_lesson_is_the_slope_of_the_cost",
     ("lab teacher answers", "lab teacher more", "lab teacher names")),
    ("Knowledge distillation: great heat",
     "the limit in the paper of Hinton, Vinyals and Dean",
     "test_teacher_lab.py::test_great_heat_compares_the_numbers_themselves",
     ("lab teacher numbers",)),
    ("Integrals in formulas", "`quad` of SciPy",
     "test_script.py::test_an_integral_is_the_one_of_scipy", ()),
    ("Typed-in line, ridge, lasso, logistic regression", "NumPy, scikit-learn",
     "test_playground.py::test_a_penalty_gives_the_ridge_and_the_lasso_of_scikit_learn", ()),
    ("Test of a typed-in line", "scikit-learn on the same splits",
     "test_fair_test.py::test_a_line_of_ones_own_is_the_linear_regression_of_scikit_learn", ()),
    ("Test: the interval of a difference", "the formula of Nadeau and Bengio with SciPy",
     "test_fair_test.py::test_the_interval_is_the_one_of_nadeau_and_bengio", ()),
    ("k-means", "scikit-learn from the same start",
     "test_clusters.py::test_k_means_never_gets_worse_and_ends_like_scikit_learn", ("groups means",)),
    ("Mixture of Gaussians", "scikit-learn from the same start",
     "test_clusters.py::test_the_mixture_ends_like_scikit_learn", ("groups mixture",)),
    ("DBSCAN", "scikit-learn", "test_clusters.py::test_dbscan_finds_the_groups_of_scikit_learn",
     ("groups density",)),
    ("Silhouette, Rand index", "scikit-learn",
     "test_clusters.py::test_the_scores_agree_with_scikit_learn", ()),
    ("Naive Bayes, linear and square borders, nearest neighbours", "scikit-learn",
     "test_borders.py::test_the_chances_are_those_of_scikit_learn",
     tuple(f"border {n}" for n in ("naive", "linear", "square", "nearest"))),
    ("Decision tree", "scikit-learn", "test_borders.py::test_the_trees_are_those_of_scikit_learn",
     ("border tree", "border forest")),
    ("Gradient boosting", "the loss of scikit-learn",
     "test_borders.py::test_gradient_boosting_loses_as_much_as_in_scikit_learn",
     ("border gradient",)),
    ("Support vector machine", "libsvm", "test_borders.py::test_the_street_is_that_of_libsvm",
     ("border street",)),
    ("Perceptron", "scikit-learn", "test_borders.py::test_the_perceptron_makes_the_same_corrections",
     ("border perceptron",)),
    ("AdaBoost", "scikit-learn", "test_borders.py::test_ada_boost_judges_like_scikit_learn",
     ("border ada",)),
    ("Gaussian process", "scikit-learn",
     "test_lab_methods.py::test_a_gaussian_process_is_that_of_scikit_learn", ("lab curves gp",)),
    ("Bayesian regression", "a Gaussian process of the same powers",
     "test_lab_methods.py::test_bayesian_regression_is_a_gaussian_process_of_its_powers",
     ("lab curves bayes",)),
    ("Ridge and lasso paths", "scikit-learn",
     "test_lab_methods.py::test_the_paths_are_those_of_scikit_learn",
     ("lab curves ridge", "lab curves lasso")),
    ("Support vector regression", "libsvm",
     "test_lab_methods.py::test_support_vector_regression_is_that_of_libsvm", ("lab curves tube",)),
    ("Boosted curves", "the loss of scikit-learn",
     "test_lab_methods.py::test_boosting_loses_as_much_as_in_scikit_learn",
     ("lab curves boosting",)),
    ("Hierarchical groups", "`linkage` of SciPy",
     "test_lab_methods.py::test_joining_is_that_of_scipy", ("lab nearness joining",)),
    ("Mean shift", "scikit-learn",
     "test_lab_methods.py::test_mean_shift_finds_the_tops_of_scikit_learn", ("lab nearness uphill",)),
    ("Spectral groups", "scikit-learn",
     "test_lab_methods.py::test_spectral_groups_are_those_of_scikit_learn",
     ("lab nearness spectral",)),
    ("PCA", "scikit-learn", "test_lab_methods.py::test_pca_shows_as_much_as_in_scikit_learn",
     ("lab dimensions pca",)),
    ("t-SNE: the chances", "scikit-learn",
     "test_lab_methods.py::test_the_chances_of_t_sne_are_those_of_scikit_learn",
     ("lab dimensions tsne",)),
    ("Autoencoder: slopes", "measured slopes",
     "test_lab_methods.py::test_the_slopes_of_the_autoencoder_are_right", ("lab dimensions auto",)),
    ("Kernel density", "scikit-learn",
     "test_lab_models.py::test_kernel_density_is_that_of_scikit_learn", ("lab making kernels",)),
    ("Kalman filter", "one large Gaussian over all moments",
     "test_lab_models.py::test_the_kalman_filter_is_the_exact_answer", ("lab tracking kalman",)),
    ("PageRank", "an eigenvector from NumPy",
     "test_lab_models.py::test_page_rank_is_the_first_vector_of_the_walk", ("lab ties importance",)),
    ("Label spreading", "the equation of its end",
     "test_lab_models.py::test_label_spreading_ends_where_the_equation_says",
     ("lab ties spreading",)),
    ("Alternating least squares", "a table without noise, which has to be filled exactly",
     "test_lab_models.py::test_a_table_without_noise_is_filled_exactly", ("lab tables alternating",)),
    ("Isolation forest", "scikit-learn",
     "test_new_labs.py::test_the_forest_judges_like_that_of_scikit_learn", ("lab unusual forest",)),
    ("Local outlier factor", "scikit-learn",
     "test_new_labs.py::test_the_outlier_factor_is_that_of_scikit_learn", ("lab unusual local",)),
    ("Robust Gaussian", "`MinCovDet` of scikit-learn",
     "test_new_labs.py::test_the_robust_gaussian_finds_the_closest_points",
     ("lab unusual gaussian",)),
    ("ARIMA: the fit", "`least_squares` of SciPy",
     "test_new_labs.py::test_an_arma_model_is_fitted_as_well_as_scipy_does", ("lab forecast arima",)),
    ("Forecast bands", "many simulated futures",
     "test_new_labs.py::test_the_doubt_of_arima_is_that_of_many_futures", ()),
    ("Networks: slopes", "measured slopes",
     "test_network.py::test_backpropagation_agrees_with_the_cost", ("model network",)),
    ("GAN: slopes", "measured slopes",
     "test_gan.py::test_the_slopes_of_both_losses_are_the_measured_ones", ()),
    ("Diffusion: walks", "a cloud whose answer is known as a formula",
     "test_diffusion.py::test_walks_through_a_cloud_with_a_known_answer", ()),
]  # fmt: skip

# Counts by hand, promises, and the same calculation done a second way: nothing comes from outside.
INSIDE = [
    ("Evolutionary algorithms: the rule of one fifth",
     "the share of better children it has to hold",
     "test_offspring_lab.py::test_one_fifth_of_the_children_are_better",
     ("lab offspring single", "lab offspring adapting", "lab offspring programming")),
    ("Evolutionary algorithms: JADE",
     "how far its settings may move at most",
     "test_offspring_lab.py::test_jade_remembers_what_worked",
     ("lab offspring jade",)),
    ("Evolutionary algorithms: the immune system",
     "the best copies change least, as published",
     "test_offspring_lab.py::test_the_best_clones_change_least",
     ("lab offspring clones",)),
    ("Evolutionary algorithms: how often each one arrives",
     "the same count, made again",
     "test_offspring_lab.py::test_the_examples_say_how_often_it_arrives",
     ("lab offspring entropy", "lab offspring chance", "lab offspring cultural")),
    ("Swarm optimization: how particles fly, and who hears whom",
     "one step by hand",
     "test_swarms_lab.py::test_a_particle_flies_as_published",
     ("lab swarms flock", "lab swarms ring")),
    ("Swarm optimization: the artificial bee colony",
     "one number for each visit, and never higher",
     "test_swarms_lab.py::test_a_bee_changes_one_number_at_a_time",
     ("lab swarms flowers",)),
    ("Swarm optimization: the Bees Algorithm",
     "how fast a patch shrinks",
     "test_swarms_lab.py::test_patches_shrink_and_are_given_up",
     ("lab swarms patches",)),
    ("Swarm optimization: bacteria",
     "whole strokes, four at most, and only while it gets better",
     "test_swarms_lab.py::test_bacteria_swim_on_only_while_it_gets_better",
     ("lab swarms bacteria",)),
    ("Swarm optimization: glowworms",
     "whom each one may follow, and how far",
     "test_swarms_lab.py::test_glowworms_follow_a_brighter_one_in_sight",
     ("lab swarms lights",)),
    ("Swarm optimization: how often each one arrives",
     "the same count, made again",
     "test_swarms_lab.py::test_the_examples_say_how_often_it_arrives",
     ("lab swarms rumour", "lab swarms chance", "lab swarms school")),
    ("Nature-inspired metaheuristics: every rule",
     "counts its tries, stays on the ground, never loses what it found",
     "test_zoo_lab.py::test_every_rule_counts_its_tries_and_stays_on_the_ground",
     ("lab zoo salps", "lab zoo jaya", "lab zoo dragonflies", "lab zoo hole", "lab zoo empires", "lab zoo fireworks")),
    ("Nature-inspired metaheuristics: gravity",
     "the pull does not depend on the distance, as published",
     "test_zoo_lab.py::test_what_the_masses_pull_does_not_depend_on_the_distance",
     ("lab zoo masses",)),
    ("Nature-inspired metaheuristics: those beside them",
     "the same count as in the examples",
     "test_zoo_lab.py::test_some_end_no_better_than_pure_chance",
     ("lab zoo flock", "lab zoo genetic", "lab zoo differential", "lab zoo chance")),
    ("Symbolic regression: nodes and steps that are not used",
     "they change nothing",
     "test_formula_lab.py::test_what_is_not_used_does_not_count",
     ("lab formula wires", "lab formula lists")),
    ("Symbolic regression: how many seeds find it",
     "the same count, made again",
     "test_formula_lab.py::test_the_examples_say_how_many_seeds_hit_it",
     ("lab formula trees", "lab formula chance")),
    ("Neuroevolution: a small network",
     "the same one by hand",
     "test_growing_lab.py::test_a_small_network_by_hand",
     ("lab growing growing", "lab growing painting")),
    ("Neuroevolution: painted weights",
     "after the place of a link",
     "test_growing_lab.py::test_every_link_is_painted_after_where_it_is",
     ("lab growing painting",)),
    ("Neuroevolution: who dies",
     "the oldest, even if it is the best",
     "test_growing_lab.py::test_the_oldest_dies_and_not_the_worst",
     ("lab growing aging",)),
    ("Neuroevolution: how many seeds get it right",
     "the same count, made again",
     "test_growing_lab.py::test_the_examples_say_how_many_seeds_get_it_right",
     ("lab growing weights", "lab growing cloud", "lab growing chance")),
    ("Multi-objective optimization: a sum of both goals",
     "only the two ends of a border that bulges",
     "test_front_lab.py::test_a_sum_never_finds_what_lies_between_the_ends",
     ("lab front sums",)),
    ("Multi-objective optimization: how much is found",
     "the same share, made again",
     "test_front_lab.py::test_the_examples_say_how_much_of_the_area_is_found",
     ("lab front chance",)),
    ("Novelty search: the eyes",
     "where a line first crosses a wall",
     "test_newness_lab.py::test_the_free_way_ends_at_the_first_wall",
     ("lab newness goal", "lab newness chance")),
    ("Novelty search: how new a place is",
     "the mean distance to the nearest 15",
     "test_newness_lab.py::test_newness_is_the_mean_distance_to_the_nearest",
     ("lab newness new", "lab newness both", "lab newness local")),
    ("Novelty search: the map",
     "the shortest way to every field, kept by hand",
     "test_newness_lab.py::test_every_field_keeps_the_shortest_way",
     ("lab newness elites",)),
    ("Novelty search: who gets there",
     "the same count, made again",
     "test_newness_lab.py::test_the_examples_say_how_many_seeds_get_there",
     ()),
    ("Catastrophic forgetting: how much is lost",
     "the same share, made again",
     "test_forgetting_lab.py::test_the_examples_say_how_much_is_lost",
     ("lab forgetting answers", "lab forgetting together")),
    ("Adversarial examples: the limits",
     "never further than allowed, never beyond black and white",
     "test_fooled_lab.py::test_no_attack_goes_further_than_allowed",
     ("lab fooled small", "lab fooled once", "lab fooled another", "lab fooled chance")),
    ("Adversarial examples: how many are left",
     "the same share, made again",
     "test_fooled_lab.py::test_the_examples_say_how_many_are_left",
     ()),
    ("Network pruning: which cut costs more",
     "every cut made, and the cost measured again",
     "test_pruning_lab.py::test_the_harm_foretells_which_cut_costs_more",
     ()),
    ("Network pruning: what is cut stays cut",
     "the number of connections after each round",
     "test_pruning_lab.py::test_what_is_cut_stays_cut",
     ("lab pruning size", "lab pruning slope", "lab pruning chance", "lab pruning fresh")),
    ("Network pruning: whole neurons",
     "all 64 connections or none",
     "test_pruning_lab.py::test_whole_neurons_go_whole",
     ("lab pruning neurons",)),
    ("Network pruning: the ticket",
     "the first weights of the network",
     "test_pruning_lab.py::test_the_ticket_begins_where_it_began",
     ("lab pruning ticket",)),
    ("Meta-learning (MAML): many networks at once",
     "each network by itself",
     "test_quick_lab.py::test_many_networks_at_once_are_each_one_of_its_own",
     ("lab quick reptile", "lab quick average", "lab quick none")),
    ("Meta-learning (MAML): how far it is off",
     "the same number, made again",
     "test_quick_lab.py::test_the_examples_say_how_far_it_is_off",
     ()),
    ("Active learning: voices",
     "cases worked out by hand",
     "test_asking_lab.py::test_voices_that_agree_have_nothing_to_gain",
     ("lab asking voices",)),
    ("Active learning: never the same point twice",
     "the list of questions",
     "test_asking_lab.py::test_no_point_is_asked_twice",
     ("lab asking far", "lab asking mixed", "lab asking chance")),
    ("Active learning: who finds the island",
     "the same count, made again",
     "test_asking_lab.py::test_the_examples_say_who_finds_the_island",
     ()),
    ("Self-supervised learning: the views",
     "the digit moved by whole dots",
     "test_alike_lab.py::test_the_views_are_the_digit_moved_by_whole_dots",
     ()),
    ("Self-supervised learning: how many stand among their own kind",
     "the same share, made again",
     "test_alike_lab.py::test_the_examples_say_how_many_stand_among_their_own_kind",
     ("lab alike straight",)),
    ("Knowledge distillation: the hidden digit",
     "the same end when its pictures are changed",
     "test_teacher_lab.py::test_a_hidden_digit_is_never_shown",
     ()),
    ("Knowledge distillation: how many are right",
     "the same share, made again",
     "test_teacher_lab.py::test_the_examples_say_what_the_teacher_is_worth",
     ()),
    ("Flow", "it can be undone, and its density adds up to 1",
     "test_lab_models.py::test_a_flow_can_be_undone_and_its_chances_add_up_to_one",
     ("lab making flow",)),
]  # fmt: skip

# What has no reference from outside, and what is known about it all the same.
OPEN = [
    ("Brute force, random search, own rule",
     "simple enough to be tested by their promises: it never climbs, a typed rule walks like the built-in one",
     tuple(f"algorithm {n}" for n in ("BruteForce", "RandomSearch", "OwnRule"))),
    ("Bayesian optimisation: which place is chosen",
     "the guess and the doubt are checked, the choice from fixed places is a decision of this app", ()),
    ("Plans for the learning rate", "the shapes are our own; only their range and direction are tested", ()),
    ("The moves of t-SNE and UMAP on the plane",
     "the chances, the ties and the curve are checked, the picture is not. UMAP pushes every pair instead of a few "
     "that are drawn, so it differs from the published program on purpose", ()),
    ("How a self-organizing map begins and how fast it draws in",
     "each step is checked, but the plan from half a side to 0.4 ties is our own", ()),
    ("Graph network: what it learns",
     "slopes come from the same tested rules; what they learn has no reference",
     ("lab ties convolution",)),
    ("What trained networks end with",
     "it depends on the seed. Slopes and steps are checked, the end is not comparable with another program", ()),
    ("Built-in tables",
     "where they come from is in THIRD_PARTY_NOTICES.md. No test compares them with their source", ()),
    ("The pictures in the browser", "the browser tests look at what is drawn, not at every number", ()),
]  # fmt: skip

# What the line on the page of the app says about those of them that a person can choose.
UNCHECKED = {
    "algorithm BruteForce": "It tries every place of a grid, and the tests only ask that it misses none.",
    "algorithm RandomSearch": "The tests only ask that it never climbs and that its seed repeats it.",
    "algorithm OwnRule": "It is your own rule. The built-in rules, typed in, walk as they do on their own.",
}

CONVENTIONS = [
    "The cost of a line is the mean of ½ (prediction − y)², so it is the sum of squares divided by 2 n.",
    "Penalties count next to the *mean* of the cost, not next to the sum. `alpha` of scikit-learn is n times as large.",
    "With a weight for class 1 the cost is still divided by the number of rows, not by the sum of the weights.",
    "`1/2x` in a formula means (1/2) · x.",
    "AIC of a forecast is n · ln(RSS / n) + 2 (k + 1). Other programs add constants, so only differences compare.",
    "Forecast bands take 1.96 standard errors, also for short series, where Student's t would be wider.",
    "The particle filter uses the first sighting twice: to place its guesses, and to weigh them.",
    "A nonlinear boundary value problem may have several solutions. The one reached from 0 is shown.",
    "CMA-ES takes the constants of Hansen's tutorial. His newer programs learn the shape and the width with slightly others.",
    "SAM, AdaBelief and LAMB add their tiny number, 1e-8, at the place where Adam does.",
]

# Measured by hand with files from NIST, see `nist` in `reference_checks.py`.
NIST_FOUND = {
    "Misra1a": (True, True), "Thurber": (True, True), "MGH17": (True, True),
    "Lanczos3": (True, True), "Eckerle4": (False, True), "Hahn1": (False, False),
    "MGH09": (True, True), "Rat43": (True, True), "BoxBOD": (True, True), "Gauss1": (True, True),
}  # fmt: skip

KINDS = {ROUNDING: "last digits", METHOD: "approximation", CHANCE: "chance"}


def short(value: float) -> str:
    return "0" if value == 0 else f"{value:.1e}" if not 0.01 <= value < 100 else f"{value:.2g}"


def anchor(row: str) -> str:
    """A name in front of a row, if a line on the page of the app leads to it."""
    here = next((subject for subject, (_text, to) in said().items() if to == row), None)
    return f'<a id="{name(here)}"></a>' if here else ""


def name(subject: str) -> str:
    return re.sub(r"[^a-z]+", "-", subject.lower())


def digits(tolerance: float) -> int:
    return math.floor(-math.log10(tolerance) + 1e-9)


@lru_cache(maxsize=1)
def said() -> dict[str, tuple[str, str]]:
    """For everything a person can choose: the line, and the row of the page it leads to. The best
    comparison counts: one that is measured in every run, then one with a test of its own."""
    told = {}
    for subject, text in UNCHECKED.items():
        row = next(what for what, _known, covers in OPEN if subject in covers)
        told[subject] = f"Not checked against anything outside the app. {text}", row
    for rows, begins in ((INSIDE, "Only tested inside the app"), (ELSEWHERE, "Checked against")):
        for what, source, _test, covers in reversed(rows):
            part, source = what.partition(": ")[2], source.replace("`", "")
            text = f": {part or what} ({source})." if rows is INSIDE else f" {source}"
            if rows is ELSEWHERE:
                text += f": {part}." if part else "."
            told |= {subject: (begins + text, what) for subject in covers}
    for one in CHECKS:
        if one.short:
            usual = "equal within chance" if one.kind == CHANCE else None
            how = one.how or usual or f"to {digits(one.tolerance)} digits"
            part, rest = one.part and f": {one.part}", one.rest and f" {one.rest}"
            text = f"Checked against {one.short}, {how}{part}.{rest}"
            told |= {subject: (text, one.method) for subject in one.covers}
    # Most optimizers of the networks are the algorithms of the first page.
    for name, one in OPTIMIZERS.items():
        if f"optimizer {name}" not in told:
            told[f"optimizer {name}"] = told[f"algorithm {one.algorithm}"]
    return {
        one: row
        for one, row in told.items()
        if one.split()[0] not in ("model", "function", "activation", "score")
    }


def lines() -> str:
    """What the page of the app says about its methods. The digits are those that the tests demand,
    so the line holds on every computer."""
    told = said()
    places = {}
    for subject, (_text, row) in told.items():
        places.setdefault(row, name(subject))
    rows = [
        f"  {json.dumps(k)}: {json.dumps([told[k][0], places[told[k][1]]], ensure_ascii=False)},"
        for k in sorted(told)
    ]
    return "\n".join(
        [
            "// Written by backend/tests/unit/validation_page.py from what the tests compare. A test fails when",
            "// it is not up to date. For every method: the line, and its place in docs/validation.md.",
            "export const REFERENCES = {",
            *rows,
            "};",
            "",
        ]
    )


def write(measured: list[float]) -> str:
    text = [
        "# What the numbers are checked against",
        "",
        "[Back to the start](../README.md) · [How exact it is](exactness.md)",
        "",
        "This page is written by `backend/tests/unit/validation_page.py`. Every value in the first table is measured",
        "again by `test_validation.py` in each run of the tests, which fail if an error is above its limit, or if this page",
        "shows another number than the measurement. The limits come from the reason next to them, not from the result.",
        "The references share no code with the app. They do share NumPy, and with it the basic operations.",
        "",
        "## Measured in every run",
        "",
        "Errors are parts of the largest right value. For methods with chance they are counted in standard errors.",
        "",
        "| Method | Reference | What is compared | Largest error | Limit | Why this limit | Kind |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for one, error in zip(CHECKS, measured, strict=True):
        cells = (
            anchor(one.method) + one.method,
            one.reference,
            one.quantity,
            short(error),
            short(one.tolerance),
        )
        text.append("| " + " | ".join((*cells, one.why, KINDS[one.kind])) + " |")
    text += [
        "",
        "*Last digits*: the error depends on the processor, so the page may be off by a factor of 100. *Approximation* and",
        "*chance*: by a factor of 2.",
        "",
        "## Certified nonlinear fits of NIST",
        "",
        "The [Statistical Reference Datasets](https://www.itl.nist.gov/div898/strd/) have fits with 11 certified digits. They are",
        "Standard Reference Database 140, and we found no clear licence to pass them on, so they are not in this repository",
        "and not in the normal run. With the files in a folder, `NIST_STRD=folder pytest tests/unit/test_validation.py` compares",
        "ten of them. The cost at the certified weights agrees to 1e-10. This is where the trust region algorithm of the",
        "playground ends after at most 1500 steps, from both starts of NIST: *found* means all weights agree to 1e-6.",
        "",
        "| Data set | First start (far) | Second start (near) |",
        "| --- | --- | --- |",
        *(
            f"| {name} | {' | '.join('found' if one else '**not found**' for one in both)} |"
            for name, both in NIST_FOUND.items()
        ),
        "",
        "## Compared by a test of its own",
        "",
        "| What | With what | Test in `backend/tests/unit` |",
        "| --- | --- | --- |",
        *(
            f"| {anchor(what)}{what} | {source} | `{test}` |"
            for what, source, test, covers in ELSEWHERE
        ),
        "",
        "## Tested only from inside",
        "",
        "Counts by hand, promises that must hold, and the same calculation done a second way.",
        "",
        "| What | How | Test in `backend/tests/unit` |",
        "| --- | --- | --- |",
        *(
            f"| {anchor(what)}{what} | {source} | `{test}` |"
            for what, source, test, covers in INSIDE
        ),
        "",
        "## Not checked from outside",
        "",
        "| What | What is known |",
        "| --- | --- |",
        *(f"| {anchor(what)}{what} | {known} |" for what, known, covers in OPEN),
        "",
        "## Conventions",
        "",
        "Other programs may show another number for these, and both are right.",
        "",
        *(f"- {one}" for one in CONVENTIONS),
        "",
    ]
    return "\n".join(text)


def shown_errors(text: str) -> list[str]:
    """The errors in the first table of the page."""
    table = text.split("## Measured in every run")[1].split("\n## ")[0]
    rows = [re.split(r" \| ", line) for line in table.splitlines() if line.startswith("| ")]
    return [row[3] for row in rows[2:]]


if __name__ == "__main__":
    PAGE.write_text(write([one.measure() for one in CHECKS]), encoding="utf-8")
    LINES.write_text(lines(), encoding="utf-8")
    print(f"written: {PAGE}, {LINES}")
