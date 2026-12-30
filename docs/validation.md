# What the numbers are checked against

[Back to the start](../README.md) · [How exact it is](exactness.md)

This page is written by `backend/tests/unit/validation_page.py`. Every value in the first table is measured
again by `test_validation.py` in each run of the tests, which fail if an error is above its limit, or if this page
shows another number than the measurement. The limits come from the reason next to them, not from the result.
The references share no code with the app. They do share NumPy, and with it the basic operations.

## Measured in every run

Errors are parts of the largest right value. For methods with chance they are counted in standard errors.

| Method | Reference | What is compared | Largest error | Limit | Why this limit | Kind |
| --- | --- | --- | --- | --- | --- | --- |
| Linear regression | NIST StRD, data set Norris: certified to 15 digits | lowest point, and the sum of squares there | 2.4e-13 | 1.0e-11 | error of least squares: ε (κ + κ² · residual / size) with κ ≈ 850, times 36 rows | last digits |
| Logistic regression with a weight for class 1 | LogisticRegression of scikit-learn (newton-cholesky) | lowest point, 6 settings | 1.6e-14 | 1.0e-09 | scikit-learn stops at a slope of 1e-12, divided by the least curvature, 1e-3 | last digits |
| Himmelblau, Styblinski–Tang, Rosenbrock | roots of the polynomials that belong to them, from NumPy; (1, 1) for Rosenbrock | every lowest place | 3.2e-15 | 1.0e-13 | roots of polynomials of degree 4 and 3, all of them single | last digits |
| Slope and curvature of all functions and activations | Cauchy's integral over a circle in the complex plane, functions written in NumPy | first and second derivative at 41 places | 1.1e-14 | 1.0e-12 | ε · largest value on the circle / radius², with a radius of 0.25 | last digits |
| Gradient descent, momentum, Nesterov | the published rules in exact fractions | 40 steps on a parabola | 1.1e-16 | 1.0e-13 | 40 steps of a few roundings each, and the bowl damps them | last digits |
| SAM, AdaBelief, Lion, LAMB | the rules of the papers (Foret 2021, Zhuang 2020, Chen 2023, You 2020), written anew | 30 steps on a parabola | 3.6e-08 | 1.0e-06 | LAMB: the paper adds 1e-6, the app 1e-8, to slopes of about 1 | approximation |
| FTRL-Proximal | its definition (McMahan 2013): the lowest point of a sum over all steps, by bisection | 25 steps, 3 settings | 3.9e-16 | 1.0e-12 | 25 steps of sums and roots | last digits |
| BFGS and L-BFGS | the secant equation and the end after n steps on a parabola (Nocedal and Wright, 6.1) | guess of the curvature after every step, 6 weights | 1.3e-14 | 1.0e-10 | ε times the condition of the curvature, 100, times the 36 numbers of the table | last digits |
| Nelder–Mead | scipy.optimize.minimize from the same triangle | the lowest corner after each of 60 steps on Himmelblau | 2.5e-16 | 1.0e-13 | the same sums in the same order | last digits |
| Simulated annealing | Boltzmann's distribution: at an even heat T the mean height over a round bowl is T | mean height over 24,000 steps | 0.14 | 4.5 | standard errors, from the means of 40 parts; by chance beyond it 1 time in 15,000 | chance |
| CMA-ES, differential evolution, genetic algorithm, particle swarm | they only compare costs, so any rising function of the cost leaves the walk as it is | 25 steps on Himmelblau and on 10 + 2 · cost | 0 | 0 | the walks must be the same bit by bit | last digits |
| Bayesian optimisation | GaussianProcessRegressor of scikit-learn (Matérn 5/2) and the normal distribution of SciPy | guess, doubt and chance at 200 places | 3.5e-15 | 1.0e-08 | ε / 1e-6, the number that keeps the table solvable, times 12 places, and a root of it | last digits |
| Muon, Adam, AdamW, LAMB and SAM for networks | scipy.linalg.polar, and the rules of the papers layer by layer | 5 steps of a network with 2 layers | 4.9e-07 | 1.0e-06 | LAMB: the paper adds 1e-6, the app 1e-8, to slopes of about 1 | approximation |
| True values of a maze | linear programming with SciPy (HiGHS): the least values that no move can beat | value of every free place, 3 mazes, slippery floor | 4.5e-12 | 1.0e-06 | HiGHS keeps every condition to 1e-7, and with a discount of 0.9 that adds up ten times | last digits |
| LSTM and GRU | the equations of Hochreiter and Schmidhuber with a forget gate, and of Cho, number by number | states over 12 moments | 2.2e-16 | 1.0e-13 | 12 moments of sums over 6 numbers | last digits |
| Variational autoencoder | the integral of p · log(p / q) with SciPy | distance of the codes from noise | 1.9e-16 | 1.0e-09 | quad is asked for 1e-10 | last digits |
| Hopfield network | coins: the other pictures push a dot (p − 1)(n − 1) times by chance, a binomial distribution | how often a dot of a learned random picture wants to turn over, in 2 × 2,000 networks | 1.2 | 4.5 | standard errors, from the 2,000 networks; by chance beyond it 1 time in 70,000 | chance |
| Modern Hopfield network | the published energy (Ramsauer and others, arXiv:2008.02217) and scipy.optimize.minimize | where it ends from a damaged picture, for 4 numbers of pictures and sharpnesses | 9.4e-11 | 1.0e-06 | the energy is flat at its lowest point: ε in the height is √ε in the place, times 64 dots | last digits |
| Restricted Boltzmann machine | the sum over all 2⁸ states of the hidden neurons | free energy, and the chance of every hidden neuron | 9.4e-16 | 1.0e-12 | sums of 64 weights inside an exponential function | last digits |
| Convolutional network for digits | scipy.ndimage.correlate | maps of 4 windows over 5 digits | 0 | 1.0e-13 | sums of 9 products | last digits |
| UMAP | scipy.optimize.least_squares, as the authors do it | a and b of the curve 1 / (1 + a d²ᵇ), 4 settings | 2.3e-05 | 5.0e-04 | ten lines of the last grid of the search, which lie 5e-5 apart, for a diagonal valley | approximation |
| Hidden Markov model | forward algorithm over all 1600 fields as one long list, in logarithms | expected place at 40 moments, with wrong and missing sightings | 1.8e-15 | 1.0e-11 | 40 products of tables with rows that add up to 1 | last digits |
| Particle filter | one large Gaussian: the exact answer when no sighting is wrong | expected place at 25 moments, mean of 40 seeds | 2.5 | 5 | standard errors; 50 numbers, by chance beyond it 1 time in 1,600 | chance |
| Exponential smoothing | the equations of Holt and Winters with level, slope and season, number by number | surprises, level, slope and season, 3 settings | 4.4e-16 | 1.0e-12 | 60 moments of a few sums each | last digits |
| Forecast with a line and waves | a line and one number for every place in the season, solved with the pseudoinverse of NumPy | forecasts and their standard errors with all 6 waves, 48 moments | 8.3e-15 | 1.0e-10 | ε times the squared condition of the table, about 100, times 48 rows | last digits |
| Machines that pay by chance | the exact expected loss of a player who chooses by lot | loss after 200 rounds, mean of 200 players | 0 | 4 | standard errors; by chance beyond it 1 time in 16,000 | chance |
| Distance between two clouds of points | scipy.stats.wasserstein_distance, for every side on its own | sliced Wasserstein distance, and the floor | 3.6e-08 | 1.0e-06 | the app adds in single precision: 6e-8, times the size of the numbers | last digits |
| Mean of a trembling walk (averaged SGD) | the mean of all places of plain stochastic descent, from NumPy | 300 steps | 2.7e-16 | 1.0e-12 | a running mean instead of one sum: ε for each of 300 steps | last digits |

*Last digits*: the error depends on the processor, so the page may be off by a factor of 100. *Approximation* and
*chance*: by a factor of 2.

## Certified nonlinear fits of NIST

The [Statistical Reference Datasets](https://www.itl.nist.gov/div898/strd/) have fits with 11 certified digits. They are
Standard Reference Database 140, and we found no clear licence to pass them on, so they are not in this repository
and not in the normal run. With the files in a folder, `NIST_STRD=folder pytest tests/unit/test_validation.py` compares
ten of them. The cost at the certified weights agrees to 1e-10. This is where the trust region algorithm of the
playground ends after at most 1500 steps, from both starts of NIST: *found* means all weights agree to 1e-6.

| Data set | First start (far) | Second start (near) |
| --- | --- | --- |
| Misra1a | found | found |
| Thurber | found | found |
| MGH17 | found | found |
| Lanczos3 | found | found |
| Eckerle4 | **not found** | found |
| Hahn1 | **not found** | **not found** |
| MGH09 | found | found |
| Rat43 | found | found |
| BoxBOD | found | found |
| Gauss1 | found | found |

## Compared by a test of its own

| What | With what | Test in `backend/tests/unit` |
| --- | --- | --- |
| Cost, slope and curvature of the models with data | 60 digits (`decimal`), fractions | `test_exact.py::test_every_step_is_measured_exactly` |
| Lowest point of the neuron | scan and Nelder–Mead of SciPy | `test_lowest_point.py::test_one_neuron` |
| Lowest point of two terms, also with a robust error or an L1 penalty | `least_squares` of SciPy, KKT conditions, `ElasticNet` | `test_lowest_point.py::test_two_terms` |
| AdaGrad, RMSProp, Adadelta, Rprop, Adam, AdamW, Nadam, AMSGrad, Adamax, RAdam, momentum | recorded paths of PyTorch 2.16 | `test_more_algorithms.py::test_the_same_path_as_pytorch` |
| CMA-ES: 30 steps in three directions | recorded steps of `purecma`, by the author of the method, with the width by the formula of his tutorial | `test_outside.py::test_cma_es_walks_like_the_program_of_its_author` |
| Particle swarm: 30 steps of 12 points | recorded steps of scikit-opt 0.6.6 | `test_outside.py::test_the_swarm_flies_like_that_of_scikit_opt` |
| Self-organizing map: 8 steps of the net | recorded batch steps of SuSi 1.4.3 | `test_outside.py::test_the_net_of_neurons_moves_like_that_of_susi` |
| Conjugate gradient | two steps are enough on a parabola | `test_more_algorithms.py::test_conjugate_directions_need_two_steps_on_a_bowl` |
| Newton's method | one step is enough on a parabola | `test_algorithms.py::test_newton_needs_one_step_for_a_bowl` |
| Trust region: the step | every place inside a circle | `test_more_algorithms.py::test_the_lowest_place_inside_a_circle` |
| Standard errors and 95 % regions | 600 collections of data | `test_uncertainty.py::test_the_region_holds_the_truth_95_times_in_100` |
| Differential equations | solutions known as a formula, and the order of the error | `test_reference.py::test_the_error_shrinks_as_the_theory_says` |
| Networks that go wrong with an equation: the solutions they are measured against | Runge–Kutta | `test_law_labs.py::test_the_solutions_are_those_of_runge_kutta` |
| One network for every setting: the solutions it is measured against | Runge–Kutta | `test_law_labs.py::test_the_solutions_for_every_k_are_those_of_runge_kutta` |
| Finding the law: which terms, and their numbers | the law the measurements were made with | `test_law_labs.py::test_the_law_behind_the_measurements_is_found` |
| Finding the law of hares and lynx | a published Bayesian fit (case study of Stan) | `test_law_labs.py::test_hares_and_lynx_agree_with_a_published_fit` |
| Keeping the energy: the right movement | the time of a swing as an elliptic integral, and its energy | `test_law_labs.py::test_the_right_pendulum_has_the_right_period` |
| Layers that flow: how a small piece grows | the formula of Liouville, from the divergence along the way | `test_flow_lab.py::test_a_small_piece_grows_as_liouville_says` |
| Where to measure next: how unsure it is | the doubt in the two unknown numbers of the law, without a network | `test_doubt_lab.py::test_the_doubt_is_that_of_the_two_unknown_numbers` |
| Draw it, solved at once: the spring under a weak push | the formula for a spring that does not get stiffer | `test_operator_lab.py::test_a_weak_push_moves_the_spring_as_the_formula_says` |
| Draw it, solved at once: warmth along a rod | a solution known as a formula | `test_operator_lab.py::test_the_rod_agrees_with_a_known_solution` |
| How far ahead: how fast a tiny distance grows | the published value 0.9056 (Viswanath) | `test_chaos_lab.py::test_a_tiny_distance_grows_as_fast_as_published` |
| The error that falls twice: the last weights | `lstsq` of NumPy, the equations of ridge, and gradient descent step by step | `test_twice_lab.py::test_the_weights_agree_with_other_ways_to_them` |
| Keeping it upright: how fast a hanging pole swings on a free cart | a formula of mechanics | `test_balance_lab.py::test_a_hanging_pole_swings_as_fast_as_the_formula_says` |
| Keeping it upright: the formula LQR | the cost of all steps, added up one by one | `test_balance_lab.py::test_the_formula_costs_what_the_riccati_equation_says` |
| Generation by generation: crossing | the published chances of the spread factor | `test_offspring_lab.py::test_children_of_the_binary_crossover_are_spread_as_published` |
| Generation by generation: the rule of one fifth | the share of better children it has to hold | `test_offspring_lab.py::test_one_fifth_of_the_children_are_better` |
| Generation by generation: differential evolution | that of SciPy, over 20 seeds | `test_offspring_lab.py::test_differential_evolution_gets_as_low_as_that_of_scipy` |
| Generation by generation: JADE | how far its settings may move at most | `test_offspring_lab.py::test_jade_remembers_what_worked` |
| Generation by generation: SHADE and L-SHADE | the published averages, and how fast the group shrinks | `test_offspring_lab.py::test_the_memory_keeps_what_brought_most` |
| Generation by generation: natural evolution strategy | one step of the paper by hand | `test_offspring_lab.py::test_the_cloud_of_natural_evolution_moves_as_the_paper_says` |
| Generation by generation: the immune system | the best copies change least, as published | `test_offspring_lab.py::test_the_best_clones_change_least` |
| Generation by generation: how often each one arrives | the same count, made again | `test_offspring_lab.py::test_the_examples_say_how_often_it_arrives` |
| Ants find the way: the shortest way | all sets of cities (Held and Karp), and the published way through Berlin | `test_ants_lab.py::test_the_shortest_way_is_the_shortest` |
| Ants find the way: how ants choose | the published chances | `test_ants_lab.py::test_ants_choose_as_often_as_the_formula_says` |
| Ants find the way: how the scent changes | the published rules, way by way | `test_ants_lab.py::test_the_scent_changes_as_published` |
| Ants find the way: crossing two tours | the order crossover, rule by rule | `test_ants_lab.py::test_the_order_crossover_is_that_of_the_books` |
| Swarms: the constants of the particles | the formula of Clerc and Kennedy | `test_swarms_lab.py::test_the_pulls_are_those_of_clerc_and_kennedy` |
| Swarms: how particles fly, and who hears whom | one step by hand | `test_swarms_lab.py::test_a_particle_flies_as_published` |
| Swarms: ants without ways | the published chances and widths, over 16 000 throws | `test_swarms_lab.py::test_ants_without_ways_choose_and_throw_as_published` |
| Swarms: the artificial bee colony | one number for each visit, and never higher | `test_swarms_lab.py::test_a_bee_changes_one_number_at_a_time` |
| Swarms: the Bees Algorithm | how fast a patch shrinks | `test_swarms_lab.py::test_patches_shrink_and_are_given_up` |
| Swarms: bacteria | whole strokes, four at most, and only while it gets better | `test_swarms_lab.py::test_bacteria_swim_on_only_while_it_gets_better` |
| Swarms: glowworms | whom each one may follow, and how far | `test_swarms_lab.py::test_glowworms_follow_a_brighter_one_in_sight` |
| Swarms: how often each one arrives | the same count, made again | `test_swarms_lab.py::test_the_examples_say_how_often_it_arrives` |
| New names, old ideas: who is drawn to the middle | the list of Kudela (2023), with his limit | `test_zoo_lab.py::test_the_same_ones_are_drawn_to_the_middle_as_published` |
| New names, old ideas: every rule | counts its tries, stays on the ground, never loses what it found | `test_zoo_lab.py::test_every_rule_counts_its_tries_and_stays_on_the_ground` |
| New names, old ideas: gravity | the pull does not depend on the distance, as published | `test_zoo_lab.py::test_what_the_masses_pull_does_not_depend_on_the_distance` |
| New names, old ideas: long flights | how often a step of Lévy is longer than another | `test_zoo_lab.py::test_flights_are_as_long_as_those_of_levy` |
| New names, old ideas: those beside them | the same count as in the examples | `test_zoo_lab.py::test_some_end_no_better_than_pure_chance` |
| Bits that breed: the best row | all rows there are | `test_genes_lab.py::test_the_best_row_is_the_best_of_all` |
| Bits that breed: one and its child | the exact running time of Böttcher, Doerr and Neumann (2010) | `test_genes_lab.py::test_one_and_its_child_need_as_long_as_the_theory_says` |
| Bits that breed: crossing | how often the parent changes along a row | `test_genes_lab.py::test_children_take_each_bit_from_a_parent` |
| Bits that breed: chances that learn | the published steps, by hand | `test_genes_lab.py::test_the_chances_move_as_published` |
| Bits that breed: tabu search | a changed bit rests | `test_genes_lab.py::test_a_changed_bit_rests` |
| Bits that breed: groups of bits | the groups that were put into the data | `test_genes_lab.py::test_groups_that_are_in_the_data_are_found` |
| Bits that breed: a network of bits | the links that were put into the data | `test_genes_lab.py::test_the_network_finds_what_depends_on_what` |
| Bits that breed: cooling | from the set warmth to a hundredth of it | `test_genes_lab.py::test_cooling_ends_at_a_hundredth` |
| No one in charge: ants on two bridges | the measured chance, and every trace counted | `test_together_lab.py::test_every_ant_leaves_scent_where_it_leaves_and_where_it_arrives` |
| No one in charge: the shortest way through the tubes | Dijkstra | `test_together_lab.py::test_the_slime_mould_finds_the_shortest_way` |
| No one in charge: what flows through the tubes | nothing is lost (Kirchhoff) | `test_together_lab.py::test_nothing_is_lost_on_the_way_through_the_tubes` |
| No one in charge: traces of the particles | as much fades as is laid | `test_together_lab.py::test_traces_fade_as_fast_as_they_are_laid` |
| No one in charge: order and noise | no noise, full noise, and less order with more of it | `test_together_lab.py::test_order_melts_with_noise` |
| No one in charge: a flock of birds | from no order to nearly full order | `test_together_lab.py::test_birds_become_a_flock` |
| Formulas that breed: every way to write a formula | the text that is shown, calculated by Python | `test_formula_lab.py::test_the_text_of_a_formula_is_what_is_calculated` |
| Formulas that breed: reading a row of signs | the published example | `test_formula_lab.py::test_a_row_is_read_level_by_level` |
| Formulas that breed: reading a row of numbers | a row that was read by hand | `test_formula_lab.py::test_numbers_choose_the_rules` |
| Formulas that breed: nodes and steps that are not used | they change nothing | `test_formula_lab.py::test_what_is_not_used_does_not_count` |
| Formulas that breed: how many seeds find it | the same count, made again | `test_formula_lab.py::test_the_examples_say_how_many_seeds_hit_it` |
| Networks that grow: NEAT | the published number of networks for the four corners | `test_growing_lab.py::test_neat_solves_the_four_corners_about_as_fast_as_published` |
| Networks that grow: a small network | the same one by hand | `test_growing_lab.py::test_a_small_network_by_hand` |
| Networks that grow: painted weights | after the place of a link | `test_growing_lab.py::test_every_link_is_painted_after_where_it_is` |
| Networks that grow: the slope | small steps in every weight | `test_growing_lab.py::test_the_slope_is_that_of_small_steps` |
| Networks that grow: who dies | the oldest, even if it is the best | `test_growing_lab.py::test_the_oldest_dies_and_not_the_worst` |
| Networks that grow: how many seeds get it right | the same count, made again | `test_growing_lab.py::test_the_examples_say_how_many_seeds_get_it_right` |
| Many best answers: layers | the definition, taken away layer by layer | `test_front_lab.py::test_layers_are_those_of_the_definition` |
| Many best answers: area | 200 000 random places | `test_front_lab.py::test_the_area_is_that_of_many_random_places` |
| Many best answers: the best area | the integrals of the known borders | `test_front_lab.py::test_the_best_areas_are_the_known_ones` |
| Many best answers: a sum of both goals | only the two ends of a border that bulges | `test_front_lab.py::test_a_sum_never_finds_what_lies_between_the_ends` |
| Many best answers: how much is found | the same share, made again | `test_front_lab.py::test_the_examples_say_how_much_of_the_area_is_found` |
| Looking for the new: the eyes | where a line first crosses a wall | `test_newness_lab.py::test_the_free_way_ends_at_the_first_wall` |
| Looking for the new: how new a place is | the mean distance to the nearest 15 | `test_newness_lab.py::test_newness_is_the_mean_distance_to_the_nearest` |
| Looking for the new: the map | the shortest way to every field, kept by hand | `test_newness_lab.py::test_every_field_keeps_the_shortest_way` |
| Looking for the new: who gets there | the same count, made again | `test_newness_lab.py::test_the_examples_say_how_many_seeds_get_there` |
| An arms race: sorting networks | sorting every order of six numbers, and Floyd's network for eight | `test_arms_lab.py::test_who_sorts_zeros_and_ones_sorts_everything` |
| An arms race: tests that breed | the same tests one by one | `test_arms_lab.py::test_nobody_gets_worse_on_the_tests_it_was_asked` |
| An arms race: a chase | straight ways by hand | `test_arms_lab.py::test_a_chase_by_hand` |
| An arms race: what a memory does | 12 seeds with and without | `test_arms_lab.py::test_a_memory_helps_the_hunters` |
| An arms race: how many questions it takes | the same count, made again | `test_arms_lab.py::test_the_examples_say_how_many_questions_it_takes` |
| Rules that fight: XCS | one step of learning by hand | `test_rules_lab.py::test_one_step_of_learning_by_hand` |
| Rules that fight: the size of the crowd | never more than allowed | `test_rules_lab.py::test_a_crowd_never_gets_too_large` |
| Rules that fight: lists | the first rule that fits, one place after the other | `test_rules_lab.py::test_the_first_rule_that_fits_decides` |
| Rules that fight: detectors | the distance to the nearest normal example | `test_rules_lab.py::test_no_detector_touches_a_normal_example` |
| Rules that fight: how much is right | the same share, made again | `test_rules_lab.py::test_the_examples_say_how_much_is_right` |
| What is forgotten: the slopes | another program for slopes, value by value | `test_forgetting_lab.py::test_the_slopes_are_those_of_the_other_program` |
| What is forgotten: springs | learning everything at once, for a model without hidden neurons | `test_forgetting_lab.py::test_without_hidden_neurons_the_whole_table_forgets_nothing` |
| What is forgotten: ten digits in pairs | the finding of van de Ven and Tolias (2019) that only what is shown again helps | `test_forgetting_lab.py::test_springs_do_not_help_to_tell_all_digits_apart` |
| What is forgotten: how much is lost | the same share, made again | `test_forgetting_lab.py::test_the_examples_say_how_much_is_lost` |
| Fooling a network: the smallest change | a formula, for a network without hidden neurons | `test_fooled_lab.py::test_without_hidden_neurons_the_smallest_change_is_known` |
| Fooling a network: the limits | never further than allowed, never beyond black and white | `test_fooled_lab.py::test_no_attack_goes_further_than_allowed` |
| Fooling a network: the dot that hurts the most | every picture with one changed dot | `test_fooled_lab.py::test_the_dot_that_hurts_the_most` |
| Fooling a network: how many are left | the same share, made again | `test_fooled_lab.py::test_the_examples_say_how_many_are_left` |
| Cutting a network down: the harm | the bend of the cost, measured | `test_pruning_lab.py::test_the_harm_is_the_bend_of_the_cost` |
| Cutting a network down: which cut costs more | every cut made, and the cost measured again | `test_pruning_lab.py::test_the_harm_foretells_which_cut_costs_more` |
| Cutting a network down: what is cut stays cut | the number of connections after each round | `test_pruning_lab.py::test_what_is_cut_stays_cut` |
| Cutting a network down: whole neurons | all 64 connections or none | `test_pruning_lab.py::test_whole_neurons_go_whole` |
| Cutting a network down: the ticket | the first weights of the network | `test_pruning_lab.py::test_the_ticket_begins_where_it_began` |
| Walking a hill by chance: the shares | the normal distribution | `test_sampling_lab.py::test_how_often_each_place_should_be_visited` |
| Walking a hill by chance: walkers that are already right | the spread of the hill, 20,000 walkers | `test_sampling_lab.py::test_who_is_already_right_stays_right` |
| Walking a hill by chance: the error of Langevin's steps | the formula for a bell-shaped hill | `test_sampling_lab.py::test_without_the_question_the_hill_gets_too_wide` |
| Walking a hill by chance: the slopes | differences | `test_sampling_lab.py::test_the_slope_is_that_of_the_hill` |
| Learning to learn: many networks at once | each network by itself | `test_quick_lab.py::test_many_networks_at_once_are_each_one_of_its_own` |
| Learning to learn: the slope through a step | differences of the cost after the step | `test_quick_lab.py::test_the_slope_through_a_step` |
| Learning to learn: how far it is off | the same number, made again | `test_quick_lab.py::test_the_examples_say_how_far_it_is_off` |
| Which one to ask: the learner | the slope of its cost is 0, and its bend is that of differences | `test_asking_lab.py::test_the_learner_stands_at_the_lowest_place_and_knows_the_bend` |
| Which one to ask: a border on a line | halving: 10 questions for 1023 places | `test_asking_lab.py::test_on_a_line_every_question_halves_what_is_left` |
| Which one to ask: voices | cases worked out by hand | `test_asking_lab.py::test_voices_that_agree_have_nothing_to_gain` |
| Which one to ask: never the same point twice | the list of questions | `test_asking_lab.py::test_no_point_is_asked_twice` |
| Which one to ask: who finds the island | the same count, made again | `test_asking_lab.py::test_the_examples_say_who_finds_the_island` |
| Learning without names: the slopes | differences | `test_alike_lab.py::test_the_slope_is_that_of_the_cost` |
| Learning without names: the best places on a circle | partners together and all pairs evenly spread (Wang and Isola) | `test_alike_lab.py::test_on_a_circle_the_best_is_known` |
| Learning without names: the views | the digit moved by whole dots | `test_alike_lab.py::test_the_views_are_the_digit_moved_by_whole_dots` |
| Learning without names: how many stand among their own kind | the same share, made again | `test_alike_lab.py::test_the_examples_say_how_many_stand_among_their_own_kind` |
| Teacher and student: the lesson | differences of the cost | `test_teacher_lab.py::test_the_lesson_is_the_slope_of_the_cost` |
| Teacher and student: great heat | the limit in the paper of Hinton, Vinyals and Dean | `test_teacher_lab.py::test_great_heat_compares_the_numbers_themselves` |
| Teacher and student: the hidden digit | the same end when its pictures are changed | `test_teacher_lab.py::test_a_hidden_digit_is_never_shown` |
| Teacher and student: how many are right | the same share, made again | `test_teacher_lab.py::test_the_examples_say_what_the_teacher_is_worth` |
| Integrals in formulas | `quad` of SciPy | `test_script.py::test_an_integral_is_the_one_of_scipy` |
| Typed-in line, ridge, lasso, logistic regression | NumPy, scikit-learn | `test_playground.py::test_a_penalty_gives_the_ridge_and_the_lasso_of_scikit_learn` |
| k-means | scikit-learn from the same start | `test_clusters.py::test_k_means_never_gets_worse_and_ends_like_scikit_learn` |
| Mixture of Gaussians | scikit-learn from the same start | `test_clusters.py::test_the_mixture_ends_like_scikit_learn` |
| DBSCAN | scikit-learn | `test_clusters.py::test_dbscan_finds_the_groups_of_scikit_learn` |
| Silhouette, Rand index | scikit-learn | `test_clusters.py::test_the_scores_agree_with_scikit_learn` |
| Naive Bayes, linear and square borders, nearest neighbours | scikit-learn | `test_borders.py::test_the_chances_are_those_of_scikit_learn` |
| Decision tree | scikit-learn | `test_borders.py::test_the_trees_are_those_of_scikit_learn` |
| Gradient boosting | loss of scikit-learn | `test_borders.py::test_gradient_boosting_loses_as_much_as_in_scikit_learn` |
| Support vector machine | libsvm | `test_borders.py::test_the_street_is_that_of_libsvm` |
| Perceptron | scikit-learn | `test_borders.py::test_the_perceptron_makes_the_same_corrections` |
| AdaBoost | scikit-learn | `test_borders.py::test_ada_boost_judges_like_scikit_learn` |
| Gaussian process | scikit-learn | `test_lab_methods.py::test_a_gaussian_process_is_that_of_scikit_learn` |
| Bayesian regression | a Gaussian process of the same powers | `test_lab_methods.py::test_bayesian_regression_is_a_gaussian_process_of_its_powers` |
| Ridge and lasso paths | scikit-learn | `test_lab_methods.py::test_the_paths_are_those_of_scikit_learn` |
| Support vector regression | libsvm | `test_lab_methods.py::test_support_vector_regression_is_that_of_libsvm` |
| Boosted curves | loss of scikit-learn | `test_lab_methods.py::test_boosting_loses_as_much_as_in_scikit_learn` |
| Hierarchical groups | `linkage` of SciPy | `test_lab_methods.py::test_joining_is_that_of_scipy` |
| Mean shift | scikit-learn | `test_lab_methods.py::test_mean_shift_finds_the_tops_of_scikit_learn` |
| Spectral groups | scikit-learn | `test_lab_methods.py::test_spectral_groups_are_those_of_scikit_learn` |
| PCA | scikit-learn | `test_lab_methods.py::test_pca_shows_as_much_as_in_scikit_learn` |
| t-SNE: the chances | scikit-learn | `test_lab_methods.py::test_the_chances_of_t_sne_are_those_of_scikit_learn` |
| Autoencoder: slopes | measured slopes | `test_lab_methods.py::test_the_slopes_of_the_autoencoder_are_right` |
| Kernel density | scikit-learn | `test_lab_models.py::test_kernel_density_is_that_of_scikit_learn` |
| Flow | it can be undone, and its density adds up to 1 | `test_lab_models.py::test_a_flow_can_be_undone_and_its_chances_add_up_to_one` |
| Kalman filter | one large Gaussian over all moments | `test_lab_models.py::test_the_kalman_filter_is_the_exact_answer` |
| PageRank | eigenvector from NumPy | `test_lab_models.py::test_page_rank_is_the_first_vector_of_the_walk` |
| Label spreading | the equation of its end | `test_lab_models.py::test_label_spreading_ends_where_the_equation_says` |
| Alternating least squares | a table without noise is filled exactly | `test_lab_models.py::test_a_table_without_noise_is_filled_exactly` |
| Isolation forest | scikit-learn | `test_new_labs.py::test_the_forest_judges_like_that_of_scikit_learn` |
| Local outlier factor | scikit-learn | `test_new_labs.py::test_the_outlier_factor_is_that_of_scikit_learn` |
| Robust Gaussian | `MinCovDet` of scikit-learn | `test_new_labs.py::test_the_robust_gaussian_finds_the_closest_points` |
| ARIMA: the fit | `least_squares` of SciPy | `test_new_labs.py::test_an_arma_model_is_fitted_as_well_as_scipy_does` |
| Forecast bands | many simulated futures | `test_new_labs.py::test_the_doubt_of_arima_is_that_of_many_futures` |
| word2vec: slopes | measured slopes | `test_new_labs.py::test_the_slopes_of_a_word_are_the_measured_ones` |
| Counting words | a small table by hand | `test_new_labs.py::test_pairs_and_surprise_are_what_counting_by_hand_gives` |
| Networks: slopes | measured slopes | `test_network.py::test_backpropagation_agrees_with_the_cost` |
| Transformer: slopes | measured slopes | `test_attention.py::test_every_slope_agrees_with_the_measured_one` |
| GAN: slopes | measured slopes | `test_gan.py::test_the_slopes_of_both_losses_are_the_measured_ones` |
| Diffusion: walks | a cloud whose answer is known as a formula | `test_diffusion.py::test_walks_through_a_cloud_with_a_known_answer` |

## Not checked from outside

| What | What is known |
| --- | --- |
| Stochastic gradient descent, steepest descent, coordinate descent | only by what they must do: every row once per epoch, right angles between steps, one number at a time |
| Brute force, random search, own rule | simple enough to be tested by their promises: it never climbs, a typed rule walks like the built-in one |
| The step rules of differential evolution and the genetic algorithm | above only that they use nothing but the order of costs. Their steps are not compared with another program, only with a second version of our own |
| Bayesian optimisation: which place is chosen | the guess and the doubt are checked, the choice from fixed places is a decision of this app |
| Plans for the learning rate | the shapes are our own; only their range and direction are tested |
| Adafactor | simplified; compared with RMSProp in the one case in which both must agree |
| The moves of t-SNE and UMAP on the plane | the chances, the ties and the curve are checked, the picture is not. UMAP pushes every pair instead of a few that are drawn, so it differs from the published program on purpose |
| How a self-organizing map begins and how fast it draws in | each step is checked, but the plan from half a side to 0.4 ties is our own |
| Which picture a Hopfield network ends in | the ties are checked and the energy only falls, but the known pictures are drawn and not random, so no formula says how many fit |
| Learning of the Boltzmann machine | contrastive divergence is no exact slope. Energy and chances are checked, not the way it learns |
| Matrix factorization one by one | only by its examples |
| Bandits: Thompson, upper bounds, gradient | the counting of losses is checked with a player who chooses by lot. How good these rules are is not compared with published numbers |
| Agents of the lab *world* | the true values are checked against many walks and the clipped loss of PPO against its measured slope. The learning is only tested by whether it finds a good way |
| Graph network, full and straight network for digits | slopes come from the same tested rules; what they learn has no reference |
| What trained networks end with | it depends on the seed. Slopes and steps are checked, the end is not comparable with another program |
| Built-in tables | that the values were copied rightly from their source is not tested here |
| The pictures in the browser | the browser tests look at what is drawn, not at every number |

## Conventions

Other programs may show another number for these, and both are right.

- The cost of a line is the mean of ½ (prediction − y)², so it is the sum of squares divided by 2 n.
- Penalties count next to the *mean* of the cost, not next to the sum. `alpha` of scikit-learn is n times as large.
- With a weight for class 1 the cost is still divided by the number of rows, not by the sum of the weights.
- `1/2x` in a formula means (1/2) · x.
- AIC of a forecast is n · ln(RSS / n) + 2 (k + 1). Other programs add constants, so only differences compare.
- Forecast bands take 1.96 standard errors, also for short series, where Student's t would be wider.
- The particle filter uses the first sighting twice: to place its guesses, and to weigh them.
- A nonlinear boundary value problem may have several solutions. The one reached from 0 is shown.
- CMA-ES takes the constants of Hansen's tutorial. His newer programs learn the shape and the width with slightly others.
- SAM, AdaBelief and LAMB add their tiny number, 1e-8, at the place where Adam does.
