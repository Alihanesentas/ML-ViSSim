"""Writes `docs/validation.md`: what is compared with what, how far it is off, and what is open.

cd backend && python -m tests.unit.validation_page
"""

import re
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))

from reference_checks import CHANCE, CHECKS, METHOD, ROUNDING

PAGE = Path(__file__).parents[3] / "docs" / "validation.md"

# Comparisons with something outside the app that have a test of their own: what, with what, where.
ELSEWHERE = [
    ("Cost, slope and curvature of the models with data", "60 digits (`decimal`), fractions",
     "test_exact.py::test_every_step_is_measured_exactly", ("model neuron", "model curve_regression")),
    ("Lowest point of the neuron", "scan and Nelder–Mead of SciPy",
     "test_lowest_point.py::test_one_neuron", ("model neuron",)),
    ("Lowest point of two terms, also with a robust error or an L1 penalty",
     "`least_squares` of SciPy, KKT conditions, `ElasticNet`",
     "test_lowest_point.py::test_two_terms", ("model curve_regression",)),
    ("AdaGrad, RMSProp, Adadelta, Rprop, Adam, AdamW, Nadam, AMSGrad, Adamax, RAdam, momentum",
     "recorded paths of PyTorch 2.16", "test_more_algorithms.py::test_the_same_path_as_pytorch",
     tuple(f"algorithm {n}" for n in ("AdaGrad", "RMSProp", "Adadelta", "RProp", "Adam", "AdamW",
                                      "Nadam", "AMSGrad", "Adamax", "RAdam"))),
    ("CMA-ES: 30 steps in three directions",
     "recorded steps of `purecma`, by the author of the method, with the width by the formula of his tutorial",
     "test_outside.py::test_cma_es_walks_like_the_program_of_its_author", ("algorithm CMAES",)),
    ("Particle swarm: 30 steps of 12 points", "recorded steps of scikit-opt 0.6.6",
     "test_outside.py::test_the_swarm_flies_like_that_of_scikit_opt", ("algorithm ParticleSwarm",)),
    ("Self-organizing map: 8 steps of the net", "recorded batch steps of SuSi 1.4.3",
     "test_outside.py::test_the_net_of_neurons_moves_like_that_of_susi", ("lab dimensions som",)),
    ("Conjugate gradient", "two steps are enough on a parabola",
     "test_more_algorithms.py::test_conjugate_directions_need_two_steps_on_a_bowl",
     ("algorithm ConjugateGradient",)),
    ("Newton's method", "one step is enough on a parabola",
     "test_algorithms.py::test_newton_needs_one_step_for_a_bowl", ("algorithm Newton",)),
    ("Trust region: the step", "every place inside a circle",
     "test_more_algorithms.py::test_the_lowest_place_inside_a_circle", ("algorithm TrustRegion",)),
    ("Standard errors and 95 % regions", "600 collections of data",
     "test_uncertainty.py::test_the_region_holds_the_truth_95_times_in_100", ()),
    ("Differential equations", "solutions known as a formula, and the order of the error",
     "test_reference.py::test_the_error_shrinks_as_the_theory_says", ()),
    ("Networks that go wrong with an equation: the solutions they are measured against", "Runge–Kutta",
     "test_law_labs.py::test_the_solutions_are_those_of_runge_kutta",
     ("lab astray at_once", "lab astray longer", "lab astray moving")),
    ("One network for every setting: the solutions it is measured against", "Runge–Kutta",
     "test_law_labs.py::test_the_solutions_for_every_k_are_those_of_runge_kutta",
     ("lab family together", "lab family alone", "lab family copied")),
    ("Finding the law: which terms, and their numbers", "the law the measurements were made with",
     "test_law_labs.py::test_the_law_behind_the_measurements_is_found",
     ("lab law slopes", "lab law weak")),
    ("Finding the law of hares and lynx", "a published Bayesian fit (case study of Stan)",
     "test_law_labs.py::test_hares_and_lynx_agree_with_a_published_fit", ("lab law weak",)),
    ("Keeping the energy: the right movement", "the time of a swing as an elliptic integral, and its energy",
     "test_law_labs.py::test_the_right_pendulum_has_the_right_period",
     ("lab energy ordinary", "lab energy keeper")),
    ("Layers that flow: how a small piece grows", "the formula of Liouville, from the divergence along the way",
     "test_flow_lab.py::test_a_small_piece_grows_as_liouville_says",
     ("lab flow flow", "lab flow jumps")),
    ("Where to measure next: how unsure it is",
     "the doubt in the two unknown numbers of the law, without a network",
     "test_doubt_lab.py::test_the_doubt_is_that_of_the_two_unknown_numbers",
     ("lab doubt bayes", "lab doubt many", "lab doubt free")),
    ("Draw it, solved at once: the spring under a weak push",
     "the formula for a spring that does not get stiffer",
     "test_operator_lab.py::test_a_weak_push_moves_the_spring_as_the_formula_says",
     ("lab operator deep", "lab operator nearest")),
    ("Draw it, solved at once: warmth along a rod", "a solution known as a formula",
     "test_operator_lab.py::test_the_rod_agrees_with_a_known_solution",
     ("lab operator matrix",)),
    ("How far ahead: how fast a tiny distance grows", "the published value 0.9056 (Viswanath)",
     "test_chaos_lab.py::test_a_tiny_distance_grows_as_fast_as_published",
     ("lab chaos law", "lab chaos echo", "lab chaos powers")),
    ("The error that falls twice: the last weights",
     "`lstsq` of NumPy, the equations of ridge, and gradient descent step by step",
     "test_twice_lab.py::test_the_weights_agree_with_other_ways_to_them",
     ("lab twice smallest", "lab twice penalty", "lab twice descent", "lab twice whole")),
    ("Keeping it upright: how fast a hanging pole swings on a free cart", "a formula of mechanics",
     "test_balance_lab.py::test_a_hanging_pole_swings_as_fast_as_the_formula_says",
     ("lab balance slopes", "lab balance trying")),
    ("Keeping it upright: the formula LQR", "the cost of all steps, added up one by one",
     "test_balance_lab.py::test_the_formula_costs_what_the_riccati_equation_says",
     ("lab balance formula",)),
    ("Integrals in formulas", "`quad` of SciPy",
     "test_script.py::test_an_integral_is_the_one_of_scipy", ()),
    ("Typed-in line, ridge, lasso, logistic regression", "NumPy, scikit-learn",
     "test_playground.py::test_a_penalty_gives_the_ridge_and_the_lasso_of_scikit_learn", ()),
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
    ("Gradient boosting", "loss of scikit-learn",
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
    ("Boosted curves", "loss of scikit-learn",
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
    ("Flow", "it can be undone, and its density adds up to 1",
     "test_lab_models.py::test_a_flow_can_be_undone_and_its_chances_add_up_to_one",
     ("lab making flow",)),
    ("Kalman filter", "one large Gaussian over all moments",
     "test_lab_models.py::test_the_kalman_filter_is_the_exact_answer", ("lab tracking kalman",)),
    ("PageRank", "eigenvector from NumPy",
     "test_lab_models.py::test_page_rank_is_the_first_vector_of_the_walk", ("lab ties importance",)),
    ("Label spreading", "the equation of its end",
     "test_lab_models.py::test_label_spreading_ends_where_the_equation_says",
     ("lab ties spreading",)),
    ("Alternating least squares", "a table without noise is filled exactly",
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
    ("word2vec: slopes", "measured slopes",
     "test_new_labs.py::test_the_slopes_of_a_word_are_the_measured_ones",
     ("lab meaning skip", "lab meaning bag")),
    ("Counting words", "a small table by hand",
     "test_new_labs.py::test_pairs_and_surprise_are_what_counting_by_hand_gives",
     ("lab meaning counting",)),
    ("Networks: slopes", "measured slopes",
     "test_network.py::test_backpropagation_agrees_with_the_cost", ("model network",)),
    ("Transformer: slopes", "measured slopes",
     "test_attention.py::test_every_slope_agrees_with_the_measured_one", ()),
    ("GAN: slopes", "measured slopes",
     "test_gan.py::test_the_slopes_of_both_losses_are_the_measured_ones", ()),
    ("Diffusion: walks", "a cloud whose answer is known as a formula",
     "test_diffusion.py::test_walks_through_a_cloud_with_a_known_answer", ()),
]  # fmt: skip

# What has no reference from outside, and what is known about it all the same.
OPEN = [
    ("Stochastic gradient descent, steepest descent, coordinate descent",
     "only by what they must do: every row once per epoch, right angles between steps, one number at a time",
     tuple(f"algorithm {n}" for n in
           ("StochasticGradientDescent", "SteepestDescent", "CoordinateDescent"))),
    ("Brute force, random search, own rule",
     "simple enough to be tested by their promises: it never climbs, a typed rule walks like the built-in one",
     tuple(f"algorithm {n}" for n in ("BruteForce", "RandomSearch", "OwnRule"))),
    ("The step rules of differential evolution and the genetic algorithm",
     "above only that they use nothing but the order of costs. Their steps are not compared with another "
     "program, only with a second version of our own", ()),
    ("Bayesian optimisation: which place is chosen",
     "the guess and the doubt are checked, the choice from fixed places is a decision of this app", ()),
    ("Plans for the learning rate", "the shapes are our own; only their range and direction are tested", ()),
    ("Adafactor", "simplified; compared with RMSProp in the one case in which both must agree",
     ("optimizer adafactor",)),
    ("The moves of t-SNE and UMAP on the plane",
     "the chances, the ties and the curve are checked, the picture is not. UMAP pushes every pair instead of a few "
     "that are drawn, so it differs from the published program on purpose", ()),
    ("How a self-organizing map begins and how fast it draws in",
     "each step is checked, but the plan from half a side to 0.4 ties is our own", ()),
    ("Which picture a Hopfield network ends in",
     "the ties are checked and the energy only falls, but the known pictures are drawn and not random, so no formula "
     "says how many fit", ()),
    ("Learning of the Boltzmann machine",
     "contrastive divergence is no exact slope. Energy and chances are checked, not the way it learns", ()),
    ("Matrix factorization one by one", "only by its examples", ("lab tables one_by_one",)),
    ("Bandits: Thompson, upper bounds, gradient",
     "the counting of losses is checked with a player who chooses by lot. How good these rules are is not "
     "compared with published numbers",
     ("lab bandits thompson", "lab bandits bounds", "lab bandits gradient")),
    ("Agents of the lab *world*",
     "the true values are checked against many walks and the clipped loss of PPO against its measured slope. "
     "The learning is only tested by whether it finds a good way",
     tuple(f"lab world {n}" for n in ("actor_critic", "reinforce", "ppo", "deep_q", "dyna",
                                      "double_q", "monte_carlo", "tree_search"))),
    ("Graph network, full and straight network for digits",
     "slopes come from the same tested rules; what they learn has no reference",
     ("lab ties convolution", "lab digits full", "lab digits straight")),
    ("What trained networks end with",
     "it depends on the seed. Slopes and steps are checked, the end is not comparable with another program", ()),
    ("Built-in tables", "that the values were copied rightly from their source is not tested here", ()),
    ("The pictures in the browser", "the browser tests look at what is drawn, not at every number", ()),
]  # fmt: skip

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
        cells = (one.method, one.reference, one.quantity, short(error), short(one.tolerance))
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
        *(f"| {what} | {source} | `{test}` |" for what, source, test, _covers in ELSEWHERE),
        "",
        "## Not checked from outside",
        "",
        "| What | What is known |",
        "| --- | --- |",
        *(f"| {what} | {known} |" for what, known, _covers in OPEN),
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
    print(f"written: {PAGE}")
