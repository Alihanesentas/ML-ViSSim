# How exact it is

[Back to the start](../README.md) · [What the numbers are checked against, with every error, and what is not checked](validation.md)

- Every step also returns `gradient_norm`, `excess_cost` (height above the lowest possible cost) and
  `converged`. A walk has arrived when going on could lower the cost by no more than a millionth of
  a millionth of its typical size. Watching the cost is not enough: with a learning rate of 0.001 it
  changes by less than 0.0001 per step long before the lowest point, at 1.5 times the lowest cost.
- The small network has 19 numbers with its usual settings, and its surface is a cut through the results of three real
  trainings. Its slope comes from backpropagation. A walk stays in the cut, which the page says.
- The settings of a model change its real cost, slope and lowest point, not only the picture. An L1
  penalty folds the surface along both axes, and its lowest point is searched on every side of the folds,
  so a number that becomes zero is exactly zero. While the surface moves into a new shape, balls and
  paths move with it; the numbers next to it are always those of the backend.
- The slope of a typed-in function is exact as well: it follows the rules of calculus through the
  formula instead of comparing two costs. Typed in, the built-in models give the same path.
- The page *Playground* has exact slopes and an exact curvature for up to 120 weights, through sums, cases,
  slopes and integrals as well. They are compared with measured slopes and with a second way of calculating them, integrals
  with SciPy (they are taken at 16 places after Gauss and Legendre), the lowest points with least squares of NumPy and the logistic
  regression of scikit-learn. The view *Neurons* is calculated from the same steps: the parts of its neurons add up to
  the network, and those of its equations to the cost. A network that solves an equation is an approximation, so the page says how far it
  is off a classical numerical solution on the rows, at most. That one is itself
  calculated on several grids until two of them agree to a hundredth of its height at 99 of 100 places. If they do not,
  the page says that there is nothing to compare with. It is tested with 20 exact solutions
  (`tests/unit/test_playground.py`, `tests/unit/test_script.py`, `tests/unit/test_equations.py`,
  `tests/unit/test_reference.py`).
- Without a solution to compare with, that page looks for signs against an answer (`services/playground/trust.py`). The limits
  were set on 336 trainings with 24 laws and ranges, where they found 93 % of the wrong answers (more than 5 % off) and called no
  right one (less than 2 % off) wrong. On 128 trainings with 8 other laws they found 84 %, and again no right one was called wrong.
  Every answer was asked against four others, drawn four times. Three signs without other networks found 39 % and 45 %.
- The test in the playground scales the columns and chooses settings from the rows that are learned from alone. Changing the rows that
  are held back changes nothing in what is learned. The interval of a difference is the corrected one of Nadeau and Bengio, divided
  among all others that are compared: splits share most of their rows, and the usual interval would be far too narrow. A typed-in
  line gets the errors of the linear regression of scikit-learn. Among models that are equally good a difference is
  rarely claimed (`tests/unit/test_fair_test.py`).
- A run says where it ended: `minimum`, `local_minimum`, `saddle`, `diverged`, `step_limit`,
  `finished` (a search has tried everything) or `outside` (a valley beyond the range of an own function).
- Every step returns a `state` text to send back with the next one. It holds the exact position and
  what the algorithm remembers, so a client that rounds to single precision still
  gets exactly the path of an unbroken run.
- Every step of a walk was measured a second time with 60 digits, for all models that learn from data.
  The cost agrees to 14 digits, the slope to 13. The height above the lowest cost agrees to 4 digits
  even where it is only 10⁻²⁰ of a typical cost. Subtracting two costs would give nothing but rounding
  errors there (`tests/unit/test_exact.py`).
- Every algorithm is written twice: in `algorithms/` for the app and in `recipes/` as a short function that needs nothing
  of it. Both walk the same path to seven digits, on several surfaces (`tests/unit/test_recipes.py`). Eleven of them are also compared
  with recorded paths of PyTorch, to nine digits (`tests/unit/test_more_algorithms.py`). CMA-ES walks like the program of its author, the
  particle swarm like scikit-opt, and the net of a self-organizing map like SuSi, all with the same draws of chance
  (`tests/unit/test_outside.py`). Those that networks learn with are compared with PyTorch and pytorch-optimizer as well.
- An epoch is one round through the data. Stochastic gradient descent shuffles the rows for every
  epoch and reads each of them once; all other algorithms read all rows in every step. The cost shown
  is always that of all rows, never of the few that were just read.
- `GET /analyze` returns the lowest point, the curvature, the largest learning rate that still
  works, one that suits the data, and how well the slope formula agrees with the cost itself.
- `GET /analyze` also says how well the data fixes the lowest point: standard errors, the region that
  holds the true one 95 times in 100, and the cost below which a walk only fits noise. This was
  checked by collecting data 600 times with even noise, uneven noise and outliers.
- Algorithms are compared from many starts, by the steps to a cost close to the lowest one and by
  how often they read all the data. A step of Newton's method reads it twice, a step of stochastic
  gradient descent only in part.
- Tables of up to 100,000 rows give the same surface as the direct sum over all rows, to twelve
  digits, and to six for logistic regression. Only the comparisons over many starts or settings use
  a random part of a large table, and they say so.
- Settings of models without a surface are judged by rows the model has not seen (five parts, each
  predicted from the others). Every error has a standard error, and settings that the data cannot
  tell apart are not ranked: the simplest of them is proposed.
- Inertia never rises and the likelihood of a mixture never falls, to the last digits a computer
  keeps. A group may not become narrower than a set width: it is raised to it along its own axes, which
  is the most likely group allowed, instead of adding something to every spread. The ends of k-means,
  EM and DBSCAN agree with those of scikit-learn from the same start (`tests/unit/test_clusters.py`).
- The classifiers are compared with scikit-learn (`tests/unit/test_borders.py`): the same trees, the same chances for
  naive Bayes, LDA, QDA and neighbours, the same errors for AdaBoost and the same loss for gradient boosting. The
  support vectors agree with libsvm to the accuracy at which the search stops. The test points are never learned from.
- The labs are checked in another way wherever there is one: against scikit-learn, SciPy and libsvm for curves, groups
  and densities, against one large Gaussian for the Kalman filter, against the eigenvector for PageRank, against
  thousands of walks for the worth of an agent's way. The slopes of every network agree with measured ones
  (`tests/unit/test_lab_methods.py`, `tests/unit/test_lab_models.py`). The outlier factor and the isolation forest are
  compared with scikit-learn, ARIMA with a search by SciPy, and the bands of the forecasts with 20,000 futures of the
  same model (`tests/unit/test_new_labs.py`).
- The labs *PINN failure modes* and *Parametric PINN* measure every network against the solution as a
  formula. The formulas are compared with Runge–Kutta, and what the examples say about how many networks succeed is counted again in every run of the tests
  (`tests/unit/test_law_labs.py`).
- The lab *Equation discovery (SINDy)* knows the law its measurements were made with and shows it. For the counted hares and lynx nobody
  knows it. There the numbers are compared with the published ones of a Bayesian fit by the authors of Stan: 0.55, 0.028,
  0.80 and 0.024 with an uncertainty of about 0.06, 0.004, 0.09 and 0.004. The lab finds 0.53, 0.025, 0.92 and 0.026.
- In the lab *Hamiltonian neural network* the right movement is calculated with Runge–Kutta in steps of 0.05. The energy of the
  pendulum stays the same to a few millionths, and the time of a swing agrees with the elliptic integral.
- In the lab *Neural ODE and ResNet* the picture and the counts of the neural ODE come from 60 steps of Runge–Kutta, whatever
  number of steps it had in its training. Both counts are shown. Carried back from the end, every point arrives where it began.
- In the lab *Cart-pole control* cart and pole move in steps of 0.04 s with the midpoint rule, and in every step
  the motor gets a new order. Without a force the energy stays the same to 0.05 of 10 in ten seconds. The pole is a
  weight at the end of a rod of 1 m without weight, nothing rubs, and at the end of the rail the test is over. "Hours of practice"
  are the simulated time of all movements that a training used, not the time you wait for it.
- In the lab *PINN uncertainty* the band of the Bayesian PINN is exact for its network: 200 neurons that stay as they began,
  and a last layer whose chances are calculated. The band is twice the standard deviation to both sides. With a law that holds,
  the truth lay in it nearly every time, so it is a little too careful. The swing and the greenhouse are made up, not measured.
- In the lab *Operator learning (DeepONet)* the spring is calculated with Runge–Kutta in steps of 0.025, and the rod with its formula.
  Equations as small as these are solved just as fast without a network. The gain comes where one calculation takes hours. How
  unusual a push is, is its distance from the examples, measured in the bends that they are made of.
- In the lab *Forecasting chaos (Lorenz)* the weather of Lorenz is calculated with Runge–Kutta in steps of 0.01. A forecast counts as lost when it
  is off by 40 % of the size of the butterfly. Numbers in a computer have about 16 digits, so after some 35 units of time even the
  line called right is only one possible weather. The forecasts are compared with each other in the same arithmetic.
- In the lab *Double descent* the last weights are calculated, not trained, and ten billion steps of gradient descent
  are one formula. Only the method *All weights trained* walks every step. How high the peak is, changes much with the points, so
  the pale line shows the middle of 20 collections.
- In the lab *Evolutionary algorithms* every place asked for its height counts as one try, also those of the first group, and a
  generation that has begun is finished. "Arrived" means closer than 0.05 to a lowest place, on a square from −2 to 2. With
  several pairs of numbers every pair has to be that close. The 20 other seeds are really run, for every setting.
- In the lab *Ant colony optimization (TSP)* "the shortest way known" comes from a long search of its own: untie, cut into four pieces, untie
  again, from three starts. With 11 cities it is always the exact one, and for the 52 places in Berlin it is the published one. With 60 cities
  it may be a few thousandths too long. If a method finds a shorter way, that one counts. The nearest city and 2-opt stand
  beside the ants because they need no learning and only a moment.
- In the lab *Swarm optimization* the constants are those of the papers, for a ground from −2 to 2. Particles may fly over the edge, and out
  there nothing is tried. The bees of the *Bees Algorithm* search a patch that shrinks, which its authors added a few years later.
  Bacteria do not call each other: that part of the paper is left out. Stochastic diffusion was made for finding
  a pattern. Here everyone judges one pair of its numbers against somebody else.
- The rules in the lab *Nature-inspired metaheuristics* are those of the papers. Lengths that a paper gives as a number of its own are
  scaled to a ground from −2 to 2. Whom each one is close to is what the critical papers say for harmony search, fireflies, bats,
  cuckoos, grey wolves, whales, moths, ant lions, gravitational search and biogeography. For the others it is our own reading of the rule.
- Which of them are drawn to the middle agrees with the list of Kudela (2023) for 25 of the 29 that are in it. Salps, dragonflies
  and Jaya are on his list, and here the difference is small. The fireworks are not on it, and here they are drawn to the middle, as others
  have found.
- In the lab *Genetic algorithms on bit strings* the best row is always known: the one for the bag is calculated over all choices (dynamic programming). The groups of ECGA
  have at most six bits, and a bit of BOA depends on at most three others. Of large groups sixty rows are drawn, evenly from the best to the worst.
- In the lab *Swarm intelligence* the ants use the chance that was measured in the experiment, but they do not turn back half way, as real ones sometimes do.
  With two places the tubes of the slime mould grow as fast as their flow, and it is proven that only the shortest way is left then. It takes
  forever, so a way within half a percent counts as the shortest. With more places the growth has a limit.
- In the lab *Symbolic regression* a formula has found the points when it is closer than 0.01 to every one of them, the usual limit for these tests.
  Whatever is divided by nothing is one, as Koza had it. The numbers 1 and 2 are given, all others have to be built from them.
- In the lab *Neuroevolution* one look means that one network answers for all points once. A step along the slope is one look too, though
  it takes about three times as long. "Right" is strict: every point has to be on its side. HyperNEAT was made for networks with
  thousands of links. The one that it paints here has 48, so what it is good at cannot be seen.
- In the lab *Multi-objective optimization* the area is measured up to 1.1 in both goals and given in percent of the area under the known border. Even
  40 perfect answers don't reach 100, since the steps between them are lost. The tests ZDT1, ZDT2 and ZDT3 are used with 2 to 30 numbers. The
  papers use 30.
- In the lab *Novelty search* a robot makes 80 steps, has five eyes that see at most as far as the maze is wide, and stops a little
  before a wall. The network has four hidden nodes and is not grown, other than in the paper on novelty search, where NEAT makes it. What
  the eyes see is worked out before, for a grid of 128 by 128 places and 128 directions.
- In the lab *Coevolution* a chase takes at most 90 moves and always begins at the same two places. Small differences between two computers grow
  in it, so the percentages for hunters and prey can differ by some points from one computer to another. The sorting networks stop at
  the first one that sorts everything and are not made shorter after that.
- In the lab *Learning classifier systems* XCS and ZCS follow the published formulas, with boxes in place of patterns of zeros and ones. XCS swallows
  smaller rules in both of the ways that are described. Rules that are always wrong are of use to it too, but they are not drawn.
- In the lab *Catastrophic forgetting* the springs of EWC come from the squared slopes of the cost (Fisher), those of the table from their full products.
  Both take the network to be straight near its weights, so they are exact only without hidden neurons. For digits the table is made from 60 examples of each pair.
- In the lab *Adversarial examples* the pictures have only 8 by 8 dots, so the changes can be seen. The well-known pictures in which nobody sees a
  difference have thousands of dots. DeepFool measures by the dot that changes most, and may go a little beyond the smallest change.
- In the lab *Network pruning* the harm of a cut is taken from the squared slopes (Fisher), which is the bend of the cost only without
  hidden neurons or where the network has learned well. All connections compete with each other, not layer by layer as with the lottery ticket of Frankle and Carbin.
- In the lab *MCMC sampling* all methods get the same number of looks at the hill, whether for its height or its slope. Gibbs is the
  exception: one of its looks takes in a whole line. The first tenth of every walk is not counted. The shares to compare with are sums over a fine net.
- In the lab *Meta-learning (MAML)* the bend that MAML needs is measured with two more slopes close to each other. It agrees with the cost after
  the step to seven digits. The published tests use waves up to a height of 5, here it is 2, and the practice is kept short so that it is quick.
- In the lab *Active learning* the learner with the soft hills gets its doubt from the bend of its cost (Laplace), the network from five
  trainings with other first weights. After every answer the learner begins anew. With another processor single questions can come in another order.
- In the lab *Self-supervised learning* a network goes down to two numbers at once, so that one can see them. The published methods learn 128 numbers,
  and t-SimCNE goes to two only at the end. PCA is here fitted to the same digits.
- In the lab *Knowledge distillation* the slopes are multiplied by the squared heat, as in the paper, so that the heat does not change how fast it learns.
  Only the first pictures have a name for the student. The teacher has learned with all 1300.
- UMAP calculates the push between all pairs, where the usual program draws some of them by lot. The pictures are
  therefore alike, not equal. The digits are the 1797 test digits of the UCI set that comes with scikit-learn.
- The diffusion model is measured against the best possible answer, which is known as a formula for a
  given set of points: the page shows the lowest loss that can be reached at all. The distance to real
  points is a sliced Wasserstein distance to 20 fresh clouds, and the same distance between real
  clouds stands next to it. The network calculates with 4-byte numbers.
- The two rivals are judged by the same distance, and by how many parts of the shape get at least a quarter of
  their even share of points. The slope of the WGAN penalty is exact and agrees with measured slopes for every
  single number. The game itself is chaotic: the last digits of another processor lead to another game after a
  few hundred steps, on the same computer it is always the same.
- The transformer is tested on up to 400 sequences that its training never draws, or on the last fifth
  of a text. An answer counts only if every symbol of it is right. Its slopes agree with measured
  ones for every single number, and a second, slow version written from the formula gives the same
  attention. It learns with 4-byte numbers; the weights shown are calculated with 8 bytes.
- `GET /get_cost_surface?resolution=20&bound=10` also returns `accuracy`: how far the flat triangles
  lie from the true surface. With 20 points per side that is up to 0.28, three times the lowest cost
  of the default data; with 100 points it is 0.01.
- The prediction intervals of the lab are counted out on rows they have not seen. With a nominal 90 % the cross-validated one holds between 87.5 and
  95 % over 40 tables, also with heavy tails and with a model of the wrong form. The least squares formula holds 90 % for a right
  model with normal noise, and fewer where the noise is uneven.
