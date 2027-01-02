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
| <a id="algorithm-gradientdescent"></a>Gradient descent, momentum, Nesterov | the published rules in exact fractions | 40 steps on a parabola | 1.1e-16 | 1.0e-13 | 40 steps of a few roundings each, and the bowl damps them | last digits |
| <a id="algorithm-lamb"></a>SAM, AdaBelief, Lion, LAMB | the rules of the papers (Foret 2021, Zhuang 2020, Chen 2023, You 2020), written anew | 30 steps on a parabola | 3.6e-08 | 1.0e-06 | LAMB: the paper adds 1e-6, the app 1e-8, to slopes of about 1 | approximation |
| FTRL-Proximal | its definition (McMahan 2013): the lowest point of a sum over all steps, by bisection | 25 steps, 3 settings | 3.9e-16 | 1.0e-12 | 25 steps of sums and roots | last digits |
| <a id="algorithm-bfgs"></a>BFGS and L-BFGS | the secant equation and the end after n steps on a parabola (Nocedal and Wright, 6.1) | guess of the curvature after every step, 6 weights | 1.3e-14 | 1.0e-10 | ε times the condition of the curvature, 100, times the 36 numbers of the table | last digits |
| <a id="algorithm-neldermead"></a>Nelder–Mead | scipy.optimize.minimize from the same triangle | the lowest corner after each of 60 steps on Himmelblau | 2.5e-16 | 1.0e-13 | the same sums in the same order | last digits |
| <a id="algorithm-simulatedannealing"></a>Simulated annealing | Boltzmann's distribution: at an even heat T the mean height over a round bowl is T | mean height over 24,000 steps | 0.14 | 4.5 | standard errors, from the means of 40 parts; by chance beyond it 1 time in 15,000 | chance |
| CMA-ES, differential evolution, genetic algorithm, particle swarm | they only compare costs, so any rising function of the cost leaves the walk as it is | 25 steps on Himmelblau and on 10 + 2 · cost | 0 | 0 | the walks must be the same bit by bit | last digits |
| <a id="algorithm-bayesiansearch"></a>Bayesian optimisation | GaussianProcessRegressor of scikit-learn (Matérn 5/2) and the normal distribution of SciPy | guess, doubt and chance at 200 places | 3.5e-15 | 1.0e-08 | ε / 1e-6, the number that keeps the table solvable, times 12 places, and a root of it | last digits |
| <a id="optimizer-muon"></a>Muon, Adam, AdamW, LAMB and SAM for networks | scipy.linalg.polar, and the rules of the papers layer by layer | 5 steps of a network with 2 layers | 4.9e-07 | 1.0e-06 | LAMB: the paper adds 1e-6, the app 1e-8, to slopes of about 1 | approximation |
| <a id="agent-q"></a>True values of a maze | linear programming with SciPy (HiGHS): the least values that no move can beat | value of every free place, 3 mazes, slippery floor | 4.5e-12 | 1.0e-06 | HiGHS keeps every condition to 1e-7, and with a discount of 0.9 that adds up ten times | last digits |
| LSTM and GRU | the equations of Hochreiter and Schmidhuber with a forget gate, and of Cho, number by number | states over 12 moments | 2.2e-16 | 1.0e-13 | 12 moments of sums over 6 numbers | last digits |
| Variational autoencoder | the integral of p · log(p / q) with SciPy | distance of the codes from noise | 1.9e-16 | 1.0e-09 | quad is asked for 1e-10 | last digits |
| <a id="lab-patterns-hopfield"></a>Hopfield network | coins: the other pictures push a dot (p − 1)(n − 1) times by chance, a binomial distribution | how often a dot of a learned random picture wants to turn over, in 2 × 2,000 networks | 1.2 | 4.5 | standard errors, from the 2,000 networks; by chance beyond it 1 time in 70,000 | chance |
| <a id="lab-patterns-modern"></a>Modern Hopfield network | the published energy (Ramsauer and others, arXiv:2008.02217) and scipy.optimize.minimize | where it ends from a damaged picture, for 4 numbers of pictures and sharpnesses | 9.4e-11 | 1.0e-06 | the energy is flat at its lowest point: ε in the height is √ε in the place, times 64 dots | last digits |
| <a id="lab-patterns-boltzmann"></a>Restricted Boltzmann machine | the sum over all 2⁸ states of the hidden neurons | free energy, and the chance of every hidden neuron | 9.4e-16 | 1.0e-12 | sums of 64 weights inside an exponential function | last digits |
| Convolutional network for digits | scipy.ndimage.correlate | maps of 4 windows over 5 digits | 0 | 1.0e-13 | sums of 9 products | last digits |
| <a id="lab-dimensions-umap"></a>UMAP | scipy.optimize.least_squares, as the authors do it | a and b of the curve 1 / (1 + a d²ᵇ), 4 settings | 2.3e-05 | 5.0e-04 | ten lines of the last grid of the search, which lie 5e-5 apart, for a diagonal valley | approximation |
| <a id="lab-tracking-hidden"></a>Hidden Markov model | forward algorithm over all 1600 fields as one long list, in logarithms | expected place at 40 moments, with wrong and missing sightings | 1.8e-15 | 1.0e-11 | 40 products of tables with rows that add up to 1 | last digits |
| <a id="lab-tracking-particles"></a>Particle filter | one large Gaussian: the exact answer when no sighting is wrong | expected place at 25 moments, mean of 40 seeds | 2.5 | 5 | standard errors; 50 numbers, by chance beyond it 1 time in 1,600 | chance |
| <a id="lab-forecast-smoothing"></a>Exponential smoothing | the equations of Holt and Winters with level, slope and season, number by number | surprises, level, slope and season, 3 settings | 4.4e-16 | 1.0e-12 | 60 moments of a few sums each | last digits |
| <a id="lab-forecast-regression"></a>Forecast with a line and waves | a line and one number for every place in the season, solved with the pseudoinverse of NumPy | forecasts and their standard errors with all 6 waves, 48 moments | 8.3e-15 | 1.0e-10 | ε times the squared condition of the table, about 100, times 48 rows | last digits |
| <a id="lab-bandits-greedy"></a>Machines that pay by chance | the exact expected loss of a player who chooses by lot | loss after 200 rounds, mean of 200 players | 0 | 4 | standard errors; by chance beyond it 1 time in 16,000 | chance |
| Distance between two clouds of points | scipy.stats.wasserstein_distance, for every side on its own | sliced Wasserstein distance, and the floor | 3.6e-08 | 1.0e-06 | the app adds in single precision: 6e-8, times the size of the numbers | last digits |
| <a id="algorithm-averagedsgd"></a>Mean of a trembling walk (averaged SGD) | the mean of all places of plain stochastic descent, from NumPy | 300 steps | 2.7e-16 | 1.0e-12 | a running mean instead of one sum: ε for each of 300 steps | last digits |
| <a id="algorithm-momentum"></a>AdaGrad, RMSProp, Adadelta, Rprop, Adam, AdamW, Nadam, AMSGrad, Adamax, RAdam, momentum | recorded walks of PyTorch 2.16, in double precision | the place after 40 steps on Himmelblau | 1.6e-12 | 1.0e-09 | Adamax and RAdam add their tiny number, 1e-8, at another place than PyTorch | approximation |
| <a id="algorithm-adabelief"></a>AdaBelief, Lion, SAM, FTRL | recorded walks of pytorch-optimizer 4.1.2, in double precision | the place after 40 steps on Himmelblau | 3.9e-09 | 1.0e-08 | AdaBelief adds its tiny number at another place; SAM divides by the length plus 1e-12 | approximation |
| <a id="algorithm-steepestdescent"></a>Steepest descent, coordinate descent | on a parabola the best length of a step is a fraction, and one number after the other is the method of Gauss and Seidel | 12 steps | 1.7e-16 | 1.0e-13 | on a parabola the slope along a line is straight, so the search ends in its lowest point | last digits |
| <a id="algorithm-conjugategradient"></a>Conjugate gradient | the lowest point of a parabola from numpy.linalg.solve: it has to be reached after as many steps as weights | 2 weights after 2 steps, both kinds | 2.6e-16 | 1.0e-13 | on a parabola the slope along a line is straight, so the search ends in its lowest point | last digits |
| <a id="algorithm-newton"></a>Newton's method | Newton's rule on Himmelblau in exact fractions | 5 steps from (3.5, 2.5) | 1.3e-16 | 1.0e-13 | each step halves the wrong digits of the one before, so only the last rounding stays | last digits |
| <a id="algorithm-trustregion"></a>Trust region: the step | the bend that puts the step on the edge of the circle (Moré and Sorensen), from scipy.optimize.brentq | 200 parabolas, a third of them bowls | 5.2e-13 | 1.0e-09 | brentq is asked for 1e-14, which is divided by how fast the length changes with the bend | last digits |
| <a id="algorithm-stochasticgradientdescent"></a>Stochastic gradient descent | its rule in exact fractions, on the rows that a step says it reads; every epoch reads each row once | 39 steps, 3 epochs of 200 rows | 6.0e-17 | 1.0e-12 | a mean over 16 rows in every step, and the bowl damps the errors | last digits |
| <a id="algorithm-cmaes"></a>CMA-ES | recorded steps of `purecma` (pycma 4.6.0), by the author of the method, with the width by the formula of his tutorial | middle, width and shape of the cloud after 30 steps in three directions, with the same draws | 8.8e-14 | 1.0e-09 | 30 steps of a few roundings, each of them made larger by the steep valley | last digits |
| <a id="algorithm-particleswarm"></a>Particle swarm | recorded steps of scikit-opt 0.6.6 | best place and middle of 12 points after 10 and 30 steps, with the same draws | 0 | 1.0e-11 | 30 steps of a few roundings each | last digits |
| <a id="algorithm-differentialevolution"></a>Differential evolution | differential_evolution of SciPy (rand1bin), with the same settings and first groups | mean logarithm of the lowest cost after 12 generations on Himmelblau, 400 runs each | 0.94 | 4.5 | standard errors; by chance beyond it 1 time in 150,000 | chance |
| <a id="algorithm-geneticalgorithm"></a>Genetic algorithm | recorded runs of DEAP 1.4.4 with the same parts: the lower of two, a blend, a Gaussian change, and the best one stays | mean logarithm of the lowest cost after 20 generations on Himmelblau, 1500 runs | 0.75 | 4.5 | standard errors; by chance beyond it 1 time in 150,000 | chance |
| <a id="lab-memory-rnn"></a>Plain network with a memory | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | answers, and the slope of the loss in every weight | 2.6e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-memory-lstm"></a>LSTM | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | answers, and the slope of the loss in every weight | 2.1e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-memory-gru"></a>GRU, as Cho and others wrote it | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | answers, and the slope of the loss in every weight | 8.9e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="page-attention"></a>Transformer, with and without its small networks | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | answers, and the slope of the loss in every weight | 7.7e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-digits-convolution"></a>Three networks for digits | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | answers, and the slope of the loss in every weight | 1.8e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-asking-far"></a>Networks that are cut, held, fooled, taught or asked | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | answers, and the slope in every weight and every input | 4.3e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-pruning-harm"></a>Optimal brain damage, and the table of Fisher | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | harm of every cut, and all bends of a softmax loss | 1.9e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-fooled-small"></a>Adversarial examples | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | the direction that hurts the most, for 6 pictures | 0 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-making-flow"></a>RealNVP | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | how likely 6 points are, with the determinant of all derivatives | 1.4e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-making-vae"></a>Variational autoencoder: training | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | both parts of the loss, and their slope in every weight | 2.0e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="page-diffusion"></a>The network of the diffusion model | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | answers, and the slope of the loss in every weight | 4.9e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="page-gan"></a>GAN: classic, saturating, and WGAN with a penalty | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | losses of both sides, their slopes, and the slope of the penalty | 2.2e-10 | 1.0e-07 | the app adds a tiny number to a root, or ends a search for a slope at a small distance | approximation |
| <a id="lab-alike-circle"></a>SimCLR, t-SimCNE, VICReg | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | loss, and its slope in every place | 1.3e-09 | 1.0e-07 | the app adds a tiny number to a root, or ends a search for a slope at a small distance | approximation |
| <a id="lab-teacher-numbers"></a>A student that learns from soft answers | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | slope of the divergence at a heat of 4 | 5.2e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-quick-reptile"></a>MAML, first order and with second derivatives | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | slope after one step of learning, and through it | 9.2e-09 | 1.0e-07 | the app adds a tiny number to a root, or ends a search for a slope at a small distance | approximation |
| <a id="lab-meaning-skip"></a>word2vec | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | loss with 3 words that do not fit, and its slopes | 1.8e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-ties-convolution"></a>Graph network | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | answers, and the slope of the loss in every weight | 4.6e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-world-ppo"></a>PPO: the clipped loss | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | loss of 20 moves, and its slope | 6.0e-17 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-doubt-bayes"></a>Networks for equations | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | values, first and second derivatives, and slopes through all of them | 4.4e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-operator-deep"></a>DeepONet | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | answers, and the slope of the loss in every weight | 7.7e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-flow-flow"></a>Neural ODE and a residual network | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | where 5 points end, and the slope through all steps | 2.0e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| The small network of the first page | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | answers, and the slope of the loss in every weight | 5.6e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="optimizer-adafactor"></a>Adafactor for networks | recorded numbers of PyTorch 2.16, with its own slopes (autograd) | 12 steps | 2.4e-16 | 1.0e-11 | a few rounded sums per value; both sides add up in another order | last digits |
| <a id="lab-world-monte-carlo"></a>Monte Carlo | the exact expected reward after every move, from the chances of the map | its table after 1500 episodes by lot, 10 seeds | 2.8 | 6 | standard errors over 10 seeds; the largest of 68 numbers is above 6 once in 80 times | chance |
| <a id="lab-world-reinforce"></a>REINFORCE and the actor of the actor-critic | the exact slope of the expected reward (policy gradient theorem), from the chances of the map | the push on every like, 1500 episodes, 10 seeds | 3 | 6 | standard errors over 10 seeds; the largest of 68 numbers is above 6 once in 80 times | chance |
| <a id="lab-world-double-q"></a>Double Q-learning and Dyna-Q | linear programming (SciPy), with the rules read from the map once more | both tables, where the ground does not slip | 1.1e-16 | 1.0e-06 | every visit halves the error; 3000 episodes | last digits |
| <a id="lab-world-deep-q"></a>Deep Q-network | linear programming (SciPy), with the rules read from the map once more | what it expects of every field after 200 episodes, mean of 3 seeds | 3.9e-03 | 0.05 | a network with 32 neurons in a layer comes near the table, but is none | approximation |
| <a id="lab-bandits-thompson"></a>Thompson sampling | Bayes' rule and the chance to be the best one, by numerical integration | how often each of 5 machines is chosen, 200,000 draws | 1.2 | 4.5 | standard errors; the largest of 5 is above 4.5 once in 30,000 times | chance |
| <a id="lab-bandits-gradient"></a>Gradient bandit | the exact slope of the expected win | the mean push on every like | 2.9e-15 | 1.0e-12 | a few sums; what is usual must cancel | last digits |
| <a id="lab-bandits-bounds"></a>Upper bounds (UCB) | the loss that Auer, Cesa-Bianchi and Fischer (2002) promise at most | loss of 200 players after 2000 rounds, as a share of it | 0.15 | 1 | a promise and no value: it only has to stay below | approximation |
| <a id="lab-tables-one-by-one"></a>Filling a table one place at a time | least squares for each row and each column (`numpy.linalg.lstsq`) | what a pass changes there, as a part of what it changes at the beginning | 5.4e-05 | 1.0e-03 | the numbers of a row move on while the pass goes on; that grows with the rate, 1e-5 | approximation |
| <a id="lab-zoo-jaya"></a>Jaya | mealpy 3.1.0, 200,000 draws | where 6 of them go, on average, and the average square, 40,000 draws | 2 | 4.5 | standard errors; the largest of 24 is above 4.5 once in 6,000 times | chance |
| <a id="lab-zoo-salps"></a>Salp swarm | mealpy 3.1.0, 200,000 draws | where 6 of them go, on average, and the average square, 40,000 draws | 1.2 | 4.5 | standard errors; the largest of 24 is above 4.5 once in 6,000 times | chance |
| <a id="lab-genes-cooling"></a>Cooling a row of bits | the law of Boltzmann, over all 256 rows | how often each worth is seen while the warmth stays, 400,000 tries | 2.4e-03 | 0.01 | one try depends on the one before, so chance is larger here than for so many draws | chance |
| <a id="lab-genes-genetic"></a>Crossing rows of bits | the chance of every child, over all pairs of parents, cuts and changes (after Vose, 1999) | how often each of 16 children is born, 300,000 births | 3.3 | 4.8 | standard errors; the largest of 48 is above 4.8 once in 13,000 times | chance |
| <a id="lab-offspring-single"></a>One place and one child | the chance to land inside a ball, integrated numerically | how often a child is nearer to the middle, 200,000 children | 0.76 | 4.5 | standard errors; the largest of 3 is above 4.5 once in 50,000 times | chance |
| <a id="lab-offspring-adapting"></a>Steps that are inherited | the published law: the logarithm of a step moves by a bell | how wide the children stand around their parents, 400,000 numbers | 1.1 | 4.5 | standard errors; the largest of 4 is above 4.5 once in 37,000 times | chance |
| <a id="lab-offspring-entropy"></a>Cross-entropy method | the mean and the spread of the best fifth of a bell, as a formula | the next cloud on a slope, 200,000 points | 5.5e-03 | 0.01 | the noise of 40,000 points that stay | chance |
| <a id="lab-offspring-jade"></a>JADE | the published formula, over all it can draw | the average place of 12 children, and its square, 60,000 draws | 2.4 | 4.8 | standard errors; the largest of 48 is above 4.8 once in 13,000 times | chance |
| <a id="lab-zoo-chance"></a>New places, anywhere | the share of the ground that is lower, counted on a fine grid | how often 300 tries get below a height, 4,000 runs | 1.6 | 4.5 | standard errors; the largest of 5 is above 4.5 once in 30,000 times | chance |
| <a id="lab-together-noisy"></a>Order and noise (Vicsek) | the mean of a cosine over the noise, as a formula | order of 200,000 birds that all see each other | 2.4e-03 | 5.0e-03 | the noise of 200 groups of 1000 birds | chance |
| <a id="lab-meaning-counting"></a>Counting and folding words | a table counted word by word, and the best narrow table there is (Eckart and Young) | surprise of all pairs of words, and what folding it to 16 numbers loses | 2.9e-15 | 1.0e-09 | a table of a few dozen words, folded | last digits |
| <a id="lab-front-sums"></a>A sum of both goals | the lowest place of every sum, as a formula | the sum that each of its searches reaches, as a part of the lowest one | 2.8e-12 | 0.02 | each search has only its share of the tries | approximation |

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
| <a id="algorithm-bruteforce"></a>Grid search: points, costs and best grid point on Rosenbrock's surface | `scipy.optimize.brute` without polishing | `test_search_accuracy.py::test_grid_against_scipy` |
| <a id="algorithm-randomsearch"></a>Random search: one-step probabilities on a spherical quadratic | the noncentral chi-square CDF in SciPy | `test_search_accuracy.py::test_random_search_against_noncentral_chi_square` |
| Cost, slope and curvature of the models with data | 60 digits (`decimal`), fractions | `test_exact.py::test_every_step_is_measured_exactly` |
| Lowest point of the neuron | scan and Nelder–Mead of SciPy | `test_lowest_point.py::test_one_neuron` |
| Lowest point of two terms, also with a robust error or an L1 penalty | `least_squares` of SciPy, KKT conditions, `ElasticNet` | `test_lowest_point.py::test_two_terms` |
| <a id="lab-dimensions-som"></a>Self-organizing map: 8 steps of the net | recorded batch steps of SuSi 1.4.3 | `test_outside.py::test_the_net_of_neurons_moves_like_that_of_susi` |
| Standard errors and 95 % regions | 600 collections of data | `test_uncertainty.py::test_the_region_holds_the_truth_95_times_in_100` |
| Differential equations | solutions known as a formula, and the order of the error | `test_reference.py::test_the_error_shrinks_as_the_theory_says` |
| Networks that go wrong with an equation: the solutions they are measured against | Runge–Kutta | `test_law_labs.py::test_the_solutions_are_those_of_runge_kutta` |
| Parametric PINN: the solutions it is measured against | Runge–Kutta | `test_law_labs.py::test_the_solutions_for_every_k_are_those_of_runge_kutta` |
| <a id="lab-law-weak"></a>Equation discovery (SINDy): which terms, and their numbers | the law the measurements were made with | `test_law_labs.py::test_the_law_behind_the_measurements_is_found` |
| Equation discovery (SINDy) of hares and lynx | a published Bayesian fit (case study of Stan) | `test_law_labs.py::test_hares_and_lynx_agree_with_a_published_fit` |
| Hamiltonian neural network: the right movement | the time of a swing as an elliptic integral, and its energy | `test_law_labs.py::test_the_right_pendulum_has_the_right_period` |
| Neural ODE and ResNet: how a small piece grows | the formula of Liouville, from the divergence along the way | `test_flow_lab.py::test_a_small_piece_grows_as_liouville_says` |
| PINN uncertainty: how unsure it is | the doubt in the two unknown numbers of the law, without a network | `test_doubt_lab.py::test_the_doubt_is_that_of_the_two_unknown_numbers` |
| <a id="lab-operator-nearest"></a>Operator learning (DeepONet): the spring under a weak push | the formula for a spring that does not get stiffer | `test_operator_lab.py::test_a_weak_push_moves_the_spring_as_the_formula_says` |
| <a id="lab-operator-matrix"></a>Operator learning (DeepONet): warmth along a rod | a solution known as a formula | `test_operator_lab.py::test_the_rod_agrees_with_a_known_solution` |
| <a id="lab-chaos-law"></a>Forecasting chaos (Lorenz): how fast a tiny distance grows | the published value 0.9056 (Viswanath) | `test_chaos_lab.py::test_a_tiny_distance_grows_as_fast_as_published` |
| <a id="lab-twice-smallest"></a>Double descent: the last weights | `lstsq` of NumPy, the equations of ridge, and gradient descent step by step | `test_twice_lab.py::test_the_weights_agree_with_other_ways_to_them` |
| <a id="lab-balance-slopes"></a>Cart-pole control: how fast a hanging pole swings on a free cart | a formula of mechanics | `test_balance_lab.py::test_a_hanging_pole_swings_as_fast_as_the_formula_says` |
| <a id="lab-balance-formula"></a>Cart-pole control: the formula LQR | the cost of all steps, added up one by one | `test_balance_lab.py::test_the_formula_costs_what_the_riccati_equation_says` |
| <a id="lab-zoo-genetic"></a>Evolutionary algorithms: crossing | the published chances of the spread factor | `test_offspring_lab.py::test_children_of_the_binary_crossover_are_spread_as_published` |
| <a id="lab-zoo-differential"></a>Evolutionary algorithms: differential evolution | SciPy, over 20 seeds | `test_offspring_lab.py::test_differential_evolution_gets_as_low_as_that_of_scipy` |
| Evolutionary algorithms: SHADE and L-SHADE | the published averages, and how fast the group shrinks | `test_offspring_lab.py::test_the_memory_keeps_what_brought_most` |
| <a id="lab-offspring-natural"></a>Evolutionary algorithms: natural evolution strategy | one step of the paper by hand | `test_offspring_lab.py::test_the_cloud_of_natural_evolution_moves_as_the_paper_says` |
| <a id="lab-ants-memetic"></a>Ant colony optimization (TSP): the shortest way | all sets of cities (Held and Karp), and the published way through Berlin | `test_ants_lab.py::test_the_shortest_way_is_the_shortest` |
| <a id="lab-ants-system"></a>Ant colony optimization (TSP): how ants choose | the published chances | `test_ants_lab.py::test_ants_choose_as_often_as_the_formula_says` |
| <a id="lab-ants-colony"></a>Ant colony optimization (TSP): how the scent changes | the published rules, way by way | `test_ants_lab.py::test_the_scent_changes_as_published` |
| <a id="lab-ants-genetic"></a>Ant colony optimization (TSP): crossing two tours | the order crossover, rule by rule | `test_ants_lab.py::test_the_order_crossover_is_that_of_the_books` |
| <a id="lab-zoo-flock"></a>Swarm optimization: the constants of the particles | the formula of Clerc and Kennedy | `test_swarms_lab.py::test_the_pulls_are_those_of_clerc_and_kennedy` |
| <a id="lab-swarms-archive"></a>Swarm optimization: ants without ways | the published chances and widths, over 16 000 throws | `test_swarms_lab.py::test_ants_without_ways_choose_and_throw_as_published` |
| <a id="lab-zoo-cuckoos"></a>Nature-inspired metaheuristics: who is drawn to the middle | the list of Kudela (2023) | `test_zoo_lab.py::test_the_same_ones_are_drawn_to_the_middle_as_published` |
| Nature-inspired metaheuristics: long flights | how often a step of Lévy is longer than another | `test_zoo_lab.py::test_flights_are_as_long_as_those_of_levy` |
| <a id="lab-genes-chance"></a>Genetic algorithms on bit strings: the best row | all rows there are | `test_genes_lab.py::test_the_best_row_is_the_best_of_all` |
| <a id="lab-genes-single"></a>Genetic algorithms on bit strings: one and its child | the exact running time of Böttcher, Doerr and Neumann (2010) | `test_genes_lab.py::test_one_and_its_child_need_as_long_as_the_theory_says` |
| <a id="lab-genes-vector"></a>Genetic algorithms on bit strings: chances that learn | the published steps, by hand | `test_genes_lab.py::test_the_chances_move_as_published` |
| <a id="lab-genes-linkage"></a>Genetic algorithms on bit strings: groups of bits | the groups that were put into the data | `test_genes_lab.py::test_groups_that_are_in_the_data_are_found` |
| <a id="lab-genes-arrows"></a>Genetic algorithms on bit strings: a network of bits | the links that were put into the data | `test_genes_lab.py::test_the_network_finds_what_depends_on_what` |
| <a id="lab-together-bridges"></a>Swarm intelligence: ants on two bridges | the measured chance, and every trace counted | `test_together_lab.py::test_every_ant_leaves_scent_where_it_leaves_and_where_it_arrives` |
| <a id="lab-together-slime"></a>Swarm intelligence: the shortest way through the tubes | the way that Dijkstra's algorithm finds | `test_together_lab.py::test_the_slime_mould_finds_the_shortest_way` |
| <a id="lab-formula-trees"></a>Symbolic regression: every way to write a formula | Python, which calculates the text that is shown | `test_formula_lab.py::test_the_text_of_a_formula_is_what_is_calculated` |
| Symbolic regression: reading a row of signs | the published example | `test_formula_lab.py::test_a_row_is_read_level_by_level` |
| Symbolic regression: reading a row of numbers | a row that was read by hand | `test_formula_lab.py::test_numbers_choose_the_rules` |
| <a id="lab-growing-growing"></a>Neuroevolution: NEAT | the published number of networks for the four corners | `test_growing_lab.py::test_neat_solves_the_four_corners_about_as_fast_as_published` |
| <a id="lab-growing-aging"></a>Neuroevolution: the slope | small steps in every weight | `test_growing_lab.py::test_the_slope_is_that_of_small_steps` |
| <a id="lab-front-sorting"></a>Multi-objective optimization: layers | the definition, one layer after the other | `test_front_lab.py::test_layers_are_those_of_the_definition` |
| <a id="lab-front-surface"></a>Multi-objective optimization: area | a count of 200 000 random places | `test_front_lab.py::test_the_area_is_that_of_many_random_places` |
| <a id="lab-front-parts"></a>Multi-objective optimization: the best area | the integrals of the known borders | `test_front_lab.py::test_the_best_areas_are_the_known_ones` |
| <a id="lab-arms-all"></a>Coevolution: sorting networks | sorting every order of six numbers, and Floyd's network for eight | `test_arms_lab.py::test_who_sorts_zeros_and_ones_sorts_everything` |
| Catastrophic forgetting: the slopes | another program for slopes, value by value | `test_forgetting_lab.py::test_the_slopes_are_those_of_the_other_program` |
| Catastrophic forgetting: springs | learning everything at once, for a model without hidden neurons | `test_forgetting_lab.py::test_without_hidden_neurons_the_whole_table_forgets_nothing` |
| Catastrophic forgetting: ten digits in pairs | the finding of van de Ven and Tolias (2019) that only what is shown again helps | `test_forgetting_lab.py::test_springs_do_not_help_to_tell_all_digits_apart` |
| <a id="lab-fooled-border"></a>Adversarial examples: the smallest change | the formula for a network without hidden neurons | `test_fooled_lab.py::test_without_hidden_neurons_the_smallest_change_is_known` |
| Adversarial examples: the dot that hurts the most | every picture with one changed dot | `test_fooled_lab.py::test_the_dot_that_hurts_the_most` |
| Network pruning: the harm | the bend of the cost, measured | `test_pruning_lab.py::test_the_harm_is_the_bend_of_the_cost` |
| MCMC sampling: the shares | the normal distribution | `test_sampling_lab.py::test_how_often_each_place_should_be_visited` |
| <a id="lab-sampling-metropolis"></a>MCMC sampling: how far the walkers spread | the spread of the hill, 20,000 walkers | `test_sampling_lab.py::test_who_is_already_right_stays_right` |
| <a id="lab-sampling-langevin"></a>MCMC sampling: the error of Langevin's steps | the formula for a bell-shaped hill | `test_sampling_lab.py::test_without_the_question_the_hill_gets_too_wide` |
| <a id="lab-sampling-downhill"></a>MCMC sampling: the slopes | measured differences | `test_sampling_lab.py::test_the_slope_is_that_of_the_hill` |
| Meta-learning (MAML): the slope through a step | differences of the cost after the step | `test_quick_lab.py::test_the_slope_through_a_step` |
| Active learning: the learner | the slope of its cost is 0, and its bend is that of differences | `test_asking_lab.py::test_the_learner_stands_at_the_lowest_place_and_knows_the_bend` |
| Active learning: a border on a line | halving: 10 questions for 1023 places | `test_asking_lab.py::test_on_a_line_every_question_halves_what_is_left` |
| <a id="lab-alike-together"></a>Self-supervised learning: the slopes | measured differences | `test_alike_lab.py::test_the_slope_is_that_of_the_cost` |
| Self-supervised learning: the best places on a circle | partners together and all pairs evenly spread (Wang and Isola) | `test_alike_lab.py::test_on_a_circle_the_best_is_known` |
| Knowledge distillation: the lesson | differences of the cost | `test_teacher_lab.py::test_the_lesson_is_the_slope_of_the_cost` |
| Knowledge distillation: great heat | the limit in the paper of Hinton, Vinyals and Dean | `test_teacher_lab.py::test_great_heat_compares_the_numbers_themselves` |
| Integrals in formulas | `quad` of SciPy | `test_script.py::test_an_integral_is_the_one_of_scipy` |
| Typed-in line, ridge, lasso, logistic regression | NumPy, scikit-learn | `test_playground.py::test_a_penalty_gives_the_ridge_and_the_lasso_of_scikit_learn` |
| Test of a typed-in line | scikit-learn on the same splits | `test_fair_test.py::test_a_line_of_ones_own_is_the_linear_regression_of_scikit_learn` |
| Test: the interval of a difference | the formula of Nadeau and Bengio with SciPy | `test_fair_test.py::test_the_interval_is_the_one_of_nadeau_and_bengio` |
| <a id="groups-means"></a>k-means | scikit-learn from the same start | `test_clusters.py::test_k_means_never_gets_worse_and_ends_like_scikit_learn` |
| <a id="groups-mixture"></a>Mixture of Gaussians | scikit-learn from the same start | `test_clusters.py::test_the_mixture_ends_like_scikit_learn` |
| <a id="groups-density"></a>DBSCAN | scikit-learn | `test_clusters.py::test_dbscan_finds_the_groups_of_scikit_learn` |
| Silhouette, Rand index | scikit-learn | `test_clusters.py::test_the_scores_agree_with_scikit_learn` |
| <a id="border-naive"></a>Naive Bayes, linear and square borders, nearest neighbours | scikit-learn | `test_borders.py::test_the_chances_are_those_of_scikit_learn` |
| <a id="border-tree"></a>Decision tree | scikit-learn | `test_borders.py::test_the_trees_are_those_of_scikit_learn` |
| <a id="border-gradient"></a>Gradient boosting | the loss of scikit-learn | `test_borders.py::test_gradient_boosting_loses_as_much_as_in_scikit_learn` |
| <a id="border-street"></a>Support vector machine | libsvm | `test_borders.py::test_the_street_is_that_of_libsvm` |
| <a id="border-perceptron"></a>Perceptron | scikit-learn | `test_borders.py::test_the_perceptron_makes_the_same_corrections` |
| <a id="border-ada"></a>AdaBoost | scikit-learn | `test_borders.py::test_ada_boost_judges_like_scikit_learn` |
| <a id="lab-curves-gp"></a>Gaussian process | scikit-learn | `test_lab_methods.py::test_a_gaussian_process_is_that_of_scikit_learn` |
| <a id="lab-curves-bayes"></a>Bayesian regression | a Gaussian process of the same powers | `test_lab_methods.py::test_bayesian_regression_is_a_gaussian_process_of_its_powers` |
| <a id="lab-curves-ridge"></a>Ridge and lasso paths | scikit-learn | `test_lab_methods.py::test_the_paths_are_those_of_scikit_learn` |
| <a id="lab-curves-tube"></a>Support vector regression | libsvm | `test_lab_methods.py::test_support_vector_regression_is_that_of_libsvm` |
| <a id="lab-curves-boosting"></a>Boosted curves | the loss of scikit-learn | `test_lab_methods.py::test_boosting_loses_as_much_as_in_scikit_learn` |
| <a id="lab-nearness-joining"></a>Hierarchical groups | `linkage` of SciPy | `test_lab_methods.py::test_joining_is_that_of_scipy` |
| <a id="lab-nearness-uphill"></a>Mean shift | scikit-learn | `test_lab_methods.py::test_mean_shift_finds_the_tops_of_scikit_learn` |
| <a id="lab-nearness-spectral"></a>Spectral groups | scikit-learn | `test_lab_methods.py::test_spectral_groups_are_those_of_scikit_learn` |
| <a id="lab-dimensions-pca"></a>PCA | scikit-learn | `test_lab_methods.py::test_pca_shows_as_much_as_in_scikit_learn` |
| <a id="lab-dimensions-tsne"></a>t-SNE: the chances | scikit-learn | `test_lab_methods.py::test_the_chances_of_t_sne_are_those_of_scikit_learn` |
| <a id="lab-dimensions-auto"></a>Autoencoder: slopes | measured slopes | `test_lab_methods.py::test_the_slopes_of_the_autoencoder_are_right` |
| <a id="lab-making-kernels"></a>Kernel density | scikit-learn | `test_lab_models.py::test_kernel_density_is_that_of_scikit_learn` |
| <a id="lab-tracking-kalman"></a>Kalman filter | one large Gaussian over all moments | `test_lab_models.py::test_the_kalman_filter_is_the_exact_answer` |
| <a id="lab-ties-importance"></a>PageRank | an eigenvector from NumPy | `test_lab_models.py::test_page_rank_is_the_first_vector_of_the_walk` |
| <a id="lab-ties-spreading"></a>Label spreading | the equation of its end | `test_lab_models.py::test_label_spreading_ends_where_the_equation_says` |
| <a id="lab-tables-alternating"></a>Alternating least squares | a table without noise, which has to be filled exactly | `test_lab_models.py::test_a_table_without_noise_is_filled_exactly` |
| <a id="lab-unusual-forest"></a>Isolation forest | scikit-learn | `test_new_labs.py::test_the_forest_judges_like_that_of_scikit_learn` |
| <a id="lab-unusual-local"></a>Local outlier factor | scikit-learn | `test_new_labs.py::test_the_outlier_factor_is_that_of_scikit_learn` |
| <a id="lab-unusual-gaussian"></a>Robust Gaussian | `MinCovDet` of scikit-learn | `test_new_labs.py::test_the_robust_gaussian_finds_the_closest_points` |
| <a id="lab-forecast-arima"></a>ARIMA: the fit | `least_squares` of SciPy | `test_new_labs.py::test_an_arma_model_is_fitted_as_well_as_scipy_does` |
| Forecast bands | many simulated futures | `test_new_labs.py::test_the_doubt_of_arima_is_that_of_many_futures` |
| word2vec: slopes | measured slopes | `test_new_labs.py::test_the_slopes_of_a_word_are_the_measured_ones` |
| Networks: slopes | measured slopes | `test_network.py::test_backpropagation_agrees_with_the_cost` |
| Transformer: slopes | measured slopes | `test_attention.py::test_every_slope_agrees_with_the_measured_one` |
| GAN: slopes | measured slopes | `test_gan.py::test_the_slopes_of_both_losses_are_the_measured_ones` |
| Diffusion: walks | a cloud whose answer is known as a formula | `test_diffusion.py::test_walks_through_a_cloud_with_a_known_answer` |

## Tested only from inside

Counts by hand, promises that must hold, and the same calculation done a second way.

| What | How | Test in `backend/tests/unit` |
| --- | --- | --- |
| <a id="algorithm-ownrule"></a>Custom rule: a time-dependent update with memory | six steps in exact fractions on Rosenbrock's surface | `test_search_accuracy.py::test_typed_rule_against_fractions` |
| <a id="lab-world-tree-search"></a>Tree search: one rollout into a pit and the optimal return without slip | discounted rewards on a three-move and an eight-move path | `test_search_accuracy.py::test_tree_rollout_and_optimum` |
| Evolutionary algorithms: the rule of one fifth | the share of better children it has to hold | `test_offspring_lab.py::test_one_fifth_of_the_children_are_better` |
| Evolutionary algorithms: JADE | how far its settings may move at most | `test_offspring_lab.py::test_jade_remembers_what_worked` |
| <a id="lab-offspring-clones"></a>Evolutionary algorithms: the immune system | the best copies change least, as published | `test_offspring_lab.py::test_the_best_clones_change_least` |
| <a id="lab-offspring-cultural"></a>Evolutionary algorithms: how often each one arrives | the same count, made again | `test_offspring_lab.py::test_the_examples_say_how_often_it_arrives` |
| Swarm optimization: how particles fly, and who hears whom | one step by hand | `test_swarms_lab.py::test_a_particle_flies_as_published` |
| <a id="lab-swarms-flowers"></a>Swarm optimization: the artificial bee colony | one number for each visit, and never higher | `test_swarms_lab.py::test_a_bee_changes_one_number_at_a_time` |
| <a id="lab-swarms-patches"></a>Swarm optimization: the Bees Algorithm | how fast a patch shrinks | `test_swarms_lab.py::test_patches_shrink_and_are_given_up` |
| <a id="lab-swarms-bacteria"></a>Swarm optimization: bacteria | whole strokes, four at most, and only while it gets better | `test_swarms_lab.py::test_bacteria_swim_on_only_while_it_gets_better` |
| <a id="lab-swarms-lights"></a>Swarm optimization: glowworms | whom each one may follow, and how far | `test_swarms_lab.py::test_glowworms_follow_a_brighter_one_in_sight` |
| <a id="lab-swarms-rumour"></a>Swarm optimization: how often each one arrives | the same count, made again | `test_swarms_lab.py::test_the_examples_say_how_often_it_arrives` |
| <a id="lab-zoo-dragonflies"></a>Nature-inspired metaheuristics: every rule | counts its tries, stays on the ground, never loses what it found | `test_zoo_lab.py::test_every_rule_counts_its_tries_and_stays_on_the_ground` |
| <a id="lab-zoo-masses"></a>Nature-inspired metaheuristics: gravity | the pull does not depend on the distance, as published | `test_zoo_lab.py::test_what_the_masses_pull_does_not_depend_on_the_distance` |
| Nature-inspired metaheuristics: those beside them | the same count as in the examples | `test_zoo_lab.py::test_some_end_no_better_than_pure_chance` |
| Genetic algorithms on bit strings: crossing | how often the parent changes along a row | `test_genes_lab.py::test_children_take_each_bit_from_a_parent` |
| <a id="lab-genes-tabu"></a>Genetic algorithms on bit strings: tabu search | a changed bit rests | `test_genes_lab.py::test_a_changed_bit_rests` |
| Genetic algorithms on bit strings: cooling | from the set warmth to a hundredth of it | `test_genes_lab.py::test_cooling_ends_at_a_hundredth` |
| Swarm intelligence: what flows through the tubes | nothing is lost (Kirchhoff) | `test_together_lab.py::test_nothing_is_lost_on_the_way_through_the_tubes` |
| <a id="lab-together-trails"></a>Swarm intelligence: traces of the particles | as much fades as is laid | `test_together_lab.py::test_traces_fade_as_fast_as_they_are_laid` |
| Swarm intelligence: order and noise | no noise, full noise, and less order with more of it | `test_together_lab.py::test_order_melts_with_noise` |
| <a id="lab-together-boids"></a>Swarm intelligence: a flock of birds | from no order to nearly full order | `test_together_lab.py::test_birds_become_a_flock` |
| Symbolic regression: nodes and steps that are not used | they change nothing | `test_formula_lab.py::test_what_is_not_used_does_not_count` |
| <a id="lab-formula-chance"></a>Symbolic regression: how many seeds find it | the same count, made again | `test_formula_lab.py::test_the_examples_say_how_many_seeds_hit_it` |
| <a id="lab-growing-painting"></a>Neuroevolution: a small network | the same one by hand | `test_growing_lab.py::test_a_small_network_by_hand` |
| Neuroevolution: painted weights | after the place of a link | `test_growing_lab.py::test_every_link_is_painted_after_where_it_is` |
| Neuroevolution: who dies | the oldest, even if it is the best | `test_growing_lab.py::test_the_oldest_dies_and_not_the_worst` |
| <a id="lab-growing-weights"></a>Neuroevolution: how many seeds get it right | the same count, made again | `test_growing_lab.py::test_the_examples_say_how_many_seeds_get_it_right` |
| Multi-objective optimization: a sum of both goals | only the two ends of a border that bulges | `test_front_lab.py::test_a_sum_never_finds_what_lies_between_the_ends` |
| <a id="lab-front-chance"></a>Multi-objective optimization: how much is found | the same share, made again | `test_front_lab.py::test_the_examples_say_how_much_of_the_area_is_found` |
| <a id="lab-newness-goal"></a>Novelty search: the eyes | where a line first crosses a wall | `test_newness_lab.py::test_the_free_way_ends_at_the_first_wall` |
| <a id="lab-newness-new"></a>Novelty search: how new a place is | the mean distance to the nearest 15 | `test_newness_lab.py::test_newness_is_the_mean_distance_to_the_nearest` |
| <a id="lab-newness-elites"></a>Novelty search: the map | the shortest way to every field, kept by hand | `test_newness_lab.py::test_every_field_keeps_the_shortest_way` |
| Novelty search: who gets there | the same count, made again | `test_newness_lab.py::test_the_examples_say_how_many_seeds_get_there` |
| <a id="lab-arms-foes"></a>Coevolution: tests that breed | the same tests one by one | `test_arms_lab.py::test_nobody_gets_worse_on_the_tests_it_was_asked` |
| <a id="lab-arms-chase"></a>Coevolution: a chase | straight ways by hand | `test_arms_lab.py::test_a_chase_by_hand` |
| <a id="lab-arms-past"></a>Coevolution: what a memory does | 12 seeds with and without | `test_arms_lab.py::test_a_memory_helps_the_hunters` |
| Coevolution: how many questions it takes | the same count, made again | `test_arms_lab.py::test_the_examples_say_how_many_questions_it_takes` |
| <a id="lab-rules-xcs"></a>Learning classifier systems: XCS | one step of learning by hand | `test_rules_lab.py::test_one_step_of_learning_by_hand` |
| <a id="lab-rules-zcs"></a>Learning classifier systems: the size of the crowd | never more than allowed | `test_rules_lab.py::test_a_crowd_never_gets_too_large` |
| <a id="lab-rules-lists"></a>Learning classifier systems: lists | the first rule that fits, one place after the other | `test_rules_lab.py::test_the_first_rule_that_fits_decides` |
| <a id="lab-rules-detectors"></a>Learning classifier systems: detectors | the distance to the nearest normal example | `test_rules_lab.py::test_no_detector_touches_a_normal_example` |
| Learning classifier systems: how much is right | the same share, made again | `test_rules_lab.py::test_the_examples_say_how_much_is_right` |
| Catastrophic forgetting: how much is lost | the same share, made again | `test_forgetting_lab.py::test_the_examples_say_how_much_is_lost` |
| Adversarial examples: the limits | never further than allowed, never beyond black and white | `test_fooled_lab.py::test_no_attack_goes_further_than_allowed` |
| Adversarial examples: how many are left | the same share, made again | `test_fooled_lab.py::test_the_examples_say_how_many_are_left` |
| Network pruning: which cut costs more | every cut made, and the cost measured again | `test_pruning_lab.py::test_the_harm_foretells_which_cut_costs_more` |
| Network pruning: what is cut stays cut | the number of connections after each round | `test_pruning_lab.py::test_what_is_cut_stays_cut` |
| Network pruning: whole neurons | all 64 connections or none | `test_pruning_lab.py::test_whole_neurons_go_whole` |
| Network pruning: the ticket | the first weights of the network | `test_pruning_lab.py::test_the_ticket_begins_where_it_began` |
| Meta-learning (MAML): many networks at once | each network by itself | `test_quick_lab.py::test_many_networks_at_once_are_each_one_of_its_own` |
| Meta-learning (MAML): how far it is off | the same number, made again | `test_quick_lab.py::test_the_examples_say_how_far_it_is_off` |
| Active learning: voices | cases worked out by hand | `test_asking_lab.py::test_voices_that_agree_have_nothing_to_gain` |
| Active learning: never the same point twice | the list of questions | `test_asking_lab.py::test_no_point_is_asked_twice` |
| Active learning: who finds the island | the same count, made again | `test_asking_lab.py::test_the_examples_say_who_finds_the_island` |
| Self-supervised learning: the views | the digit moved by whole dots | `test_alike_lab.py::test_the_views_are_the_digit_moved_by_whole_dots` |
| <a id="lab-alike-straight"></a>Self-supervised learning: how many stand among their own kind | the same share, made again | `test_alike_lab.py::test_the_examples_say_how_many_stand_among_their_own_kind` |
| Knowledge distillation: the hidden digit | the same end when its pictures are changed | `test_teacher_lab.py::test_a_hidden_digit_is_never_shown` |
| Knowledge distillation: how many are right | the same share, made again | `test_teacher_lab.py::test_the_examples_say_what_the_teacher_is_worth` |
| Flow | it can be undone, and its density adds up to 1 | `test_lab_models.py::test_a_flow_can_be_undone_and_its_chances_add_up_to_one` |
| Counting words | a small table by hand | `test_new_labs.py::test_pairs_and_surprise_are_what_counting_by_hand_gives` |

## Not checked from outside

| What | What is known |
| --- | --- |
| Bayesian optimisation: which place is chosen | the guess and the doubt are checked, the choice from fixed places is a decision of this app |
| Plans for the learning rate | the shapes are our own; only their range and direction are tested |
| The moves of t-SNE and UMAP on the plane | the chances, the ties and the curve are checked, the picture is not. UMAP pushes every pair instead of a few that are drawn, so it differs from the published program on purpose |
| How a self-organizing map begins and how fast it draws in | each step is checked, but the plan from half a side to 0.4 ties is our own |
| Which picture a Hopfield network ends in | the ties are checked and the energy only falls, but the known pictures are drawn and not random, so no formula says how many fit |
| Learning of the Boltzmann machine | contrastive divergence is no exact slope. Energy and chances are checked, not the way it learns |
| Graph network, full and straight network for digits | slopes come from the same tested rules; what they learn has no reference |
| What trained networks end with | it depends on the seed. Slopes and steps are checked, the end is not comparable with another program |
| Built-in tables | where they come from is in THIRD_PARTY_NOTICES.md. The 52 places in Berlin were compared with a published copy once, by hand. No test looks at the others |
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
