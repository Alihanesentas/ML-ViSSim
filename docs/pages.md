# Pages

[README](../README.md) · [List with pictures](https://alihanesentas.github.io/ML-ViSSim/simulations.html) · [Guide](https://alihanesentas.github.io/ML-ViSSim/guide.html)

## All pages

### Optimization

- [Optimizers on a cost surface](https://alihanesentas.github.io/ML-ViSSim/index.html): 36 optimizers on a 3D cost surface with two parameters, or an update rule you type in.
- [Optimizer comparison](https://alihanesentas.github.io/ML-ViSSim/race.html): All optimizers on the same surface at once, ranked by steps or by function evaluations.
- [Cost surface comparison](https://alihanesentas.github.io/ML-ViSSim/compare-surfaces.html): Up to four surfaces with different data, model or loss, rotated and played together.
- [MCMC sampling](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=sampling): Metropolis, Langevin, HMC and Gibbs samplers on a 2D density.

### Custom models and PINNs

- [Playground](https://alihanesentas.github.io/ML-ViSSim/playground.html): Write any model as a formula, set its weights by hand, load your own table, and train it.
- [PINN equation solver](https://alihanesentas.github.io/ML-ViSSim/playground.html?goal=solve): Type a differential equation. A physics-informed network is built from it, trained, and compared with a numerical solver.
- [Physics-informed loss](https://alihanesentas.github.io/ML-ViSSim/physics.html): The same network trained with and without your equations: every loss term, and where the physics helps or hurts.

### Scientific machine learning

- [PINN failure modes](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=astray): Ten initializations of one PINN. Many converge to a wrong solution. Curriculum training and adaptive sampling as fixes.
- [Parametric PINN](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=family): One PINN trained for a whole range of a coefficient. Changing the coefficient needs no retraining.
- [PINN uncertainty](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=doubt): A Bayesian PINN with its uncertainty band, used to choose the next measurement.
- [Operator learning (DeepONet)](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=operator): Draw a forcing function. A trained DeepONet returns the solution in one forward pass.
- [Equation discovery (SINDy)](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=law): Sparse regression recovers the governing equation from measurements, also from your own table.
- [Hamiltonian neural network](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=energy): A pendulum learned by a plain network, which drifts in energy, and by a Hamiltonian one, which conserves it.

### Supervised learning

- [Decision boundaries](https://alihanesentas.github.io/ML-ViSSim/borders.html): Ten classifiers on two classes in 2D, from the perceptron to gradient boosting.
- [Regression and uncertainty](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=curves): Gaussian process, Bayesian regression, ridge, lasso, SVR and boosting on the same noisy points.
- [Double descent](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=twice): Test error peaks where the number of weights equals the number of points, then falls again.
- [Matrix factorization](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=tables): Missing ratings predicted from a low-rank factorization, by ALS or SGD.
- [Active learning](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=asking): Labels are expensive. The learner picks which point to label next, and the choice can go wrong.

### Unsupervised and graph learning

- [Clustering](https://alihanesentas.github.io/ML-ViSSim/clusters.html): k-means, Gaussian mixture (EM) and DBSCAN, one iteration at a time.
- [Hierarchical and spectral clustering](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=nearness): Agglomerative clustering, mean shift and spectral clustering.
- [Dimensionality reduction](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=dimensions): t-SNE, UMAP, PCA, a self-organizing map and an autoencoder on data with up to ten dimensions.
- [Anomaly detection](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=unusual): Isolation forest, local outlier factor and a robust Gaussian on unlabelled points.
- [Learning on graphs](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=ties): A graph convolutional network, label spreading and PageRank on a social network.
- [Self-supervised learning](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=alike): Digit embeddings learned without labels, from pairs of augmented views (SimCLR, VICReg).

### Neural networks

- [Neural network (MLP)](https://alihanesentas.github.io/ML-ViSSim/network.html): The output of every neuron, epoch by epoch, and how the layers transform the input plane.
- [Digit recognition (CNN)](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=digits): Filters, feature maps and class scores of a small CNN on handwritten digits.
- [Recurrent networks (RNN, LSTM, GRU)](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=memory): Hidden states at every time step while the network solves a memory task.
- [Transformer attention](https://alihanesentas.github.io/ML-ViSSim/attention.html): A small transformer trained from scratch, with the attention weights of every head.
- [Word embeddings](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=meaning): word2vec trained on a small text, with analogies such as king and queen.
- [Associative memory (Hopfield)](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=patterns): Hopfield networks and an RBM restore corrupted 8 × 8 patterns.
- [Neural ODE and ResNet](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=flow): A neural ODE moves points along continuous paths, a residual network in discrete jumps.
- [Meta-learning (MAML)](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=quick): MAML, FOMAML and Reptile learn an initialization that fits a new sine wave from five points.
- [Knowledge distillation](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=teacher): A small network trained on the soft labels of a large one, including for a digit it never saw.

### Forgetting, attacks and pruning

- [Catastrophic forgetting](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=forgetting): A network trained on one task after another loses the earlier ones. EWC, SI, LwF and replay compared.
- [Adversarial examples](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=fooled): FGSM, PGD and DeepFool change a digit slightly until the classifier reads it wrong.
- [Network pruning](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=pruning): Remove weights by magnitude, gradient or OBD and see when accuracy drops. Includes lottery tickets.

### Generative models

- [Diffusion model](https://alihanesentas.github.io/ML-ViSSim/diffusion.html): A denoising network turns noise into a shape, a word or your own drawing.
- [Generative adversarial network (GAN)](https://alihanesentas.github.io/ML-ViSSim/gan.html): Generator and discriminator trained against each other in 2D, with mode collapse and WGAN.
- [Normalizing flow, VAE and KDE](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=making): Three models fitted to 2D points, and new samples drawn from them.

### Reinforcement learning and control

- [Q-learning and SARSA](https://alihanesentas.github.io/ML-ViSSim/maze.html): Tabular agents in a maze. Click to place walls and see the value function change.
- [Reinforcement learning algorithms](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=world): Monte Carlo, actor-critic, REINFORCE, PPO, DQN, Dyna-Q, double Q-learning and MCTS on a grid world.
- [Cart-pole control](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=balance): Two learned controllers and LQR balance a pole on a cart, recover from a push, and swing it up.
- [Multi-armed bandits](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=bandits): Thompson sampling, UCB, epsilon-greedy and a gradient bandit on six arms.

### Evolutionary and swarm algorithms

- [Evolutionary algorithms](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=offspring): Fifteen algorithms from the genetic algorithm to CMA-ES: selection, crossover, mutation and replacement, step by step.
- [Ant colony optimization (TSP)](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=ants): The travelling salesman problem with ant colonies, a genetic algorithm, simulated annealing and 2-opt.
- [Swarm optimization](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=swarms): Particle swarm, bee colony, bacterial foraging and others, and how shared information changes the search.
- [Nature-inspired metaheuristics](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=zoo): Grey wolf, whale, bat and 29 others. Many are close variants of a few methods, and many are biased towards the centre of the search space.
- [Genetic algorithms on bit strings](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=genes): Genetic algorithm, PBIL, UMDA, BOA, tabu search and others on binary problems.
- [Swarm intelligence](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=together): Ants on a double bridge, slime mould and flocking birds: global order from local rules.
- [Symbolic regression](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=formula): Genetic programming in five encodings searches for a formula that fits the points.
- [Neuroevolution](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=growing): NEAT, HyperNEAT and evolution strategies train networks without gradients.
- [Multi-objective optimization](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=front): NSGA-II, SPEA2, MOEA/D and others approximate the Pareto front of two conflicting objectives.
- [Novelty search](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=newness): Robots in a deceptive maze: objective-based search gets stuck, novelty search and MAP-Elites do not.
- [Coevolution](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=arms): Two populations evolve against each other: sorting networks against test cases, predators against prey.
- [Learning classifier systems](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=rules): XCS and ZCS evolve sets of readable rules. Negative selection as an immune-inspired detector.

### Time series and state estimation

- [Kalman and particle filters](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=tracking): State estimation from noisy measurements, also with a hidden Markov model.
- [Time series forecasting](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=forecast): ARIMA, Holt–Winters and least squares, with 95 % prediction intervals.
- [Forecasting chaos (Lorenz)](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=chaos): Reservoir computing predicts the Lorenz system for a while, until small errors have grown.

## Common features

- **Examples** load settings that show one effect, with a note on what to look for.
- The picture and the charts are interactive: play, pause or step through the computation, turn and zoom 3D views, click points to
  read exact values. No page starts playing by itself.
- **Save video** plays the run once and saves it as MP4 or WebM, depending on the browser, with the most important values in the
  picture. The view can be turned meanwhile.
- A small icon beside every control explains what the setting does. It appears when the pointer or the keyboard is on the control.
- **Tour** gives an overview of the page in half a minute. A note on the first visit says that it is there.
- The address stores all settings, so a reload or a copied link shows the same picture. Imported tables are not part of it and stay on
  your computer.
- Charts, equations and the picture belong together. Pointing at a chart reads all its lines at that step, and a click goes there. Pointing at a line
  of the equations marks the point, the cluster or the neuron that it is about.
- The key with the three dots in the player plays a run backwards, repeats a part of it, and lists its moments and the earlier runs with what was
  changed. Every change can be undone.
- **Inspect**, in the simulations that have it, shows how the value at a chosen place was calculated. **Sensitivity** runs a setting over its range and
  draws how the result depends on it, with other seeds if one likes.
- The number beside a slider also takes values beyond the slider. A run that has diverged, oscillates or is stuck says so, with the number that shows it.
- Between two steps the picture moves in a straight line, for readability only. All values shown belong to computed steps.

### Introduction in ten steps

The [list of pages](https://alihanesentas.github.io/ML-ViSSim/simulations.html#way) starts with ten steps for newcomers. Each step has one page, one example and
one question. The step is shown above the settings, with a button that opens the example. The browser remembers the last step.

1. Gradient descent and the learning rate (*Optimizers on a cost surface*)
2. Local minima and momentum (*Optimizers on a cost surface*)
3. Comparing optimizers (*Optimizer comparison*)
4. Overfitting and test error (*Decision boundaries*)
5. Hidden neurons and decision boundaries (*Neural network (MLP)*)
6. Learned features in a CNN (*Digit recognition (CNN)*)
7. Clustering without labels (*Clustering*)
8. Reinforcement learning (*Q-learning and SARSA*)
9. Generative models: diffusion (*Diffusion model*)
10. Writing your own model (*Playground*)

A step is one line in `frontend/js/core/way.js`, and so is the hint after which step a category is easy to follow.

### Guide

[`guide.html`](https://alihanesentas.github.io/ML-ViSSim/guide.html) covers all pages in ten chapters, in the order of the ten steps. An example opened
from the guide shows its section beside the picture, with a link to the next one. **This page in the guide**, in the list of pages, leads
to the section of the current page.

## Optimization

### Optimizers on a cost surface

- Generate data from a pattern or a formula, or import a CSV table, choose a model, and compare up to four optimizers. The plus at the
  upper right of the picture adds one.
- Type a function of your own. Every other name in it becomes a parameter with a slider, and the surface changes with it. A random
  surface can be generated as well.
- Type an update rule of your own, line by line, and compare it with the known ones. The page writes back how it reads the rule and what
  the rule does.
- Choose a transparent surface, a solid block or a contour map. Click a step to read its w0, w1 and cost. Move the pointer near a step to see its w0 and w1.
- Double-click the surface to set the start, or double-tap on a phone.
- Every built-in model has settings: loss, L1 and L2 penalty, power, activation, number of neurons, shape of the test functions and more.
- Learning rate schedules: ten, from a constant rate to one cycle. **Steps** shows the rate next to the length of every step.
- **Formula** writes out the current step with its numbers. *0.9 · 4.8056 + (1 − 0.9) · 28.61* can be checked with a calculator.
- **Log** lists all steps. A click on a row, or the arrow keys, select a step. All steps can be saved as CSV.
- **Save as a notebook** exports data, surface and algorithms as plain NumPy for Jupyter or Google Colab. The notebook compares its result
  with the page, and with PyTorch where it has the same algorithm.
- The arrow at every ball is the direction of steepest descent, with the angle between it and the next step.
- **Bowl** shows the local quadratic model of a step: the step goes to its minimum. The learning rate is the width of that parabola, and
  Newton's method measures it.
- **Batch** shows, for stochastic gradient descent, the cost surface of the next mini-batch. Its rows are marked in the data.
- **Swarm** starts 256 runs all over the surface. The colour shows the minimum in which each one ends.
- **Loss curves** shows slices of the surface along w0 and w1, the gradient at every ball, and the cost of every single row.
- The page also shows the exact minimum, the largest stable learning rate, the error of the drawn surface, and how far the noise in the
  data could move the minimum.
- Further tabs: 25 learning rates at once, runs from a grid of 144 starts, and cross-validation for models without a cost surface
  (k-nearest neighbours, decision tree, random forest).
- Population methods such as particle swarm or CMA-ES show all their points at every step.

![A narrow and a wide quadratic model below a ball on a surface](images/bowl.png)

![256 balls end in four minima, each in the colour of its minimum](images/swarm.png)

### Optimizer comparison

All optimizers run on the same surface from the same start, each on a small map.

- Click a map to set the start, choose another surface or type one.
- **Same evaluations** gives all algorithms the same number of function and gradient evaluations. One step of a swarm needs dozens of
  function evaluations, one step of gradient descent a single gradient.
- **Ranking** lists the number of steps and evaluations until convergence, with a link to watch a run in 3D.
- All learning rates can be scaled together, for example by ten, or follow a schedule.

### Cost surface comparison

Two to four surfaces side by side: the same model with different settings, or another algorithm on the same surface.

- All surfaces rotate, zoom and play together.
- With **One height scale** the same height is the same cost everywhere. With **Separate scales** each surface fills its box.
- A chart shows the cost of all runs, and a table their end points and distances to the minimum.

### MCMC sampling

The fraction of samples in the wrong place after 600 evaluations of the density for each of 100 chains, with the best of three or four
step sizes, mean of 3 seeds:

| | Correlated Gaussian | Banana-shaped | Two modes, all chains start in one |
|---|---|---|---|
| Metropolis | 3 % | 3 % | **3 %** |
| Langevin (unadjusted) | 2 % | 12 % | 69 % |
| Langevin with Metropolis correction (MALA) | 3 % | 5 % | 70 % |
| Hamiltonian Monte Carlo (HMC) | 3 % | 4 % | 70 % |
| Gibbs sampling | **2 %** | **2 %** | **3 %** |
| Parallel tempering | 5 % | 3 % | 4 % |

Metropolis only crosses between the modes with steps so large that 9 of 10 are rejected, and Gibbs only because the two modes overlap slightly in
one coordinate. The gradient does not help there, because it leads back to the mode the chain is in.

## Custom models and PINNs

### Playground

The Playground is the lab of the project. Data, model, cost and hyperparameters are set once, and every screen is calculated from them.
The [introduction](https://alihanesentas.github.io/ML-ViSSim/intro.html) shows what it does in slides with live pictures.

- The first three screens are **Features** (the prediction along each column), **Math** (the terms of the selected screen with their
  values) and **Training** (the trajectory on the cost surface). The plus opens the library with all others.
- Drag a screen by its title: to an edge to split, to the middle for a tab. Arrangements can be saved. The keys 1, 2 and 3 fold the panels.
- All screens follow one time bar. The chain icon unlinks a screen, so that it plays by itself. **Change from here** continues the
  training from a step with other settings.
- Simulations that can use a table, such as clustering, decision boundaries, forecasts, a diffusion model and a GAN, open beside the model and
  run on its data. **Math** then shows their equations with the numbers of the step they stand at. Click the simulation first. All other
  simulations are pages of their own.
- Algorithms from the library, such as a particle swarm or a simplex, train the same model on the same cost.
- In **Math** a term can be opened down to its factors and switched off. The weight of a loss term can be changed there.
- Bring data by dropping a CSV or Excel file, pasting cells, drawing points or choosing a pattern. In your own table every cell can be edited.
- **Checks**, below the screens, tests the model: gradient, convergence, generalization, other initializations and cross-validation.
- **Cross-validation** compares the model with ten ready ones on training and validation rows. The test rows are evaluated at the end, with
  a button of their own, and the lab counts how often.
- **Hyperparameter search** tries settings over ranges of your choice and scores them on validation folds. The number of trials stands beside
  the result.
- **Prediction interval** draws the range in which new values lie with a chosen probability, and counts how many unseen rows it holds.
- **Experiments**, below the screens, keeps every finished run with its data, model, cost, settings and result in the browser. Runs can be
  compared, opened again and saved as a report, CSV or JSON.
- `playground.html?alone` shows the page without the lab: a surface over two weights of your choice, the view into the neurons of an
  equation, a video, and the values of every weight at every step.

- Build a formula from symbols: fractions, powers, roots, sums, layers, conditions, derivatives and integrals. **Building blocks** insert whole
  models such as a hidden layer or a Fourier series.
- Or type: `/` makes a fraction, `^` a power, `_` an index and `sum(` a sum. The arrow keys move in and out of every box, and **Text** shows the
  formula as plain text.
- Every name that is not a column of the data becomes a trainable weight, up to 120 of them. `w[i]` in a sum over `i` is a separate weight for
  every `i`.

  | Input | Meaning |
  |---|---|
  | `sum(k, 1, 5, a[k] * sin(k*x))`, `prod(…)` | a sum or a product with an index |
  | `h[i] = tanh(w[i]*x + b[i])` | an intermediate line, used as `h[i]` below. The last line is the model |
  | `f(u) = u * exp(-u)` | a function of your own, used as `f(2x)` |
  | `if(x > c, a, b)` | a condition |
  | `diff(f(x), x)` | the exact derivative |
  | `int(t, 0, x, exp(-t^2))` | an integral |
  | `at(diff(p, t), t, 0)` | a value at a point, here the derivative at t = 0 |
  | `x[j]`, `columns` | the column with this number, and the number of columns |

- Choose the loss of a row or write it, with `p` for the prediction and `y` for the true value. It may use the weights: `+ 0.1 * w1^2` is a ridge
  penalty. **Minimize a function** needs no data.
- **Add to the cost** puts a differential equation or a condition beside the data, such as `p'' + 2.89 p = 0`, with a weight. The derivatives are
  in the units of the table, so a table is not standardized as long as an equation is in the cost. The data term can be switched off.
- The line below the formula names the kind of model. If the cost is quadratic in the weights, its exact minimum stands there too.
- Generate rows from a formula with up to 12 columns, noise and outliers, or open a CSV with up to 40 columns and 5,000 rows. A part of the rows is
  held out as test data.
- Data settings: distribution and growth of the noise, distribution of the inputs, a gap without rows, correlated columns. Training settings: batch
  size, L2 and L1 penalty.
- Up to four of 34 algorithms, or an update rule of your own, train the model. Unchecked weights stay fixed.
- **Continue here** starts the next run at the current weights of the first algorithm.

### PINN equation solver

Type any differential equation. The network, its initial weights and the conditions are generated from it:

| Input | Meaning |
|---|---|
| `u'' + 0.6u' + 4u = 0`, `d²u/dt² = -u` | an ordinary differential equation |
| `u_t = 0.2 u_xx`, `∂u/∂t = ∂²u/∂x²` | a partial differential equation in up to three variables |
| `x' = x - x y` and `y' = x y - y` below it | a system with up to four unknown functions |
| `u(0) = 1`, `u'(0) = 0`, `u(x, 0) = sin(pi x)` | conditions. Time is the last variable. Missing conditions are added |
| `k = 0.6` | the value of a parameter, 1 if not given |
| `u = y` | the solution has to fit measurements, and the parameters of the equation are estimated. With **Own table**, y is the target, and the variables have to be columns |

- The generated network and all loss terms can be edited. The number beside an equation is its weight. The cost is the mean squared residual.
- **Neurons**, in `playground.html?goal=solve&alone`, shows the training from inside, at every step: the output of each neuron and their sum, the residual at every position, and one step
  with its numbers at a position you choose.
- **Range** trains on the first part of the time range and extends it during the first half of the steps. On the whole range at once, a network can converge to a
  wrong solution that also satisfies the equation, such as 0. Six initializations each, correct means an error below 5 %:

  | Equation, up to | Whole range | 5 pieces |
  |---|---|---|
  | logistic growth, t = 5 | 0 of 6 | **6 of 6** |
  | logistic growth, t = 10 | 1 of 6 | **6 of 6** |
  | two stable states, u' = u − u³, t = 8 | 3 of 6 | **6 of 6** |
  | epidemic model, t = 20 | 2 of 6 | **5 of 6** |
  | oscillating input, u' = −u + sin(2t), t = 10 | **5 of 6** | 3 of 6 |
  | damped spring, t = 6 | **6 of 6** | 5 of 6 |
  | damped spring t = 12, Van der Pol t = 10, Lotka–Volterra t = 12 | 0 of 6 | 0 of 6 |

  So it does not help in every case. A long range with many oscillations needs more neurons and more steps first. The option is not available with
  conditions at both ends or with measurements.
- **Check the solution** reports whether the result is reliable. If a reference solution exists, the error against it decides. Otherwise the page looks for:
  - a residual above a fifth of the terms of the equation at its worst point, which a low mean cost can hide
  - an initial or boundary value that is missed
  - a cost that is ten times as high at new points
  - **Compare with four more networks:** they are trained on the same equation with other initial weights, two of them with the other **Range**. If one of
    them has a similar residual but another solution, one of the two is wrong

  With thresholds set on other equations, this was tested on 128 trainings with 8 new equations. The first three signs found 45 % of the wrong solutions, and
  with the four networks 84 %. None of the 80 correct solutions was rejected. A missing warning is therefore not a proof: if all networks converge to the same
  wrong solution, nothing shows it.
- **Loss terms** shows the share and the gradient norm of each equation, **Estimated parameters** how an unknown coefficient converges.
- The reference solution comes from a classical method: Runge–Kutta or collocation for one variable, finite differences for two. If none applies, or if its result
  still changes on a finer grid, the page says why. A known solution can be typed in.

### Physics-informed loss

- Type equations with one or several unknown functions of up to three variables, initial and boundary conditions, parameters, functions such as
  `K(u) = k exp(u)`, and an external forcing.
- Five networks are trained at once from the same initial weights and the same measurements: on the measurements only, the same with early stopping and weight decay
  chosen on a validation split, with initial and boundary conditions, with the equations, and on the equations alone. Two methods without a network are shown as well:
  linear interpolation and the numerical solution.
- The loss is shown as `L = w₁·L₁ + w₂·L₂ + …` with the values of the current step. Every term has a name, an equation, a weight, its own collocation points, its share
  of the loss and its gradient norm. Terms can be changed, removed and added.
- The error is reported for three regions: between the measurements, in a gap, and beyond the last measurement.
- Rounding differs between processors, and a long training can amplify it. With initial weights changed by 10⁻¹⁴, the error of the network without equations after the
  last measurement of the first example was between 0.6 and 4.6, and that of the network with equations between 0.002 and 0.006. The regularized network is not always the
  better one of the two without equations.
- The data can follow other equations than the networks are given, which shows when physics makes the result worse.
- Unknown parameters, such as a cooling rate, can be estimated.
- **Repeated runs** trains everything with 3 to 10 sets of measurements and initial weights, for more measurements, more noise, other weights or a wrong parameter. It says so
  when there is no clear difference.
- A table of your own can hold measurements, positions, times and an external forcing.
- Generated measurements come from the equations you type. How much the equations help there says nothing about how well they describe reality. Only your own data can show that.

## Scientific machine learning

### PINN failure modes

Ten networks with different initial weights are trained on the same equation, to show how much depends on chance. How many of 50 networks reach the solution within 5 %, with
the settings of the examples and five seeds:

| Equation | Fixed collocation points | Curriculum in time | Residual-based sampling |
|---|---|---|---|
| Logistic growth, up to t = 8 | 18 | **49** | 20 |
| A short pulse | 4 | 13 | **33** |
| Damped oscillator, up to t = 20 | **40** | 13 | 29 |

No method helps for every equation. The page shows the residual at the collocation points and everywhere: for the pulse the second value gives a warning, for the logistic
equation neither does.

### Parametric PINN

A coefficient k of the equation is an input of the network, like the time. After one training the slider of k changes the solution without retraining. Error over all k from 0
to 2, median of ten seeds:

| Equation | PINN with k as an input | Fit to 4 solutions | 8 solutions | 12 solutions |
|---|---|---|---|---|
| Damped oscillator, friction k | 0.7 % | 71 % | 8 % | 0.3 % |
| Logistic growth, rate k | 0.2 % | 7 % | 0.7 % | 0.1 % |
| Driven system, relaxation rate k | 0.2 % | 67 % | 11 % | 1.8 % |

A network can also be trained on known solutions, if enough of them are available. For values of k outside the training range neither works, and the residual, which can be
evaluated without knowing the solution, shows this.

### PINN uncertainty

The network estimates its uncertainty and chooses the position of the next measurement. Click to choose it yourself. Median error over 20 seeds, with a measurement noise of 5 %:

| Damped oscillation, after | 0 | 2 | 4 | 6 | 10 measurements |
|---|---|---|---|---|---|
| Bayesian PINN | 100 % | **4 %** | 3 % | 2 % | 3 % |
| Ensemble of twelve PINNs | 100 % | 86 % | 53 % | 17 % | 4 % |
| Without the equation | 100 % | 131 % | 129 % | 99 % | 22 % |

An ensemble that agrees can still be wrong: before the third measurement almost the whole true curve lies outside its band. Along a greenhouse, where only the two ends are
unknown, two adaptively placed sensors leave an error of 7 %, two evenly spaced ones 44 %. If something happens that the equation does not contain, the band stays narrow around a
wrong solution. Only a larger tolerance of the equation helps.

### Operator learning (DeepONet)

The network learns the map from a forcing function to the solution. Draw a forcing, and the solution is computed without training. Median error over 8 seeds for forcings that
were not in the training data:

| | Stiffening spring | Step-shaped forcing | High-frequency forcing | Heated rod |
|---|---|---|---|---|
| DeepONet, 1000 examples | **8 %** | **12 %** | 205 % | 3 % |
| Linear map | 38 % | 73 % | 177 % | **0 %** |
| Nearest neighbour | 38 % | 32 % | 148 % | 29 % |
| DeepONet, 50 examples | 38 % | 29 % | 322 % | |

The spring is nonlinear, so no matrix fits it. The rod follows a linear equation, and there no network is needed. The high-frequency forcing lies far outside the training data, and
all three methods fail on it.

### Equation discovery (SINDy)

Starts with measurements over time and a library of candidate terms such as x, x y or sin x. The term whose removal increases the error least is dropped, and this repeats until the error
grows too much. How often exactly the right terms remain in 20 noise samples, from derivatives and in the weak form:

| | Noise 3 % | 5 % | 10 % | 15 % |
|---|---|---|---|---|
| Damped oscillator | 20 · 20 | 19 · 20 | 12 · **20** | 3 · **16** |
| Lotka–Volterra | 20 · 20 | 20 · 20 | 9 · **18** | 1 · **9** |
| Van der Pol | 20 · 20 | 18 · 20 | 2 · 7 | 2 · 6 |
| Pendulum, with sines | 16 · 18 | 16 · 15 | 7 · **13** | 2 · **9** |
| Logistic growth | 19 · 20 | 14 · 19 | 5 · **12** | 0 · 8 |
| Lorenz, powers up to 2 | 20 · 19 | 17 · 13 | 3 · 4 | 0 · 0 |

An equation can only be found if its terms are in the library. The page accepts your own CSV table with the time and up to three variables.

### Hamiltonian neural network

Two networks learn from the same 100 noisy states and then predict the motion for a time of 60, about 15 periods. Largest energy error, with 20 seeds:

| | Plain network | Hamiltonian network |
|---|---|---|
| Error of the derivatives of a pendulum, median | 3.0 % | 2.4 % |
| Pendulum: energy error, median | 34 % | **2 %** |
| Spring | 54 % | **3 %** |
| Double well | 100 % | **14 %** |

With friction it is the other way round: the Hamiltonian network cannot lose energy and is wrong, and the page shows that.

## Supervised learning

### Decision boundaries

Ten classifiers for two classes in 2D: perceptron, support vector machine, naive Bayes, LDA, QDA, k-nearest neighbours, decision tree, random forest, AdaBoost and gradient boosting.

- Every training step is shown: a moving line, the support vectors, the splits of a tree, the growing weights of misclassified points. The colour is the prediction, and a
  stronger colour means a higher confidence.
- Some points are held out for testing, so overfitting becomes visible.
- Add your own points, or give some of them a wrong label.
- **All ten** shows the boundary of every method on the same points, and **One setting** the test accuracy for every value of one hyperparameter.

### Double descent

Networks with 1 to 1000 neurons are trained on the same 20 points. Median test error over 20 data sets:

| | Best with fewer than 16 neurons | 20 neurons | 32 | 1000 |
|---|---|---|---|---|
| Minimum-norm least squares | 15 % | **382 %** | 27 % | 17 % |
| The same, data without noise | 6 % | 19 % | 2 % | **1 %** |
| Ridge regression, penalty 0.01 | 19 % | 15 % | 14 % | 17 % |
| Gradient descent, 1000 steps | 22 % | 19 % | 15 % | **12 %** |
| Gradient descent, 10 billion steps | 15 % | 31 % | 27 % | 17 % |

Beyond the peak many weights fit all points, and those with the smallest norm give a smooth curve. A penalty or early stopping removes the peak. When all weights are trained
with Adam, there is no peak either.

### Active learning

Test accuracy after 25 queries, mean of 20 runs:

| | Two moons | A distant cluster | Random labels on the right |
|---|---|---|---|
| **Gaussian process** | | | |
| Uncertainty sampling | **99.6 %** | **99 %** | **96 %** |
| Query by committee | 99 % | 99 % | 91 % |
| Farthest point (coverage) | 99 % | 99 % | 92 % |
| Random sampling | 96 % | 98 % | 88 % |
| **A small network** | | | |
| Uncertainty sampling | **99 %** | 89 % | 83 % |
| Query by committee | **99 %** | 90 % | **95 %** |
| Farthest point (coverage) | **99 %** | **99 %** | 92 % |
| Random sampling | 94 % | 96 % | 88 % |

A network is confident even where it has no data. So it misses the distant cluster in 15 of 20 runs, and a committee of five networks still does in 12.

## Unsupervised and graph learning

### Clustering

k-means, a Gaussian mixture (EM) and DBSCAN, with every iteration.

- Centroids move and leave a trail, ellipses adapt to their points, and DBSCAN expands from neighbour to neighbour. A point that belongs to several clusters gets a mixture of
  their colours.
- Generate clusters of different size, width and stretch, choose another shape, or add your own points. Drag a centroid to set the initialization.
- The surface over the plane shows the density of the mixture, the squared distance to the nearest centroid, or the number of neighbours.
- Run the same method from up to 200 starts, see how many get stuck, and open any result.
- Compare BIC, silhouette score and inertia for one to eight clusters.

### Self-supervised learning

No labels are used in training. The share of test digits whose ten nearest neighbours are mostly of the same class, median of 6 networks:

| | Five digits | Shifted by one pixel | All ten | Shifted by one pixel |
|---|---|---|---|---|
| Contrastive, Euclidean (t-SimCNE) | **90 %** | **88 %** | 60 % | **56 %** |
| Contrastive, on the unit circle (SimCLR) | 80 % | 75 % | 43 % | 40 % |
| VICReg | 84 % | 82 % | 55 % | 51 % |
| Positive pairs only | 37 % | 27 % | 21 % | 13 % |
| PCA (no training) | 72 % | 35 % | **64 %** | 26 % |

Two dimensions are too few for all ten digits. The effect of the training shows with shifted digits: the network has learned that a shift does not matter.

## Neural networks

### Neural network (MLP)

A network with up to 8 layers of 32 neurons, trained with backpropagation.

- The output of every neuron over the input plane and the strength of every connection, epoch by epoch.
- **16 starts** repeats the training with 16 initializations. It shows how much of the result is chance. Click one to open it.
- **Algorithms** trains the same network with each of 20 optimizers, from gradient descent to Lion, LAMB and Muon, each at a suitable learning rate.
- **Split** divides the points into training, validation and test set. The same training runs with 16 splits and shows how far a score can be from the accuracy on 2,000 new points.
  **Best of 16** selects one of 16 networks by its validation score, and shows why the test set must not be used for that.
- **Folding** shows how each layer transforms the input plane until a straight cut separates the classes. A layer with more than three neurons is projected to the three directions
  with the largest variance, and the page shows how much they cover.
- **Signals** follows one point through the network, with the output of every neuron and the share of every connection.
- Choose the input features: x₁, x₂, their squares and product, sines, or any formula of x1 and x2 such as `sin(x1) * x2`. Up to 32.
- Type an activation function, any formula of z such as `z * sigmoid(z)`. Its derivative is computed exactly.
- **Own points** lets you draw the data or import a CSV with two numeric columns and one with two classes. Three in ten points are held out.
- The training loss is compared with the loss on 1,000 validation points. Where the curves separate, overfitting starts.
- The gradient norm of every layer shows how gradients vanish in a deep sigmoid network.
- The loss surface is drawn in the plane of the two main directions of the training, with the share of the path that lies in this plane.

![Sixty points split into training, validation and test set, and the scores of sixteen such splits](images/split.png)

![The path of the training on the loss surface](images/loss.png)

![A network that has learned two spirals](images/network.png)

![Sixteen initializations, four of which solve the task](images/wall.png)

![A sheet with two spirals, folded by three layers until a flat cut separates them](images/folding.png)

### Digit recognition (CNN)

The filters, feature maps and class scores of a small convolutional network, compared with a fully connected network and softmax regression.

![A convolutional network with a handwritten five, its filters and feature maps](images/digits.png)

### Transformer attention

A small transformer with up to 4 layers of 4 heads each, trained in a few seconds.

- Tasks: reverse, copy or sort a sequence, continue a pattern, count brackets, or predict the next character of your own text.
- The attention of each head as lines or heat maps, with the exact weights in a table. Play the training to see the pattern form.
- Generate the answer symbol by symbol, with the probability of every symbol.
- Switch off a head and everything is recomputed without it, which shows how important it was.
- With two layers an induction head forms. The example with one layer shows the difference.

Space plays the training, W generates the answer, left and right move through the answer, up and down through the training.

![Two layers of a transformer that continues a pattern](images/attention.png)

### Neural ODE and ResNet

The task is to separate a disc from the ring around it. A flow is continuous and cannot tear the plane, so in two dimensions it cannot separate them completely. Of 4000 test points,
with 20 seeds:

| | Error, median | Error, worst seed | Seeds without error |
|---|---|---|---|
| Neural ODE in the plane | 0.9 % | 3.3 % | **0** of 20 |
| Neural ODE with one additional dimension | **0 %** | 0.2 % | **18** of 20 |
| Residual network in the plane | 1.6 % | 3.3 % | 3 of 20 |
| Residual network with one additional dimension | 0 % | 2.1 % | 12 of 20 |
| Neural ODE in the plane, trained with a single solver step | 7.4 % | 26.7 % | 0 of 20 |

The last one looks correct as long as it is evaluated with the same single step (1.3 % median). It has learned a jump instead of a flow.

![Orange points generated from noise form two moons](images/flow.png)

### Meta-learning (MAML)

A network gets five points of a new sine wave. Its error after some gradient steps on them, median of 100 waves and 5 seeds, after 1500 meta-training iterations with 16 waves each:

| Gradient steps on the new points | 0 | 1 | 3 | 10 |
|---|---|---|---|---|
| MAML | 79 % | **32 %** | **22 %** | **18 %** |
| First-order MAML (FOMAML) | 81 % | 37 % | 28 % | 23 % |
| Reptile | 80 % | 38 % | 26 % | 20 % |
| Joint training | 81 % | 84 % | 80 % | 71 % |
| No meta-training | 127 % | 116 % | 112 % | 107 % |

Before the first step all kinds of training are equally good. The difference is the effect of a step. If the new wave has 1.6 times the frequency of the training tasks, the error of MAML is
127 percent, no better than without any training.

### Knowledge distillation

A network with 10 neurons is trained on labels, and on the outputs of a network with 64 neurons for the same images. Test accuracy, median of 12 students. The teacher reaches 98.6 percent:

| | 60 images | 200 images | 1300 images | 1300 without any 3: all digits | digit 3 only |
|---|---|---|---|---|---|
| Labels only | 81 % | 93 % | **97 %** | 90 % | 0 % |
| Soft targets, temperature 8 | **87 %** | **95 %** | 96 % | 94 % | 54 % |
| Soft targets, temperature 20 | | | | 95 % | 81 % |
| Logit matching | **87 %** | **95 %** | 96 % | **96 %** | **90 %** |

Hinton, Vinyals and Dean, with large networks and 60,000 images, reached 98.6 percent on the digit 3 after raising its bias. Here it is 94 percent with temperature 20 and a bias of 3.

## Forgetting, attacks and pruning

### Catastrophic forgetting

A network learns one task after another. Error on all tasks at the end, median of 20 seeds, and accuracy on ten digits learned in five pairs (5 seeds, each method with the best strength
that was tried):

| | A curve in four parts | Ten digits, two at a time |
|---|---|---|
| Fine-tuning (no protection) | 83 % error | 19 % correct |
| L2 penalty on all weights | 50 % | 19 % |
| Synaptic intelligence (SI) | 25 % | 44 % |
| Elastic weight consolidation (EWC) | 21 % | 42 % |
| Full Laplace approximation | 13 % | 70 % |
| Experience replay, five examples | 10 % | 87 % |
| Learning without forgetting (LwF), new inputs | 73 % | 49 % |
| Learning without forgetting (LwF), old inputs | **5 %** | **97 %** |
| Joint training | 6 % | 96 % |

In the published comparison of van de Ven and Tolias, EWC and SI stay at 20 percent on the digits, and only methods that replay data exceed 90. Here EWC does better with a tuned strength, and
still far worse than five stored examples.

### Adversarial examples

Accuracy on 497 test digits if no pixel may change by more than the given number of 16 grey levels, median of 8 networks:

| | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Random noise | 98 % | 98 % | 96 % | 93 % |
| FGSM | 98 % | 74 % | 31 % | 6 % |
| PGD | 98 % | 72 % | 17 % | **1 %** |
| Transfer attack | 98 % | 77 % | 29 % | 3 % |
| PGD, against adversarial training | 95 % | 88 % | 72 % | 48 % |

For half of all digits two changed pixels are enough, and against the adversarially trained network a single one. It is weaker there than the standard network, because it was trained on small
changes of all pixels, not on large changes of a few.

### Network pruning

Connections are removed in four rounds. Test accuracy after the remaining ones have been trained further, mean of 8 networks:

| Connections left | 100 % | 47 % | 22 % | 11 % | 5 % |
|---|---|---|---|---|---|
| Magnitude pruning | 98 % | 98 % | 97 % | 88 % | 76 % |
| Weight times gradient (SNIP) | 98 % | 98 % | 96 % | 91 % | 80 % |
| Optimal brain damage (OBD) | 98 % | 98 % | 97 % | **95 %** | 85 % |
| Neuron pruning | 98 % | 98 % | 95 % | 75 % | 44 % |
| Lottery ticket (rewind) | 98 % | 98 % | 98 % | **95 %** | **90 %** |
| Lottery ticket mask, new weights | 98 % | 98 % | 97 % | **96 %** | **90 %** |
| Random pruning | 98 % | 96 % | 89 % | 69 % | 38 % |

The lottery ticket is ahead because it is trained for 500 steps after every round and the others for 120. Frankle and Carbin found that the original initialization matters below about 21 percent. Here
it does not: the same mask with new initial weights is just as good.

## Generative models

### Diffusion model

A small diffusion model generates a heart, a butterfly, a word or your own drawing. The network, its gradients, Adam, DDPM and DDIM are written in NumPy.

- The path of every point from noise to the shape, in 2D or with the noise step as the third axis.
- An earlier state of the training can be selected, to see what the same noise becomes with it.
- **Arrows** shows the predicted direction at every position.
- The distance between generated and real points stands next to that between two samples of real points, and the loss next to its lowest possible value.
- With only twenty training points the network memorizes them.

### Generative adversarial network (GAN)

A generator and a discriminator are trained against each other. Both, their gradients and Adam are written in NumPy.

- Real and generated points at every stored step, on the output of the discriminator. **Hills** shows it as a surface.
- **Gradients** shows the training signal of the generator, **Noise grid** how it deforms a square into the shape, and **Trail** the path of the mean of its points.
- Losses: non-saturating, the original minimax loss with vanishing gradients, and WGAN with a gradient penalty.
- The distance to the real points, and the number of modes covered, which measures mode collapse.
- Both networks have their own layers, neurons and learning rates. The examples show mode collapse, a vanishing gradient and oscillation.

## Reinforcement learning and control

### Q-learning and SARSA

Agents learn to cross a maze. The height of a cell is its learned value.

- Compare Q-learning, SARSA and expected SARSA in rooms, narrow mazes, an area with obstacles or along a cliff, with pits, step costs and random slips.
- A light from every cell can follow the greedy policy. Its colour shows whether it leads to the goal, into a pit or in circles.
- Click a cell to add or remove a wall, and the agents are trained again.
- The learned values, the true ones from value iteration, and the error between them.
- The expected return of the learned policy is computed exactly, not estimated from episodes.

![The learned value of every cell of a maze as its height, and the way to the goal](images/maze.png)

### Cart-pole control

A cart balances a pole and is pushed twice. The same controller is shown at four stages of its training. With 20 seeds:

| | Simulated training time | Balances a nearly upright pole and recovers from the pushes | Swings up a hanging pole | Share of initial states it can recover, median |
|---|---|---|---|---|
| Gradients through the simulator | 55 minutes | **17** of 20 | 0 | 11 % |
| Evolution strategy | 160 hours | 15 of 20 | **12** of 20 | **78 %** |
| LQR (no training) | none | yes, up to about 35° | no | 10 % |

With known equations training is 170 times faster, but it only works near the upright position. Trained from all initial angles, that method learns nothing. A controller counts as successful if it succeeds from
nearly all of 200 initial states (95 % for balancing, 80 % for the swing-up).

## Evolutionary and swarm algorithms

None of these methods uses a gradient. Many are named after animals, and some are the same method under another name. The pages say which.

### Evolutionary algorithms

How many of 20 seeds reach the minimum with 600 evaluations, on four test functions:

| | Rosenbrock | Narrow valley | Many local minima | Deceptive |
|---|---|---|---|---|
| Genetic algorithm | 4 | 16 | 10 | 2 |
| (1+1) evolution strategy | 1 | **20** | 4 | 1 |
| Differential evolution | **16** | **20** | 10 | 2 |
| JADE | 8 | **20** | **20** | 2 |
| SHADE | 9 | 19 | **20** | 3 |
| L-SHADE | 13 | **20** | **20** | 1 |
| CMA-ES | **16** | **20** | 4 | 3 |
| Natural evolution strategy | **16** | **20** | 7 | 1 |
| Cross-entropy method | 1 | 6 | 13 | 0 |
| Island model | 4 | 17 | 15 | 1 |
| Clonal selection | 2 | 8 | 9 | **7** |
| Random search | 0 | 8 | 3 | **7** |

In the deceptive function a wide basin leads away from a deep, small hole. Methods that learn from their samples move into the basin, and random search wins. Only clonal selection, which keeps adding random points,
does as well. With eight variables instead of two, random search ends 5 above the minimum of the narrow valley, a genetic algorithm 0.4, and CMA-ES converges with 20 of 20 seeds.

### Ant colony optimization (TSP)

How much longer than the shortest known tour the results are, median of 20 maps with 30 cities and of 12 runs on berlin52:

| | 30 cities | Shortest tour found | berlin52 | Tours |
|---|---|---|---|---|
| Ant system | 0.4 % | 6 of 20 | 0.9 % | 3000 |
| Ant colony system | 0.0 % | 11 of 20 | 2.3 % | 3000 |
| Max-min ant system | 0.0 % | 11 of 20 | 1.7 % | 3000 |
| Genetic algorithm | 14 % | 0 | 76 % | 12 000 |
| Memetic algorithm (2-opt on every child) | **0.0 %** | **18** of 20 | **0.0 %** | 300 |
| Simulated annealing | 0.1 % | 10 of 20 | 2.4 % | 60 000 moves |
| Nearest neighbour, then 2-opt | 1.9 % | 4 of 20 | 3.9 % | one |
| Random tours | 146 % | 0 | 225 % | 3000 |

Without the distance information, with pheromone only, ants end 67 % above the shortest tour. Click into the picture to add a city.

### Swarm optimization

How many of 20 seeds reach the minimum with 1200 evaluations, and how many of four equal minima are occupied at the end:

| | Rosenbrock | Many local minima | Deceptive | Minima occupied, of four |
|---|---|---|---|---|
| Particle swarm (global best) | **16** | 19 | 3 | 1.0 |
| Particle swarm (ring topology) | 8 | 18 | 5 | 2.8 |
| Ant colony for continuous domains (ACO_R) | 11 | 14 | 0 | 0.9 |
| Artificial bee colony | 3 | **20** | 9 | 2.6 |
| Bees Algorithm | 8 | 11 | 12 | 2.5 |
| Bacterial foraging | 5 | 16 | 11 | 2.1 |
| Glowworm swarm | 2 | 1 | 12 | **3.1** |
| Fish school search | 3 | 10 | 0 | 1.0 |
| Stochastic diffusion search | 7 | 11 | **18** | 2.0 |
| Random search | 5 | 7 | 7 | 0.4 |

The more information is shared, the faster the swarm converges, and the more often to the same wrong point. On Rosenbrock some swarms are worse than random search.

### Nature-inspired metaheuristics

32 methods named after animals or other phenomena, with a note on the established method each one is close to. How many of 20 seeds reach the minimum with 1500 evaluations, when it lies exactly at the centre of the
search space and when it does not:

| | Close to | At the centre | Elsewhere |
|---|---|---|---|
| Harmony search (2001) | Evolution strategy | 16 | **20** |
| Biogeography (2008) | Genetic algorithm | 13 | 6 |
| Grey wolf (2014) | Particle swarm | 4 | 1 |
| Whale (2016) | Particle swarm | 13 | 0 |
| Harris hawks (2019) | Particle swarm | **20** | 0 |
| Slime mould (2020) | Particle swarm | **20** | 0 |
| Sparrow search (2020) | none | **20** | 0 |
| Arithmetic optimization (2021) | none | **20** | 0 |
| Particle swarm (1995) | | 2 | 0 |
| Random search | | 0 | 0 |

Most test functions in these papers have their minimum at the centre. A method with a bias towards the centre looks excellent there and fails when the minimum is shifted.
[Kudela (2023)](https://arxiv.org/abs/2301.01984) found this bias in 47 of 90 methods. Hundreds more such methods have been published.

### Genetic algorithms on bit strings

In the trap function every block of four bits is best when all are ones, but every small step leads to zeros. How many of 10 seeds find the best string of 32 bits with 10 000 evaluations, and the median result:

| | Bits of a block adjacent | Scattered |
|---|---|---|
| Genetic algorithm, one-point crossover | 1 of 10, 94 % | 0, 89 % |
| Memetic algorithm | 0, 88 % | 0, 84 % |
| (1+1) evolutionary algorithm | 0, 78 % | 0, 78 % |
| PBIL | 0, 88 % | 0, 84 % |
| UMDA | 0, 75 % | 0, 75 % |
| ECGA, learns groups of bits | **10 of 10** | **10 of 10** |
| BOA, learns a Bayesian network | **10 of 10** | **10 of 10** |
| Tabu search | **10 of 10** | 9 of 10 |
| Random search | 0, 75 % | 0, 72 % |

If every bit counts independently, as in the image task, it is the other way round: the (1+1) algorithm needs 720 evaluations, a genetic algorithm 2600, and BOA 7200.

### Swarm intelligence

Simulations of the systems that inspired these methods. Nothing is optimized here. Ants choose between two bridges by pheromone: with 20 seeds they settle on the short one 13 times and on the long one 6 times. If the
short bridge opens 500 seconds late, they stay on the long one every time. A network of tubes that widen with the flow finds the shortest path, and birds that only see their neighbours fly in one direction.

### Symbolic regression

Evolution searches for a formula through 21 points. How many of 8 seeds fit every point with 5000 evaluations:

| | x³ + x² + x | x⁴ + x³ + x² + x | sin x + sin(x + x²) | A function with a corner |
|---|---|---|---|---|
| Genetic programming | 6 | **7** | 2 | 0 |
| Cartesian genetic programming | 5 | 3 | 1 | 0 |
| Linear genetic programming | 4 | 4 | 1 | **1** |
| Gene expression programming | **7** | **7** | **4** | 0 |
| Grammatical evolution | 1 | 0 | 0 | 0 |
| Random search | 3 | 0 | 0 | 0 |

In grammatical evolution one changed number alters the meaning of everything after it, so children hardly resemble their parents.

### Neuroevolution

Small networks trained without gradients. How many of 5 seeds classify every point correctly with 6000 evaluations on all points, and the median number of evaluations needed:

| | A ring | XOR | Two moons | Two spirals |
|---|---|---|---|---|
| NEAT | 0, 89 % correct | 3, after 5150 | 0, 93 % correct | 0 |
| HyperNEAT | 0, 80 % correct | **5**, after 3700 | 0, 84 % correct | 0 |
| Genetic algorithm on the weights | **5**, after 4400 | **5**, after 430 | **5**, after 3300 | 0 |
| Evolution strategy | 0, 86 % correct | 2 | **5**, after 3500 | 0 |
| Architecture search (aging evolution) | **5**, after 160 | **5**, after 80 | **5**, after 240 | **2** |
| Gradient descent (Adam), for comparison | **5**, after 39 | **5**, after 8 | **5**, after 78 | 0 |

If a gradient is available, nothing is faster. But it does not find an architecture: six nodes are too few for the spirals, and only architecture search solves them.

### Multi-objective optimization

The share of the best possible hypervolume reached with 6000 evaluations and 40 solutions, median of 8 seeds, worst seed in brackets:

| | Convex front | Concave front | Five separate segments |
|---|---|---|---|
| NSGA-II | 98 % (98) | 97 % (96) | 99 % (93) |
| SPEA2 | 99 % (99) | 98 % (98) | 96 % (82) |
| MOEA/D | 99 % (98) | 98 % (97) | 93 % (82) |
| SMS-EMOA | 99 % (99) | 98 % (98) | 94 % (94) |
| Multi-objective particle swarm (MOPSO) | 97 % (97) | 96 % (95) | 98 % (97) |
| Weighted sum | 80 % (73) | 53 % (37) | 72 % (58) |
| Random search | 23 % (13) | 0 % | 29 % (21) |

On the two continuous fronts all five are close together. The segmented front separates them: each method loses a whole segment on some seeds.

### Novelty search

Robots drive through a maze. How many of 5 seeds reach the goal within 5000 evaluations, the median number of evaluations, and how many of the 256 cells of the maze were reached:

| | Winding path | Closed box | Hardly any walls |
|---|---|---|---|
| Objective-based search | **0**, 63 cells | **0**, 72 cells | 5, after 37 |
| Novelty search | **5**, after 2593, 239 cells | **5**, after 2090, 248 cells | 5, after 37 |
| Weighted sum of novelty and goal | 4, after 3547, 215 cells | 2, 120 cells | 5, after 37 |
| Novelty search with local competition | 2, 206 cells | 3, after 4069, 196 cells | 5, after 37 |
| MAP-Elites | 1, 184 cells | 2, 158 cells | 5, after 37 |
| Random search | 0, 130 cells | 1, 160 cells | 5, after 37 |

A search that only follows the goal covers less of the maze than random search. Without a deceptive wall none of this is needed.

### Coevolution

Two populations evolve against each other. Million test evaluations until a sorting network sorts every input, median of 5 seeds. All seeds succeed unless a number is given in brackets:

| | Six inputs | Eight inputs | Ten inputs |
|---|---|---|---|
| Evolving test cases | 0.22 | 0.87 | 8.6 |
| Evolving test cases, with archive | 0.14 | 0.96 | **5.0** |
| Random test cases | **0.08** | **0.85** | 6.3 |
| All test cases | 0.10 | 1.7 | 13.3 |
| Random networks | more than 4 (2 of 5) | never | never |

Hillis reported that parasites help. Here they save evaluations compared with testing everything, but random test cases are about as good. Predators that are also evaluated against earlier prey catch about 77 percent of
all earlier prey, without the archive 54 (24 seeds). For the prey it makes little difference.

### Learning classifier systems

Sets of readable rules, each an axis-parallel box. Share of the plane classified correctly, median of 3 seeds. The last row is the result of always predicting the more frequent class:

| | 3 × 3 checkerboard | Diagonal line | Ring | One box |
|---|---|---|---|---|
| XCS | 95 % | 93 % | 89 % | **99 %** |
| ZCS | 68 % | 93 % | 70 % | 80 % |
| Pittsburgh approach | **97 %** | **96 %** | **90 %** | 98 % |
| Negative selection, normal examples only | 87 % | 95 % | 89 % | 93 % |
| Random rule sets | 71 % | 87 % | 74 % | 95 % |
| Always the same class | 55 % | 51 % | 62 % | 80 % |

The Pittsburgh approach is ahead on tasks as small as these, but it uses the same 300 examples again and again, while XCS and ZCS see every example once. In ZCS general rules that are mostly right displace the accurate ones.

## Time series and state estimation

### Forecasting chaos (Lorenz)

In a chaotic system a small error grows tenfold in 2.5 time units, so better measurements extend the forecast only a little. How long a forecast stays correct, median of 20 seeds:

| | Correct for | Range |
|---|---|---|
| Exact equations, 3 correct digits of the initial state | 8.6 | 6.5 – 11 |
| 6 digits | 16 | 15 – 18 |
| 9 digits | 24 | 21 – 27 |
| 12 digits | 32 | 26 – 34 |
| Echo state network, 300 neurons, trained on 80 time units | **9.0** | 6.6 – 12 |
| The same, trained on 10 units | 4.2 | 1.2 – 9.7 |
| The same with 50 neurons | 2.9 | 0.3 – 6.1 |
| Next-generation reservoir (28 weights), trained on 10 units | 7.3 | 4.5 – 12 |

Every forecast fails eventually, but the networks continue to produce the correct attractor: they have learned the long-term statistics, not one trajectory. With 50 neurons only 10 of 20 do.

## Methods of the labs

These pages share one layout: a picture for every step, charts below it, and **All methods**, which runs every method on the same data. In *Regression and uncertainty*,
*Hierarchical and spectral clustering* and several others a click adds data points.

| Page | Methods |
|---|---|
| MCMC sampling | Metropolis; Langevin (unadjusted); Langevin with Metropolis correction (MALA); Hamiltonian Monte Carlo (HMC); Gibbs sampling; Parallel tempering; Gradient ascent (no sampling) |
| PINN failure modes | Fixed collocation points; Curriculum in time; Residual-based sampling |
| Parametric PINN | PINN with k as an input; One PINN per k; Fit to known solutions |
| PINN uncertainty | Bayesian PINN; Ensemble of twelve PINNs; Without the equation |
| Operator learning (DeepONet) | DeepONet; Linear map; Nearest neighbour |
| Equation discovery (SINDy) | SINDy (derivatives); Weak form (integrals) |
| Hamiltonian neural network | Plain network; Hamiltonian network |
| Regression and uncertainty | Gaussian process; Bayesian regression; Ridge; Lasso; Support vector regression; Gradient boosting |
| Double descent | Minimum-norm least squares; Ridge regression; Gradient descent; All weights trained |
| Matrix factorization | Alternating least squares; Stochastic gradient descent |
| Active learning | Uncertainty sampling; Query by committee; Farthest point (coverage); Uncertainty with random exploration; Random sampling |
| Hierarchical and spectral clustering | Hierarchical clustering; Mean shift; Spectral clustering |
| Dimensionality reduction | t-SNE; UMAP; PCA; Self-organizing map; Autoencoder |
| Anomaly detection | Isolation forest; Local outlier factor; Robust Gaussian (MCD) |
| Learning on graphs | Graph convolutional network (GCN); Label spreading; PageRank |
| Self-supervised learning | Contrastive, Euclidean (t-SimCNE); Contrastive, on the unit circle (SimCLR); VICReg; Positive pairs only; PCA (no training) |
| Digit recognition (CNN) | Convolutional network (CNN); Fully connected network; Softmax regression |
| Recurrent networks (RNN, LSTM, GRU) | LSTM; GRU; Plain RNN |
| Word embeddings | word2vec (skip-gram); word2vec (CBOW); PMI and SVD |
| Associative memory (Hopfield) | Hopfield network; Modern Hopfield network; Restricted Boltzmann machine (RBM) |
| Neural ODE and ResNet | Neural ODE; Residual network |
| Meta-learning (MAML) | MAML; First-order MAML (FOMAML); Reptile; Joint training; No meta-training |
| Knowledge distillation | Soft targets; Logit matching; Distillation on unlabelled images; Labels only |
| Catastrophic forgetting | Fine-tuning (no protection); L2 penalty on all weights; Elastic weight consolidation (EWC); Synaptic intelligence (SI); Full Laplace approximation; Learning without forgetting (LwF); Experience replay; Joint training |
| Adversarial examples | Projected gradient descent (PGD); Fast gradient sign method (FGSM); DeepFool; Few-pixel attack; Transfer attack; Random noise |
| Network pruning | Magnitude pruning; Weight times gradient (SNIP); Optimal brain damage (OBD); Neuron pruning; Lottery ticket (rewind); Lottery ticket mask, new weights; Random pruning |
| Normalizing flow, VAE and KDE | Normalizing flow; Variational autoencoder; Kernel density |
| Reinforcement learning algorithms | Actor-critic; Policy gradient (REINFORCE); PPO; Deep Q-network (DQN); Dyna-Q; Double Q-learning; Monte Carlo; Monte Carlo tree search (MCTS) |
| Cart-pole control | Gradients through the simulator; Evolution strategy; LQR (no training) |
| Multi-armed bandits | Thompson sampling; Upper confidence bound (UCB); Epsilon-greedy; Gradient bandit |
| Evolutionary algorithms | Genetic algorithm; Genetic algorithm with fitness sharing; (1+1) evolution strategy; Evolution strategy (μ/2, λ); Evolutionary programming; Differential evolution; JADE (self-adapting DE); SHADE; L-SHADE; CMA-ES; Natural evolution strategy (xNES); Cross-entropy method; Cultural algorithm; Island model; Clonal selection (CLONALG); Random search |
| Ant colony optimization (TSP) | Ant system; Ant colony system; Max-min ant system; Genetic algorithm; Memetic algorithm; Simulated annealing; 2-opt local search; Random tours |
| Swarm optimization | Particle swarm (global best); Particle swarm (ring topology); Ant colony for continuous domains (ACO_R); Artificial bee colony; Bees Algorithm; Bacterial foraging; Glowworm swarm; Fish school search; Stochastic diffusion search; Random search |
| Nature-inspired metaheuristics | Harmony search (2001); Firefly algorithm (2009); Bat algorithm (2010); Cuckoo search (2009); Grey wolf optimizer (2014); Whale optimization (2016); Moth-flame optimization (2015); Ant lion optimizer (2015); Salp swarm (2017); Sine cosine algorithm (2016); Harris hawks (2019); Gravitational search (2009); Teaching and learning (2011); Biogeography (2008); Jaya (2016); Flower pollination (2012); Black hole (2013); Invasive weeds (2006); Imperialist competition (2007); Cat swarm (2006); Multi-verse optimizer (2016); Fireworks algorithm (2010); Brain storm (2011); Dragonfly algorithm (2016); Grasshopper optimization (2017); Slime mould algorithm (2020); Arithmetic optimization (2021); Equilibrium optimizer (2020); Marine predators (2020); Sparrow search (2020); Butterfly optimization (2019); Elephant herding (2015); Particle swarm (1995); Genetic algorithm; Differential evolution (1997); Random search |
| Genetic algorithms on bit strings | Genetic algorithm; Memetic algorithm; (1+1) evolutionary algorithm; Simulated annealing; Tabu search; PBIL; UMDA; Compact genetic algorithm (cGA); ECGA; Bayesian optimization algorithm (BOA); Random search |
| Swarm intelligence | Ants, double bridge experiment; Slime mould, flow model; Slime mould, particle model; Boids; Vicsek model |
| Symbolic regression | Genetic programming; Cartesian genetic programming; Linear genetic programming; Gene expression programming; Grammatical evolution; Random search |
| Neuroevolution | NEAT; HyperNEAT; Genetic algorithm on the weights; Evolution strategy; Architecture search (aging evolution); Gradient descent (Adam); Random search |
| Multi-objective optimization | NSGA-II; SPEA2; MOEA/D; SMS-EMOA; Multi-objective particle swarm (MOPSO); Weighted sum; Random search |
| Novelty search | Objective-based search; Novelty search; Weighted sum of novelty and goal; Novelty search with local competition; MAP-Elites; Random search |
| Coevolution | Networks against test cases; Networks against test cases, with archive; Networks, random test cases; Networks, all test cases; Random networks; Predator and prey; Predator and prey, with archive |
| Learning classifier systems | XCS; ZCS; Pittsburgh approach; Negative selection; Random rule sets |
| Kalman and particle filters | Kalman filter; Particle filter; Hidden Markov model |
| Time series forecasting | ARIMA; Exponential smoothing (Holt–Winters); Trend and Fourier terms (least squares) |
| Forecasting chaos (Lorenz) | Exact equations; Echo state network; Next-generation reservoir (polynomial) |

## Keys

In the player of a simulation:

| Key | What it does |
| --- | --- |
| Space | Play and pause |
| ← → | One step back or on, with Shift ten |
| Home, End | To the first and to the last step |
| B | Play backwards |
| [ and ] | Begin and end a part that is repeated. Shift and the pointer choose it on the bar |
| L | Repeat the run, or the chosen part |
| , and . | To the moment before and to the next one |
| Ctrl+Z, Ctrl+Shift+Z | Undo a change of the settings, and do it again |
| I | Inspect a place, where a simulation has it. The arrow keys move the place, Enter chooses it, Escape ends it |

On the pages with a surface, R returns to the start. W A S D move the camera, Q and E go down and up, F follows the ball, and 0 shows the whole surface.
