<h1 align="center">ML-ViSSim</h1>

<p align="center"><b>See how a machine learns: every step of the walk down the cost surface, calculated and never made up.</b></p>

<p align="center">
  <a href="https://github.com/Alihanesentas/ML-ViSSim/actions/workflows/backend.yml"><img alt="Tests" src="https://github.com/Alihanesentas/ML-ViSSim/actions/workflows/backend.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
  <img alt="Python 3.12 or newer" src="https://img.shields.io/badge/python-3.12%2B-blue">
</p>

<p align="center"><a href="https://alihanesentas.github.io/ML-ViSSim/"><b>▶ Open it in your browser</b></a>, there is nothing to install</p>

![Three algorithms walk down the same surface. Two stop in the first valley, one rolls on into the lowest](images/walk.gif)

Interactive simulations for everyone who wants to understand what learning machines really do: 36 ways down a
cost surface, from gradient descent to CMA-ES, and more than 60 models, from a straight line to a transformer.
Choose data and a method, change every number, and watch each step with its exact values.

| | |
|---|---|
| ![A sheet with two spirals is folded until a flat cut parts them](images/folding.gif) | ![Balls roll into four valleys, each in the colour of its valley](images/swarm.png) |
| **How a network thinks in space.** It folds the plane of its data, layer by layer, until one flat cut parts the colours. | **256 starts at once.** The colours show from the first step on which valley catches which part. |
| ![A network that has learned two spirals](images/network.png) | ![Lights cross a maze, some to the goal and some in circles](images/maze.png) |
| **A whole network, neuron by neuron.** See what each one answers, epoch by epoch, and send a point through it. | **An agent that learns by trying.** A light from every place shows where its best moves lead. |
| ![A round and a long bowl under a ball on a surface](images/bowl.png) | ![Sixteen small pictures, four of them with the right answer](images/wall.png) |
| **What a step believes.** Every step goes to the bottom of a bowl, and the learning rate is its width. | **A matter of luck.** The same training from sixteen beginnings: some find the rule, others stay stuck. |
| ![A network looks at a handwritten five, with its patterns and where it finds them](images/digits.png) | ![Orange points made from noise have the shape of two moons](images/flow.png) |
| **What a network sees in a digit.** The patterns its windows look for, and where it finds them. | **Points out of noise.** A flow bends a straight net until noise has the shape of the data. |

**Three things to try first**, from the list *Open an example*:

1. *How long should a step be?* A learning rate of 1.8 jumps across the valley and arrives. 2.05 never does.
2. *Stuck in the wrong valley.* Momentum rolls through the valley in which the others stop.
3. *Learning by heart*, on the page *Whole network*. The loss on its own points falls while the loss on
   new ones climbs.

## Run it on your own computer

Needs Python 3.12 or newer. Take the package of the
[latest release](https://github.com/Alihanesentas/ML-ViSSim/releases/latest) or clone this repository, then:

```sh
python3 start.py
```

The first start sets up `PythonBackend/.venv`, which takes a few minutes and needs the internet.
After that nothing is loaded from the internet. The page opens in the browser by itself.

The project began with a client made in Unity. It still shows the cost surface and one walk, but everything new is in
the browser. To see it, start the backend, open `UnityFrontend/` in Unity and press Play. It looks at port 5000,
which AirPlay Receiver uses on a Mac: switch that off in System Settings first.

## Without a server

The [page on the internet](https://alihanesentas.github.io/ML-ViSSim/) has no server. The same Python backend
runs inside the visitor's browser, with [Pyodide](https://pyodide.org). A table you import never leaves
your computer.

- The first visit loads about 11 MB. SciPy and scikit-learn follow only when a calculation needs them.
- The numbers are those of the server: the tests compare both, in the engines of Chrome and Safari.
- Long calculations take longer than on your own computer with `start.py`.

`python BrowserBackend/build.py site` makes this version in the folder `site`. Any host for plain
files can serve it.

## What is where

| Folder | Contents |
|---|---|
| `PythonBackend/` | All calculations, behind a small HTTP interface |
| `WebFrontend/` | The client for the browser, served by the backend |
| `BrowserBackend/` | What it takes to run both without a server |
| `UnityFrontend/` | The first client, for the desktop (Unity 6000.0.60f1) |
| `design/` | The first sketch of the interface |

## What the web client does

- Generate data from a pattern or a formula of your own, or import a CSV table, choose a model, and compare up to three algorithms.
- Type in a function of your own. Every other name in it becomes a parameter with a slider, and the
  surface, its values and the walks change with it. Or let a random surface be made up.
- Look through the surface into a coordinate box with a cost axis, or switch to a solid block or a map.
  A ball only ever stands at a calculated place, at its exact cost; nothing between two steps is made up.
- Turn the surface. Double-click it to start somewhere else, or tap it twice on a phone.
- Take the tour: 30 seconds on what is to be seen. A first visit begins with it, and **Tour** in the
  title opens it again.
- Play, pause and step. The cost, the slope and the fitted curve follow every step.
- **Save video**, on every page, plays what is shown once and hands it over as a file, with its most
  important numbers in the picture. The view can be turned meanwhile. It is MP4 or WebM, whichever the
  browser makes; one that makes neither says so.
- See the exact lowest point, the largest stable learning rate and the error of the drawn surface.
- See how far noise in the data could move the lowest point.
- Type in an algorithm of your own, line by line, and let it run against the known ones. While you type, the
  page writes back how it reads the rule and what the rule does. It never guesses in silence. Functions of
  your own are read the same way.
- Open one of ten examples, from a learning rate that is too large to a walk that leaves a saddle.
  Each one says what to look for.
- Press **Bowl** to see what a step takes the ground for: a bowl with the same slope, whose bottom it goes
  to. A learning rate is the width of that bowl; Newton's method measures it.
- Open **Formula** to see the last step worked out line by line, with its real numbers. *0.9 · 4.8056 + (1 − 0.9) · 28.61*
  can be typed into any calculator.
- **Save as a notebook** takes data, surface and algorithms along as plain NumPy for Jupyter or Google Colab. At its end the
  notebook compares itself with the page, and with PyTorch where it has the same algorithm.
- Open **Loss curves** for the plain picture: the cost when only w0 or only w1 changes, the slope at every
  ball, and what every row of the data adds to the cost.
- With stochastic gradient descent, press **Batch** to see the ground as the few rows of the next step show
  it: a net that swings over the surface with every step. Those rows are marked in the data.
- See the steepest way down as an arrow on every ball, and by how many degrees the next step turns
  off from it.
- Walk from 144 starts at once, and see from where each algorithm arrives, how fast and in which
  valley.
- Press **Swarm** and 256 balls start all over the surface at once. The colour of a ball is that of the
  valley it will come to rest in, so the first step already shows which valley catches which part.
  A dot stays where each one has set out.
- Try every setting of models that have no surface (nearest neighbours, decision tree, random
  forest), and see where they begin to learn the noise by heart.
- Try 25 learning rates at once, and save all steps as CSV.
- The address holds the settings, so a reload or a copied link shows the same picture.

- Every built-in model has settings: loss, L1 and L2 penalty, power, activation, number of neurons,
  shape of the test surfaces and more. The surface moves into its new shape while a slider is dragged.
- Move through the space with the mouse, the wheel (towards the pointer) or the keys, or let the camera
  follow the ball. Depth colours can be switched off.

- Follow an algorithm that sends out many points, such as a particle swarm or CMA-ES. All its points stand on
  the surface at every step.
- Let the learning rate follow one of ten plans, and open **Steps** to see it next to the length of every step.

### All algorithms

Every algorithm walks down the same surface from the same start, each on a small map of its own.

- Press any place on a map to begin there, choose another surface or type in one of your own.
- Choose **Same work** for a fair race: one step of a swarm asks for dozens of costs, one step of gradient
  descent for a single slope. The page counts how often each one looks at the surface.
- Open **Ranking** to see who needs how many steps and how much work, and a link to watch any of them in 3D.
- Make every learning rate ten times larger, or let all of them follow a plan.

### A whole network

The second page trains a network with up to 8 layers of 32 neurons. Everything on it is calculated by
a real training, with slopes from backpropagation; nothing is a prepared animation.

- See what every neuron answers for every place of the data, and how strong each connection is, epoch by epoch.
- Choose **16 starts** and the same training begins 16 times with other numbers. The networks learn next to
  each other, and one sees how much of a success was luck. Click one to look into it.
- Choose **Algorithms** and the same training runs once with each of 20 algorithms, from gradient descent to
  Lion, LAMB and Muon, each at a learning rate that suits it.
- Open **Split** and the points part into train, validation and test, each with its live score. The same
  training runs with 16 splits, so one sees how far a score can lie from the one on 2,000 new points.
  **Best of 16** lets validation choose one of 16 networks, and shows why the test must not take part in that.
- Open **Folding** to see how it does that. The network lays the plane of the data over a sheet and folds it
  layer by layer, until one flat cut parts the two colours. The sheet follows every epoch. A layer with
  more than three neurons is seen from the three directions that hold most of it, and the page says how much.
- Watch **signals** run through it: the way of one point, with the real answer of every neuron and the
  share of every connection. Click a point to send that one.
- Choose the **features** the network is given of a point: x₁, x₂, their squares and product, or waves.
- Choose the layers, activation, first weights, algorithm, learning rate, batch, penalty and data.
- Compare the loss on the network's own points with that on 1,000 new ones: where they part, it
  begins to learn by heart.
- See the length of the slope in every layer, and how it vanishes in a deep sigmoid network.
- See the loss surface in the plane of the two main directions of the training. The page says how
  much of the way lies in this plane. The ball stands at its real loss, on or off the surface.

![Sixty points parted into train, validation and test, and the scores of sixteen such splits](images/split.png)

![The way of the training down the loss surface](images/loss.png)

### A learning agent

The third page lets agents learn to cross a maze by trying. Every place stands as high as the value
the agent has for it, and every move changes exactly the number it really changed.

- Compare Q-learning, SARSA and expected SARSA in rooms, narrow mazes, a stony field or along a cliff,
  with pits, a price for every move and a slippery floor.
- Switch on **All ways**: a light from every place follows the best moves the agent knows. Its colour tells
  whether they lead to the goal, into a pit or in circles, and a list counts them.
- Click a place to put or remove a wall, and the agents learn the new maze.
- See the learned values, the true ones from value iteration, and the error between them.
- See what the learned way really brings on average, calculated and not estimated from walks.

### Side by side

The page *Side by side* shows two to four surfaces next to each other: the same model with other settings, or
another algorithm on the same surface. All are real surfaces and walks from the same start.

- They turn, zoom and play together, so each one is seen from the same side at the same step.
- With **One height scale** the same height is the same cost everywhere. With **Own scales** each surface
  fills its box. The page always says which one is shown and what it covers.
- Below, one chart holds the cost of all walks, and a table where each of them ended and how far that is
  from the lowest point.

### Drawing borders

The page *Drawing borders* teaches ten classifiers to tell two classes of points apart: the perceptron, support
vectors, naive Bayes, LDA, QDA, nearest neighbours, a decision tree, a random forest, AdaBoost and gradient boosting.

- Watch every step: a line that turns, the points that hold the street, the cuts of a tree, the points that grow
  heavy. The colour of a place is the answer there, and the stronger it is, the surer.
- Some points are kept for the test, so you see when a method only learns by heart.
- Click in points of your own, or give some of them the wrong label.
- Open **All ten** for the border of every method on the same points, and **One setting** to see how the test
  changes with it.

### Finding groups

The page *Finding groups* looks for groups in points without labels, with k-means, a mixture of Gaussians (EM) or
DBSCAN, and shows every single step of the real calculation.

- Watch centres move and leave a trail, ellipses turn into the shape of their points, or DBSCAN walk
  from neighbour to neighbour. A point that belongs to several groups gets a mixture of their colours.
- Make blobs of different size, width and stretch, take another shape, or click in points of your own.
  Drag a centre to start from there.
- Look at the surface over the plane: the density of the mixture, the squared distance to the nearest
  centre, or the number of neighbours.
- See how the same search ends from up to 200 starts, how many of them get stuck, and open any result.
- Compare BIC, silhouette and inertia for one to eight groups.

### Twelve labs

These pages share one screen: a picture for every step, charts below it, and **All methods**, which runs all of them
on the same data. The list at the upper left opens them.

| Lab | Methods |
|---|---|
| Curves and doubt | Gaussian process, Bayesian regression, ridge, lasso, support vector regression, gradient boosting |
| Filling the holes | matrix factorization with alternating least squares and stochastic gradient descent |
| Groups by nearness | hierarchical grouping, mean shift, spectral grouping |
| Many directions to two | t-SNE, UMAP, PCA, self-organizing map, autoencoder |
| Known by their friends | graph network (GCN), label spreading, PageRank |
| Reading digits | convolutional network, full network, softmax regression |
| Networks with a memory | LSTM, GRU, plain RNN |
| Remembering pictures | Hopfield network, modern Hopfield network, restricted Boltzmann machine |
| Where points come from | normalizing flow, variational autoencoder, kernel density |
| Seven ways to act | actor-critic, REINFORCE, deep Q-network, Dyna-Q, double Q-learning, Monte Carlo, tree search |
| Try or stay | Thompson sampling, UCB, epsilon-greedy, gradient bandit |
| Following the unseen | Kalman filter, particle filter, hidden Markov model with Viterbi |

In *Curves and doubt* and *Groups by nearness* a click adds points of your own.

### Diffusion: from noise to a shape

The page *Diffusion* trains a small diffusion model and lets it turn noise into a shape: a heart, a
butterfly, a word you type or something you draw. The network, its slopes, Adam, DDPM and DDIM are
written in NumPy.

- See every point walk from noise to the shape, flat or with the noise step as the third axis. A point
  only ever stands at a place that was calculated; nothing is made up between two steps.
- Go back in the training and see what the same noise became when the network had learned less.
- Switch on **Arrows** to see at every place where the network leads a point.
- Compare the new points with real ones. The distance stands next to the one between real points,
  and the loss next to the lowest one there is.
- Learn from twenty points, and it learns them by heart.

### Two rivals: a generator against a discriminator

The page *Two rivals* trains a GAN. One network makes points out of noise, the other learns to tell them
from real ones, and the first learns from the second. Both, their slopes and Adam are written in NumPy.

- See real and made points at every kept moment of the game, on ground that shows where the discriminator
  takes a point for real. **Hills** makes a landscape of it.
- Switch on **Pushes** to see where the discriminator sends each point, **Bent noise** to see how the
  generator folds a square into the shape, and **Trail** to follow the middle of its points.
- Choose the classic loss, the first one, which gets stuck, or WGAN with a penalty on the slope.
- Read the distance to real points next to the one between real points, and how many parts of the shape get
  points at all. That is how mode collapse is counted.
- Give each network its own layers, neurons and learning rate, and watch the game go wrong: a generator
  that leaves out most dots, one that stands still, and two that run round in circles.

### Attention

The page *Attention* trains a small transformer in a few seconds and shows what it looks at. It has up to 4 layers
with 4 heads each, written in numpy together with its slopes.

- Let it learn to reverse, copy or sort, to go on with a pattern, to count brackets, or to guess the
  characters of a text of your own.
- See which symbols each head looks at, as curved lines or heat maps, with the exact weights in a table.
  Play the training and watch the pattern form.
- Step through the answer symbol by symbol, with the chance of every symbol that could come next.
- Turn a head off. Everything is calculated again without it, so you see what it was good for.
- Watch an induction head form with two layers, and see what one layer makes of the same task.

Here space plays the training, W writes the answer, left and right move through the answer, up and down
through the training.

![Two layers of a transformer that goes on with a pattern](images/attention.png)

### Keys

On the pages with a surface, space plays, the arrow keys step, R goes back to the start. W A S D fly, Q and E go down and up, F follows
the ball, 0 shows the whole surface.

## Tests

```sh
cd PythonBackend
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/ruff check . && .venv/bin/pytest -q
```

The web client is tested in a real browser; see `browser_tests/test_page.py`. The version without a
server has its own tests in `browser_tests/test_site.py`.

## How exact it is

<details>
<summary>Open</summary>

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
- A run says where it ended: `minimum`, `local_minimum`, `saddle`, `diverged`, `step_limit`,
  `finished` (a search has tried everything) or `outside` (a valley beyond the range of an own function).
- Every step returns a `state` text to send back with the next one. It holds the exact position and
  what the algorithm remembers, so a client that rounds to single precision, as Unity does, still
  gets exactly the path of an unbroken run.
- Every step of a walk was measured a second time with 60 digits, for all models that learn from data.
  The cost agrees to 14 digits, the slope to 13. The height above the lowest cost agrees to 4 digits
  even where it is only 10⁻²⁰ of a typical cost. Subtracting two costs would give nothing but rounding
  errors there (`tests/test_exact.py`).
- Every algorithm is written twice: in `algorithms/` for the app and in `recipes/` as a short function that needs nothing
  of it. Both walk the same path to seven digits, on several surfaces (`tests/test_recipes.py`). Eleven of them are also compared
  with recorded paths of PyTorch, to nine digits (`tests/test_more_algorithms.py`).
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
  EM and DBSCAN agree with those of scikit-learn from the same start (`tests/test_clusters.py`).
- The classifiers are compared with scikit-learn (`tests/test_borders.py`): the same trees, the same chances for
  naive Bayes, LDA, QDA and neighbours, the same errors for AdaBoost and the same loss for gradient boosting. The
  support vectors agree with libsvm to the accuracy at which the search stops. The test points are never learned from.
- The labs are checked in another way wherever there is one: against scikit-learn, SciPy and libsvm for curves, groups
  and densities, against one large Gaussian for the Kalman filter, against the eigenvector for PageRank, against
  thousands of walks for the worth of an agent's way. The slopes of every network agree with measured ones
  (`tests/test_lab_methods.py`, `tests/test_lab_models.py`).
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

</details>

## What there is to choose from

- **Models:** straight line, curve, logistic regression, one neuron, a small network, and three test surfaces that
  need no data (Rosenbrock, Himmelblau, Styblinski–Tang).
- **Algorithms:** gradient descent, stochastic gradient descent, momentum, Nesterov, RMSProp, Adam,
  Newton, brute force, random search, and any rule you type in.
- **Data:** generated from a pattern or a typed-in formula, or a CSV table of your own. It stays in memory.

## Interface

<details>
<summary>Open</summary>

| Request | Answer |
|---|---|
| `GET /health` | whether the backend is ready |
| `GET /catalog` | all models and algorithms with their settings, datasets and patterns |
| `POST /define_function` | a function of your own; `formula`, `loss`, `parameters`, `window`. Its `name` is then a model |
| `POST /configure_model` | a built-in `model` with other `settings`. Its `name` is then a model |
| `GET /made_up_function` | a random landscape; the same `seed` gives the same one |
| `GET /network_choices` | data shapes, activations, first weights and algorithms for `/train_network` |
| `POST /train_algorithms` | the same training once with every algorithm for networks |
| `POST /train_many` | the same training from sixteen beginnings: what every network answers and how much of it is right |
| `POST /train_network` | a whole training: losses, slopes, pictures of the neurons and the loss surface |
| `GET /maze_choices` | kinds of mazes and learning rules for `/train_agent` |
| `POST /train_agent` | agents in a maze: every episode, exact walks and tables of up to 80 of them, and the true values |
| `GET /border_choices` | kinds of points, methods and kernels for `/learn_border` |
| `POST /learn_border` | one classifier on two classes: up to 100 of its steps, each with a picture of its answers |
| `POST /judge_border` | only how it ends: a small picture and the share of right answers |
| `GET /group_choices` | kinds of points, methods, starts and group shapes for `/find_groups` |
| `POST /find_groups` | one search for groups with all its steps; `surface` adds pictures of the whole plane |
| `POST /try_group_starts` | the same search from many starts: scores, how many got stuck, the different results |
| `POST /score_groups` | inertia, silhouette and BIC for one number of `groups` |
| `GET /lab_choices/<lab>` | title, methods, settings with their limits, and examples of one lab |
| `POST /run_lab/<lab>` | all steps of a `method`: layers to draw, numbers and a sentence for each; `last` asks only for the end |
| `GET /diffusion_choices` | shapes, noise schedules and methods for the diffusion model |
| `POST /begin_diffusion` | a training as far as it is; a new one has not learned yet. Its `id` is used below |
| `POST /train_diffusion` | goes on with it for a quarter of a second. Ask again while its `state` is `learning` |
| `POST /walk_diffusion` | all points in every step from noise to shape, at one `moment` of the training, and their distance to real points |
| `POST /noise_diffusion` | real points in every step into the noise |
| `POST /arrows_diffusion` | the noise the network sees at every place of a grid, in every step |
| `GET /gan_choices` | shapes and losses for the two rivals |
| `POST /begin_gan` | a game as far as it is; a new one has not begun to learn. Its `id` is used below |
| `POST /train_gan` | goes on with it for a quarter of a second, and sends the losses after step `since` and the kept moments after the first `frames` |
| `GET /attention_choices` | the tasks for the transformer |
| `POST /train_attention` | prepares a training, or finds the one with the same settings. Its `id` is used below |
| `POST /continue_attention` | trains for a moment and tells how far it is: losses, and scores on sequences it has never seen |
| `POST /read_attention` | what it writes behind a `sequence` at every moment, all attention weights and chances; `off` lists heads to leave out |
| `POST /heads_attention` | where every head looks at one `moment`, and the scores without it |
| `POST /symbols_attention` | symbols and places as points on their two main directions |
| `POST /read_rule` | the parameters of a typed-in algorithm. It runs as `OwnRule`, with `rule` and the parameters as `hyperparameters` |
| `POST /generate_data` | a new dataset; `pattern` (`own` with a `formula` of x), `samples`, `noise`, `outliers`, `seed` |
| `POST /import_data` | a dataset from CSV text; `content`, `x_column`, `y_column`, `standardize` |
| `GET /data` | the points of a dataset |
| `POST /predict` | the line or curve of a model at one position |
| `GET /cost_grid` | the surface as lists, over a range that suits the data |
| `GET /get_cost_surface` | the surface as a mesh, for Unity |
| `GET /analyze` | facts about the surface |
| `POST /calculate_next_step` | one step |
| `POST /run_simulation` | a whole run |
| `POST /worked_steps` | `count` steps after the `first` ones, line by line: `formula`, `numbers` and `value` |
| `POST /notebook` | the walks of one to three `walkers` as a Jupyter notebook |
| `POST /search_learning_rate` | the steps needed with many learning rates |
| `POST /try_starts` | one algorithm from `side` x `side` starts: which arrive, steps, looks at the data |
| `POST /search_hyperparameter` | the error of `knn`, `decision_tree` or `random_forest` for every setting |

</details>

## How the backend is built

- `expressions.py`: reads typed-in formulas and calculates their exact slopes and curvatures.
- `models/`: cost functions. A new one implements `BaseModel` and is registered in
  `models/__init__.py`.
- `algorithms/`: ways to walk over the surface. A new one implements `BaseAlgorithm` and is
  registered in `algorithms/__init__.py`.
- `labs/`: the methods of the labs. Each is a generator that yields a `Frame` for every step, made of dots, lines, bands
  and tables. A new method needs no new page. `slopes.py` finds the slopes of any calculation, for all networks here.
- `recipes/`: every algorithm once more as a short function. `worked.py` runs it line by line and writes down the numbers,
  `surfaces.py` and `notebook.py` make the notebook.
- `services/`: datasets, surfaces, runs, analysis and the catalog.
- `api/`: reads requests and turns errors into JSON answers with a message. One file for every page,
  listed in `app.py`.
- `packing.py`: turns many numbers into short text for the client.

## How the web client is built

- `main.js`: connects the settings, the backend and the pictures. `state.js` holds what the page
  knows, `api.js` sends the requests through `transport.js`.
- `page.js`: what every page needs: messages, tabs, keys, the clock of the playback, and the numbers
  beside the picture.
- `scene.js`: the surface, the paths and the balls. `plot.js`: the small line and scatter charts.
- `readings.js`: the numbers of one step. `worked.js`: its formula with these numbers, and the notebook. `compare.js`: the tabs that try many things at once.
- `own.js`: the form for a function of your own. `tour.js`: the cards of the tour. `film.js`: the video.
- `network.js`: the page of the whole network. `neurons.js` draws the network and its answers,
  `signals.js` the way of a point through it, `fold.js` the sheet that is folded,
  `wall.js` many networks next to each other.
- `swarm.js`: hundreds of balls at once. `bowl.js`: the bowl whose bottom a step goes to.
  `batch.js`, `ground.js`: the ground that the rows of one step show.
- `maze.js`: the page of the learning agent. `mazescene.js` draws the maze, `flow.js` the
  lights on all ways, `mazeexamples.js` holds its examples.
- `compare-surfaces.js`: the page with several surfaces. `compare-examples.js` holds its examples,
  `sheet.js` makes one picture of all of them for the video.
- `borders.js`: the page that draws borders. `borderplane.js` draws the points and the border, `bordertrials.js`
  the comparisons, `borderexamples.js` holds the examples. `paper.js`: the plane it shares with the next page.
- `lab.js`: the page of all labs. `labplane.js` draws the layers of a step and knows no method.
  `pages.js`: the list of all pages.
- `clusters.js`: the page that finds groups. `clusterplane.js` draws the plane, `clusterspace.js` the
  surface over it, `clustertries.js` the many starts and scores, `clusterexamples.js` holds the examples.
- `diffusion.js`: the page of the diffusion model. `cloud.js` draws its points and paths, `sketch.js`
  takes a drawing, `diffusionexamples.js` holds its examples.
- `race.js`: the page with all algorithms. `racemaps.js` draws its small maps.
- `gan.js`: the page of the two rivals. `rivalscene.js` draws their game, `ganexamples.js` holds its
  examples. `planform.js`: the settings of this page and the diffusion page, and how the address keeps them.
- `attention.js`: the page of the transformer. `arcs.js` draws its lines and heat maps,
  `attentionexamples.js` holds its examples.
- `pages.js`: the list of pages in the navigation. A new page is one more line.
- `examples.js`: the examples. A new one is one more entry.

## License

[MIT](LICENSE). Some files belong to others and keep their own terms: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
