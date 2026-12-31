# The pages

[Back to the start](../README.md). All of them in pictures: [the gallery](https://alihanesentas.github.io/ML-ViSSim/simulations.html).

## The way from nothing

The gallery begins with ten steps for somebody who has never seen any of this. Each one is an idea, a page, an example to open there and
one thing to look for:

1. Learning means walking downhill (*Two numbers*)
2. The nearest valley is not always the lowest (*Two numbers*)
3. There are many ways down (*All algorithms*)
4. Learning is not learning by heart (*Drawing borders*)
5. One neuron draws one line (*Whole network*)
6. A network finds out what to look for (*Reading digits*)
7. There is order without any answers (*Finding groups*)
8. Some things are learned by trying (*Learning agent*)
9. What takes noise away can make something new (*Diffusion*)
10. Now one of your own (*Playground*)

Who comes along the way sees the step above the settings, with a button that opens its example. The browser remembers how far one has
come. No page is left out: in the gallery every other one says after which step it is easy to follow.

A new step is one line in `frontend/js/core/way.js`, and so is the hint for a new group of pages.

## The guide

[`guide.html`](https://alihanesentas.github.io/ML-ViSSim/guide.html) goes through all simulations in ten chapters, in the order of the ten steps.
An example that is opened from it has its part of the guide beside the picture, with the way to the next part. **This page in the guide**, in the
list of pages, leads there from any simulation.

## Two numbers

- Generate data from a pattern or a formula of your own, or import a CSV table, choose a model, and compare up to four algorithms. The plus at the upper
  right of the picture brings one more, there as in the playground and on *Side by side*.
- Type in a function of your own. Every other name in it becomes a parameter with a slider, and the
  surface, its values and the walks change with it. Or let a random surface be made up.
- Look through the surface into a coordinate box with a cost axis, or switch to a solid block or a map.
  At a step a ball stands at its calculated place and its exact cost. Between two steps it rolls along the straight
  line that joins them, only so that the eye can follow it; no number is made up for it.
- Click the dot of a step, or tap it, to read its w0, w1 and cost right beside it. A click next to it or Esc closes that again.
- Come near to a step with the mouse, and its w0 and w1 fade in over it as a matrix.
- Turn the surface. Double-click it to start somewhere else, or tap it twice on a phone.
- Take the tour: 30 seconds on what is to be seen. A first visit begins with it, and **Tour** in the
  title opens it again.
- Play, pause, or go step by step with the buttons beside Play or the arrow keys. No page begins to play by itself.
  The cost, the slope and the fitted curve follow every step.
- Open **Log** for all steps with all numbers. A click on a row, or the arrow keys in it, lead the picture to that step
  and open its numbers there.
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
  follow the ball. Depth colours can be switched off. In the light look they go from yellow at the lowest place to dark red.

- Follow an algorithm that sends out many points, such as a particle swarm or CMA-ES. All its points stand on
  the surface at every step.
- Let the learning rate follow one of ten plans, and open **Steps** to see it next to the length of every step.

![A round and a long bowl under a ball on a surface](images/bowl.png)

## All algorithms

Every algorithm walks down the same surface from the same start, each on a small map of its own.

- Press any place on a map to begin there, choose another surface or type in one of your own.
- Choose **Same work** for a fair race: one step of a swarm asks for dozens of costs, one step of gradient
  descent for a single slope. The page counts how often each one looks at the surface.
- Open **Ranking** to see who needs how many steps and how much work, and a link to watch any of them in 3D.
- Make every learning rate ten times larger, or let all of them follow a plan.

## The playground

A place for models of your own.

- Build a formula from symbols. Click into it and choose a sign: a fraction, a power, a root, a sum, or one of the
  **Building blocks** such as a hidden layer or a Fourier series. What is chosen in the formula goes into the new box.
- Or type: `/` makes a fraction, `^` a power, `_` an index and `sum(` a sum. The arrow keys lead in and out of every
  box, and **Text** shows the same formula as one writes it in a program.
- Every name that is no column of the data becomes a weight, up to 120 of them. `w[i]` in a sum over `i` is another
  weight for every `i`.

  | Write | for |
  |---|---|
  | `sum(k, 1, 5, a[k] * sin(k*x))`, `prod(…)` | a sum or a product, with a letter that counts |
  | `h[i] = tanh(w[i]*x + b[i])` | a line of its own, to use as `h[i]` below. The last line is the model |
  | `f(u) = u * exp(-u)` | a function of your own, to use as `f(2x)` |
  | `if(x > c, a, b)` | one thing or the other |
  | `diff(f(x), x)` | the exact slope |
  | `int(t, 0, x, exp(-t^2))` | an integral |
  | `at(diff(p, t), t, 0)` | something at one place, here the slope at the beginning |
  | `x[j]`, `columns` | the column with this number, and how many there are |

- Choose the cost of a row or build it as well, with `p` for the prediction and `y` for the truth. It may use the
  weights: `+ 0.1 * w1^2` is a ridge penalty. **Find its lowest point** needs no data.
- **Solve an equation (PINN)** instead, also in the list of pages, with a physics-informed network (PINN). Type any differential equation, and the network,
  its first weights and the conditions are made from it:

  | Type | for |
  |---|---|
  | `u'' + 0.6u' + 4u = 0`, `d²u/dt² = -u` | an equation in one variable |
  | `u_t = 0.2 u_xx`, `∂u/∂t = ∂²u/∂x²` | one in several, up to three |
  | `x' = x - x y` and `y' = x y - y` below it | a system, with up to four unknown functions |
  | `u(0) = 1`, `u'(0) = 0`, `u(x, 0) = sin(pi x)` | conditions. The time comes last. Those that are missing are added |
  | `k = 0.6` | the value of a number in the equation. Without it, it is 1 |
  | `u = y` | the solution has to meet the measurements. The numbers of the equation are then looked for. With **Own table**, y is its target, and the variables have to be its columns |

- **Made from it** shows the network and everything it has to fulfil, to change by hand. The number beside an equation
  says how much it counts. The cost is the squared difference of its two sides.
- **How it learns** shows the training from inside, at every step:
  - what each neuron adds, and the network as their sum
  - the left side of the law minus the right one, at every place. Where it is 0 the law holds
  - one step in numbers, at a place you choose: the answer of the network and its slopes, the same put into the
    equations, what that costs, and the weights that move the most
- **Range** lets the training begin with the first piece of the time and add the others in the first half of the steps. All
  at once, a network can fall down to a wrong solution that fulfils the law as well, such as 0 for ever. Six starts each, a start
  counts as right with an error below 5 %:

  | Law, up to | All at once | In 5 pieces |
  |---|---|---|
  | growth to a limit, t = 5 | 0 of 6 | **6 of 6** |
  | growth to a limit, t = 10 | 1 of 6 | **6 of 6** |
  | two resting places, u' = u − u³, t = 8 | 3 of 6 | **6 of 6** |
  | an illness that spreads, t = 20 | 2 of 6 | **5 of 6** |
  | a push that swings, u' = −u + sin(2t), t = 10 | **5 of 6** | 3 of 6 |
  | a spring, t = 6 | **6 of 6** | 5 of 6 |
  | a spring t = 12, an oscillator of van der Pol t = 10, hunters and prey t = 12 | 0 of 6 | 0 of 6 |

  So it is no cure for everything. A long range with many swings needs more neurons and more steps first. It cannot be
  chosen where conditions stand at two ends or measurements hold the solution.
- **Can this answer be trusted?** A box beside the picture says so at the end of the training. If there is a solution to compare
  with, it has the last word. If there is none, it looks for signs:
  - a law that is broken at its worst place by more than a fifth of its terms, which a low mean cost hides
  - a value at the beginning or at an edge that is missed
  - a cost that is ten times as high at new places
  - **Ask four more networks:** they learn the same with other first weights, two of them with the other **Range**. If one
    fulfils the law at least about as well and says something else, one of the two is wrong. Their curves appear in the picture

  With limits set on other laws, this was tried on 128 trainings with 8 laws it had not seen. The first three signs found 45 % of
  the wrong answers, and with the four networks 84 %. None of the 80 right ones was called wrong. So silence is no proof: when all networks
  roll into the same wrong valley, nothing speaks against it.
- Below, **Every equation** shows what each of them costs and how hard it pulls at the weights. If a condition pulls much
  harder than the law, change the number beside it. **Numbers of the law** shows how a friction is found.
- The found solution is compared with a classical one: Runge–Kutta or collocation for one variable, differences for a time
  and a place or for two places. If neither fits, or if its answer still changes on a finer grid, the page says why. A solution you know can be typed in as well.
- Drag a weight: the white curve follows at once, and its cost is shown. **Go on from here** begins the next walk
  where the first algorithm stands.
- Make rows from a rule with up to 12 columns, noise and outliers, or open a CSV with up to 40 columns and 5,000 rows.
  A part of the rows is held back, and the cost on it is shown beside the other.
- **More about the data**: another kind of noise, noise that grows, rows that lie evenly or mostly in the middle, a gap
  without rows, and columns that are alike.
- **More about the training**: how many rows a step sees, and a penalty on squared (ridge) or absolute weights (lasso).
- Let up to four of 34 algorithms learn it, or a rule of your own. Keep a weight as it is by taking away its tick.
- **Surface** shows the cost over any two of the weights. The others stay where the walk ended, or where it was at the
  step you choose with **Cut here**. **Predictions** shows the model against the data, and
  **Map** what it says everywhere over two of the columns.
- **Every weight** lists all numbers, and saves every step as a CSV.
- **Test**, beside **Build**, compares the model with up to ten ready ones of scikit-learn, from the mean over a random forest
  to a neural network. All of them learn from the same rows and are asked about the same others:
  - The rows are cut into parts, each part is held back once, and that is done again in several rounds. If the rows follow
    each other in time, choose **The last rows**.
  - The others try a few settings on a quarter of the rows they learn from. Your model can begin from several first weights in
    every split. The one with the lowest cost on the rows it learned from counts.
  - A difference is only called one if its 95 % interval leaves out 0. The interval takes into account that the splits share
    rows, and that there are several others.
  - **How they learn** shows yours beside another one, step by step, tree by tree or level by level, with the error on the
    learned rows and on the new ones. If most of a clear difference comes from a third of the rows, the page says from which.
  - The notes say what speaks against the numbers: a cost that was still falling, few rows for many weights, rows that are in
    the table twice, or many models tried on the same rows.
- The link in the address bar brings all of it back, except a table: that never leaves your computer.

## What physics adds

- Type equations of your own: one or several unknown functions of up to three variables, how it starts, what holds at the
  edges, numbers, functions of your own such as `K(u) = k exp(u)`, and a push from outside.
- Five networks learn at once, from the same first weights and the same measurements: from measurements only, the same
  trained carefully (it chooses its penalty and when to stop by guessing measurements it leaves out), with start and edges,
  with the equations, and from the equations alone. Next to them stand two that need no network: straight lines between
  the measurements, and the equations solved by a classical method.
- See the total loss as `L = w₁·L₁ + w₂·L₂ + …` with the numbers of the current step. Every term has a name, an equation, a
  weight, points of its own, its share of the loss, and how hard it pulls at the weights. Change them, remove them, or add more.
- The error is given for three parts: where it was measured, in a gap, and after the last measurement.
- Every processor rounds a little differently, and a long training can make much of that. With first weights changed by a
  hundred-trillionth, the network without equations was between 0.6 and 4.6 off after the last measurement of the first example,
  and the one with them between 0.002 and 0.006. The careful network is not always the better one of the two without equations.
- Let the truth follow other equations than the networks are told, and see when physics does harm.
- Let the page find numbers that nobody knows, such as a rate of cooling.
- "How much does it help?" repeats everything with 3 to 10 sets of measurements and first networks, for more measurements, more
  noise, other weights, or a wrong number. It says so when there is no clear difference.
- Take a table of your own. Its columns are measurements, places and times, or a push from outside. It stays on your computer.
- The truth that the made measurements come from follows typed-in equations. How much the equations help there says nothing
  about how well they describe the real world. Only a table of your own can tell that.

## A whole network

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
- Choose the **features** the network is given of a point: x₁, x₂, their squares and product, waves, or **any formula of x1 and x2 that you type in**,
  such as `sin(x1) * x2`. A network can have up to 32.
- Type in an **activation of your own**, any formula of z such as `z * sigmoid(z)`. The network learns with its exact slope.
- Choose the shape **Own points** to draw the data, or take it from a CSV with two columns of numbers and one with two
  classes. Three in ten points are kept aside to stand for new ones. A table never leaves your computer.
- Choose the layers, activation, first weights, algorithm, learning rate, batch, penalty and data.
- Compare the loss on the network's own points with that on 1,000 new ones: where they part, it
  begins to learn by heart.
- See the length of the slope in every layer, and how it vanishes in a deep sigmoid network.
- See the loss surface in the plane of the two main directions of the training. The page says how
  much of the way lies in this plane. The ball stands at its real loss, on or off the surface.

![Sixty points parted into train, validation and test, and the scores of sixteen such splits](images/split.png)

![The way of the training down the loss surface](images/loss.png)

![A network that has learned two spirals](images/network.png)

![Sixteen small pictures, four of them with the right answer](images/wall.png)

## A learning agent

The third page lets agents learn to cross a maze by trying. Every place stands as high as the value
the agent has for it, and every move changes exactly the number it really changed.

- Compare Q-learning, SARSA and expected SARSA in rooms, narrow mazes, a stony field or along a cliff,
  with pits, a price for every move and a slippery floor.
- Switch on **All ways**: a light from every place follows the best moves the agent knows. Its colour tells
  whether they lead to the goal, into a pit or in circles, and a list counts them.
- Click a place to put or remove a wall, and the agents learn the new maze.
- See the learned values, the true ones from value iteration, and the error between them.
- See what the learned way really brings on average, calculated and not estimated from walks.

![Lights cross a maze, some to the goal and some in circles](images/maze.png)

## Side by side

The page *Side by side* shows two to four surfaces next to each other: the same model with other settings, or
another algorithm on the same surface. All are real surfaces and walks from the same start.

- They turn, zoom and play together, so each one is seen from the same side at the same step.
- With **One height scale** the same height is the same cost everywhere. With **Own scales** each surface
  fills its box. The page always says which one is shown and what it covers.
- Below, one chart holds the cost of all walks, and a table where each of them ended and how far that is
  from the lowest point.

## Drawing borders

The page *Drawing borders* teaches ten classifiers to tell two classes of points apart: the perceptron, support
vectors, naive Bayes, LDA, QDA, nearest neighbours, a decision tree, a random forest, AdaBoost and gradient boosting.

- Watch every step: a line that turns, the points that hold the street, the cuts of a tree, the points that grow
  heavy. The colour of a place is the answer there, and the stronger it is, the surer.
- Some points are kept for the test, so you see when a method only learns by heart.
- Click in points of your own, or give some of them the wrong label.
- Open **All ten** for the border of every method on the same points, and **One setting** to see how the test
  changes with it.

## Finding groups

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

## Forty-five labs

These pages share one screen: a picture for every step, charts below it, and **All methods**, which runs all of them
on the same data. The list at the upper left opens them.

| Lab | Methods |
|---|---|
| When a PINN goes wrong | all at once, longer piece by piece, asking where the law is broken |
| One network for every setting | the law for every k, a new network for each k, copies of finished solutions |
| Where to measure next | Bayesian PINN, twelve PINNs that vote, the same network without the law |
| Draw it, solved at once | DeepONet, one table of numbers (least squares), the most similar example |
| Finding the law | sparse identification (SINDy) from slopes and in its weak form |
| Keeping the energy | ordinary network, Hamiltonian network |
| Layers that flow | neural ODE, residual network |
| Curves and doubt | Gaussian process, Bayesian regression, ridge, lasso, support vector regression, gradient boosting |
| The error that falls twice | smallest weights that fit, with a penalty, gradient descent, all weights trained |
| Filling the holes | matrix factorization with alternating least squares and stochastic gradient descent |
| Groups by nearness | hierarchical grouping, mean shift, spectral grouping |
| Many directions to two | t-SNE, UMAP, PCA, self-organizing map, autoencoder |
| Known by their friends | graph network (GCN), label spreading, PageRank |
| Reading digits | convolutional network, full network, softmax regression |
| Odd ones out | isolation forest, local outlier factor, robust Gaussian |
| Words as places | word2vec as skip-gram and CBOW, counting with PMI and SVD |
| Networks with a memory | LSTM, GRU, plain RNN |
| Remembering pictures | Hopfield network, modern Hopfield network, restricted Boltzmann machine |
| Where points come from | normalizing flow, variational autoencoder, kernel density |
| Eight ways to act | actor-critic, REINFORCE, PPO, deep Q-network, Dyna-Q, double Q-learning, Monte Carlo, tree search |
| Keeping it upright | learning through the physics, learning by trying (evolution), formula (LQR) |
| Try or stay | Thompson sampling, UCB, epsilon-greedy, gradient bandit |
| Following the unseen | Kalman filter, particle filter, hidden Markov model with Viterbi |
| What comes next | ARIMA, Holt–Winters, least squares with waves |
| How far ahead | the law with a start that is a little off, echo state network, learned products |
| Generation by generation | genetic algorithm, also with sharing and on islands, evolution strategies with the rule of one fifth and with inherited steps, evolutionary programming, differential evolution, JADE, SHADE, L-SHADE, CMA-ES, natural evolution strategy, cross-entropy, cultural algorithm, clonal selection, pure chance |
| Ants find the way | ant system, ant colony system, max-min ant system, genetic algorithm with order crossover, memetic algorithm, simulated annealing, 2-opt, random tours |
| Swarms | particle swarm, also in a ring, ants without ways (ACO_R), artificial bee colony, Bees Algorithm, bacterial foraging, glowworms, fish school, stochastic diffusion, pure chance |
| New names, old ideas | harmony search, fireflies, bats, cuckoos, grey wolves, whales, moths, ant lions, salps, sine cosine, Harris hawks, gravitational search, teaching and learning, biogeography, Jaya, flower pollination, black hole, invasive weeds, imperialist competition, cats, multi-verse, fireworks, brain storm, dragonflies, grasshoppers, slime mould, arithmetic optimization, equilibrium, marine predators, sparrows, butterflies, elephants, and four well-known ones beside them |
| Bits that breed | genetic algorithm with one cut or even crossing, memetic algorithm, (1+1), simulated annealing, tabu search, PBIL, UMDA, compact genetic algorithm, ECGA, BOA, pure chance |
| No one in charge | ants on two bridges, slime mould as a net of tubes, slime mould of particles, flock of birds (boids), birds that make mistakes (Vicsek) |
| Formulas that breed | genetic programming, Cartesian genetic programming, linear genetic programming, gene expression programming, grammatical evolution, pure chance |
| Networks that grow | NEAT, HyperNEAT, genetic algorithm on the weights, evolution strategy as at OpenAI, evolution of shapes in which the oldest dies, the slope for comparison, pure chance |
| Many best answers | NSGA-II, SPEA2, MOEA/D, SMS-EMOA, a particle swarm with a store, one sum after the other, pure chance |
| Looking for the new | the nearest to the goal, novelty search, newness and goal together, novelty with local competition, MAP-Elites, pure chance |
| An arms race | networks against tests that breed, the same with a memory, tests by chance, all tests, pure chance, hunters and prey, hunters and prey with a memory |
| Rules that fight | XCS, ZCS, whole lists of rules that breed, detectors by negative selection, lists by pure chance |
| What is forgotten | just going on, holding all weights, EWC, SI, a whole table of springs (Laplace), asking the old self (LwF), keeping a few examples, everything again |
| Fooling a network | many small steps (PGD), one step (FGSM), over the nearest border (DeepFool), only a few dots, made for another network, pure chance |
| Cutting a network down | the smallest go, size times slope, the least harm (OBD), whole neurons, the lottery ticket, the same from another start, pure chance |
| Walking a hill by chance | Metropolis, Langevin, Langevin with the question at the end (MALA), Hamiltonian Monte Carlo, Gibbs, parallel tempering, only the slope |
| Learning to learn | MAML, the short way (FOMAML), Reptile, simply learning all of them, without practice |
| Which one to ask | where it is least sure, where many voices differ, where it has never been, least sure and now and then by chance, by chance |
| Learning without names | pull and push on a plane (t-SimCNE), on a circle (SimCLR), pull and keep the spread (VICReg), only pull, without learning (PCA) |
| Teacher and student | the teacher's answers (distillation), the teacher's numbers, pictures without a name, only the names |

In *Curves and doubt* and *Groups by nearness* a click adds points of your own, in *Where to measure next* it chooses the place. In *Draw it, solved at once* you draw a whole curve.

*When a PINN goes wrong* trains ten networks with other first weights on the same equation, so one sees how much is luck.
How many of 50 networks have found the solution to 5 %, with the settings of the examples and five seeds:

| Equation | All at once | Longer piece by piece | Asking where the law is broken |
|---|---|---|---|
| Growth with a limit, up to t = 8 | 18 | **49** | 20 |
| A short push | 4 | 13 | **33** |
| A spring, up to t = 20 | **40** | 13 | 29 |

There is no help that fits every equation. The cost where the law is asked stands beside the cost everywhere: with the push the
second one gives a warning, with the growth neither does.

In *One network for every setting* a number k of the equation is an input of the network, like the time. After one training the
slider of k changes the solution at once. The error over all k from 0 to 2, middle of ten seeds:

| Equation | Learns the law | Copies 4 solutions | Copies 8 | Copies 12 |
|---|---|---|---|---|
| A spring with friction k | 0.7 % | 71 % | 8 % | 0.3 % |
| Growth with speed k | 0.2 % | 7 % | 0.7 % | 0.1 % |
| A push that swings | 0.2 % | 67 % | 11 % | 1.8 % |

So a network can also learn from finished solutions, if somebody has calculated enough of them. For a k beyond its training
neither is of use, and the law, which can be checked without knowing the solution, says so.

In *Where to measure next* a network says how unsure it is, and chooses the place of the next measurement itself. The error of the
curve in the middle of 20 seeds, with measurements that are 5 % off:

| A swing, after | 0 | 2 | 4 | 6 | 10 measurements |
|---|---|---|---|---|---|
| Bayesian PINN | 100 % | **4 %** | 3 % | 2 % | 3 % |
| Twelve PINNs | 100 % | 86 % | 53 % | 17 % | 4 % |
| Without the law | 100 % | 131 % | 129 % | 99 % | 22 % |

Twelve networks that agree need not be right: before the third measurement nearly the whole curve lies outside of their band.
Along a greenhouse, where only the two ends are unknown, two sensors at places of its own choice leave an error of 7 %, and two
spread evenly 44 %. If something happens that the law does not know, the band stays narrow and is wrong. Only less trust in the
law helps.

In *Draw it, solved at once* a network has learned what follows from a push, for every push of a kind and not for one. Draw one, and
the answer comes without any training. The error for pushes it has not seen, in the middle of 8 seeds:

| | Stiff spring | A push that jumps | Fast shaking | Heated rod |
|---|---|---|---|---|
| DeepONet, 1000 examples | **8 %** | **12 %** | 205 % | 3 % |
| One table of numbers (least squares) | 38 % | 73 % | 177 % | **0 %** |
| The most similar example | 38 % | 32 % | 148 % | 29 % |
| DeepONet, 50 examples | 38 % | 29 % | 322 % | |

The spring gets stiffer, so no table fits it. The rod obeys a linear law, and there a network is not needed. Fast shaking is unlike
everything in the examples, and none of the three knows what to do with it.

*Finding the law* begins with measurements over time and a list of candidates such as x, x y or sin x. The candidate that is
missed least goes, then the next one, until no other can. What is left is the equation. How often exactly the right terms
were left, in 20 collections of noise, from slopes and in the weak form:

| | Noise 3 % | 5 % | 10 % | 15 % |
|---|---|---|---|---|
| A spring | 20 · 20 | 19 · 20 | 12 · **20** | 3 · **16** |
| Hunters and prey | 20 · 20 | 20 · 20 | 9 · **18** | 1 · **9** |
| A pulse (Van der Pol) | 20 · 20 | 18 · 20 | 2 · 7 | 2 · 6 |
| A pendulum, with sines | 16 · 18 | 16 · 15 | 7 · **13** | 2 · **9** |
| Growth | 19 · 20 | 14 · 19 | 5 · **12** | 0 · 8 |
| Butterfly (Lorenz), powers up to 2 | 20 · 19 | 17 · 13 | 3 · 4 | 0 · 0 |

A law can only be found if its terms are among the candidates. The page also takes a table of your own (CSV): the time, and up
to three columns that change with it. It stays on your computer.

In *Keeping the energy* two networks learn from the same 100 noisy places how something moves, and then go on alone for a
time of 60, about 15 swings. How far the energy was off at most, with 20 seeds:

| | Ordinary network | Hamiltonian network |
|---|---|---|
| Slopes of a pendulum, off in the middle | 3.0 % | 2.4 % |
| A pendulum: energy off, in the middle | 34 % | **2 %** |
| A spring | 54 % | **3 %** |
| Two valleys | 100 % | **14 %** |

With friction it is the other way round: the Hamiltonian network cannot lose energy, so it is wrong, and the page shows that.

In *Layers that flow* a disc has to be parted from the ring around it. A flow never tears the plane, so in the plane it cannot
get the disc out without opening the ring. Of 4000 fresh points, with 20 seeds:

| | Wrong, in the middle | Wrong, at worst | Seeds with none wrong |
|---|---|---|---|
| Neural ODE in the plane | 0.9 % | 3.3 % | **0** of 20 |
| Neural ODE with one more direction | **0 %** | 0.2 % | **18** of 20 |
| Residual network in the plane | 1.6 % | 3.3 % | 3 of 20 |
| Residual network with one more direction | 0 % | 2.1 % | 12 of 20 |
| Neural ODE in the plane, trained with a single step | 7.4 % | 26.7 % | 0 of 20 |

The last one looks fine as long as it is run with that same step (1.3 % in the middle). It has learned a jump and not a flow.

In *Keeping it upright* a cart has to hold a pole that falls by itself, and somebody pushes it twice. The same network is shown
at four moments of its learning. With 20 seeds:

| | Practice | Holds a pole that nearly stands, and takes the pushes | Swings a hanging pole up | Starts in the map it can save, in the middle |
|---|---|---|---|---|
| Learns through the physics | 55 minutes | **17** of 20 | 0 | 11 % |
| Learns by trying | 160 hours | 15 of 20 | **12** of 20 | **78 %** |
| Formula (LQR) | none | yes, up to about 35° | no | 10 % |

Who knows the equations learns 170 times faster, but only near the middle. Asked to practise from everywhere, it learns nothing.
A network counts here if it does so from nearly all of 200 starts (95 % standing, 80 % hanging).

In *How far ahead* a small model of the weather is foretold. In a chaotic world a tiny error grows tenfold in 2.5 units of time, so
better measurements buy little. For how long a forecast is right, in the middle of 20 seeds:

| | Right for | From, to |
|---|---|---|
| The law itself, 3 digits of the start are right | 8.6 | 6.5 – 11 |
| 6 digits | 16 | 15 – 18 |
| 9 digits | 24 | 21 – 27 |
| 12 digits | 32 | 26 – 34 |
| Echo state network, 300 neurons, after 80 units of the past | **9.0** | 6.6 – 12 |
| The same after 10 units | 4.2 | 1.2 – 9.7 |
| The same with 50 neurons | 2.9 | 0.3 – 6.1 |
| Learned products (28 numbers), after 10 units | 7.3 | 4.5 – 12 |

Each forecast goes wrong in the end, but the networks go on to draw the right butterfly: they have learned the climate, not the
weather of a certain day. With 50 neurons only 10 of 20 do.

In *The error that falls twice* networks with 1 to 1000 neurons learn the same 20 points. How far the curve is off at new places, in
the middle of 20 collections of points:

| | Best with fewer neurons than 16 | 20 neurons | 32 | 1000 |
|---|---|---|---|---|
| Smallest weights that fit | 15 % | **382 %** | 27 % | 17 % |
| The same, points without noise | 6 % | 19 % | 2 % | **1 %** |
| With a penalty of 0.01 | 19 % | 15 % | 14 % | 17 % |
| Gradient descent, 1000 steps | 22 % | 19 % | 15 % | **12 %** |
| Gradient descent, 10 billion steps | 15 % | 31 % | 27 % | 17 % |

Beyond the peak many weights fit all points, and the smallest are a calm curve. A penalty, or an early end, takes the peak away.
When all weights are trained with Adam, no peak shows either.

### Evolution and swarms

These labs show how methods learn that never see a slope: they make many tries, keep what is better, and tell each other about
it. Many of them carry the name of an animal, and some are the same method under another name. The labs say so.

In *Generation by generation* points look for the lowest place, and lines lead from parents to children. How many of 20 seeds arrive
with 600 tries, on five kinds of ground:

| | Bent valley | Narrow ditch | Many bowls | Trap |
|---|---|---|---|---|
| Genetic algorithm | 4 | 16 | 10 | 2 |
| One and its child, (1+1) | 1 | **20** | 4 | 1 |
| Differential evolution | **16** | **20** | 10 | 2 |
| JADE | 8 | **20** | **20** | 2 |
| SHADE | 9 | 19 | **20** | 3 |
| L-SHADE | 13 | **20** | **20** | 1 |
| CMA-ES | **16** | **20** | 4 | 3 |
| Natural evolution strategy | **16** | **20** | 7 | 1 |
| Cross-entropy | 1 | 6 | 13 | 0 |
| Islands | 4 | 17 | 15 | 1 |
| Clonal selection | 2 | 8 | 9 | **7** |
| Pure chance | 0 | 8 | 3 | **7** |

The trap is a wide valley that leads away from a deep hole. Whoever learns walks into it, and chance wins. Only the immune system,
which sends out new ones all the time, does as well. With eight numbers
instead of two, chance ends 5 above the bottom of the ditch, a genetic algorithm 0.4, and CMA-ES arrives with 20 of 20 seeds.

In *Ants find the way* every ant goes from city to city, rather to near ones and rather where it smells of others. How much longer than the
shortest way known the tours are in the end, in the middle of 20 maps with 30 cities and of 12 runs in Berlin:

| | 30 cities | Shortest way found | 52 places in Berlin | Tours |
|---|---|---|---|---|
| Ant system | 0.4 % | 6 of 20 | 0.9 % | 3000 |
| Ant colony system | 0.0 % | 11 of 20 | 2.3 % | 3000 |
| Max-min ant system | 0.0 % | 11 of 20 | 1.7 % | 3000 |
| Genetic algorithm | 14 % | 0 | 76 % | 12 000 |
| Memetic algorithm: every child is untied | **0.0 %** | **18** of 20 | **0.0 %** | 300 |
| Simulated annealing | 0.1 % | 10 of 20 | 2.4 % | 60 000 small changes |
| Nearest city, then 2-opt | 1.9 % | 4 of 20 | 3.9 % | one |
| Random tours | 146 % | 0 | 225 % | 3000 |

Ants that do not see which city is near, and have only the scent, end 67 % too long. Click into the picture to add a city.

In *Swarms* many simple ones look for the lowest place, and differ in what they tell each other. How many of 20 seeds arrive with 1200
tries, and how many of four valleys of the same depth have somebody in them at the end:

| | Bent valley | Many bowls | Trap | Valleys of four |
|---|---|---|---|---|
| Particle swarm | **16** | 19 | 3 | 1.0 |
| Particle swarm in a ring | 8 | 18 | 5 | 2.8 |
| Ants without ways (ACO_R) | 11 | 14 | 0 | 0.9 |
| Artificial bee colony | 3 | **20** | 9 | 2.6 |
| Bees Algorithm | 8 | 11 | 12 | 2.5 |
| Bacterial foraging | 5 | 16 | 11 | 2.1 |
| Glowworms | 2 | 1 | 12 | **3.1** |
| Fish school | 3 | 10 | 0 | 1.0 |
| Stochastic diffusion | 7 | 11 | **18** | 2.0 |
| Pure chance | 5 | 7 | 7 | 0.4 |

The more they share, the faster they are, and the sooner they all sit in the same wrong place. On the bent valley some swarms are
worse than pure chance.

*New names, old ideas* has 32 searches that carry the name of an animal or of something else, and says of each one what it is close to.
How many of 20 seeds arrive with 1500 tries, when the lowest place is exactly in the middle of the ground and when it is not:

| | Close to | In the middle | Elsewhere |
|---|---|---|---|
| Harmony search (2001) | Evolution strategy | 16 | **20** |
| Biogeography (2008) | Genetic algorithm | 13 | 6 |
| Grey wolf (2014) | Particle swarm | 4 | 1 |
| Whale (2016) | Particle swarm | 13 | 0 |
| Harris hawks (2019) | Particle swarm | **20** | 0 |
| Slime mould (2020) | Particle swarm | **20** | 0 |
| Sparrows (2020) | none | **20** | 0 |
| Arithmetic (2021) | none | **20** | 0 |
| Particle swarm (1995) | | 2 | 0 |
| Pure chance | | 0 | 0 |

Most test problems of the papers have their lowest place in the middle. A method that is drawn there looks excellent, and is lost when the
goal moves. [Kudela (2023)](https://arxiv.org/abs/2301.01984) found it in 47 of 90 methods. There are hundreds more of these names.

*Bits that breed* shows evolution on rows of zeros and ones. In the trap every block of four bits is best when all are ones, but every
small step leads to zeros. How many of 10 seeds find the best row of 32 bits with 10 000 tries, and how good they end in the middle:

| | Bits of a block side by side | Scattered |
|---|---|---|
| Genetic algorithm, one cut | 1 of 10, 94 % | 0, 89 % |
| Memetic algorithm | 0, 88 % | 0, 84 % |
| One and its child, (1+1) | 0, 78 % | 0, 78 % |
| PBIL | 0, 88 % | 0, 84 % |
| UMDA | 0, 75 % | 0, 75 % |
| ECGA, learns groups of bits | **10 of 10** | **10 of 10** |
| BOA, learns a network of bits | **10 of 10** | **10 of 10** |
| Tabu search | **10 of 10** | 9 of 10 |
| Pure chance | 0, 75 % | 0, 72 % |

Where every bit counts for itself, as in the picture, it is the other way round: one row with its child needs 720 tries, a genetic algorithm 2600,
and BOA 7200.

*No one in charge* shows where the ideas for these methods come from. Nothing here looks for a lowest place. Ants choose between two bridges
by scent alone: with 20 seeds they end on the short one 13 times and on the long one 6 times. If the short bridge opens 500 seconds late, they stay on the
long one every time. A net of tubes in which much flow makes wide finds the shortest way, and birds that know only their neighbours fly as one.

In *Formulas that breed* evolution looks for a formula through 21 points. How many of 8 seeds hit every point with 5000 tries:

| | x³ + x² + x | x⁴ + x³ + x² + x | sin x + sin(x + x²) | A corner |
|---|---|---|---|---|
| Genetic programming, trees | 6 | **7** | 2 | 0 |
| Cartesian, a net of nodes | 5 | 3 | 1 | 0 |
| Linear, a list of steps | 4 | 4 | 1 | **1** |
| Gene expression, a row of signs | **7** | **7** | **4** | 0 |
| Grammatical evolution, a row of numbers | 1 | 0 | 0 | 0 |
| Pure chance | 3 | 0 | 0 | 0 |

In grammatical evolution one changed number changes the meaning of all behind it, and children hardly resemble their parents.

*Networks that grow* trains small networks without a slope. How many of 5 seeds get every point right with 6000 looks at all points, and
after how many looks in the middle:

| | A ring | Four corners | Two moons | Two spirals |
|---|---|---|---|---|
| NEAT, grows links and nodes | 0, 89 % right | 3, after 5150 | 0, 93 % right | 0 |
| HyperNEAT, paints a network | 0, 80 % right | **5**, after 3700 | 0, 84 % right | 0 |
| Genetic algorithm on the weights | **5**, after 4400 | **5**, after 430 | **5**, after 3300 | 0 |
| Evolution strategy | 0, 86 % right | 2 | **5**, after 3500 | 0 |
| Shapes breed, each one trained shortly | **5**, after 160 | **5**, after 80 | **5**, after 240 | **2** |
| The slope, for comparison | **5**, after 39 | **5**, after 8 | **5**, after 78 | 0 |

Where there is a slope, nothing is faster. But the slope does not find a shape: six nodes are too few for the spirals, and only the shapes that
breed solve them.

*Many best answers* shows evolution with two goals that work against each other. How much of the best possible area is found with 6000 tries
and 40 answers, middle of 8 seeds and the worst of them in brackets:

| | Bulges inwards | Bulges outwards | Five pieces |
|---|---|---|---|
| NSGA-II | 98 % (98) | 97 % (96) | 99 % (93) |
| SPEA2 | 99 % (99) | 98 % (98) | 96 % (82) |
| MOEA/D | 99 % (98) | 98 % (97) | 93 % (82) |
| SMS-EMOA | 99 % (99) | 98 % (98) | 94 % (94) |
| Particle swarm with a store | 97 % (97) | 96 % (95) | 98 % (97) |
| One sum after the other | 80 % (73) | 53 % (37) | 72 % (58) |
| Pure chance | 23 % (13) | 0 % | 29 % (21) |

On two smooth borders all five are close to each other. The five pieces separate them: each method loses a whole piece on some seeds.

*Looking for the new* sends robots through a maze. How many of 5 seeds have a robot at the goal after 5000 tries, after how many tries in the
middle, and how many of the 256 fields of the maze were reached:

| | Round many corners | Out of a bowl | Nothing in the way |
|---|---|---|---|
| Nearest to the goal | **0**, 63 fields | **0**, 72 fields | 5, after 37 |
| Novelty search | **5**, after 2593, 239 fields | **5**, after 2090, 248 fields | 5, after 37 |
| Newness and goal together | 4, after 3547, 215 fields | 2, 120 fields | 5, after 37 |
| New, and better than the neighbours | 2, 206 fields | 3, after 4069, 196 fields | 5, after 37 |
| MAP-Elites | 1, 184 fields | 2, 158 fields | 5, after 37 |
| Pure chance | 0, 130 fields | 1, 160 fields | 5, after 37 |

Evolution that looks only for the goal sees less of the maze than chance does. Without a trap nobody needs any of this.

*An arms race* lets two sides breed against each other. How many million questions it takes until a network sorts everything, middle of 5
seeds, all of which get there unless a number stands in brackets:

| | Six numbers | Eight numbers | Ten numbers |
|---|---|---|---|
| Tests that breed | 0.22 | 0.87 | 8.6 |
| Tests that breed, with a memory | 0.14 | 0.96 | **5.0** |
| Tests by chance | **0.08** | **0.85** | 6.3 |
| All tests | 0.10 | 1.7 | 13.3 |
| Pure chance | more than 4 (2 of 5) | never | never |

Hillis found that parasites help. Here they save questions against asking everything, but tests by chance are about as good. Hunters that
have to win against old prey too catch about 77 percent of all prey before them, and without a memory 54 (24 seeds). For the prey it changes little.

*Rules that fight* learns with boxes that can be read. How much of the plane is right, middle of 3 seeds. The last row is what the same answer
everywhere would get:

| | Nine squares | A slanted line | A ring | One box |
|---|---|---|---|---|
| Crowd of accurate rules (XCS) | 95 % | 93 % | 89 % | **99 %** |
| Crowd of rich rules (ZCS) | 68 % | 93 % | 70 % | 80 % |
| Whole lists breed | **97 %** | **96 %** | **90 %** | 98 % |
| Detectors, only normal examples | 87 % | 95 % | 89 % | 93 % |
| Lists by pure chance | 71 % | 87 % | 74 % | 95 % |
| The same answer everywhere | 55 % | 51 % | 62 % | 80 % |

Whole lists are ahead on tasks as small as these, but they see the same 300 examples again and again. A crowd sees every example once. For
ZCS wide rules that are mostly right push out the exact ones.

<!-- evolution -->
### Where learning breaks, and learning with less

*What is forgotten* teaches a network one piece after the other. How far it is off on everything at the end, in the middle of 20 seeds, and for
ten digits in five pairs how many it can still tell apart (5 seeds, each method with the best strength that was tried):

| | A curve in four pieces | Ten digits, two at a time |
|---|---|---|
| Just go on learning | 83 % off | 19 % right |
| Hold all weights | 50 % | 19 % |
| Hold what did the work (SI) | 25 % | 44 % |
| Hold the important ones (EWC) | 21 % | 42 % |
| Hold them together (Laplace) | 13 % | 70 % |
| Keep five examples | 10 % | 87 % |
| Ask the old self (LwF), at the new inputs | 73 % | 49 % |
| Ask the old self, at the old inputs | **5 %** | **97 %** |
| Everything again | 6 % | 96 % |

In the published comparison of van de Ven and Tolias EWC and SI stay at 20 percent on the digits, and only methods that show something again come
above 90. Here EWC does better with a strength chosen for it, and still far worse than five kept examples.

*Fooling a network* changes new digits so that a network reads them wrong. How many of 497 new digits are still right, in the middle of 8
networks, if no dot may change by more than so many of 16 shades:

| | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Pure chance | 98 % | 98 % | 96 % | 93 % |
| One step (FGSM) | 98 % | 74 % | 31 % | 6 % |
| Many small steps (PGD) | 98 % | 72 % | 17 % | **1 %** |
| Made for another network | 98 % | 77 % | 29 % | 3 % |
| Many small steps, against a hardened network | 95 % | 88 % | 72 % | 48 % |

For half of all digits two changed dots are enough, and against the hardened network a single one. It is weaker there than the usual network: it
has practised with small changes of all dots, not with large ones of a few.

*Cutting a network down* takes connections away in four rounds. How many new digits are right after the rest has learned on, mean of 8 networks:

| Connections left | 100 % | 47 % | 22 % | 11 % | 5 % |
|---|---|---|---|---|---|
| The smallest go | 98 % | 98 % | 97 % | 88 % | 76 % |
| Size times slope | 98 % | 98 % | 96 % | 91 % | 80 % |
| The least harm (OBD) | 98 % | 98 % | 97 % | **95 %** | 85 % |
| Whole neurons | 98 % | 98 % | 95 % | 75 % | 44 % |
| Back to the start (lottery ticket) | 98 % | 98 % | 98 % | **95 %** | **90 %** |
| The same, from another start | 98 % | 98 % | 97 % | **96 %** | **90 %** |
| Pure chance | 98 % | 96 % | 89 % | 69 % | 38 % |

The ticket is ahead because it learns 500 steps after every cut and the others 120. Frankle and Carbin found that its first values matter from
about 21 percent downwards. Here they do not: from another start the same connections do as well.

*Walking a hill by chance* does not look for the best place. How many of the visits are at the wrong place after 600 looks at the hill for each of
100 walkers, with the best of three or four lengths of a step, mean of 3 seeds:

| | A long ridge | A bent hill | Two hills, all begin on one |
|---|---|---|---|
| Metropolis | 3 % | 3 % | **3 %** |
| Slope and chance (Langevin) | 2 % | 12 % | 69 % |
| The same, then ask (MALA) | 3 % | 5 % | 70 % |
| Let it roll (HMC) | 3 % | 4 % | 70 % |
| One direction at a time (Gibbs) | **2 %** | **2 %** | **3 %** |
| Hot and cold change places | 5 % | 3 % | 4 % |

Metropolis crosses only with steps so long that 9 of 10 are refused, and Gibbs only because these two hills overlap a little when seen from
the side. The slope is of no use there: it leads back up the hill the walker is on.

*Learning to learn* gives a network five points of a wave it has never seen. How far it is off after some steps of gradient descent on them, in
the middle of 100 waves and of 5 seeds, after 1500 rounds of practice with 16 waves each:

| Steps on the new points | 0 | 1 | 3 | 10 |
|---|---|---|---|---|
| The best place to begin (MAML) | 79 % | **32 %** | **22 %** | **18 %** |
| The same, the short way (FOMAML) | 81 % | 37 % | 28 % | 23 % |
| Towards where it ends (Reptile) | 80 % | 38 % | 26 % | 20 % |
| Simply learn all of them | 81 % | 84 % | 80 % | 71 % |
| Without practice | 127 % | 116 % | 112 % | 107 % |

At the beginning practice of every kind is worth the same. The difference is what a step does. If the new wave goes up and down 1.6 times as
fast as those of the practice, MAML ends 127 percent off and is no better than a network that knows nothing.

*Which one to ask* lets the learner choose. How many new points are right after 25 questions, mean of 20 tries:

| | Two moons | A small island | Fog on the right |
|---|---|---|---|
| **One who knows where it knows nothing** | | | |
| Where it is least sure | **99.6 %** | **99 %** | **96 %** |
| Where many voices differ | 99 % | 99 % | 91 % |
| Where it has never been | 99 % | 99 % | 92 % |
| By chance | 96 % | 98 % | 88 % |
| **A small network** | | | |
| Where it is least sure | **99 %** | 89 % | 83 % |
| Where many voices differ | **99 %** | 90 % | **95 %** |
| Where it has never been | **99 %** | **99 %** | 92 % |
| By chance | 94 % | 96 % | 88 % |

A network is sure of itself also where it has never been. So it leaves the island out in 15 of 20 tries, and five networks together still do in 12.

*Learning without names* never says which digit it is. How many new digits have mostly their own kind among their ten nearest, in the middle of 6
networks:

| | Five kinds | Moved by one dot | All ten | Moved by one dot |
|---|---|---|---|---|
| Pull and push, on a plane | **90 %** | **88 %** | 60 % | **56 %** |
| Pull and push, on a circle | 80 % | 75 % | 43 % | 40 % |
| Pull, and keep the spread | 84 % | 82 % | 55 % | 51 % |
| Only pull | 37 % | 27 % | 21 % | 13 % |
| Without learning (PCA) | 72 % | 35 % | **64 %** | 26 % |

All ten do not fit on a plane here. What is learned shows when the digits are moved: the network was told that this does not matter.

*Teacher and student* trains a network with 10 neurons, once with names and once with what a network with 64 neurons says about the same
pictures. How many new digits are right, in the middle of 12 students. The teacher gets 98.6 percent:

| | 60 pictures | 200 pictures | 1300 pictures | 1300 without any 3: all digits | the threes |
|---|---|---|---|---|---|
| Only the names | 81 % | 93 % | **97 %** | 90 % | 0 % |
| The teacher's answers, heat 8 | **87 %** | **95 %** | 96 % | 94 % | 54 % |
| The teacher's answers, heat 20 | | | | 95 % | 81 % |
| The teacher's numbers | **87 %** | **95 %** | 96 % | **96 %** | **90 %** |

Hinton, Vinyals and Dean, with large networks and 60,000 pictures, came to 98.6 percent of the threes after they had raised the number of the
three. Here it is 94 percent with heat 20 and 3 added.

<!-- breaks -->
![A network looks at a handwritten five, with its patterns and where it finds them](images/digits.png)

![Orange points made from noise have the shape of two moons](images/flow.png)

## Diffusion: from noise to a shape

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

## Two rivals: a generator against a discriminator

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

## Attention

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

## Keys

On the pages with a surface, space plays, the arrow keys step, R goes back to the start. W A S D fly, Q and E go down and up, F follows
the ball, 0 shows the whole surface.
