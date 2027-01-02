# Changes

## 0.5.0

All pages have one look, the introduction is a slider with live pictures, and every screen can be dragged into the lab.
This version also brings everything listed under 0.4.0, which had no release of its own.

- **One look for all pages:** the lab, the guide, the list of simulations and the simulations share their greys, typefaces and parts. Panels
  touch, numbers stand in tables, and colour belongs to the data. The rules are written down in [docs/look.md](docs/look.md).
- **The introduction is a slider about the lab:** full-screen slides that a finger, the mouse, a wheel or the arrow keys move sideways. Each
  has a live picture: a cost surface with Adam and a particle swarm, a formula on its way to the data, the boundary a network learns, three
  clustering methods, PCA and UMAP of handwritten digits, a PINN, a cross-validation and diffusion. All of them come from the
  lab's own calculations. The bar below has the colours of the run and moves the picture, and **Open the lab** is there on every slide.
- **The pictures of the introduction can be held:** dragging turns them, the wheel brings them nearer to the pointer, and with the right button or
  Shift they move. On a phone two fingers do it, and one goes on turning the slides. From the front they look as before. Turned, a third calculated number
  stands up: the probability of a class, the distance to a centre or the density that a clustering method goes by, the steps of a fit
  or of a diffusion behind each other. **Front view**, a double click or the key 0 brings the first view back.
- **Six slides of the introduction are experiments:** they calculate in the page what the backend calculates, and the tests compare the two. Set the start on
  the cost surface, drag a point of the formula, the network or the clusters, add one with a click, write a digit, or move a row
  of the comparison. The picture, the numbers in the equations, the chart and the result change at once. Every slider shows in colours where its values lead, and some of them lead to
  runs that diverge. The run goes forward and back step by step, and **Undo** and **Start over** take changes back.
- **Every screen can be dragged in:** a screen that the data do not fit opens all the same, says what is missing and offers an example that
  has it. The data change only when that button is pressed, and **Undo** brings them back.
- **The time as a spectrum:** the bar of the lab and of every simulation shows its run in the colours of the cost surface, red where the cost, the error
  or the measure of that method is highest and violet where it is lowest. Several optimizers, or training and validation, stand one above the other. Pointing at
  the bar says what its colours stand for. Below them is a ruler with the steps.
- **Charts as in a paper:** they have a closed frame with long and short ticks on all sides, and so have the flat pictures of the
  clusters, the decision boundaries, the lab simulations and the screens of the lab. There the corner also says which place the pointer is at.
- **Colours of values in the lab:** the projection of the rows by *y* and the outlier scores have the spectrum and its scale beside the picture.
- **Saving a chart:** pointing at it brings **CSV** for its numbers in full and **SVG** for the picture.
- **Equations in the lab on a phone:** the formula and the whole bar of the time are seen again. Another rule for the rows of the page had won.
- **Linked views in every simulation:** a chart reads all its lines at the step under the pointer, and a click or the arrow keys go there. A line of the
  equations rings the point, the cluster or the neuron that it is about, and the other way round. The equations can stand beside the picture.
- **Control of the time:** a run plays backwards, a part of it is repeated, and marks on the bar lead to its moments, such as the lowest validation loss or
  the step where a cost begins to grow. Changes are undone and done again. The last runs stand in a list with what was changed and how they ended, and the
  chart shows the run before in a pale line.
- **Your model inside the simulations:** a simulation that learns *y* draws the model of the lab as a dashed line over its own, at the step and with
  the cost that the lab shows. **From the lab** beside its settings names the data, the model, the cost and the step, and another example can be opened right
  there. Simulations that work on the rows alone, such as the clusters, say that the model has no part in them.
- **An example keeps your screens:** once a screen has been added, closed or moved, an example brings its data and its model and leaves the screens where they
  are. **Show its screens** brings those of the example, and **Undo** brings back both the model and the screens of before.
- **A ball apart from the surface is joined to it:** with more than two weights the surface is the cost in a plane, and the ball has the cost of all weights.
  Where the two differ, a line joins the ball with its place on the surface, and **Math** shows both costs. The surface over two weights has a finer grid.
- **Sensitivity of a result:** a new tab beside the charts of the simulations runs a setting over its whole range and draws how the result depends on it. Other seeds show
  how much of that is chance. **All settings** compares how much each one changes the result. A click on a point uses its value.
- **Sensitivity of the cost to every weight:** a new screen of the lab lists for each weight the derivative and the curvature of the cost and how the cost
  changes when the weight moves by 1 % or 10 %. Below it stands how far the predictions move with the chosen weight, and **Math** splits the change into
  its first, second and higher orders.
- **How a run has ended:** every search and training among the simulations says whether it has converged, is still moving, oscillates, is stuck or has
  diverged, with the number that shows it. Where theory knows a limit, it stands beside it with its formula.
- **Beyond the sliders:** the number beside a slider takes values beyond its range, so learning rates, step sizes and noise can be set where a method
  fails. A refused value says the limit and why.
- **Experiments that fail:** 17 new examples fail on purpose, from boosting with a learning rate above two to an overconfident Kalman filter.
- **Inspect a place:** in eight simulations **Inspect** shows how the value at a place of one's choice was calculated at the present step. Lines open into
  the numbers behind them, and the equations follow when the step changes.
- **Symbolic regression finds the same on every computer:** two formulas of equal value could count as different because of the last digit of a sine, so a seed
  led to another search on a Mac than on Linux. The errors are rounded to ten digits now.
- **Fewer simulations, and only those that fit the lab:** thirteen simulations that could not use the data or the model of the lab were
  taken out: the learning agent, attention, digits, words as places, remembering pictures, the world of the agents, cart-pole control, bandits,
  the ant colony, genetic algorithms, the flock, the robot arm and the learned rules. Their addresses lead to the playground. The code as it was
  is kept in the branch `archive/all-simulations`.
- **The introduction to the simulations has eight steps** in place of ten.
- **Rows of the whole table:** simulations that use only some rows of a table took the first ones. Now they take them evenly from the whole table and say how
  many they use. **Noise** now also moves the rows of the groups.

## 0.4.0

- **One context in the lab:** data, model, cost and hyperparameters are set once, and every screen is calculated from them. Each screen says
  at its top what it uses. Simulations of clustering, decision boundaries, diffusion, GANs and more run on the data of the lab. The others
  stay pages of their own, with the equations of their steps.
- **One cost:** a term for the data, differential equations and conditions with their weights, and penalties are added up. An equation is added
  to any model, and the data term can be switched off. The line at the top always shows the model and its cost. A table is not
  standardized as long as an equation is in the cost, because the derivatives are in the units of the table.
- **What kind of model it is** is proven from its formula: linear or polynomial regression, logistic regression, or the weights in which it is
  nonlinear. If the cost is quadratic in the weights, its exact minimum from the normal equations stands beside the training.
- **Algorithms from the library** train the same model on the same cost. Particles and simplices are drawn on the cost surface.
- **Gradient clipping, early stopping, and uniform, Gaussian, Xavier and He initial weights.**
- **Model selection never sees the test rows.** Cross-validation used all rows before. Now it uses training and validation rows only, and a
  button evaluates the chosen models on the test rows and counts how often that was done.
- **Examples keep your table:** an example brings its model and cost to the table that is open, says which columns are missing, and can be undone.
- **Faster:** a training asks for no cost or gradient twice, the cost surface is calculated only if a screen shows it, going back to a model
  calculates nothing again, and a calculation stops as soon as something else is asked for.
- **Experiments:** every finished run is kept in the browser with its data, model, cost, hyperparameters, seeds and result. Runs are compared
  side by side, opened again with the same result, and saved as a report, CSV or JSON.
- **Hyperparameter search:** learning rate, penalties, batch size and other settings are tried over ranges of one's choice and scored on
  validation folds. The test rows take no part, and the number of trials is written down with the result.
- **Prediction intervals:** the range in which new values lie with a chosen probability, cross-validated (CV+) for any model or from the least
  squares formula. The screen counts how many unseen rows it really holds. For two classes it compares predicted probabilities with
  observed shares.
- **The lab on a phone:** one screen at a time fills the window, with the names of the others above it. The time, the settings, the library
  and the log stand at the foot, and the last three come from below and are pulled down again. The line at the top always speaks of
  the screen that is seen: the formula of the model, the data, or the name of a simulation.
- **Training, validation and test rows in the lab:** one bar shares them out, by its borders or by typed percentages. The screen **Loss** draws the
  cost of the training and the validation rows side by side and marks the step with the lowest validation cost. A table of at least 50
  rows begins with 60, 20 and 20 %. The test rows have no part in the training, the mark or the scale of the columns.
- **Equations of every simulation in the lab:** the screen **Math** shows the equations of the selected simulation at its current step, with the
  numbers of that step. They come from the calculation itself, and a test puts them into every formula again.
- **A wrong solution is seen:** the screen **Features** of the lab also shows a network that ended outside the heights of the solution.
- **The library of the lab** is ordered by what one wants to do, from regression and clustering to time series.
- **Gradient descent, step by step:** the former introduction has a page of its own, `gradient-descent.html`, linked from the guide. On a
  phone every part of it is a page with its own picture.
- **No count of the simulations:** the pages and the README say what the simulations cover, not how many there are.
- **Bees Algorithm without scouts:** it ended with an error as soon as a patch was given up.
- **Symbolic regression:** the error under the plot is called what it is, the mean absolute error.

## 0.3.0

The Playground has become a lab in which a model, its data and its training are
seen side by side, and all other simulations open in it. Methods from evolution to physics-informed networks have been added,
and the results are compared with other programs, published values and exact answers in every run of the tests.

### The lab

- **The Playground is a lab:** a model, its data and its training are shown on several screens at once, and pointing at something in one
  marks it in the others. It begins with the prediction along every feature, the terms of the prediction with their values, and the
  trajectory on the cost surface. Screens are added with the plus or dragged in, split, stacked and closed. There are 16 of them, among
  them the loss and its terms, the residual of an equation, basins of attraction, a projection by PCA, UMAP or t-SNE, clusters, outliers,
  baseline models, cross-validation and a formula search. All other simulations open in the lab as well, with their old addresses.
- **Data of your own in the lab:** drop a CSV or Excel file, paste cells, draw points or begin with a pattern. Cells can be edited. Nothing is
  uploaded.
- **Checks:** a gradient check, convergence, generalization, other initializations, cross-validation, and for equations the error against a
  solver, the residual at new points and the agreement with other networks.
- **The plane of the training:** with more than two weights the cost surface is the plane through the final weights in which they moved most.
- **Test a model of your own:** `playground.html?alone` shows the Playground without the lab, with **Build** and **Test**. A typed-in model meets up to ten ready ones, from the mean to a
  neural network, on the same rows held back, again and again. The page says which differences are more than luck, how both learn
  step by step, where a difference comes from, and what speaks against the result.

### Physics-informed networks

- **Physics-informed loss:** the same network learns from measurements alone and from measurements and typed-in
  equations, from the same first weights, on the same rows and with the same number of steps. The loss is a list of any
  length: each term has a name, an equation, a weight and points of its own. The errors are measured where there were
  measurements, in a gap, and behind the last one, against a solution no network has a part in. The network without
  equations also comes in a careful version that chooses its own penalty and when to stop. It is not always better, but
  the equations have to beat it, too. An experiment repeats this
  for other numbers of measurements, more noise, other weights and wrong numbers in the equation.
- **A long range, piece by piece:** in the playground a network that solves an equation can begin with the first piece of the time
  and get the others one after the other. Growth to a limit up to t = 5 was wrong from 6 of 6 starts and is right from all of them.
  It is a choice and not the rule, because a solution that swings is often found better all at once.
- **Can this answer be trusted?** The playground says so when a network solves an equation: how far it is off a known solution, or, if there
  is none, whether the law is broken at some place, a condition is missed, or four more networks say something else. On laws it was
  not made with it found 84 % of the wrong answers and called no right one wrong.
- **Equations of your own** can have functions of your own, such as `K(u) = k exp(u)`, short names, slopes of whole products,
  a flow through an edge, and a push from outside out of a column of a table. The classical solver knows them too.
- **Differential equations:** the solution a network is compared with is now calculated on several grids. If it still
  changes from one to the next, the page says so instead of showing it. Before, a steep front (Burgers with a friction of
  0.01) was off by up to 4.5 % where it is steepest, and a condition at the wrong edge gave a solution that does not exist. For laws such as
  `u_t = u_x`, where everything moves to the left, the condition that is added now stands at the edge it comes in from.

### New simulations

- **PINN failure modes:** Ten networks with other first weights learn the same equation. With growth up to a
  limit most of them get stuck at zero with a low cost, and a short push falls between the times at which the law is asked.
  Two ways help, each where it fits: letting the range grow piece by piece, and moving the times to where the law is
  broken most. The cost everywhere stands beside the cost of the training.
- **Parametric PINN:** A network takes a number of the equation, such as a friction, as an input and
  learns the law for all its values at once. Then a slider changes the solution without a step of training. Beside it stand a
  network that is trained anew for each value, and one that copies finished solutions instead of learning the law.
- **Equation discovery (SINDy):** From measurements over time it writes down the equation behind them (SINDy): of all candidate
  terms one after the other goes, until the rest is needed. It works from slopes or, better with noise, from sums over some
  moments (the weak form), with six made laws, with the furs of hares and lynx from 1900 to 1920, and with a table of your own.
- **Hamiltonian neural network:** An ordinary and a Hamiltonian network learn from the same measurements how a pendulum, a
  spring or a ball between two valleys moves. Left alone, the first one wins or loses energy with every swing, the second one
  keeps it. With friction, where energy is lost, the second one is wrong.
- **Evolutionary algorithms:** fifteen methods from the genetic algorithm to CMA-ES. The first
  generations are shown slowly: who the parents are, what the children take from them, what changes and who is dropped. Every
  method is run with 20 other seeds as well, and pure chance stands beside them.
- **Ant colony optimization (TSP):** Ants look for the shortest way through all cities, with three published rules for their scent.
  Beside them tours have children, cool down or are simply untied. Click to add cities, or take 52 places in Berlin.
- **Swarm optimization:** nine kinds of swarm: particles, ants, two kinds of bees, bacteria, glowworms, fish and a rumour. The
  lines show the ways of the last rounds, and pure chance stands beside them.
- **Nature-inspired metaheuristics:** 32 searches that are named after animals and other things. Each one says which older method
  it is a near copy of. Move the goal out of the middle, and many of them do not find it any more.
- **Genetic algorithms on bit strings:** evolution on zeros and ones. One sees which bits of a child come from which parent, how the
  chances of a bit are learned, and how two methods find out which bits belong together.
- **Swarm intelligence:** what the swarm methods were inspired by: ants that choose between two bridges, slime mould that finds the
  shortest way, and birds that fly as one. Close the short bridge for a while, and the ants stay on the long one.
- **Symbolic regression:** evolution looks for a formula through points. On the right one sees how each method writes a
  formula down: a tree whose branches wander, a net with unused nodes, a small program, a row of signs. Click to add points.
- **Neuroevolution:** evolution trains networks. NEAT begins without hidden nodes and adds them, HyperNEAT lets a small
  network paint a large one, and in another method the shapes breed. The usual way with the slope stands beside them.
- **Multi-objective optimization:** two goals at once. Six methods look for the whole border of answers that nobody beats, on three
  tests with a known border. Adding both goals up is there too, to see why it fails if the border bulges outwards.
- **Novelty search:** robots learn to drive through a maze by evolution. Whoever rewards the way to the goal gets
  stuck in front of a wall. Novelty search asks only for new places and arrives. MAP-Elites and two mixtures are there too.
- **Coevolution:** two sides breed at the same time. Sorting networks are up against tests that try to break them, as with
  Hillis in 1990, and hunters are up against prey. A table shows every hunter against every prey of all rounds.
- **Learning classifier systems:** learning with rules that can be read. In XCS and ZCS every rule is a box, and they compete for the places.
  In another method whole lists breed. Detectors as in the immune system learn from normal examples only.
- **Catastrophic forgetting:** A network learns a curve piece by piece, or ten digits two at a time, and loses what it knew before. EWC, SI,
  a full table of springs, LwF and a few kept examples stand against that, side by side.
- **Adversarial examples:** Small changes to a handwritten digit turn the answer of a network around, while you still see the same digit.
  Five ways to find them stand beside pure chance, and a network that was hardened against them shows what that costs and where it does not help.
- **Network pruning:** Connections of a network that reads digits are cut away until it breaks, the smallest first, by the harm they
  do, neuron by neuron or by chance. The lottery ticket is tried as well, and against another start it wins nothing here.
- **MCMC sampling:** Markov chain Monte Carlo, next to gradient descent. Walkers visit each place of a hill as often as it
  is high. Their visits are held against the exact shares, also where a method fails and does not notice.
- **Meta-learning (MAML):** Networks practise on many waves, and then get five points of a new one. MAML, its short form and Reptile
  look for a good place to begin. A click chooses where the new wave is measured.
- **Active learning:** the learner sees all points but has to ask for every colour. Where it asks well it needs
  half as many answers, and where it is sure of something wrong it never finds out. A click asks a question of your own.
- **Self-supervised learning:** a network sees two views of each digit and never its name, and still sorts them
  into groups. Without the push everything falls onto one spot, and what the views leave out it does not learn to overlook.
- **Knowledge distillation:** A small network learns from how sure a large one is of every answer. With few pictures that helps, and a student
  that has never seen a three reads most of them.
- **Neural ODE and ResNet:** A neural ODE carries points without a break until a line parts their colours, a residual
  network does it in jumps. It shows what a flow cannot do in the plane, how one more direction helps, and what happens when
  the steps of the training are too large.
- **Double descent:** Networks with 1 to 1000 neurons learn the same points. With as many weights as points
  the error has a peak, and with many more it falls again (double descent). A penalty, an early end or an ordinary training
  takes the peak away.
- **Forecasting chaos (Lorenz):** A drop of 300 nearly equal starts is torn apart on the butterfly of Lorenz, and two methods that were
  never told the law foretell it from its past. It shows how little a more exact start buys, and what stays right in the end.
- **Operator learning (DeepONet):** Draw a push, and a DeepONet answers at once what follows from it, without any new training.
  Beside it the best table of numbers and the most similar example, and a push that it has never seen anything like.
- **PINN uncertainty:** A physics-informed network draws how unsure it is, and chooses the place of the next
  measurement, or you click on one. It shows how much a law is worth, that networks that agree can all be wrong, and what
  happens when the law does not know everything.
- **Cart-pole control:** A network learns to hold a pole on a cart, once by following the slope through the physics and
  once only by trying, beside the formula of control theory. All of them are pushed, and a map shows from where each can still
  save the pole. Only the one that tries learns to swing it up.

### Checked results

- **Checks from outside:** `docs/validation.md` says what the numbers are compared with, how far they are off, and what
  has no reference yet. The tests measure it again and fail when the page is wrong.
- **Five mistakes in methods, found by comparing and put right:** *Adafactor* counted its first slope twice and then went up to seven times too
  slowly for a while. *Tree search* counted a field it came back to again and again, so where nothing slips it ran into the wall for
  ever. Filling a table *one place at a time* asked a lower price for large numbers than the other method on the page did.
  *JADE*, *SHADE* and *L-SHADE* took a place that was beaten before a little less often than published. The *black hole* let stars be
  eaten by the old hole after one of them had already fallen lower.
- **Nineteen more methods with a second source:** JADE, evolution strategies, the cross-entropy method, crossing and cooling of bits, Jaya,
  salps, birds with noise, counting words and others are compared with mealpy, with a formula or by counting all cases. 288 of 331
  methods now have something outside the app beside them.
- **More methods checked from outside:** CMA-ES, the particle swarm, the self-organizing map and both Hopfield networks are now
  compared with other programs, a published energy or an exact chance. All of them agree. One thing came out: a neuron of the
  self-organizing map that hears of no point went to the middle, and now it stays where it is.
- **Lowest point:** with a table that is not standardized the search could miss it, for the neuron and for powers of x with
  a robust error or an L1 penalty. In 400 neurons with random settings and data 8 were wrong, now none.

### Look and controls

- **A new look for all pages:** still dark, with one lit picture in the middle, a typeface of its own, sliders like rulers and
  balls with light and shadow that roll from step to step. Every picture has the same colours for the same things, and a lab says
  in one line what its colours mean. Zooming is smoother, and paths keep their width on the screen.
- **A light look as well:** the half filled circle beside **Tour** changes all pages from dark to light and back. The choice stays.
  Dark is still the usual one. Every text that was measured in the light look reaches the contrast that is asked for reading (4.5 to 1).
- **Height as a redshift:** the places far above the lowest cost are red, and the closer a place comes to it, the shorter the wave, over
  orange, yellow, green and blue down to violet. Every surface shows the whole scale, in the dark and in the light look.
- **In the light look heights go from yellow to dark red:** the lowest place of a surface is yellow like the bright heart of a nebula, and
  the colour goes through orange to crimson with the height. The learning agent shows its values with the same colours. The walks have
  colours there that stay apart from the ground, also for eyes that see red and green alike. The dark look keeps its purple.
- **The redshift on more pages:** the columns of *Q-learning and SARSA* and the points of *Diffusion model* have the colours of the surfaces.
- **Light and shadow on every surface:** a valley lies in the shade of its walls, both worked out from the heights themselves. A surface has
  an edge and leaves a tinted shadow on the floor, and it hides its own folds, but never a path or a ball. The hills of *Generative adversarial network*, the
  bowls of *Clustering* and the columns of *Q-learning and SARSA* are lit in the same way. A flat place keeps the exact colour of the scale.
- **The run as a spectrum:** on *Optimizers on a cost surface* the player shows every optimizer as a strip, and each step has the colour of its
  cost on the surface.
- **Two typefaces:** STIX Two, made for scientific journals, sets titles, formulas, axes and captions. Barlow sets the controls and the
  numbers. Both come with the app, so formulas look the same on every system.
- **Numbers beside a step:** click the dot of a step, and its w0, w1 and cost stand beside it.
- **Step by step:** every page with steps has buttons for one step back and one on, and no page begins to play by itself any more.
  In **Log** a click on a row leads the picture to that step. Long walks can now be seen there as a whole.
- **A plus in the picture** brings one more algorithm, model or surface in *Optimizers on a cost surface*, *Playground* and *Cost surface comparison*. Two
  numbers can now compare four.
- **What is this?** A small sign beside every slider, choice, switch and drawing field says in a sentence or two what it is and
  what changes when it goes up or down. Every option of a list has its own words. It opens with the pointer, a key or a finger.
- **Quieter info signs:** the sign beside a setting appears when the pointer is over its row or the keyboard reaches it. On a touch
  screen it is always there, but faint.
- **Terms of the literature on the surfaces:** iterate, trajectory, local model, gap to minimum and condition number κ, in place of ball, walk,
  bowl, height above the minimum and length of the valley.

### Finding one's way

- **An introduction to scroll through:** a line learns from thirty points while one scrolls: a guess, its mistake, the surface of all
  guesses, and the walk down it with different steps and algorithms. It is worked out on the page. The bare address leads there once.
  Then it goes through all simulations, topic by topic, and says what a lab is.
- **A guide to all simulations:** ten chapters lead from the first step downhill to networks, evolution and laws of nature, in an order
  where each part needs only the ones before it. An example opens with its part of the guide beside the picture. Most parts end
  with a question to answer before looking, and a list at the end says where each word is explained. The text is short and technical, the chapters follow the order of
  the ten steps, and the panel beside a picture marks the example that is open.
- **A way from nothing:** the gallery begins with ten steps through the pages that are there, from walking downhill to a model of one's own.
  Each has an example to open and one thing to look for, and every other page says after which step it is easy to follow.
- **The tour waits:** a first visit shows a small note that there is a tour, in place of the tour itself. The note comes once.
- **Categories:** the list of simulations can be narrowed to one of eleven categories, and the menu on every page is sorted in the same way.
  The choice is part of the address. [docs/pages.md](docs/pages.md) lists and describes all pages by category.
- **Established names for all pages:** every page, method, example and setting is called what the literature calls it, for example
  *Q-learning and SARSA*, *Kalman and particle filters* or *Network pruning*. The texts on the pages are shorter and use the usual terms.
  The addresses of the pages have not changed, so old links still work.
- **A shorter README:** what the project is, how it is checked and how to run it. Everything else moved to `docs/pages.md`.
- **Where the data come from:** the digits, the places in Berlin and the furs are named with their collectors and their terms, and
  the page with all simulations says which version it is.

### Speed

- **The page on the internet opens at once:** what every page shows first was calculated beforehand by the same backend, so nobody
  waits for Python before there is something to see. It comes behind the picture and calculates everything that is changed.
- **Quicker without a server:** NumPy gets a fast matrix product and quicker loops in the browser. The digits come in a small file and no longer
  with all of scikit-learn, which saves the six pages with digits a large download. The numbers stay the same up to rounding.
- **Less to wait for:** a page reads only the lab it shows and no longer all of them, which matters most without a server,
  where every page starts Python anew. A lab keeps its last runs, so going back to a method or an example takes no time.

## 0.2.0

- **Playground:** a new page for models of your own. Build a formula with up to 120 weights from symbols or type it, make
  data from a rule or open a table with up to 40 columns, and let up to four of 34 algorithms learn it. There are sums and
  products with an index, lines and functions of your own, cases, slopes and integrals, so that it also solves
  differential equations. A weight can be dragged, and its curve follows. The surface shows the cost over any two of the
  weights, and a map the predictions over any two columns. Noise, gaps, related columns, penalties and small batches are
  settings. Slopes and curvature are exact.
- **Your own differential equation in the playground:** type it as `u'' + 0.6u' + 4u = 0`, `u_t = 0.2 u_xx` or `du/dt = …`,
  several lines for a system. The page finds the unknown functions, the variables and the orders, and makes the network, its
  first weights and the conditions that are missing (a physics-informed network, PINN). The result is compared with a
  classical numerical solution. With `u = y` it finds the numbers of a law, such as a friction, from measurements.
  The measurements can be a table of your own, and parts of your own can be added to the cost.
  Everything it makes can be changed by hand.
- **How a network learns an equation:** a new view shows at every step what each neuron adds to the solution, where the
  law does not hold yet, and one step in numbers, from the answer of the network over its slopes and the equations to the
  weights that move. Below stand the part of the cost and the pull of every equation, and the numbers of the law on their way.
- **All simulations in pictures:** a new page to begin with. It opens at once, before anything is loaded.
- The folders are now `backend/`, `frontend/`, `standalone/` and `docs/`. Inside, everything has its
  place: `js/`, `css/` and `assets/`, one folder for each page, and `core/` for what they share. The first client, made in Unity, is gone; it is
  still in the history up to version 0.1.0.
- **Whole network:** draw your own points or take them from a table, and type in an activation of your own.
- **36 algorithms** instead of nine: averaged SGD, SAM, Adadelta, Rprop, AdamW, Nadam, AMSGrad, Adamax, RAdam,
  AdaBelief, Lion, LAMB, FTRL, steepest and coordinate descent, conjugate gradient, BFGS, L-BFGS, a trust region,
  simulated annealing, Nelder–Mead, particle swarm, differential evolution, a genetic algorithm, CMA-ES,
  Bayesian optimisation and more. The points a swarm sends out are shown on the surface.
- **Plans for the learning rate:** ten of them, such as cosine, warm-up and one cycle. The tab **Steps** shows the
  rate and the length of every step.
- **All algorithms:** a new page on which all of them walk down the same surface at once, with the same number of
  steps or the same amount of work, and a ranking.
- **Whole network:** 20 algorithms and the same ten plans. The view **Algorithms** trains the same network
  with each of them, next to each other.
- **Formula:** a new tab writes out the step of a ball line by line, every formula with the numbers it is worked
  out with. It also shows typed-in rules.
- **Notebooks:** what is on the page as a file for Jupyter or Google Colab: data, surface and algorithms as plain NumPy.
  The notebook compares itself with the page, and with PyTorch where it has the same algorithm.
- Every algorithm is now written twice, and both have to walk the same path (`tests/unit/test_recipes.py`).
- **Loss curves:** the cost when only one of the two numbers changes, with the slope at every ball, and the
  loss of every single row.
- **Rules and functions in your own words:** `theta -= lr * grad` and `w_{t+1} = w_t - η ∇L(w_t)` are understood
  like `w = w - lr * g`. The page writes back how it has read them, what every name means and what
  they do, and asks where something may have been meant differently.
- **Features:** the network can be given x₁², x₂², x₁x₂ and two waves besides x₁ and x₂. One neuron is enough
  for a ring when it sees the squares. You can also type in features of your own, any formula of x1 and x2.
- **Side by side:** up to four surfaces with other settings or algorithms, one camera and one playback for all.
- **Drawing borders:** ten classifiers learn to tell two classes apart, step by step: perceptron, support vectors,
  naive Bayes, LDA, QDA, nearest neighbours, decision tree, random forest, AdaBoost and gradient boosting. Compare
  all of them on the same points, or one setting over all its values.
- **Fifteen labs** with 55 more methods that share one page. Every step is calculated and can be played:
  - *Curves and doubt*: Gaussian process, Bayesian regression, ridge, lasso, support vector regression, gradient boosting
  - *Groups by nearness*: hierarchical grouping, mean shift, spectral grouping
  - *Many directions to two*: t-SNE, UMAP, PCA, self-organizing map, autoencoder
  - *Networks with a memory*: LSTM, GRU, plain RNN
  - *Reading digits*: a convolutional network, a full network and softmax regression on real handwritten digits
  - *Where points come from*: normalizing flow, variational autoencoder, kernel density
  - *Remembering pictures*: Hopfield network, modern Hopfield network, Boltzmann machine
  - *Odd ones out*: isolation forest, local outlier factor and a robust Gaussian
  - *Words as places*: word2vec as skip-gram and CBOW, and counting with PMI and SVD
  - *What comes next*: ARIMA, Holt–Winters and least squares with waves
  - *Eight ways to act*: PPO, actor-critic, policy gradient, deep Q-network, Dyna-Q, double Q-learning, Monte Carlo, tree search
  - *Try or stay*: Thompson sampling, upper bounds, epsilon-greedy, gradient bandit
  - *Following the unseen*: Kalman filter, particle filter, hidden Markov model with Viterbi
  - *Known by their friends*: graph network, label spreading, PageRank
  - *Filling the holes*: matrix factorization with alternating least squares and stochastic gradient descent
- **A list of all simulations** in groups, on every page.
- **Finding groups:** k-means, a mixture of Gaussians (EM) and DBSCAN, step by step, with points you can
  add, centres you can move, and the density as a surface.
- **Diffusion:** a small diffusion model learns a shape, a word or your own drawing and makes it out of noise,
  point by point and step by step.
- **Two rivals:** a GAN, two networks that play against each other on points in the plane, with three losses.
  See the discriminator's answer as ground under the points, where it pushes them, and mode collapse, counted.
- **Attention:** a small transformer learns to reverse, sort, count or go on with a pattern. See which symbols each
  of its heads looks at, watch an induction head form, and turn single heads off.
- **Fixed:** without a server, a download that is stuck begins again by itself.
- **Fixed:** the last picture of a video carries the number of the last step.

## 0.1.0

The first release.

**Try it:** [alihanesentas.github.io/ML-ViSSim](https://alihanesentas.github.io/ML-ViSSim/), or unpack the package below
and run `python3 start.py` (Python 3.12 or newer).

- **The cost surface in 3D or as a map**, with the exact cost, slope and distance to the lowest point at
  every step.
- **Eight models with a surface**, among them one neuron, a small network and three well-known test
  surfaces, and any function you type in.
- **Nine algorithms**, from gradient descent to Adam and Newton's method, up to three side by side, and
  any rule you type in line by line.
- **Comparisons:** 25 learning rates or 144 starts at once, and the best setting for nearest neighbours,
  trees and forests.
- **A whole network** of up to 8 layers, with what every neuron answers, the slope of every layer and
  the loss surface around the training.
- **Your own data** from a formula or a CSV table. It stays on your computer.
- **A learning agent:** Q-learning, SARSA and expected SARSA cross a maze by trying, next to the true
  values. Click a place to build your own maze. The page works without a server and on a phone as well.
- **Bowl:** what a step of gradient descent, RMSProp or Newton's method takes the ground for, and why it
  lands where it does.
- **Batch:** the ground as the few rows of one step show it, a net that swings over the surface.
- **All ways:** a light from every place of the maze shows where the learned moves lead from there.
- **Split:** train, validation and test with their live scores, for 16 splits at once, next to the score on
  2,000 new points. It shows what a score is worth and why one keeps a test aside.
- **16 starts:** the same training from sixteen beginnings, next to each other, shows what was luck.
- **Folding:** the network folds the plane of the data in space, layer by layer, until a flat cut parts it.
- **Signals:** lights show the way of one point through the network, with its real numbers.
- **Swarm:** 256 balls roll down the surface at once, each in the colour of the valley that catches it.
  Many walks now take their steps together, which makes this and the maps of the starts many times faster.
- **Save video:** the walk down the surface, the training of a network, its folding or the way of an agent
  as a file, with one button.
- **For the first visit and for phones:** a tour of 30 seconds, a loading screen that says what is going
  on, and a layout that puts the picture first. One finger turns the surface, two zoom, two taps start
  the walk elsewhere.
- **Always dark,** so that the paths shine. A shared link shows a picture and a description.
- **A version without a server:** the Python backend runs inside the browser.

Known limits:

- The Unity client shows the straight line only. The web client can do much more.
- The version without a server needs a current browser and loads about 11 MB on the first visit.
