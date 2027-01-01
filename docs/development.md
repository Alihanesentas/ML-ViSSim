# How it is built

[Back to the start](../README.md)

## Tests

```sh
cd backend
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/ruff check . && .venv/bin/pytest -q
```

The web client is tested in a real browser; see `tests/browser/test_page.py`. The version without a
server has its own tests in `tests/browser/test_site.py`.

## Without a server

The [page on the internet](https://alihanesentas.github.io/ML-ViSSim/) has no server. The same Python backend
runs inside the visitor's browser, with [Pyodide](https://pyodide.org). A table you import never leaves
your computer.

- What a page shows first is there at once: the backend calculated it when the site was made
  (`standalone/opening.py`). Python follows behind it, and calculates everything else in the page.
- The first visit loads about 11 MB. SciPy and scikit-learn follow only when a calculation needs them.
- NumPy comes to the browser without a fast matrix product. `standalone/python/loops.c` brings one, and quicker loops for
  exp, tanh, roots and the four signs. `loops.wasm` is made from it with the line at its top.
- The numbers are those of the server: the tests compare both, in the engines of Chrome and Safari.
- Long calculations take longer than on your own computer with `start.py`.

`backend/.venv/bin/python standalone/build.py site` makes this version in the folder `site`. Any host for plain
files can serve it.

## Interface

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
| `POST /read_feature` | a typed-in `formula` of x1 and x2 as it was understood. `/train_network` takes it as one of its `features` |
| `POST /read_activation` | a typed-in `formula` of z as it was understood. `/train_network` takes it as its `activation` |
| `POST /read_points` | points of two classes out of the `content` of a CSV. `/train_network` takes them as `points`, with the `shape` `own` |
| `POST /train_network` | a whole training: losses, slopes, pictures of the neurons and the loss surface |
| `POST /read_model` | a model as it was understood: `formula`, `loss` and the names of the `columns` give its weights and its steps, for the page to calculate with. Without a `loss` it is a cost of the weights alone |
| `POST /set_up_equation` | from the `text` of a differential equation: the model, its first weights, the equations and conditions, and the columns |
| `POST /read_table` | the columns with numbers in the `content` of a CSV |
| `POST /run_playground` | up to four `walkers` learn the weights of a model of one's own, with a surface over two `axes`. `equations` (a `text` and a `weight` each) are added to the `loss`, or stand alone without one. `kind` says what sort of model it is, and `exact` is the minimum of a quadratic cost. With `ground: "none"` there is no surface. The answer then has the `parts` of the cost and the `pulls` of each equation, and `inside` the formulas of the neurons, the slopes and the equations. With a `validation` share in `data` every run has the cost of those rows as `valid` |
| `POST /check_slope`, `/check_starts` | the gradient against finite differences, and the same training from other first weights |
| `POST /basins` | where trainings from many `places` of a plane end |
| `POST /curvature` | the eigenvalues of the Hessian at some weights, and those within the drawn plane |
| `POST /loss_pulls` | the gradient norm of every term of the loss at some steps |
| `POST /map_rows` | the rows in two dimensions, by PCA, UMAP or t-SNE |
| `POST /begin_test` | the request of `/run_playground` with a `test` (`folds`, `rounds`, `hold`, `starts`, `tuned`): how many splits it has, the rows, and which ready models fit |
| `POST /test_split` | one `split` of that test: the error of the model and of each of the `rivals`, and how far off they are on every row held back |
| `POST /judge_test` | from the `errors` of all models in all splits: means, and the interval of each difference to the first one |
| `POST /search_trial` | one set of hyperparameters in the request of `/begin_test`: the errors on the validation folds |
| `POST /interval` | the band that holds new rows with the probability `level`, the `way` `cross` or `exact`, along every column, with its share of unseen rows. For two classes the predicted probabilities against the observed shares |
| `POST /final_test` | the chosen models on the `test` rows, trained on all others. To be asked once, at the end |
| `POST /watch_model` | how one model (`watch`) learns the first split: its curve over a `column` and its errors, at up to 40 steps |
| `POST /check_equation` | the same request, with the weights that were `found`. Trains four more networks for the equations and says which of them speak `against` the answer, and at which `place` a law is `broken` most |
| `POST /read_equations` | the unknowns, variables and numbers in the `text` of equations with functions of one's own |
| `POST /set_up_physics` | from the `text` of equations: the unknowns, the numbers, and a loss as a list of `terms` with suggested weights. `data` says where the measurements come from, `world` which equations really hold if it is not the same ones |
| `POST /compare_physics` | the same network trained with and without the equations: predictions, every term, every pull and the errors in each region at up to 48 steps |
| `POST /measure_physics` | the errors of all methods at one `value` of an `axis` (`count`, `noise`, `weight` or `number`), for `repeats` sets of measurements |
| `POST /read_physics_table` | the columns with numbers in the `content` of a CSV and their ranges. Empty cells are allowed |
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
| `POST /told_attention` | the equations of one `moment` of a training at the last of some `tokens`, for the lab |
| `POST /read_attention` | what it writes behind a `sequence` at every moment, all attention weights and chances; `off` lists heads to leave out |
| `POST /heads_attention` | where every head looks at one `moment`, and the scores without it |
| `POST /symbols_attention` | symbols and places as points on their two main directions |
| `POST /read_rule` | the parameters of a typed-in algorithm. It runs as `OwnRule`, with `rule` and the parameters as `hyperparameters` |
| `POST /generate_data` | a new dataset; `pattern` (`own` with a `formula` of x), `samples`, `noise`, `outliers`, `seed` |
| `POST /import_data` | a dataset from CSV text; `content`, `x_column`, `y_column`, `standardize` |
| `GET /data` | the points of a dataset |
| `POST /predict` | the line or curve of a model at one position |
| `GET /cost_grid` | the surface as lists, over a range that suits the data |
| `GET /get_cost_surface` | the surface as a mesh, for clients with a 3D engine |
| `GET /analyze` | facts about the surface |
| `POST /calculate_next_step` | one step |
| `POST /run_simulation` | a whole run |
| `POST /worked_steps` | `count` steps after the `first` ones, line by line: `formula`, `numbers` and `value`. For an algorithm with many places, `told` holds the equations of one of them |
| `POST /notebook` | the walks of one to three `walkers` as a Jupyter notebook |
| `POST /search_learning_rate` | the steps needed with many learning rates |
| `POST /try_starts` | one algorithm from `side` x `side` starts: which arrive, steps, looks at the data |
| `POST /search_hyperparameter` | the error of `knn`, `decision_tree` or `random_forest` for every setting |

## The folders

```
backend/              Python and NumPy, behind a small HTTP interface
  app.py              starts it
  api/                one file of addresses for every page
  core/               what everything builds on: errors, settings, packed numbers, typed-in formulas
                      (`script.py` is the language of the playground, `graph.py` its slopes, `kept.py` holds
                      trainings between two requests, `told.py` writes the equations of a step for the lab, `losses.py` the common losses)
  algorithms/         the ways down a surface
  models/             the models and their slopes
  services/           the calculations of the pages, one folder for each kind
    data/ surfaces/ networks/ agents/ attention/ borders/ clusters/ diffusion/ gan/
    playground/
    equations/        typed-in differential equations: `notation.py` reads them, `set_up.py` makes the network,
                      `flat.py` takes their slopes, `reference.py` solves them without one
    physics/          networks with and without equations: `loss.py` holds the list of terms, `network.py` many small
                      networks at once with all their slopes, `training.py` their steps, `comparing.py` who is right
  labs/               pages that are described in one file each
  recipes/            every algorithm once more, for the formulas and the notebook
  tests/unit/         the calculations and the interface
  tests/browser/      the pages, in a real browser

frontend/             plain HTML, CSS and JavaScript, no build step
  *.html              one file for each page
  css/                style.css for all pages, and one file for a page that needs more
  js/core/            what the pages share: requests, playback (`player.js`), settings (`planform.js`), sliders,
                      the field to draw in (`pad.js`), charts (`plot.js`) and saving them (`figure.js`), the axes of flat pictures
                      (`paper.js`), the colours of a run in the bar of the player (`course.js`), camera, tour, video
  js/surface/         the first page: the surface, the balls, own functions and rules
  js/screens/         the lab: `desk.js` lays screens side by side and hands each what it takes, `dock.js` splits and stacks them,
                      and every screen is one file
  js/network/ ...     one folder for every other page. main.js connects its settings and its pictures
  help/               what the small sign beside every control says, one file for each page. `js/core/help.js` shows it
  assets/             icon and pictures
  vendor/             three.js

standalone/           what it takes to run both without a server
  build.py            makes the site
  opening.py          what every page asks first, answered beforehand
  python/             hands the requests of the page to the backend
  web/                files that take the place of those with the same name in frontend/
```

## The look

Colours, typefaces, axes and the bar of the player are described in [look.md](look.md), with the steps that bring a page to them.

## Adding something

- **An algorithm:** one class in `backend/algorithms/`, registered in its `__init__.py`, and the same as a short
  function in `backend/recipes/`. The page finds it by itself.
- **A model:** one class in `backend/models/`, registered in its `__init__.py`.
- **A lab:** one file in `backend/labs/`, its name in `__init__.py` and one line in `frontend/js/core/pages.js`.
  The file holds a `Lab` under its own name in capital letters, and is read only when somebody opens it. It returns its
  settings, layers, curves and tables; `js/lab/` draws them and knows no method. With `clicks` a lab takes points, with
  `draws` a curve drawn by hand. Every step also says its equations as `math`, written with `core/told.py`.
- **An equation of a simulation:** `line("w_new = w - α*g", new, w=old, α=rate, g=slope)`: the formula, the result the step was
  calculated with, and the numbers in it. The page hands them on with `tell(equations, step)` from `js/core/told.js`, and the screen
  **Math** of the lab shows them. `test_told.py` puts the numbers into every formula and fails if the result is another one. Within a
  step one letter stands for one number.
- **A screen of the lab:** one file in `frontend/js/screens/` and one line in its `index.js`. It says what it takes (`table`, `model`,
  `training`, ...) and draws it. With `math` its terms appear on the screen **Math**.
- **A setting:** a sentence or two in `frontend/help/`, under its name. `method.name` is for the setting of one method alone,
  and options have words of their own. A test fails for every control and option that has none.
- **A part of the guide:** a `<section>` in `frontend/guide.html`. Its links carry the exact names of examples, and `<dfn>` marks where
  a word is explained. `js/core/guide.js` shows the part beside its simulation. A test fails for a page without a part.
- **An example:** one entry in the `examples.js` of its page.

Slopes are never estimated. `backend/labs/slopes.py` finds them for any calculation, and `backend/core/expressions.py` for
typed-in formulas.
