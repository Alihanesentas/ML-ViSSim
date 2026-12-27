# How it is built

[Back to the start](../README.md)

## Tests

```sh
cd backend
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/ruff check . && .venv/bin/pytest -q
```

The web client is tested in a real browser; see `browser_tests/test_page.py`. The version without a
server has its own tests in `browser_tests/test_site.py`.

## Without a server

The [page on the internet](https://alihanesentas.github.io/ML-ViSSim/) has no server. The same Python backend
runs inside the visitor's browser, with [Pyodide](https://pyodide.org). A table you import never leaves
your computer.

- The first visit loads about 11 MB. SciPy and scikit-learn follow only when a calculation needs them.
- The numbers are those of the server: the tests compare both, in the engines of Chrome and Safari.
- Long calculations take longer than on your own computer with `start.py`.

`python standalone/build.py site` makes this version in the folder `site`. Any host for plain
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
| `GET /get_cost_surface` | the surface as a mesh, for clients with a 3D engine |
| `GET /analyze` | facts about the surface |
| `POST /calculate_next_step` | one step |
| `POST /run_simulation` | a whole run |
| `POST /worked_steps` | `count` steps after the `first` ones, line by line: `formula`, `numbers` and `value` |
| `POST /notebook` | the walks of one to three `walkers` as a Jupyter notebook |
| `POST /search_learning_rate` | the steps needed with many learning rates |
| `POST /try_starts` | one algorithm from `side` x `side` starts: which arrive, steps, looks at the data |
| `POST /search_hyperparameter` | the error of `knn`, `decision_tree` or `random_forest` for every setting |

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
