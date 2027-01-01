<h1 align="center">ML-ViSSim</h1>

<p align="center">58 interactive machine learning simulations that run in the browser: optimizers, neural networks, clustering, reinforcement learning, generative models and physics-informed networks.</p>

<p align="center">
  <a href="https://github.com/Alihanesentas/ML-ViSSim/actions/workflows/backend.yml"><img alt="Tests" src="https://github.com/Alihanesentas/ML-ViSSim/actions/workflows/backend.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
  <img alt="Python 3.12 or newer" src="https://img.shields.io/badge/python-3.12%2B-blue">
</p>

<p align="center">
  <a href="https://alihanesentas.github.io/ML-ViSSim/simulations.html"><b>All 58 simulations</b></a>
  &nbsp;·&nbsp;
  <a href="https://alihanesentas.github.io/ML-ViSSim/simulations.html#way"><b>Introduction in ten steps</b></a>
  &nbsp;·&nbsp;
  <a href="https://alihanesentas.github.io/ML-ViSSim/guide.html"><b>Guide</b></a>
</p>

![Three optimizers in a narrow valley: one needs a single step, one oscillates between the walls, and one is slow on the valley floor](docs/images/walk.gif)

Every page computes its results while you watch, from the parameters you set. You can step through the computation, read all
values, and export the data and the algorithms as a notebook.

## Try the workspace

On macOS, open `Start-Lab.command` or run `python3 start.py --library` from the repository.
Use Python 3.12 or newer. The first launch installs dependencies inside `backend/.venv`.
The launcher opens the library in your browser. Keep its terminal open until you finish.

- Press Cmd+K or Ctrl+K to look up a simulation or tool. Learn opens the intro, the learning path, the guide and the page tour.
- On a lab page, click a chart to pause at its nearest recorded step. Choose **Save run**, name the experiment, then change a numeric control. Choose **Compare** to inspect the readings and changed controls. Match the step numbers before interpreting changes.
- Saved tabs hold URL settings and a snapshot of displayed readings for this session. They do not include uploaded tables or model checkpoints. Opening a saved tab recomputes the run.
- Drag a number sideways to adjust it. Hold Shift for precision. Double-click to type. Undo and redo cover the shared numeric sliders. Keyboard shortcuts are suspended while typing.
- In Tools, choose a visible chart to pin a copy. On desktop the settings remain available. Escape exits split, presentation and full-screen views.

### Standalone workspace example

With Node 22.12+ and esbuild on PATH, run `python3 preview/build.py`. Open
`ML-ViSSim-Lab.html` in a modern browser. The demo reuses the lab interface with
a small local linear regression engine. It works offline. Other simulations linked
from this example open the published site, which may be an earlier version.

Use `node --test tests/lab.test.mjs` for regression checks and
`node preview/benchmark.mjs` for timings. The benchmark checks chart data equivalence
before measuring initial preparation and reuse. Timings exclude DOM layout and painting.

## Pages

| [![Optimization lab](frontend/assets/gallery/index.webp)](https://alihanesentas.github.io/ML-ViSSim/) | [![Neural network (MLP)](frontend/assets/gallery/network.webp)](https://alihanesentas.github.io/ML-ViSSim/network.html) | [![PINN equation solver](frontend/assets/gallery/equations.webp)](https://alihanesentas.github.io/ML-ViSSim/playground.html?goal=solve) |
|---|---|---|
| **[Optimization lab](https://alihanesentas.github.io/ML-ViSSim/)**<br>36 optimizers on a 3D cost surface, from gradient descent to CMA-ES, or an update rule you type in. | **[Neural network (MLP)](https://alihanesentas.github.io/ML-ViSSim/network.html)**<br>The output of every neuron at every epoch, and how the layers transform the input plane. | **[PINN equation solver](https://alihanesentas.github.io/ML-ViSSim/playground.html?goal=solve)**<br>Type a differential equation. A physics-informed network solves it and is compared with a numerical solver. |
| [![Diffusion model](frontend/assets/gallery/diffusion.webp)](https://alihanesentas.github.io/ML-ViSSim/diffusion.html) | [![Transformer attention](frontend/assets/gallery/attention.webp)](https://alihanesentas.github.io/ML-ViSSim/attention.html) | [![Q-learning and SARSA](frontend/assets/gallery/maze.webp)](https://alihanesentas.github.io/ML-ViSSim/maze.html) |
| **[Diffusion model](https://alihanesentas.github.io/ML-ViSSim/diffusion.html)**<br>A denoising network generates a shape, a word or your own drawing from noise. | **[Transformer attention](https://alihanesentas.github.io/ML-ViSSim/attention.html)**<br>A small transformer trained in the browser, with the attention weights of every head. | **[Q-learning and SARSA](https://alihanesentas.github.io/ML-ViSSim/maze.html)**<br>Agents learn a maze. Click to place walls and see the values change. |

The other 52 pages are listed by category in [docs/pages.md](docs/pages.md) and, with pictures, on the
[website](https://alihanesentas.github.io/ML-ViSSim/simulations.html).

## Verification

- **By hand:** the tab **Formula** shows every line of an optimizer step with the numbers used, so it can be checked with a calculator.
- **In a notebook:** a run can be exported as plain NumPy for Jupyter or Google Colab. The notebook does not use any code of this
  app, and at the end it compares its result with the page.
- **Against PyTorch:** the same notebook repeats the run with the optimizers of PyTorch. After up to 60 steps on two surfaces the
  difference was never larger than 0.000 000 004.
- **Against other sources:** 288 of the 331 methods are compared with something outside this project: PyTorch, pytorch-optimizer,
  scikit-learn, SciPy, DEAP, mealpy, scikit-opt and pycma, or with exact results such as published formulas and the certified fits
  of NIST. 39 are only tested inside the app, and 4 are not checked: grid search, random search, your own rule and a tree search.
  The line under every picture says which case applies.

| Agreement with PyTorch | Optimizers |
|---|---|
| 14 digits or more | gradient descent, Momentum, AdaGrad, RMSProp, Adadelta, Rprop, Adam, AdamW, AMSGrad |
| 7 digits or more | Nadam, Adamax, RAdam |

The comparisons are part of the test suite and run with every change. They found five errors that the own tests had missed, all
fixed and listed in the [changelog](CHANGELOG.md). Each of the 36 optimizers is also implemented twice, once in the app and once in the
notebook, and a test compares their paths.

[All comparisons and their errors](docs/validation.md) · [Numerical accuracy and its limits](docs/exactness.md)

## Installation

The [website](https://alihanesentas.github.io/ML-ViSSim/) needs no installation. It has no server: the Python code runs in the browser with
[Pyodide](https://pyodide.org). The first visit loads about 11 MB. Imported tables stay on your computer.

To run it locally you need Python 3.12 or newer. Clone this repository or download the package of the
[latest release](https://github.com/Alihanesentas/ML-ViSSim/releases/latest), then:

```sh
python3 start.py
```

The first start creates `backend/.venv`, which takes a few minutes and needs an internet connection. After that the app works
offline. The page opens in the browser automatically.

## Repository

| Folder | Contents |
|---|---|
| [`backend/`](backend) | All calculations in Python and NumPy, a small HTTP API, and the tests |
| [`frontend/`](frontend) | The pages, in plain JavaScript with three.js, without a build step |
| [`standalone/`](standalone) | The version without a server |
| [`docs/`](docs) | [Pages](docs/pages.md), [accuracy](docs/exactness.md), [development](docs/development.md) |

A new algorithm, model or lab is one short file and one line in a list, as described in [docs/development.md](docs/development.md).

## License

[MIT](LICENSE). Some files are by others and keep their own licenses: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
