<h1 align="center">ML-ViSSim</h1>

<p align="center">Interactive machine learning simulations that run in the browser: optimizers, neural networks, clustering, reinforcement learning, generative models and physics-informed networks.</p>

<p align="center">
  <a href="https://github.com/Alihanesentas/ML-ViSSim/actions/workflows/backend.yml"><img alt="Tests" src="https://github.com/Alihanesentas/ML-ViSSim/actions/workflows/backend.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
  <img alt="Python 3.12 or newer" src="https://img.shields.io/badge/python-3.12%2B-blue">
</p>

<p align="center">
  <a href="https://alihanesentas.github.io/ML-ViSSim/playground.html"><b>Lab</b></a>
  &nbsp;·&nbsp;
  <a href="https://alihanesentas.github.io/ML-ViSSim/simulations.html"><b>All simulations</b></a>
  &nbsp;·&nbsp;
  <a href="https://alihanesentas.github.io/ML-ViSSim/simulations.html#way"><b>Introduction in ten steps</b></a>
  &nbsp;·&nbsp;
  <a href="https://alihanesentas.github.io/ML-ViSSim/guide.html"><b>Guide</b></a>
</p>

![The lab during a training: the prediction along every feature, the terms of the model with their values, and the trajectory on the cost surface](docs/images/lab.gif)

You write a model as a formula or a differential equation, give it data, and train it. The lab shows the training from
several sides at once, and the screen **Math** gives the equations with the numbers of the current step. Everything is
calculated while you watch, and nothing you load leaves your computer.

The results are tested against PyTorch, scikit-learn, SciPy, NIST and exact solutions in every run of the tests, and
[docs/validation.md](docs/validation.md) lists each comparison with its error.

## The lab

- **Models:** a formula of your own, a neural network, or a differential equation that is solved by a physics-informed network (PINN).
  One cost adds up the data, equations and penalties.
- **Data:** a CSV or Excel file, pasted cells, points you draw, or a rule with noise. One bar shares the rows out into training,
  validation and test.
- **Screens:** features, predictions, loss, trajectory, math, residual of an equation, basins of attraction, clusters, outliers,
  PCA, UMAP and t-SNE. They are linked: what you point at in one is marked in the others.
- **Checks:** gradient check, convergence, generalization, other initializations, cross-validation, and for equations the error
  against a numerical solver.
- **Experiments:** every run is kept with all it takes to repeat it, compared with others and saved as a report.
- **One context:** every screen is calculated from your data, your model, its cost and its hyperparameters. Simulations of clustering,
  decision boundaries, time series, diffusion and GANs run on your data too, each with the equations of its current step.

| ![The lab in the light look](docs/images/lab-light.png) | ![A network that solves an equation wrongly, and the checks that say so](docs/images/lab-equation.png) | ![The lab on a phone](docs/images/lab-phone.png) |
|---|---|---|
| **Light look** | **A wrong solution and the checks that find it** | **Phone** |

[**Open the lab**](https://alihanesentas.github.io/ML-ViSSim/playground.html).

## Simulations

| [![Optimizers on a cost surface](frontend/assets/gallery/index.webp)](https://alihanesentas.github.io/ML-ViSSim/index.html) | [![Neural network (MLP)](frontend/assets/gallery/network.webp)](https://alihanesentas.github.io/ML-ViSSim/network.html) | [![PINN equation solver](frontend/assets/gallery/equations.webp)](https://alihanesentas.github.io/ML-ViSSim/playground.html?goal=solve) |
|---|---|---|
| **[Optimizers on a cost surface](https://alihanesentas.github.io/ML-ViSSim/index.html)**<br>36 optimizers on a 3D cost surface, from gradient descent to CMA-ES, or an update rule you type in. | **[Neural network (MLP)](https://alihanesentas.github.io/ML-ViSSim/network.html)**<br>The output of every neuron at every epoch, and how the layers transform the input plane. | **[PINN equation solver](https://alihanesentas.github.io/ML-ViSSim/playground.html?goal=solve)**<br>Type a differential equation. A physics-informed network solves it and is compared with a numerical solver. |
| [![Diffusion model](frontend/assets/gallery/diffusion.webp)](https://alihanesentas.github.io/ML-ViSSim/diffusion.html) | [![Transformer attention](frontend/assets/gallery/attention.webp)](https://alihanesentas.github.io/ML-ViSSim/attention.html) | [![Q-learning and SARSA](frontend/assets/gallery/maze.webp)](https://alihanesentas.github.io/ML-ViSSim/maze.html) |
| **[Diffusion model](https://alihanesentas.github.io/ML-ViSSim/diffusion.html)**<br>A denoising network generates a shape, a word or your own drawing from noise. | **[Transformer attention](https://alihanesentas.github.io/ML-ViSSim/attention.html)**<br>A small transformer trained in the browser, with the attention weights of every head. | **[Q-learning and SARSA](https://alihanesentas.github.io/ML-ViSSim/maze.html)**<br>Agents learn a maze. Click to place walls and see the values change. |

All pages are listed by category in [docs/pages.md](docs/pages.md) and, with pictures, on the
[website](https://alihanesentas.github.io/ML-ViSSim/simulations.html).

## Verification

- **By hand:** the screen **Math** in the lab, and the tab **Formula** of *Optimizers on a cost surface*, show the lines of a step with the
  numbers used, so they can be checked with a calculator.
- **In a notebook:** a run of *Optimizers on a cost surface* can be exported as plain NumPy for Jupyter or Google Colab. The notebook does not use any code of this
  app, and at the end it compares its result with the page.
- **Against PyTorch:** the same notebook repeats the run with the optimizers of PyTorch. After up to 60 steps on two surfaces the
  difference was never larger than 0.000 000 004.
- **Against other sources:** 290 of the 331 methods are compared with something outside this project: PyTorch, pytorch-optimizer,
  scikit-learn, SciPy, DEAP, mealpy, scikit-opt and pycma, or with exact results such as published formulas and the certified fits
  of NIST. 41 are only tested inside the app and 0 are not checked at all. These counts describe specific checks.
  For example, a test verifies the return of a tree search rollout, while the choice of moves still depends on the seed.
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
