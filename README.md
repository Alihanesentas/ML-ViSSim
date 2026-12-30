<h1 align="center">ML-ViSSim</h1>

<p align="center"><b>See how a machine learns. Play every step, change every number, and check the calculation yourself.</b></p>

<p align="center">
  <a href="https://github.com/Alihanesentas/ML-ViSSim/actions/workflows/backend.yml"><img alt="Tests" src="https://github.com/Alihanesentas/ML-ViSSim/actions/workflows/backend.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
  <img alt="Python 3.12 or newer" src="https://img.shields.io/badge/python-3.12%2B-blue">
</p>

<p align="center">
  <a href="https://alihanesentas.github.io/ML-ViSSim/simulations.html"><b>▶ All 58 simulations</b></a>
  &nbsp;·&nbsp;
  <a href="https://alihanesentas.github.io/ML-ViSSim/simulations.html#way"><b>New here? Ten steps, one after the other</b></a>
  &nbsp;·&nbsp;
  <a href="https://alihanesentas.github.io/ML-ViSSim/guide.html"><b>The guide</b></a>
  <br>They run in your browser. There is nothing to install.
</p>

![Three algorithms walk into a narrow valley. One needs a single step, one swings from wall to wall, and one is slow on the floor](docs/images/walk.gif)

36 ways down a cost surface, from gradient descent to CMA-ES, and more than 60 models, from a straight line to a
transformer. No picture is a prepared animation: every point stands where the calculation has put it.

## What there is to see

| [![Two numbers](frontend/assets/gallery/index.webp)](https://alihanesentas.github.io/ML-ViSSim/) | [![Whole network](frontend/assets/gallery/network.webp)](https://alihanesentas.github.io/ML-ViSSim/network.html) | [![Diffusion](frontend/assets/gallery/diffusion.webp)](https://alihanesentas.github.io/ML-ViSSim/diffusion.html) |
|---|---|---|
| **Two numbers**<br>Balls walk down a cost surface in 3D. 36 algorithms, or a rule you type in. | **Whole network**<br>What every neuron answers, epoch by epoch, and how the plane is folded. | **Diffusion**<br>Noise turns into a shape, a word or your own drawing. |
| [![Learning agent](frontend/assets/gallery/maze.webp)](https://alihanesentas.github.io/ML-ViSSim/maze.html) | [![Attention](frontend/assets/gallery/attention.webp)](https://alihanesentas.github.io/ML-ViSSim/attention.html) | [![Drawing borders](frontend/assets/gallery/borders.webp)](https://alihanesentas.github.io/ML-ViSSim/borders.html) |
| **Learning agent**<br>Agents learn to cross a maze. Click to build walls in their way. | **Attention**<br>A small transformer, and what each of its heads looks at. | **Drawing borders**<br>Ten classifiers part two classes, from the perceptron to gradient boosting. |
| [![Two rivals](frontend/assets/gallery/gan.webp)](https://alihanesentas.github.io/ML-ViSSim/gan.html) | [![Reading digits](frontend/assets/gallery/digits.webp)](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=digits) | [![All algorithms](frontend/assets/gallery/race.webp)](https://alihanesentas.github.io/ML-ViSSim/race.html) |
| **Two rivals**<br>A GAN: one network makes points, the other tries to catch them. | **Reading digits**<br>What a convolutional network looks for in a handwritten digit. | **All algorithms**<br>All of them on the same surface at once, with a ranking by steps or by work. |
| [![Finding groups](frontend/assets/gallery/clusters.webp)](https://alihanesentas.github.io/ML-ViSSim/clusters.html) | [![Where points come from](frontend/assets/gallery/making.webp)](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=making) | [![Known by their friends](frontend/assets/gallery/ties.webp)](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=ties) |
| **Finding groups**<br>k-means, a mixture of Gaussians and DBSCAN, step by step. | **Where points come from**<br>A normalizing flow, a variational autoencoder and kernel density. | **Known by their friends**<br>A graph network, label spreading and PageRank. |

And more: [When a PINN goes wrong](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=astray), [One network for every setting](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=family), [Finding the law](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=law), [Keeping the energy](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=energy), [Layers that flow](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=flow), [Keeping it upright](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=balance), [Where to measure next](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=doubt), [Draw it, solved at once](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=operator), [How far ahead](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=chaos), [The error that falls twice](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=twice), [Generation by generation](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=offspring), [Ants find the way](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=ants), [Swarms](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=swarms), [New names, old ideas](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=zoo), [Bits that breed](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=genes), [No one in charge](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=together), [Formulas that breed](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=formula), [Networks that grow](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=growing), [Many best answers](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=front), [Looking for the new](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=newness), [An arms race](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=arms), [Rules that fight](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=rules), [What is forgotten](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=forgetting), [Fooling a network](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=fooled), [Cutting a network down](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=pruning), [Walking a hill by chance](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=sampling), [Learning to learn](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=quick), [Which one to ask](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=asking), [Learning without names](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=alike), [Teacher and student](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=teacher), [Odd ones out](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=unusual), [Words as places](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=meaning), [What comes next](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=forecast), [Side by side](https://alihanesentas.github.io/ML-ViSSim/compare-surfaces.html), [Curves and doubt](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=curves), [Filling the holes](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=tables), [Groups by nearness](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=nearness), [Many directions to two](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=dimensions), [Networks with a memory](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=memory), [Remembering pictures](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=patterns), [Eight ways to act](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=world), [Try or stay](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=bandits), [Following the unseen](https://alihanesentas.github.io/ML-ViSSim/lab.html?page=tracking).

| | |
|---|---|
| ![A sheet with two spirals is folded until a flat cut parts them](docs/images/folding.gif) | ![Balls roll into four valleys, each in the colour of its valley](docs/images/swarm.png) |
| **How a network thinks in space.** It folds the plane of its data, layer by layer, until one flat cut parts the colours. | **256 starts at once.** The colours show from the first step on which valley catches which part. |

What each page can do: [docs/pages.md](docs/pages.md)

**A playground for your own ideas.** On the page [Playground](https://alihanesentas.github.io/ML-ViSSim/playground.html) you build a model from
symbols, as it stands in a book: fractions, sums, layers, cases, slopes and integrals, with up to 120 weights. A deep network, a Fourier
series and a differential equation are all a few lines. Move the weights by hand and the curve follows, bring a table of your own, and choose
who learns it, or type in that rule as well.

It solves your own differential equations, too. Type `u'' + 0.6u' + 4u = 0`, `u_t = 0.2 u_xx` or a system of them: the page makes the network
and the missing conditions, trains it without a single point of the solution (a physics-informed network, PINN), and compares it with a
classical numerical method. Or give it noisy measurements, and it finds the friction.

[![The heat in a rod: what the network found, the solution of a classical method, and the difference](frontend/assets/gallery/equations.webp)](https://alihanesentas.github.io/ML-ViSSim/playground.html?goal=solve)

[![A network with two layers, built from symbols, and a map of what it predicts](frontend/assets/gallery/playground.webp)](https://alihanesentas.github.io/ML-ViSSim/playground.html)

**Three things to try first**, from the list *Open an example*:

1. *How long should a step be?* A learning rate of 1.8 jumps across the valley and arrives. 2.05 never does.
2. *Stuck in the wrong valley.* Momentum rolls through the valley in which the others stop.
3. *Learning by heart*, on the page *Whole network*. The loss on its own points falls while the loss on
   new ones climbs.

## How do I know that it is right?

You can check it yourself, in four ways.

**With a calculator.** The tab **Formula** writes out every line of a step with the numbers it was worked out with:

![The third step of Adam, line by line, with its real numbers](docs/images/formula.png)

**With a notebook.** One click saves the data, the surface and the algorithms as plain NumPy, for Jupyter or Google Colab.
The notebook holds nothing of this app and ends by comparing itself with the page.

**With PyTorch.** The same notebook takes the walk once more with the optimizers of PyTorch and prints the difference.
After up to 60 steps on two surfaces it was never larger than 0.000 000 004:

| | |
|---|---|
| The same place to 14 digits or more | gradient descent, Momentum, AdaGrad, RMSProp, Adadelta, Rprop, Adam, AdamW, AMSGrad |
| The same place to 7 digits or more | Nadam, Adamax, RAdam |

**With the line under every drawing.** It says what this very method was checked against and how closely, and leads to the row
with the numbers. 288 of the 331 methods you can choose are compared with something that is not ours:

| | |
|---|---|
| Other programs | PyTorch, pytorch-optimizer, scikit-learn, SciPy, DEAP, mealpy, scikit-opt, and CMA-ES by its author |
| Exact answers | formulas and laws from the papers, counting all cases, certified fits of NIST |

39 are only tested inside the app, by hand counts and by promises that must hold, and 4 are not checked: brute force, random
search, your own rule and a tree search. The line says so there as well. The comparisons run again with every change, and a test
fails when one of these numbers is no longer true.

The comparisons found five mistakes that our own tests had missed. They are put right and named in the
[list of changes](CHANGELOG.md). Every algorithm for surfaces is also written twice, once for the app and once as the short function
in the notebook, and both walk the same path.

[All comparisons, with every error and what is not checked](docs/validation.md) ·
[How exact it is, and where that ends](docs/exactness.md)

## Run it on your own computer

Needs Python 3.12 or newer. Clone this repository or take the package of the
[latest release](https://github.com/Alihanesentas/ML-ViSSim/releases/latest), then:

```sh
python3 start.py
```

The first start sets up `backend/.venv`, which takes a few minutes and needs the internet. After that nothing is loaded
from the internet. The page opens in the browser by itself.

The [page on the internet](https://alihanesentas.github.io/ML-ViSSim/) has no server either: the same Python runs inside your
browser, with [Pyodide](https://pyodide.org). The first visit loads about 11 MB, and a table you import never leaves your computer.

## What is where

| Folder | Contents |
|---|---|
| [`backend/`](backend) | All calculations in Python and NumPy, behind a small HTTP interface, and the tests |
| [`frontend/`](frontend) | The pages, in plain JavaScript with three.js. No build step |
| [`standalone/`](standalone) | What it takes to run both without a server |
| [`docs/`](docs) | [The pages](docs/pages.md), [how exact it is](docs/exactness.md), [how it is built](docs/development.md) |

A new algorithm, model or lab is one short file and one line in a list: [docs/development.md](docs/development.md)

## License

[MIT](LICENSE). Some files belong to others and keep their own terms: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
