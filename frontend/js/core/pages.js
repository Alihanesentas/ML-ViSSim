import { learn } from "./learn.js";
import { workspace } from "./workspace.js";
// The simulations of the web client. A new one is one more line here.
import { element } from "./format.js";
import "./help.js";
import { showGuide } from "./guide.js";
import { showWay } from "./way.js";
import "./theme.js";
// The address, the name, the picture in the gallery, and what is to be seen.
export const PAGES = {
  "Optimization": [
    ["index.html", "Optimization lab", "index", "36 optimizers on a 3D cost surface with two parameters, or an update rule you type in."],
    ["race.html", "Optimizer benchmark", "race", "All optimizers on the same surface at once, ranked by steps or by function evaluations."],
    ["compare-surfaces.html", "Surface explorer", "side", "Up to four surfaces with different data, model or loss, rotated and played together."],
    ["lab.html?page=sampling", "MCMC sampling", "sampling", "Metropolis, Langevin, HMC and Gibbs samplers on a 2D density."],
  ],
  "Custom models and PINNs": [
    ["playground.html", "Playground", "playground", "Write any model as a formula, set its weights by hand, load your own table, and train it."],
    ["playground.html?goal=solve", "PINN equation solver", "equations", "Type a differential equation. A physics-informed network is built from it, trained, and compared with a numerical solver."],
    ["physics.html", "Physics-informed loss", "physics", "The same network trained with and without your equations: every loss term, and where the physics helps or hurts."],
  ],
  "Scientific machine learning": [
    ["lab.html?page=astray", "PINN failure modes", "astray", "Ten initializations of one PINN. Many converge to a wrong solution. Curriculum training and adaptive sampling as fixes."],
    ["lab.html?page=family", "Parametric PINN", "family", "One PINN trained for a whole range of a coefficient. Changing the coefficient needs no retraining."],
    ["lab.html?page=doubt", "PINN uncertainty", "doubt", "A Bayesian PINN with its uncertainty band, used to choose the next measurement."],
    ["lab.html?page=operator", "Operator learning (DeepONet)", "operator", "Draw a forcing function. A trained DeepONet returns the solution in one forward pass."],
    ["lab.html?page=law", "Equation discovery (SINDy)", "law", "Sparse regression recovers the governing equation from measurements, also from your own table."],
    ["lab.html?page=energy", "Hamiltonian neural network", "energy", "A pendulum learned by a plain network, which drifts in energy, and by a Hamiltonian one, which conserves it."],
  ],
  "Supervised learning": [
    ["borders.html", "Decision boundaries", "borders", "Ten classifiers on two classes in 2D, from the perceptron to gradient boosting."],
    ["lab.html?page=curves", "Regression and uncertainty", "curves", "Gaussian process, Bayesian regression, ridge, lasso, SVR and boosting on the same noisy points."],
    ["lab.html?page=twice", "Double descent", "twice", "Test error peaks where the number of weights equals the number of points, then falls again."],
    ["lab.html?page=tables", "Matrix factorization", "tables", "Missing ratings predicted from a low-rank factorization, by ALS or SGD."],
    ["lab.html?page=asking", "Active learning", "asking", "Labels are expensive. The learner picks which point to label next, and the choice can go wrong."],
  ],
  "Unsupervised and graph learning": [
    ["clusters.html", "Clustering", "clusters", "k-means, Gaussian mixture (EM) and DBSCAN, one iteration at a time."],
    ["lab.html?page=nearness", "Hierarchical and spectral clustering", "nearness", "Agglomerative clustering, mean shift and spectral clustering."],
    ["lab.html?page=dimensions", "Dimensionality reduction", "dimensions", "t-SNE, UMAP, PCA, a self-organizing map and an autoencoder on data with up to ten dimensions."],
    ["lab.html?page=unusual", "Anomaly detection", "unusual", "Isolation forest, local outlier factor and a robust Gaussian on unlabelled points."],
    ["lab.html?page=ties", "Learning on graphs", "ties", "A graph convolutional network, label spreading and PageRank on a social network."],
    ["lab.html?page=alike", "Self-supervised learning", "alike", "Digit embeddings learned without labels, from pairs of augmented views (SimCLR, VICReg)."],
  ],
  "Neural networks": [
    ["network.html", "Neural network (MLP)", "network", "The output of every neuron, epoch by epoch, and how the layers transform the input plane."],
    ["lab.html?page=digits", "Digit recognition (CNN)", "digits", "Filters, feature maps and class scores of a small CNN on handwritten digits."],
    ["lab.html?page=memory", "Recurrent networks (RNN, LSTM, GRU)", "memory", "Hidden states at every time step while the network solves a memory task."],
    ["attention.html", "Transformer attention", "attention", "A small transformer trained from scratch, with the attention weights of every head."],
    ["lab.html?page=meaning", "Word embeddings", "meaning", "word2vec trained on a small text, with analogies such as king and queen."],
    ["lab.html?page=patterns", "Associative memory (Hopfield)", "patterns", "Hopfield networks and an RBM restore corrupted 8 × 8 patterns."],
    ["lab.html?page=flow", "Neural ODE and ResNet", "flow", "A neural ODE moves points along continuous paths, a residual network in discrete jumps."],
    ["lab.html?page=quick", "Meta-learning (MAML)", "quick", "MAML, FOMAML and Reptile learn an initialization that fits a new sine wave from five points."],
    ["lab.html?page=teacher", "Knowledge distillation", "teacher", "A small network trained on the soft labels of a large one, including for a digit it never saw."],
  ],
  "Forgetting, attacks and pruning": [
    ["lab.html?page=forgetting", "Catastrophic forgetting", "forgetting", "A network trained on one task after another loses the earlier ones. EWC, SI, LwF and replay compared."],
    ["lab.html?page=fooled", "Adversarial examples", "fooled", "FGSM, PGD and DeepFool change a digit slightly until the classifier reads it wrong."],
    ["lab.html?page=pruning", "Network pruning", "pruning", "Remove weights by magnitude, gradient or OBD and see when accuracy drops. Includes lottery tickets."],
  ],
  "Generative models": [
    ["diffusion.html", "Diffusion model", "diffusion", "A denoising network turns noise into a shape, a word or your own drawing."],
    ["gan.html", "Generative adversarial network (GAN)", "gan", "Generator and discriminator trained against each other in 2D, with mode collapse and WGAN."],
    ["lab.html?page=making", "Normalizing flow, VAE and KDE", "making", "Three models fitted to 2D points, and new samples drawn from them."],
  ],
  "Reinforcement learning and control": [
    ["maze.html", "Q-learning and SARSA", "maze", "Tabular agents in a maze. Click to place walls and see the value function change."],
    ["lab.html?page=world", "Reinforcement learning algorithms", "world", "Monte Carlo, actor-critic, REINFORCE, PPO, DQN, Dyna-Q, double Q-learning and MCTS on a grid world."],
    ["lab.html?page=balance", "Cart-pole control", "balance", "Two learned controllers and LQR balance a pole on a cart, recover from a push, and swing it up."],
    ["lab.html?page=bandits", "Multi-armed bandits", "bandits", "Thompson sampling, UCB, epsilon-greedy and a gradient bandit on six arms."],
  ],
  "Evolutionary and swarm algorithms": [
    ["lab.html?page=offspring", "Evolutionary algorithms", "offspring", "Fifteen algorithms from the genetic algorithm to CMA-ES: selection, crossover, mutation and replacement, step by step."],
    ["lab.html?page=ants", "Ant colony optimization (TSP)", "ants", "The travelling salesman problem with ant colonies, a genetic algorithm, simulated annealing and 2-opt."],
    ["lab.html?page=swarms", "Swarm optimization", "swarms", "Particle swarm, bee colony, bacterial foraging and others, and how shared information changes the search."],
    ["lab.html?page=zoo", "Nature-inspired metaheuristics", "zoo", "Grey wolf, whale, bat and 29 others. Many are close variants of a few methods, and many are biased towards the centre of the search space."],
    ["lab.html?page=genes", "Genetic algorithms on bit strings", "genes", "Genetic algorithm, PBIL, UMDA, BOA, tabu search and others on binary problems."],
    ["lab.html?page=together", "Swarm intelligence", "together", "Ants on a double bridge, slime mould and flocking birds: global order from local rules."],
    ["lab.html?page=formula", "Symbolic regression", "formula", "Genetic programming in five encodings searches for a formula that fits the points."],
    ["lab.html?page=growing", "Neuroevolution", "growing", "NEAT, HyperNEAT and evolution strategies train networks without gradients."],
    ["lab.html?page=front", "Multi-objective optimization", "front", "NSGA-II, SPEA2, MOEA/D and others approximate the Pareto front of two conflicting objectives."],
    ["lab.html?page=newness", "Novelty search", "newness", "Robots in a deceptive maze: objective-based search gets stuck, novelty search and MAP-Elites do not."],
    ["lab.html?page=arms", "Coevolution", "arms", "Two populations evolve against each other: sorting networks against test cases, predators against prey."],
    ["lab.html?page=rules", "Learning classifier systems", "rules", "XCS and ZCS evolve sets of readable rules. Negative selection as an immune-inspired detector."],
  ],
  "Time series and state estimation": [
    ["lab.html?page=tracking", "Kalman and particle filters", "tracking", "State estimation from noisy measurements, also with a hidden Markov model."],
    ["lab.html?page=forecast", "Time series forecasting", "forecast", "ARIMA, Holt–Winters and least squares, with 95 % prediction intervals."],
    ["lab.html?page=chaos", "Forecasting chaos (Lorenz)", "chaos", "Reservoir computing predicts the Lorenz system for a while, until small errors have grown."],
  ],
};

/** A category as it stands in an address: simulations.html?category=neural-networks */
export const slug = (category) => category.toLowerCase().replace(/[^a-z]+/g, "-");

/** Fills the navigation: the open page, and below it all pages by category. The category of the open page is unfolded. */
export function showPages() {
  const here = location.pathname.split("/").at(-1) || "index.html", page = new URLSearchParams(location.search).get("page"), goal = new URLSearchParams(location.search).get("goal");
  const open = here === "lab.html" ? `${here}?page=${page ?? "curves"}` : here === "playground.html" && goal === "solve" ? `${here}?goal=solve` : here;
  const all = Object.values(PAGES).flat(), [, title] = all.find(([href]) => href === open) ?? [null, "Pages"];
  const menu = element("details", {},
    element("summary", {}, element("span", {}, title), element("small", {}, `all ${all.length}`)),
    element("div", {}, element("a", { href: "simulations.html", class: "gallery" }, "Simulation library"), ...Object.entries(PAGES).map(([name, pages]) => element("details", { open: pages.some(([href]) => href === open) },
      element("summary", {}, element("span", {}, name), element("small", {}, pages.length)),
      ...pages.map(([href, label]) => element("a", { href, "aria-current": href === open ? "page" : false }, label))))));
  document.querySelector(".pages").replaceChildren(menu);
  const header = document.querySelector("#setup > header");
  header.append(learn(`guide.html?for=${encodeURIComponent(open)}`, document.querySelector("#tour")));
  workspace(header, all, title);
  showWay(document.querySelector(".pages"));
  showGuide(document.querySelector(".pages"));
  document.addEventListener("click", ({ target }) => { if (!menu.contains(target)) menu.open = false; });
  menu.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !menu.open) return;
    event.stopPropagation();
    menu.open = false;
    menu.firstChild.focus();
  });
}
