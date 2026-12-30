// The simulations of the web client. A new one is one more line here.
import { element } from "./format.js";
import "./help.js";
import { showGuide } from "./guide.js";
import { showWay } from "./way.js";
import "./theme.js";
// The address, the name, the picture in the gallery, and what is to be seen.
export const PAGES = {
  "Going downhill": [
    ["index.html", "Two numbers", "index", "Balls walk down a cost surface in 3D. 36 algorithms, or a rule you type in."],
    ["race.html", "All algorithms", "race", "All of them on the same surface at once, with a ranking by steps or by work."],
    ["compare-surfaces.html", "Side by side", "side", "Up to four surfaces with other settings, turned and played together."],
    ["lab.html?page=sampling", "Walking a hill by chance", "sampling", "Walkers that come to every place as often as it is high: Metropolis, Langevin, Hamilton and others."],
  ],
  "Your own ideas": [
    ["playground.html", "Playground", "playground", "Build any model from symbols, move its weights by hand, bring your own table, and see it learn."],
    ["playground.html?goal=solve", "Solve an equation (PINN)", "equations", "Type any differential equation. A physics-informed network is made from it and solves it."],
    ["physics.html", "What physics adds", "physics", "The same network with and without your own equations: every term of the loss, and how much they help or harm."],
  ],
  "Learning a law of nature": [
    ["lab.html?page=astray", "When a PINN goes wrong", "astray", "Ten networks learn one equation. Many get stuck or miss a push, and two ways help them."],
    ["lab.html?page=family", "One network for every setting", "family", "It learns the law for all frictions at once. Then a slider changes the solution without training."],
    ["lab.html?page=doubt", "Where to measure next", "doubt", "A PINN draws how unsure it is, and chooses where the next measurement helps most."],
    ["lab.html?page=operator", "Draw it, solved at once", "operator", "Draw a push. A DeepONet says at once what follows, without any new training."],
    ["lab.html?page=law", "Finding the law", "law", "From measurements alone it writes down the equation behind them. Also from a table of your own."],
    ["lab.html?page=energy", "Keeping the energy", "energy", "Two networks learn a pendulum. One drifts away, the Hamiltonian one keeps its energy."],
  ],
  "Learning from examples": [
    ["borders.html", "Drawing borders", "borders", "Ten classifiers part two classes, from the perceptron to gradient boosting."],
    ["lab.html?page=curves", "Curves and doubt", "curves", "Gaussian processes, ridge, lasso and more, with a band for what they do not know."],
    ["lab.html?page=twice", "The error that falls twice", "twice", "With as many weights as points a network is at its worst. With many more it is good again."],
    ["lab.html?page=tables", "Filling the holes", "tables", "Matrix factorization guesses the ratings nobody has given."],
    ["lab.html?page=asking", "Which one to ask", "asking", "Answers are dear. The learner chooses itself which points it wants to know, and sometimes fools itself."],
  ],
  "Finding order": [
    ["clusters.html", "Finding groups", "clusters", "k-means, a mixture of Gaussians and DBSCAN, step by step."],
    ["lab.html?page=nearness", "Groups by nearness", "nearness", "Hierarchical grouping, mean shift and spectral grouping."],
    ["lab.html?page=dimensions", "Many directions to two", "dimensions", "t-SNE, UMAP, PCA and an autoencoder lay ten directions on a plane."],
    ["lab.html?page=unusual", "Odd ones out", "unusual", "An isolation forest and others find the points that do not belong."],
    ["lab.html?page=ties", "Known by their friends", "ties", "A graph network, label spreading and PageRank."],
    ["lab.html?page=alike", "Learning without names", "alike", "Two views of one digit belong together. That is all it is told, and groups form by themselves."],
  ],
  "Neural networks": [
    ["network.html", "Whole network", "network", "What every neuron answers, epoch by epoch, and how the plane is folded."],
    ["lab.html?page=digits", "Reading digits", "digits", "What a convolutional network looks for in a handwritten digit."],
    ["lab.html?page=memory", "Networks with a memory", "memory", "What RNN, LSTM and GRU hold at every moment."],
    ["attention.html", "Attention", "attention", "A small transformer, and what each of its heads looks at."],
    ["lab.html?page=meaning", "Words as places", "meaning", "word2vec reads a text until man is to woman as king is to queen."],
    ["lab.html?page=patterns", "Remembering pictures", "patterns", "Hopfield networks repair a damaged picture dot by dot."],
    ["lab.html?page=flow", "Layers that flow", "flow", "A neural ODE carries points like a river. A residual network lets them jump."],
    ["lab.html?page=quick", "Learning to learn", "quick", "After practice on many waves a network needs only five points of a new one."],
    ["lab.html?page=teacher", "Teacher and student", "teacher", "A small network learns from the doubts of a large one, and reads a digit it has never seen."],
  ],
  "When learning breaks": [
    ["lab.html?page=forgetting", "What is forgotten", "forgetting", "One thing is learned after the other, and the first is gone. Seven ways to hold on to it."],
    ["lab.html?page=fooled", "Fooling a network", "fooled", "A small change that hardly matters to you, and the network reads a 3 as an 8."],
    ["lab.html?page=pruning", "Cutting a network down", "pruning", "Most connections of a network can be cut away, if the right ones go. Watch when it breaks."],
  ],
  "Making something new": [
    ["diffusion.html", "Diffusion", "diffusion", "Noise turns into a shape, a word or your own drawing."],
    ["gan.html", "Two rivals", "gan", "A GAN: one network makes points, the other tries to catch them."],
    ["lab.html?page=making", "Where points come from", "making", "A normalizing flow, a variational autoencoder and kernel density."],
  ],
  "Learning by trying": [
    ["maze.html", "Learning agent", "maze", "Agents learn to cross a maze. Click to build walls in their way."],
    ["lab.html?page=world", "Eight ways to act", "world", "From Monte Carlo to actor-critic, PPO, a deep Q-network and tree search."],
    ["lab.html?page=balance", "Keeping it upright", "balance", "Two networks and a formula hold a pole on a cart, take a push, and swing it up."],
    ["lab.html?page=bandits", "Try or stay", "bandits", "Six machines, one unknown best: Thompson sampling, UCB and others."],
  ],
  "Evolution and swarms": [
    ["lab.html?page=offspring", "Generation by generation", "offspring", "Parents, crossing, change and who is dropped: sixteen kinds of evolution, step by step."],
    ["lab.html?page=ants", "Ants find the way", "ants", "The shortest way through all cities: ants that leave a scent, evolution, cooling, and simply untying."],
    ["lab.html?page=swarms", "Swarms", "swarms", "Many simple ones look for the lowest place, and what they tell each other decides how it ends."],
    ["lab.html?page=zoo", "New names, old ideas", "zoo", "Wolves, whales, bats and 29 others: near copies of a few methods, and many are drawn to the middle."],
    ["lab.html?page=genes", "Bits that breed", "genes", "Rows of zeros and ones that are crossed, or drawn from what the good ones had in common."],
    ["lab.html?page=together", "No one in charge", "together", "Ants on two bridges, slime mould and birds: an order that nobody has planned."],
    ["lab.html?page=formula", "Formulas that breed", "formula", "Evolution looks for a formula through some points: as a tree, a net, a program or a row of signs."],
    ["lab.html?page=growing", "Networks that grow", "growing", "Evolution chooses the weights of a network, its shape or both, without any slope."],
    ["lab.html?page=front", "Many best answers", "front", "Two goals that work against each other. There is no best answer then, only a border of them."],
    ["lab.html?page=newness", "Looking for the new", "newness", "Robots in a maze: those that only look for the goal get stuck, and those that look for new places arrive."],
    ["lab.html?page=arms", "An arms race", "arms", "Two sides breed against each other: sorting networks against tests, and hunters against prey."],
    ["lab.html?page=rules", "Rules that fight", "rules", "Many small rules that only together know the answer, and detectors for what is not normal."],
  ],
  "Following in time": [
    ["lab.html?page=tracking", "Following the unseen", "tracking", "Kalman and particle filters, and a hidden Markov model."],
    ["lab.html?page=forecast", "What comes next", "forecast", "ARIMA, Holt–Winters and least squares forecast a series, with their doubt."],
    ["lab.html?page=chaos", "How far ahead", "chaos", "A drop of weather is torn apart. A network that was never told the law foretells it for a while."],
  ],
};

/** Fills the navigation: the open page, and a list of all of them below it. */
export function showPages() {
  const here = location.pathname.split("/").at(-1) || "index.html", page = new URLSearchParams(location.search).get("page"), goal = new URLSearchParams(location.search).get("goal");
  const open = here === "lab.html" ? `${here}?page=${page ?? "curves"}` : here === "playground.html" && goal === "solve" ? `${here}?goal=solve` : here;
  const all = Object.values(PAGES).flat(), [, title] = all.find(([href]) => href === open) ?? [null, "Pages"];
  const menu = element("details", {},
    element("summary", {}, element("span", {}, title), element("small", {}, `all ${all.length}`)),
    element("div", {}, element("a", { href: "simulations.html", class: "gallery" }, "All of them in pictures"), element("a", { href: "simulations.html#way" }, "New here? One step after the other"), element("a", { href: `guide.html?for=${encodeURIComponent(open)}` }, "This page in the guide"), ...Object.entries(PAGES).map(([name, pages]) => element("section", {}, element("h2", {}, name),
      ...pages.map(([href, label]) => element("a", { href, "aria-current": href === open ? "page" : false }, label))))));
  document.querySelector(".pages").replaceChildren(menu);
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
