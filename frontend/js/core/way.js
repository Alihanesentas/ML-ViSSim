// The way for somebody who starts from nothing. A step more is one more line here.
import { element } from "./format.js";
// The page, the example to open there, the idea behind it, and what to look for.
export const WAY = [
  ["index.html", "Three learning rates", "Gradient descent and the learning rate", "The height of the surface is the cost of the model. Three balls search for the minimum with different learning rates. Which one never converges?"],
  ["index.html", "Stuck in a local minimum", "Local minima and momentum", "Three optimizers start at the same point, and two of them stop in a local minimum. Which one gets out, and why?"],
  ["race.html", "Learning rate ten times too high", "Comparing optimizers", "All optimizers run on the same surface with ten times their usual learning rate. Which ones diverge, and which ones still converge?"],
  ["borders.html", "Overfitting with k = 1", "Overfitting and test error", "All training points are classified correctly. Compare the test points (squares), then increase the number of neighbours."],
  ["network.html", "XOR needs hidden neurons", "Hidden neurons and decision boundaries", "One neuron draws a single straight line, which cannot separate XOR. Add neurons to the layer and watch the training loss."],
  ["lab.html?page=digits", "Training the CNN", "Learned features in a CNN", "The filters start as random noise. What do they respond to after a few hundred digits?"],
  ["clusters.html", "Choosing k with the elbow", "Clustering without labels", "The points have no labels, and the number of clusters is unknown. Where does the curve of the inertia bend?"],
  ["maze.html", "Value propagation in a maze", "Reinforcement learning", "The agent finds the goal by chance at first. Watch the values spread backwards from the goal, then place a wall in its path."],
  ["diffusion.html", "Generating a heart", "Generative models: diffusion", "The network has only learned to predict noise. Watch a sample form as the predicted noise is removed step by step, then choose another shape."],
  ["playground.html", "A neural network as a formula", "Writing your own model", "Three neurons as a formula. Change the 3 above the ∑, type a different formula, or load your own table."],
];
// After which step the pages of a group are easy to follow. A group without a number gets no hint.
export const AFTER = {
  "Optimization": 3, "Supervised learning": 4, "Neural networks": 6, "Forgetting, attacks and pruning": 6, "Unsupervised and graph learning": 7, "Reinforcement learning and control": 8,
  "Generative models": 9, "Time series and state estimation": 4, "Evolutionary and swarm algorithms": 3, "Custom models and PINNs": 10, "Scientific machine learning": 10,
};

/** The address of a step, counted from 1. */
export const wayTo = (step) => { const [href] = WAY[step - 1]; return `${href}${href.includes("?") ? "&" : "?"}way=${step}`; };
/** The furthest step somebody has opened. A browser may refuse to remember that. */
export const reached = () => { try { return Math.min(Number(localStorage.getItem("way")) || 0, WAY.length); } catch { return 0; } };

const asked = () => Number(new URLSearchParams(location.search).get("way"));
export const onTheWay = () => WAY[asked() - 1] !== undefined;

/** The step below the list of pages, for somebody who came along the way. */
export function showWay(pages) {
  const at = asked(), step = WAY[at - 1];
  if (!step) return;
  try { localStorage.setItem("way", Math.max(at, reached())); } catch { /* Then the gallery begins with the first step. */ }
  const [, example, idea, look] = step, last = at === WAY.length;
  const open = () => {
    const list = document.getElementById("example");
    list.value = [...list.options].find((one) => one.textContent === example).value;
    list.dispatchEvent(new Event("change", { bubbles: true }));
  };
  pages.after(element("section", { class: "way", "aria-label": "Introduction in ten steps" },
    element("small", {}, `Step ${at} of ${WAY.length}`),
    element("h2", {}, idea),
    element("p", {}, look),
    element("button", { type: "button", onclick: open }, `Open “${example}”`),
    element("p", { class: "steps" }, at > 1 ? element("a", { href: wayTo(at - 1) }, "Back") : "", element("a", { href: "simulations.html#way" }, "All steps"),
      element("a", { class: "next", href: last ? "simulations.html#simulations" : wayTo(at + 1) }, last ? "All simulations" : "Next step"))));
}
