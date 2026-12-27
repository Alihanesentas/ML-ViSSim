// Comparisons that show one thing each, in the form the address keeps them.
// The browser tests check that every one still shows what its text says.

const DATA = { pattern: "line", samples: 200, noise: 0.3, outliers: 0, seed: 1 };
const walk = (algorithm, walk, settings = {}) => ({ algorithm, walk, settings });
const descent = (learning_rate, settings) => walk("GradientDescent", { learning_rate }, settings);

/** What the page shows at first: the first example. */
export const EXAMPLES = [
  {
    label: "With and without a penalty (L2)",
    text: "The penalty adds a bowl around zero. The surface gets rounder and steeper, so the same walk needs fewer steps. The price: the lowest point moves towards zero, away from what the data says.",
    plan: { data: DATA, model: "linear_regression", start: [-3.5, 4], steps: 200, panes: [descent(0.1, { penalty: 0 }), descent(0.1, { penalty: 1 })] },
  },
  {
    label: "Two learning rates",
    text: "One surface, two walks. With 0.1 the ball rolls down on one side, with 1.9 every step lands on the opposite wall. Yet both get a tenth closer with every step, so they are equally low all the way.",
    plan: { data: DATA, model: "linear_regression", start: [-3.5, 4], steps: 60, panes: [descent(0.1), descent(1.9)] },
  },
  {
    label: "Four activations of one neuron",
    text: "The same data, start and algorithm. Only the bend inside the neuron differs, and with it the whole landscape: ridges, flat plains, and how low one can get.",
    plan: { data: { ...DATA, pattern: "wave" }, model: "neuron", start: [-0.4, 1.7], steps: 300, panes: ["tanh", "sigmoid", "relu", "sine"].map((activation) => descent(0.5, { activation })) },
  },
  {
    label: "Squared or robust loss",
    text: "One point in ten is far off. The squared loss counts such a point very much, and its walls get steep. The robust loss counts it less.",
    plan: { data: { ...DATA, outliers: 0.1 }, model: "linear_regression", start: [-3, 4], steps: 200, panes: [descent(0.1, { loss: "squared" }), descent(0.1, { loss: "robust", delta: 0.5 })] },
  },
  {
    label: "Four ways down a bent valley",
    text: "One surface, one start, four algorithms. Newton's method knows the curvature and arrives after a few steps, momentum after some hundred. Gradient descent is still on its way.",
    plan: {
      data: DATA, model: "rosenbrock", start: [-0.75, 1.5], steps: 1000, heights: "log",
      panes: [descent(0.005), walk("Momentum", { learning_rate: 0.005, momentum: 0.9 }), walk("Adam", { learning_rate: 0.05, beta1: 0.9, beta2: 0.999 }), walk("Newton", { damping: 1 })],
    },
  },
  {
    label: "Ten rows or all rows per step",
    text: "A takes a step after every ten rows, B after all 200. Counted in rounds through the data, A is as low after two as B after forty. But A never comes to rest, and B arrives.",
    plan: { data: DATA, model: "linear_regression", start: [-3.5, 4], steps: 400, panes: [walk("StochasticGradientDescent", { learning_rate: 0.1, batch_size: 10, seed: 1 }), descent(0.1)] },
  },
];
