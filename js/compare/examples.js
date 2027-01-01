// Comparisons that show one thing each, in the form the address keeps them.
// The browser tests check that every one still shows what its text says.

const DATA = { pattern: "line", samples: 200, noise: 0.3, outliers: 0, seed: 1 };
const walk = (algorithm, walk, settings = {}) => ({ algorithm, walk, settings });
const descent = (learning_rate, settings) => walk("GradientDescent", { learning_rate }, settings);

/** What the page shows at first: the first example. */
export const EXAMPLES = [
  {
    label: "With and without an L2 penalty",
    text: "The penalty adds a paraboloid centred at zero. The surface becomes rounder and steeper, and the same optimizer needs fewer steps. In exchange the minimum moves towards zero, away from the best fit to the data.",
    plan: { data: DATA, model: "linear_regression", start: [-3.5, 4], steps: 200, panes: [descent(0.1, { penalty: 0 }), descent(0.1, { penalty: 1 })] },
  },
  {
    label: "Two learning rates",
    text: "One surface, two runs. With 0.1 the iterates approach from one side, with 1.9 every step lands on the opposite wall. Both reduce the distance by a tenth per step, so their costs are equal at every step.",
    plan: { data: DATA, model: "linear_regression", start: [-3.5, 4], steps: 60, panes: [descent(0.1), descent(1.9)] },
  },
  {
    label: "Activation functions of one neuron",
    text: "Same data, start and optimizer. Only the activation function differs, and with it the whole cost surface: ridges, plateaus, and the lowest cost that can be reached.",
    plan: { data: { ...DATA, pattern: "wave" }, model: "neuron", start: [-0.4, 1.7], steps: 300, panes: ["tanh", "sigmoid", "relu", "sine"].map((activation) => descent(0.5, { activation })) },
  },
  {
    label: "Squared and robust loss",
    text: "One point in ten is an outlier. The squared loss is dominated by them and has steep walls. The robust loss limits their influence.",
    plan: { data: { ...DATA, outliers: 0.1 }, model: "linear_regression", start: [-3, 4], steps: 200, panes: [descent(0.1, { loss: "squared" }), descent(0.1, { loss: "robust", delta: 0.5 })] },
  },
  {
    label: "Four optimizers on Rosenbrock",
    text: "Same surface and start, four optimizers. Newton's method uses the curvature and converges after a few steps, momentum after a few hundred. Gradient descent is still far away.",
    plan: {
      data: DATA, model: "rosenbrock", start: [-0.75, 1.5], steps: 1000, heights: "log",
      panes: [descent(0.005), walk("Momentum", { learning_rate: 0.005, momentum: 0.9 }), walk("Adam", { learning_rate: 0.05, beta1: 0.9, beta2: 0.999 }), walk("Newton", { damping: 1 })],
    },
  },
  {
    label: "Batch size 10 and 200",
    text: "A updates after every ten rows, B after all 200. Measured in epochs, A is as low after two as B after forty. But A keeps fluctuating, and B converges.",
    plan: { data: DATA, model: "linear_regression", start: [-3.5, 4], steps: 400, panes: [walk("StochasticGradientDescent", { learning_rate: 0.1, batch_size: 10, seed: 1 }), descent(0.1)] },
  },
];
