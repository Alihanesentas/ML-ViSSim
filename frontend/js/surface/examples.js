// Settings that show one thing each. They have the same form as the settings in the address.
// The browser tests check that every example still shows what its text says.

const DATA = { pattern: "line", samples: "200", noise: "0.3", outliers: "0", seed: "1", "max-steps": "300" };
const make = (label, text, model, start, walkers, fields = {}) => ({
  label, text,
  kept: {
    fields: { ...DATA, ...fields }, model, start,
    walkers: walkers.map(([algorithm, settings = {}], i) => ({ color: `--way-${i + 1}`, algorithm, settings, touched: true })),
  },
});

export const EXAMPLES = [
  make(
    "Three learning rates",
    "Three learning rates on the same quadratic cost. 0.1 converges directly. 1.8 jumps across the valley in every step and still converges. 2.05 gets a little higher each time: above 2, gradient descent diverges on this surface.",
    "linear_regression", [-4, -3],
    [["GradientDescent", { learning_rate: 0.1 }], ["GradientDescent", { learning_rate: 1.8 }], ["GradientDescent", { learning_rate: 2.05 }]],
    { "max-steps": "60" },
  ),
  make(
    "Ill-conditioned valley",
    "The curvature is high across the valley and low along it. Gradient descent has not converged after 300 steps. Momentum builds up velocity along the valley. Newton's method uses the Hessian and needs one step.",
    "curve_regression", [-1.5, -0.6],
    [["GradientDescent", { learning_rate: 0.04 }], ["Momentum", { learning_rate: 0.04, momentum: 0.9 }], ["Newton"]],
    { pattern: "curve" },
  ),
  {
    ...make(
      "Local model of a step",
      "Every step minimizes a quadratic model that touches the surface at the current iterate. Gradient descent only uses the gradient, so its model is a round paraboloid and the learning rate sets its width. Newton's method uses the Hessian, so its model follows the valley. Press → for the next step. Then try a rate of 0.02: the step overshoots and the cost rises.",
      "himmelblau", [4.6, 0.6],
      [["GradientDescent", { learning_rate: 0.01 }], ["Newton"]],
      { "max-steps": "40" },
    ),
    bowl: true,
  },
  make(
    "Stuck in a local minimum",
    "The gradient only contains local information. Gradient descent and Newton's method stop in the first local minimum. Momentum passes through it and reaches the global one, but only from this start: the tab Starting points shows how often.",
    "styblinski_tang", [-2, 4.3],
    [["GradientDescent", { learning_rate: 0.02 }], ["Momentum", { learning_rate: 0.02, momentum: 0.9 }], ["Newton"]],
  ),
  {
    ...make(
      "256 starts, four minima",
      "Gradient descent from starts all over the surface. All four minima are equally deep. The colour shows which minimum a start converges to: close to a border, a small step decides.",
      "himmelblau", [0, 0],
      [["GradientDescent", { learning_rate: 0.005 }]],
    ),
    swarm: true,
  },
  make(
    "Escaping a saddle point",
    "At w0 = w1 = 0 the gradient is zero, but it is not a minimum. Next to it the gradient is tiny, so gradient descent makes hardly any progress for about 50 steps. RMSProp divides by the size of the gradient and escapes after 7.",
    "neuron", [0.02, -0.03],
    [["GradientDescent", { learning_rate: 0.1 }], ["RMSProp", { learning_rate: 0.05 }]],
    { pattern: "wave" },
  ),
  make(
    "Batch size 1, 16 and 200",
    "One row per step gives a noisy path, 16 rows a smoother one, all 200 rows a smooth one. But one row costs 200 times less to evaluate. The first two never converge exactly: they fluctuate around the minimum.",
    "linear_regression", [-3, -3],
    [
      ["StochasticGradientDescent", { learning_rate: 0.1, batch_size: 1, seed: 1 }],
      ["StochasticGradientDescent", { learning_rate: 0.1, batch_size: 16, seed: 1 }],
      ["GradientDescent", { learning_rate: 0.1 }],
    ],
  ),
  {
    ...make(
      "The cost of a single batch",
      "A single row is fitted equally well by a whole line of parameters, so its cost surface is a trough without a unique minimum. The step goes towards the bottom of this trough, wherever the true minimum is. Press → and the trough turns with the next row. With 25 rows the surface is already close to the full one. The rows of the current step are marked in the data.",
      "linear_regression", [-4, -3],
      [["StochasticGradientDescent", { learning_rate: 0.2, batch_size: 1, seed: 4 }], ["StochasticGradientDescent", { learning_rate: 0.2, batch_size: 25, seed: 4 }]],
      { "max-steps": "60" },
    ),
    batch: true,
  },
  make(
    "Rosenbrock valley",
    "The gradient soon points at the wall of the curved valley. Gradient descent has not converged after 1000 steps, momentum needs a few hundred, Newton's method a few.",
    "rosenbrock", [-0.75, 1.5],
    [["GradientDescent", { learning_rate: 0.005 }], ["Momentum", { learning_rate: 0.005, momentum: 0.9 }], ["Newton"]],
    { "max-steps": "1000" },
  ),
  make(
    "Loss surface of a small network",
    "A slice through the parameter space that contains the results of three trainings with different random initializations. The three minima are almost equally deep, with ridges between them. Which one is found depends on the start.",
    "network", [7.577, 5.449],
    [["GradientDescent", { learning_rate: 0.1 }], ["Momentum", { learning_rate: 0.1, momentum: 0.9 }], ["Adam", { learning_rate: 0.2 }]],
    { pattern: "own", "data-formula": "sin(2 x) + x / 2" },
  ),
];
