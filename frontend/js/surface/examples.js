// Settings that show one thing each. They have the same form as the settings in the address.
// The browser tests check that every example still shows what its text says.

const DATA = { pattern: "line", samples: "200", noise: "0.3", outliers: "0", seed: "1", "max-steps": "300" };
const make = (label, text, model, start, walkers, fields = {}) => ({
  label, text,
  kept: {
    fields: { ...DATA, ...fields }, model, start,
    walkers: walkers.map(([algorithm, settings = {}], i) => ({ color: `--run-${i + 1}`, algorithm, settings, touched: true })),
  },
});

export const EXAMPLES = [
  make(
    "How long should a step be?",
    "Three learning rates on the same bowl. 0.1 walks straight down. 1.8 jumps across the valley with every step and still arrives. 2.05 lands a little higher each time: above 2, no walk on this surface arrives.",
    "linear_regression", [-4, -3],
    [["GradientDescent", { learning_rate: 0.1 }], ["GradientDescent", { learning_rate: 1.8 }], ["GradientDescent", { learning_rate: 2.05 }]],
    { "max-steps": "60" },
  ),
  make(
    "A long, narrow valley",
    "Down the walls is easy, along the floor is slow. Gradient descent is still on its way after 300 steps. Momentum gathers speed along the floor. Newton's method knows the curvature and needs one step.",
    "curve_regression", [-1.5, -0.6],
    [["GradientDescent", { learning_rate: 0.04 }], ["Momentum", { learning_rate: 0.04, momentum: 0.9 }], ["Newton"]],
    { pattern: "curve" },
  ),
  {
    ...make(
      "What a step believes",
      "Every step takes the ground for a bowl that touches it under the ball, and goes to its bottom. Gradient descent only knows the slope: its bowl is round, and the learning rate is its width. Newton's method measures how the ground bends, so its bowl fits the valley. Press → for the next step. Then try a rate of 0.02: the ball lands on the other side, higher than before.",
      "himmelblau", [4.6, 0.6],
      [["GradientDescent", { learning_rate: 0.01 }], ["Newton"]],
      { "max-steps": "40" },
    ),
    bowl: true,
  },
  make(
    "Stuck in the wrong valley",
    "The slope only knows the way down from here. Gradient descent and Newton's method stop in the first valley they meet. Momentum rolls through it into the lowest one, but only because of this start: open Starts to see how often.",
    "styblinski_tang", [-2, 4.3],
    [["GradientDescent", { learning_rate: 0.02 }], ["Momentum", { learning_rate: 0.02, momentum: 0.9 }], ["Newton"]],
  ),
  {
    ...make(
      "256 balls, four valleys",
      "Balls start all over the surface and roll down together. All four valleys are equally deep. The colours at the start already show which valley catches which part: next to a border, a small step decides.",
      "himmelblau", [0, 0],
      [["GradientDescent", { learning_rate: 0.005 }]],
    ),
    swarm: true,
  },
  make(
    "Leaving a saddle",
    "At w0 = w1 = 0 the ground is flat, but no valley. Next to it the slope is tiny, so gradient descent hardly gets lower for about 50 steps. RMSProp divides by the size of the slope and is on its way after 7.",
    "neuron", [0.02, -0.03],
    [["GradientDescent", { learning_rate: 0.1 }], ["RMSProp", { learning_rate: 0.05 }]],
    { pattern: "wave" },
  ),
  make(
    "Learning from a few rows",
    "One row per step gives a wild path, 16 rows a calmer one, all 200 a smooth one. But one row costs 200 times less to read. The first two never come to rest: they go on trembling around the lowest point.",
    "linear_regression", [-3, -3],
    [
      ["StochasticGradientDescent", { learning_rate: 0.1, batch_size: 1, seed: 1 }],
      ["StochasticGradientDescent", { learning_rate: 0.1, batch_size: 16, seed: 1 }],
      ["GradientDescent", { learning_rate: 0.1 }],
    ],
  ),
  {
    ...make(
      "What one row knows",
      "One row fits a whole line of answers equally well, so the ground it shows is a trough and not a bowl. A step goes towards the floor of that trough, wherever the lowest point may be. Press → and other rows come: the trough turns. The ground of 25 rows already hangs close to the real one. The rows of the step are marked in the data.",
      "linear_regression", [-4, -3],
      [["StochasticGradientDescent", { learning_rate: 0.2, batch_size: 1, seed: 4 }], ["StochasticGradientDescent", { learning_rate: 0.2, batch_size: 25, seed: 4 }]],
      { "max-steps": "60" },
    ),
    batch: true,
  },
  make(
    "A bent valley",
    "Every step down the slope soon points at the wall of the bend. Gradient descent has not arrived after 1000 steps, momentum arrives after some hundred, Newton's method after a few.",
    "rosenbrock", [-0.75, 1.5],
    [["GradientDescent", { learning_rate: 0.005 }], ["Momentum", { learning_rate: 0.005, momentum: 0.9 }], ["Newton"]],
    { "max-steps": "1000" },
  ),
  make(
    "One network, trained three times",
    "Three trainings of the same small network began at different random numbers. The surface goes through all three results: valleys almost equally deep, with ridges between them. Which one a walk finds depends on where it starts.",
    "network", [7.577, 5.449],
    [["GradientDescent", { learning_rate: 0.1 }], ["Momentum", { learning_rate: 0.1, momentum: 0.9 }], ["Adam", { learning_rate: 0.2 }]],
    { pattern: "own", "data-formula": "sin(2 x) + x / 2" },
  ),
];
