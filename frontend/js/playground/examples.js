// What the playground can begin with: a name, what is to be seen, and the plan.
const SQUARED = "(p - y)^2 / 2";
const adam = (rate) => ({ algorithm: "Adam", settings: { learning_rate: rate } });
const plain = (algorithm, settings = {}) => ({ algorithm, settings });

export const EXAMPLES = [
  ["Three columns at once", "A plane through three columns needs four weights. L-BFGS is there in a few steps, Adam takes its time. The rule that made the data was 1 + 2 x1 − 3 x2 + 0.5 x3: compare it with the numbers on the right.", {
    formula: "w0 + w1*x1 + w2*x2 + w3*x3", loss: SQUARED, weights: { w0: 0, w1: 0, w2: 0, w3: 0 },
    data: { formula: "1 + 2 x1 - 3 x2 + 0.5 x3", features: 3 }, walkers: [adam(0.1), plain("LBFGS")], steps: 200,
  }],
  ["A wave that dies away", "Four weights with a meaning: height, damping, speed and shift. Seen from here the ground has waves of its own, and a wrong speed can end in another valley. Begin with c = 4: Adam stays in the wrong one, BFGS leaps out of it.", {
    formula: "a * exp(-b * x) * sin(c * x + d)", loss: SQUARED, weights: { a: 1, b: 0.1, c: 1.7, d: 0 }, axes: ["c", "d"],
    data: { formula: "2 exp(-0.3 x) sin(2 x + 0.5)", features: 1, noise: 0.3 }, walkers: [adam(0.05), plain("BFGS")], steps: 300, show: "fit",
  }],
  ["A neural network by hand", "Three neurons with tanh, written out: ten weights. Nothing is hidden in a library. Watch the curve bend into the sine, and open “Weights by step”.", {
    formula: "v1 * tanh(a1*x + b1) + v2 * tanh(a2*x + b2) + v3 * tanh(a3*x + b3) + c", loss: SQUARED,
    weights: { v1: 1, a1: 0.7, b1: 1, v2: -0.8, a2: 1.2, b2: -1, v3: 0.5, a3: -0.6, b3: 0.3, c: 0 },
    data: { formula: "sin(1.5 x)", features: 1, noise: 0.1 }, walkers: [adam(0.05), plain("LBFGS")], steps: 600, show: "fit",
  }],
  ["Two classes, two columns", "Logistic regression as it stands in the book. y is 0 or 1, and the cost is the log loss of p. A part for the size of the weights keeps them from growing for ever.", {
    formula: "w0 + w1*x1 + w2*x2", loss: "softplus(p) - y*p + 0.01 * (w1^2 + w2^2)", weights: { w0: 0, w1: 0, w2: 0 }, axes: ["w1", "w2"],
    data: { formula: "max(0, sign(x1 + x2 - 0.5))", features: 2, noise: 0 }, walkers: [plain("GradientDescent", { learning_rate: 0.5 }), plain("Newton")], steps: 150,
  }],
  ["Outliers and the median", "A tenth of the rows is far off. The squared error would run after them. The absolute error does not care how far they are, and finds the line all the same.", {
    formula: "a + b*x", loss: "abs(p - y)", weights: { a: -1, b: -1 }, data: { formula: "1 + 2 x", features: 1, outliers: 0.1 }, walkers: [adam(0.1), plain("NelderMead")], steps: 200, show: "fit",
  }],
  ["No data, four numbers", "A cost of the weights alone: the bent valley of Rosenbrock, in four directions instead of two. The picture is a cut through it. A bad start leads into a second valley, where the cost is 3.70.", {
    formula: "100*(b - a^2)^2 + (1 - a)^2 + 100*(c - b^2)^2 + (1 - b)^2 + 100*(d - c^2)^2 + (1 - c)^2", loss: SQUARED,
    weights: { a: -1, b: 1, c: -1, d: 1 }, walkers: [plain("BFGS"), plain("Newton"), plain("CMAES")], steps: 400,
  }],
  ["Your algorithm on your model", "Both are typed in: the model above, and the rule for its steps below. Change a line of either and see what comes of it.", {
    formula: "a * x^2 + b * x + c", loss: SQUARED, weights: { a: -0.5, b: -1, c: 2 }, data: { formula: "0.5 x^2 - x + 1", features: 1, noise: 0.5 },
    walkers: [plain("OwnRule", { rule: "v = m v + g\nw = w - rate * v / (1 + t / 100)", m: 0.8, rate: 0.01 }), adam(0.05)], steps: 300, show: "fit",
  }],
];
