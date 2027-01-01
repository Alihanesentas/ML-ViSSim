// What the playground can begin with: a name, what is to be seen, and the plan.
const SQUARED = "(p - y)^2 / 2";
const adam = (rate) => ({ algorithm: "Adam", settings: { learning_rate: rate } });
const plain = (algorithm, settings = {}) => ({ algorithm, settings });

// Only the equation and its range: the page makes the network and the conditions.
const solving = (text, ranges, steps, data = {}, neurons = 8) => ({
  law: { text, neurons, layers: 1 }, formula: "0", loss: SQUARED, steps, walkers: [plain("LBFGS", { memory: 20 })],
  data: { formula: "", columns: Object.entries(ranges).map(([name, [low, high]]) => ({ name, low, high })), rows: 150, noise: 0, ...data },
});

/** Different first weights, the same on every computer. */
const mixed = (names, by, far) => Object.fromEntries(names.map((name, k) => [name, Number(((((k * by) % 1) * 2 - 1) * far).toFixed(2))]));
const EIGHT = Array.from({ length: 8 }, (_, i) => [`v${i + 1}`, ...Array.from({ length: 10 }, (_, j) => `a${i + 1}_${j + 1}`), `b${i + 1}`]).flat();
const TEN = Array.from({ length: 10 }, (_, k) => ({ name: `x${k + 1}`, low: 0, high: 1 }));

export const EXAMPLES = [
  ["Friedman function, ten features", "y depends on x1 to x5 only (Friedman 1991). Dashed: the true function. x1 and x2 interact: drag x1 and the curve of x2 changes. The quadratic effect of x3 is learned last, after step 100. x6 to x10 should stay flat.", {
    formula: "h[i] = tanh(sum(j, 1, 10, a[i, j]*x[j]) + b[i])\nsum(i, 1, 8, v[i]*h[i]) + c", loss: SQUARED, l2: 0.003, weights: mixed([...EIGHT, "c"], 0.384, 2), walkers: [plain("LBFGS", { memory: 20 })], steps: 200,
    data: { formula: "10 sin(pi x1 x2) + 20 (x3 - 0.5)^2 + 10 x4 + 5 x5", columns: TEN, rows: 500, noise: 1 },
  }],
  ["Sine model, Adam and particle swarm", "One model, one cost, two algorithms on the same rows. From these initial weights Adam ends in a local minimum, and the swarm finds the sine. The third screen is a decision tree on the same rows, for comparison.", {
    formula: "a * sin(b * x)", loss: SQUARED, weights: { a: 1, b: 0.5 }, data: { formula: "2 sin(1.7 x)", features: 1, rows: 120, noise: 0.25 },
    walkers: [adam(0.05), plain("ParticleSwarm")], steps: 200, axes: ["a", "b"], show: "fit", screens: { row: ["training", { column: ["features", ["ready", { kind: "tree" }]] }], sizes: [3, 2] },
  }],
  ["Linear regression with three columns", "Four weights. L-BFGS converges in a few steps, Adam takes longer. The data was generated from 1 + 2 x1 − 3 x2 + 0.5 x3: compare this with the weights on the right.", {
    formula: "w0 + w1*x1 + w2*x2 + w3*x3", loss: SQUARED, weights: { w0: 0, w1: 0, w2: 0, w3: 0 },
    data: { formula: "1 + 2 x1 - 3 x2 + 0.5 x3", features: 3 }, walkers: [adam(0.1), plain("LBFGS")], steps: 200,
  }],
  ["Damped oscillation", "Four parameters: amplitude, damping, frequency and phase. The cost has local minima in the frequency. From c = 4 Adam ends in a local minimum, BFGS leaves it.", {
    formula: "a * exp(-b * x) * sin(c * x + d)", loss: SQUARED, weights: { a: 1, b: 0.1, c: 1.7, d: 0 }, axes: ["c", "d"],
    data: { formula: "2 exp(-0.3 x) sin(2 x + 0.5)", features: 1, noise: 0.3 }, walkers: [adam(0.05), plain("BFGS")], steps: 300, show: "fit",
  }],
  ["A neural network as a formula", "Three tanh neurons with ten weights. The first line defines a neuron, the last one sums them. Change the 3 above the ∑ for more neurons.", {
    formula: "h[i] = tanh(a[i]*x + b[i])\nsum(i, 1, 3, v[i]*h[i]) + c", loss: SQUARED,
    weights: { v1: 1, a1: 0.7, b1: 1, v2: -0.8, a2: 1.2, b2: -1, v3: 0.5, a3: -0.6, b3: 0.3, c: 0 },
    data: { formula: "sin(1.5 x)", features: 1, noise: 0.1 }, walkers: [adam(0.05), plain("LBFGS")], steps: 600, show: "fit",
  }],
  ["Logistic regression", "Two columns, y is 0 or 1, and the loss is the cross-entropy of p. A small L2 penalty keeps the weights from growing without limit.", {
    formula: "w0 + w1*x1 + w2*x2", loss: "softplus(p) - y*p + 0.01 * (w1^2 + w2^2)", weights: { w0: 0, w1: 0, w2: 0 }, axes: ["w1", "w2"],
    data: { formula: "max(0, sign(x1 + x2 - 0.5))", features: 2, noise: 0 }, walkers: [plain("GradientDescent", { learning_rate: 0.5 }), plain("Newton")], steps: 150, show: "map",
  }],
  ["Robust regression", "A tenth of the rows are outliers. The squared error would be dominated by them. The absolute error is hardly affected and finds the line.", {
    formula: "a + b*x", loss: "abs(p - y)", weights: { a: -1, b: -1 }, data: { formula: "1 + 2 x", features: 1, outliers: 0.1 }, walkers: [adam(0.1), plain("NelderMead")], steps: 200, show: "fit",
  }],
  ["Rosenbrock in four dimensions", "No data, only a cost function of the weights. The picture shows a 2D slice. A bad start leads to a second local minimum with a cost of 3.70.", {
    formula: "100*(b - a^2)^2 + (1 - a)^2 + 100*(c - b^2)^2 + (1 - b)^2 + 100*(d - c^2)^2 + (1 - c)^2", loss: "",
    weights: { a: -1, b: 1, c: -1, d: 1 }, walkers: [plain("BFGS"), plain("Newton"), plain("CMAES")], steps: 400,
  }],
  ["Fourier series", "A square wave as a sum of sines with k = 1 to 9 and one coefficient each. Change the 9 to 25: the fit improves, but the overshoot at the jump remains (Gibbs phenomenon).", {
    formula: "sum(k, 1, 9, b[k]*sin(k*x))", loss: SQUARED, weights: Object.fromEntries(Array.from({ length: 9 }, (_, k) => [`b${k + 1}`, 0])), data: { formula: "sign(x)", features: 1, noise: 0.05, reach: 3.1, rows: 400 },
    walkers: [adam(0.05), plain("LBFGS")], steps: 200, show: "fit",
  }],
  ["Solving an ODE with a polynomial", "No data. The cost requires dp/dx = −p everywhere and p(0) = 1, and the polynomial approximates the solution e⁻ˣ. Change the equation to solve another one.", {
    formula: "sum(k, 0, 6, a[k]*x^k)", loss: "(diff(p, x) + p)^2 + (p(0) - 1)^2", weights: Object.fromEntries(Array.from({ length: 7 }, (_, k) => [`a${k}`, 0])), data: { formula: "exp(-x)", features: 1, noise: 0, reach: 2 },
    walkers: [adam(0.05), plain("LBFGS")], steps: 300, show: "fit",
  }],
  ["Physics-informed loss, twelve rows", "Twelve noisy measurements of an exponential decay. The cost adds the residual of p' = −k p to the squared error, and k is trained with the network. The true k is 0.7. Lower the weight of the residual in Math, and the network overfits.", {
    formula: "sum(i, 1, 4, v[i]*tanh(a[i]*t + b[i])) + c", loss: "(p - y)^2 / 2 + 1 * (diff(p, t) + k*p)^2", weights: { ...mixed([1, 2, 3, 4].flatMap((i) => [`v${i}`, `a${i}`, `b${i}`]), 0.384, 1.5), c: 0, k: 0.1 },
    data: { formula: "2 exp(-0.7 t)", columns: [{ name: "t", low: 0, high: 5 }], rows: 12, noise: 0.1, seed: 2 }, walkers: [plain("LBFGS", { memory: 20 })], steps: 200, show: "fit", screens: { row: ["loss", { column: ["maths", "features"] }] },
  }],
  ["A network with two layers", "Two inputs, two layers of five neurons, 51 weights, in three lines. The map shows the prediction, the dots are the data. Where a dot has the colour of the background, the prediction is right.", {
    formula: "h[i] = tanh(sum(j, 1, 2, a[i, j]*x[j]) + b[i])\ng[k] = tanh(sum(i, 1, 5, w[k, i]*h[i]) + d[k])\nsum(k, 1, 5, v[k]*g[k]) + c", loss: SQUARED, data: { formula: "sin(x1) * cos(x2)", features: 2, noise: 0.05, rows: 400 },
    walkers: [adam(0.02), plain("LBFGS")], steps: 500, show: "map",
  }],
  ["Piecewise linear with a free breakpoint", "Two lines that meet at d, and d is trained too. Drag d in the list of weights to see how the cost depends on it.", {
    formula: "a + b*x + c*relu(x - d)", loss: SQUARED, weights: { a: 0, b: 0.5, c: 0.5, d: -1 }, data: { formula: "if(x < 0.5, 1 - x, 0.5 + 2 (x - 0.5))", features: 1, noise: 0.2 }, walkers: [adam(0.05), plain("LBFGS")], steps: 300, show: "fit",
  }],
  ["Custom model and custom optimizer", "Both are typed in: the model above and the update rule below. Edit either of them.", {
    formula: "a * x^2 + b * x + c", loss: SQUARED, weights: { a: -0.5, b: -1, c: 2 }, data: { formula: "0.5 x^2 - x + 1", features: 1, noise: 0.5 },
    walkers: [plain("OwnRule", { rule: "v = m v + g\nw = w - rate * v / (1 + t / 100)", m: 0.8, rate: 0.01 }), adam(0.05)], steps: 300, show: "fit",
  }],
  ["Damped spring", "The solution is not given. The network only gets the equation and the initial conditions. Everything below the first field is generated from this line and changes with it.", solving("u'' + 0.6u' + 4u = 0", { t: [0, 6] }, 800)],
  ["Parameter estimation", "The inverse problem: u = y ties the solution to noisy measurements, and the coefficients k and s are unknown. The data was generated with k = 0.6 and s = 4. The estimates are on the right.", solving("u'' + k u' + s u = 0\nk = 0.6\ns = 4\nu = y", { t: [0, 6] }, 800, { noise: 0.05 })],
  ["Lotka–Volterra", "Two coupled equations for prey u and predators v. Below the equations you can choose which one is shown.", solving("u' = u - u v\nv' = u v - v\nu(0) = 1.5\nv(0) = 0.5", { t: [0, 6] }, 1200)],
  ["Logistic growth", "Growth with a limit. Set the end of t to 5: the network gets stuck at u = 0, which also satisfies the equation. Then set Range to 5 pieces, and it converges to the correct solution.", solving("u' = 2u(1 - u)\nu(0) = 0.1", { t: [0, 3] }, 500, {}, 6)],
  ["Heat equation", "A rod that is warm in the middle and cold at both ends. x is the position, t the time. The maps show the PINN solution, a numerical reference, and the residual.", solving("u_t = 0.2 u_xx", { x: [0, 1], t: [0, 1] }, 600)],
  ["Wave equation", "A string is displaced in the middle and released. At t = 1 it has the same shape below the axis.", solving("u_tt = u_xx", { x: [0, 1], t: [0, 1] }, 700, {}, 10)],
  ["Burgers equation", "A simple model of a flow. High values move faster than low ones, and the viscosity keeps the front from breaking. With a lower viscosity than 0.1 the problem gets harder.", solving("u_t + u u_x = 0.1 u_xx", { x: [0, 1], t: [0, 1] }, 600, {}, 10)],
  ["Poisson equation", "A stationary problem: a membrane fixed at all four edges under a uniform load.", solving("u_xx + u_zz = -2", { x: [0, 1], z: [0, 1] }, 600, {}, 10)],
];
