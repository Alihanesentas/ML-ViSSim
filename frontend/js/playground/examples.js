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
  ["Ten features, five of them useless", "y comes from x1 to x5 alone (Friedman 1991). Every feature has a small chart, and the dashed line is the truth. Drag x1 and see x2 change with it: they only work together. x3 is the last one the network understands: watch it bend after step 100. x6 to x10 should stay flat.", {
    formula: "h[i] = tanh(sum(j, 1, 10, a[i, j]*x[j]) + b[i])\nsum(i, 1, 8, v[i]*h[i]) + c", loss: SQUARED, l2: 0.003, weights: mixed([...EIGHT, "c"], 0.384, 2), walkers: [plain("LBFGS", { memory: 20 })], steps: 200,
    data: { formula: "10 sin(pi x1 x2) + 20 (x3 - 0.5)^2 + 10 x4 + 5 x5", columns: TEN, rows: 500, noise: 1 },
  }],
  ["Three columns at once", "A plane through three columns needs four weights. L-BFGS is there in a few steps, Adam takes its time. The rule that made the data was 1 + 2 x1 − 3 x2 + 0.5 x3: compare it with the numbers on the right.", {
    formula: "w0 + w1*x1 + w2*x2 + w3*x3", loss: SQUARED, weights: { w0: 0, w1: 0, w2: 0, w3: 0 },
    data: { formula: "1 + 2 x1 - 3 x2 + 0.5 x3", features: 3 }, walkers: [adam(0.1), plain("LBFGS")], steps: 200,
  }],
  ["A wave that dies away", "Four weights with a meaning: height, damping, speed and shift. Seen from here the ground has waves of its own, and a wrong speed can end in another valley. Begin with c = 4: Adam stays in the wrong one, BFGS leaps out of it.", {
    formula: "a * exp(-b * x) * sin(c * x + d)", loss: SQUARED, weights: { a: 1, b: 0.1, c: 1.7, d: 0 }, axes: ["c", "d"],
    data: { formula: "2 exp(-0.3 x) sin(2 x + 0.5)", features: 1, noise: 0.3 }, walkers: [adam(0.05), plain("BFGS")], steps: 300, show: "fit",
  }],
  ["A neural network by hand", "Three neurons with tanh and ten weights. The first line says what a neuron is, and the last one adds them up. Nothing is hidden in a library. Change the 3 above the ∑ and it has more of them.", {
    formula: "h[i] = tanh(a[i]*x + b[i])\nsum(i, 1, 3, v[i]*h[i]) + c", loss: SQUARED,
    weights: { v1: 1, a1: 0.7, b1: 1, v2: -0.8, a2: 1.2, b2: -1, v3: 0.5, a3: -0.6, b3: 0.3, c: 0 },
    data: { formula: "sin(1.5 x)", features: 1, noise: 0.1 }, walkers: [adam(0.05), plain("LBFGS")], steps: 600, show: "fit",
  }],
  ["Two classes, two columns", "Logistic regression as it stands in the book. y is 0 or 1, and the cost is the log loss of p. A part for the size of the weights keeps them from growing for ever.", {
    formula: "w0 + w1*x1 + w2*x2", loss: "softplus(p) - y*p + 0.01 * (w1^2 + w2^2)", weights: { w0: 0, w1: 0, w2: 0 }, axes: ["w1", "w2"],
    data: { formula: "max(0, sign(x1 + x2 - 0.5))", features: 2, noise: 0 }, walkers: [plain("GradientDescent", { learning_rate: 0.5 }), plain("Newton")], steps: 150, show: "map",
  }],
  ["Outliers and the median", "A tenth of the rows is far off. The squared error would run after them. The absolute error does not care how far they are, and finds the line all the same.", {
    formula: "a + b*x", loss: "abs(p - y)", weights: { a: -1, b: -1 }, data: { formula: "1 + 2 x", features: 1, outliers: 0.1 }, walkers: [adam(0.1), plain("NelderMead")], steps: 200, show: "fit",
  }],
  ["No data, four numbers", "A cost of the weights alone: the bent valley of Rosenbrock, in four directions instead of two. The picture is a cut through it. A bad start leads into a second valley, where the cost is 3.70.", {
    formula: "100*(b - a^2)^2 + (1 - a)^2 + 100*(c - b^2)^2 + (1 - b)^2 + 100*(d - c^2)^2 + (1 - c)^2", loss: "",
    weights: { a: -1, b: 1, c: -1, d: 1 }, walkers: [plain("BFGS"), plain("Newton"), plain("CMAES")], steps: 400,
  }],
  ["A Fourier series", "A square wave put together from sines: the sum counts from 1 to 9, and every term has its own weight. Change the 9 to 25 and see how close it gets, and that the overshoot at the jump never goes away.", {
    formula: "sum(k, 1, 9, b[k]*sin(k*x))", loss: SQUARED, weights: Object.fromEntries(Array.from({ length: 9 }, (_, k) => [`b${k + 1}`, 0])), data: { formula: "sign(x)", features: 1, noise: 0.05, reach: 3.1, rows: 400 },
    walkers: [adam(0.05), plain("LBFGS")], steps: 200, show: "fit",
  }],
  ["A differential equation", "No data is learned here. The cost asks that the slope of p is −p everywhere and that p(0) is 1, and the polynomial finds the answer by itself: e to the power of −x. Change the equation and it solves another one.", {
    formula: "sum(k, 0, 6, a[k]*x^k)", loss: "(diff(p, x) + p)^2 + (p(0) - 1)^2", weights: Object.fromEntries(Array.from({ length: 7 }, (_, k) => [`a${k}`, 0])), data: { formula: "exp(-x)", features: 1, noise: 0, reach: 2 },
    walkers: [adam(0.05), plain("LBFGS")], steps: 300, show: "fit",
  }],
  ["Few rows and a law in one cost", "Twelve rows with noise, and a law that is known: what is there falls in proportion to itself. Both stand in one cost, and k, how fast it falls, is learned with them. The true k is 0.7. Give the law less weight in the Math of the Loss screen, and the network runs after the noise again.", {
    formula: "sum(i, 1, 4, v[i]*tanh(a[i]*t + b[i])) + c", loss: "(p - y)^2 / 2 + 1 * (diff(p, t) + k*p)^2", weights: { ...mixed([1, 2, 3, 4].flatMap((i) => [`v${i}`, `a${i}`, `b${i}`]), 0.384, 1.5), c: 0, k: 0.1 },
    data: { formula: "2 exp(-0.7 t)", columns: [{ name: "t", low: 0, high: 5 }], rows: 12, noise: 0.1, seed: 2 }, walkers: [plain("LBFGS", { memory: 20 })], steps: 200, show: "fit", screens: [["loss", 3, 2], ["maths", 3, 1], ["features", 3, 1]],
  }],
  ["A network with two layers", "Two columns, two layers of five neurons, and 51 weights, in three lines. The map shows what it says everywhere, and the dots are the data. Where they have the same colour as the ground, it is right.", {
    formula: "h[i] = tanh(sum(j, 1, 2, a[i, j]*x[j]) + b[i])\ng[k] = tanh(sum(i, 1, 5, w[k, i]*h[i]) + d[k])\nsum(k, 1, 5, v[k]*g[k]) + c", loss: SQUARED, data: { formula: "sin(x1) * cos(x2)", features: 2, noise: 0.05, rows: 400 },
    walkers: [adam(0.02), plain("LBFGS")], steps: 500, show: "map",
  }],
  ["A bend at the right place", "Two straight lines that meet at d, and d is learned as well. Drag d in the list of weights and watch the bend move, and its cost with it.", {
    formula: "a + b*x + c*relu(x - d)", loss: SQUARED, weights: { a: 0, b: 0.5, c: 0.5, d: -1 }, data: { formula: "if(x < 0.5, 1 - x, 0.5 + 2 (x - 0.5))", features: 1, noise: 0.2 }, walkers: [adam(0.05), plain("LBFGS")], steps: 300, show: "fit",
  }],
  ["Your algorithm on your model", "Both are typed in: the model above, and the rule for its steps below. Change a line of either and see what comes of it.", {
    formula: "a * x^2 + b * x + c", loss: SQUARED, weights: { a: -0.5, b: -1, c: 2 }, data: { formula: "0.5 x^2 - x + 1", features: 1, noise: 0.5 },
    walkers: [plain("OwnRule", { rule: "v = m v + g\nw = w - rate * v / (1 + t / 100)", m: 0.8, rate: 0.01 }), adam(0.05)], steps: 300, show: "fit",
  }],
  ["A spring that comes to rest", "Nobody gives the network the curve. It only knows the law of the spring, where it begins and that it stands still there. Everything below the first field was made from that one line: write another equation, and it is made again.", solving("u'' + 0.6u' + 4u = 0", { t: [0, 6] }, 800)],
  ["Find the friction from measurements", "The other way round: u = y holds the solution to noisy measurements, and the numbers k and s of the law are looked for. The measurements were made with k = 0.6 and s = 4. What the network finds is on the right.", solving("u'' + k u' + s u = 0\nk = 0.6\ns = 4\nu = y", { t: [0, 6] }, 800, { noise: 0.05 })],
  ["Hunters and their prey", "Two equations with two unknown functions. The prey u grows by itself and is eaten by v, which starves without it. Choose under the equations which of them is shown.", solving("u' = u - u v\nv' = u v - v\nu(0) = 1.5\nv(0) = 0.5", { t: [0, 6] }, 1200)],
  ["Growth to a limit", "The more there are, the faster they grow, until there is no room. Let t end at 5: the network gets stuck at 0, which fulfils the law as well. Then choose Range: in 5 pieces, and it finds the way.", solving("u' = 2u(1 - u)\nu(0) = 0.1", { t: [0, 3] }, 500, {}, 6)],
  ["Heat in a rod", "A rod is warm in the middle and cold at both ends, and the heat flows away. x is the place and t the time. The maps show what the network found, the solution of a classical method, and where the law does not hold yet.", solving("u_t = 0.2 u_xx", { x: [0, 1], t: [0, 1] }, 600)],
  ["A string that swings", "The wave equation: a string is pulled up in the middle and let go. After the time 1 it hangs just as far below.", solving("u_tt = u_xx", { x: [0, 1], t: [0, 1] }, 700, {}, 10)],
  ["A wave that becomes steep", "The equation of Burgers, a small model of a flow. High places move faster than low ones, and the friction keeps the front from breaking. Make the friction 0.1 smaller, and it gets harder.", solving("u_t + u u_x = 0.1 u_xx", { x: [0, 1], t: [0, 1] }, 600, {}, 10)],
  ["A membrane under a load", "The equation of Poisson, without any time: a sheet is held at all four edges and pushed everywhere with the same force.", solving("u_xx + u_zz = -2", { x: [0, 1], z: [0, 1] }, 600, {}, 10)],
];
