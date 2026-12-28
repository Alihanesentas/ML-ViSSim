// What the playground can begin with: a name, what is to be seen, and the plan.
const SQUARED = "(p - y)^2 / 2";
const adam = (rate) => ({ algorithm: "Adam", settings: { learning_rate: rate } });
const plain = (algorithm, settings = {}) => ({ algorithm, settings });

// An equation and how much it counts, a column with its range, and a layer that sees the columns.
const law = (text, weight = 1) => ({ text, weight });
const span = (name, low, high) => ({ name, low, high });
const network = (size, ...names) => `h[i] = tanh(${names.map((name, k) => `${"ad"[k]}[i]*${name}`).join(" + ")} + b[i])\nsum(i, 1, ${size}, v[i]*h[i]) + c`;

export const EXAMPLES = [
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
  ["A spring that comes to rest", "Nobody gives the network the curve. It only knows the law of the spring, where it begins and that it stands still there, and it finds the movement by itself. The yellow line is the known solution, for you to compare.", {
    loss: SQUARED, formula: network(8, "t"), equations: [law("diff(diff(p, t), t) + 0.6*diff(p, t) + 4*p = 0"), law("at(p, t, 0) = 1", 10), law("at(diff(p, t), t, 0) = 0", 10)],
    data: { formula: "exp(-0.3 t)*(cos(1.9774 t) + 0.3/1.9774*sin(1.9774 t))", columns: [span("t", 0, 6)], rows: 150, noise: 0 }, walkers: [plain("LBFGS", { memory: 20 })], steps: 800, show: "fit",
  }],
  ["Find the friction from measurements", "The other way round. Here are noisy measurements of a spring, and nobody knows its friction k and its stiffness s. Both are weights like all others, and the law of the spring has to hold. The rule that made the data used k = 0.6 and s = 4: look for them on the right.", {
    loss: SQUARED, formula: network(8, "t"), equations: [law("diff(diff(p, t), t) + k*diff(p, t) + s*p = 0"), law("p = y", 20)],
    data: { formula: "exp(-0.3 t)*(cos(1.9774 t) + 0.3/1.9774*sin(1.9774 t))", columns: [span("t", 0, 6)], rows: 150, noise: 0.05 }, walkers: [plain("LBFGS", { memory: 20 })], steps: 800, show: "fit",
  }],
  ["Growth to a limit", "The more there are, the faster they grow, until there is no room. The model begins with 0.1 + t · …, so that it is 0.1 at the beginning whatever the weights are. Let t end at 4 instead of 3: it can get stuck at 0, which fulfils the law as well.", {
    loss: SQUARED, formula: "h[i] = tanh(a[i]*t + b[i])\n0.1 + t*(sum(i, 1, 5, v[i]*h[i]) + c)", equations: [law("diff(p, t) = 2*p*(1 - p)")],
    data: { formula: "1/(1 + 9*exp(-2t))", columns: [span("t", 0, 3)], rows: 100, noise: 0 }, walkers: [plain("LBFGS"), adam(0.02)], steps: 300, show: "fit",
  }],
  ["Heat in a rod", "A rod is warm in the middle and cold at both ends, and the heat flows away. x is the place and t the time. The maps show what the network found, the known solution, and what lies between them.", {
    loss: SQUARED, formula: network(8, "x", "t"), equations: [law("diff(p, t) = 0.2*diff(diff(p, x), x)"), law("at(p, t, 0) = sin(pi*x)", 10), law("at(p, x, 0) = 0", 10), law("at(p, x, 1) = 0", 10)],
    data: { formula: "exp(-0.2*pi^2*t)*sin(pi*x)", columns: [span("x", 0, 1), span("t", 0, 1)], noise: 0 }, walkers: [plain("LBFGS", { memory: 20 })], steps: 500, show: "map",
  }],
  ["A string that swings", "The wave equation: a string is pulled up in the middle and let go. After the time 1 it hangs just as far below.", {
    loss: SQUARED, formula: network(10, "x", "t"), equations: [law("diff(diff(p, t), t) = diff(diff(p, x), x)"), law("at(p, t, 0) = sin(pi*x)", 20), law("at(diff(p, t), t, 0) = 0", 5), law("at(p, x, 0) = 0", 20), law("at(p, x, 1) = 0", 20)],
    data: { formula: "sin(pi*x)*cos(pi*t)", columns: [span("x", 0, 1), span("t", 0, 1)], noise: 0 }, walkers: [plain("LBFGS", { memory: 20 })], steps: 700, show: "map",
  }],
  ["A shock that moves", "The equation of Burgers, a small model of a flow. High places move faster than low ones, and the friction keeps the front from breaking. This front has the shape of a tanh, so a network of tanh can meet it exactly.", {
    loss: SQUARED, formula: network(6, "x", "t"), equations: [law("diff(p, t) + p*diff(p, x) = 0.1*diff(diff(p, x), x)"), law("at(p, t, 0) = 1/(1 + exp(5x))", 10), law("at(p, x, -2) = 1/(1 + exp(5(-2 - t/2)))", 10), law("at(p, x, 2) = 1/(1 + exp(5(2 - t/2)))", 10)],
    data: { formula: "1/(1 + exp(5(x - t/2)))", columns: [span("x", -2, 2), span("t", 0, 2)], noise: 0 }, walkers: [plain("LBFGS", { memory: 20 })], steps: 500, show: "map",
  }],
  ["A membrane under a load", "The equation of Poisson, without any time: a sheet is held at all four edges and pushed in the middle. Take away some neurons and see what the difference becomes.", {
    loss: SQUARED, formula: network(10, "x", "z"), equations: [law("diff(diff(p, x), x) + diff(diff(p, z), z) = -2*pi^2*sin(pi*x)*sin(pi*z)"), law("at(p, x, 0) = 0", 50), law("at(p, x, 1) = 0", 50), law("at(p, z, 0) = 0", 50), law("at(p, z, 1) = 0", 50)],
    data: { formula: "sin(pi*x)*sin(pi*z)", columns: [span("x", 0, 1), span("z", 0, 1)], noise: 0 }, walkers: [plain("LBFGS", { memory: 20 })], steps: 700, show: "map",
  }],
];
