// A formula fitted to rows by Adam, step by step, as the backend of the lab does it: backend/algorithms/gradient.py. The gradient of each formula is
// written out. backend/tests/browser/test_live_formula.py compares every step with the backend.

const ONE = 0.9, TWO = 0.999, TINY = 1e-8, FAR = 1e12;

/** For every formula its weights, what it answers, and how the answer changes with each weight. */
export const FORMULAS = {
  sine: { names: ["a", "b"], answer: ([a, b], x) => a * Math.sin(b * x), pulls: ([a, b], x) => [Math.sin(b * x), a * x * Math.cos(b * x)], said: ["sin(b x)", "a x cos(b x)"] },
  shifted: { names: ["a", "b", "c"], answer: ([a, b, c], x) => a * Math.sin(b * x) + c, pulls: ([a, b], x) => [Math.sin(b * x), a * x * Math.cos(b * x), 1], said: ["sin(b x)", "a x cos(b x)", "1"] },
  line: { names: ["a", "b"], answer: ([a, b], x) => a * x + b, pulls: (_, x) => [x, 1], said: ["x", "1"] },
};

/** Half the mean of the squared errors. */
export const costOf = ({ answer }, weights, rows) => rows.reduce((sum, [x, y]) => sum + (answer(weights, x) - y) ** 2 / 2, 0) / rows.length;

/** The gradient of that cost. */
export function gradientOf({ answer, pulls, names }, weights, rows) {
  const sum = names.map(() => 0);
  for (const [x, y] of rows) { const off = answer(weights, x) - y, by = pulls(weights, x); for (let k = 0; k < sum.length; k++) sum[k] += off * by[k]; }
  return sum.map((v) => v / rows.length);
}

/** All steps of Adam from `start`: { path, cost, valid, slope, moments }. It ends where the cost gets out of hand. */
export function fit({ kind, rows, held = [], start, rate, steps }) {
  const formula = FORMULAS[kind], run = { path: [], cost: [], valid: [], slope: [], mean: [], size: [] };
  let w = [...start], m = w.map(() => 0), s = w.map(() => 0);
  for (let t = 0; t <= steps; t++) {
    const cost = costOf(formula, w, rows), g = gradientOf(formula, w, rows);
    if (!(cost < FAR)) break;
    run.path.push(w); run.cost.push(cost); run.slope.push(g);
    if (held.length) run.valid.push(costOf(formula, w, held));
    m = m.map((v, k) => ONE * v + (1 - ONE) * g[k]);
    s = s.map((v, k) => TWO * v + (1 - TWO) * g[k] ** 2);
    run.mean.push(m.map((v) => v / (1 - ONE ** (t + 1)))); run.size.push(s.map((v) => v / (1 - TWO ** (t + 1))));
    w = w.map((v, k) => v - (rate * run.mean[t][k]) / (Math.sqrt(run.size[t][k]) + TINY));
  }
  return run;
}
