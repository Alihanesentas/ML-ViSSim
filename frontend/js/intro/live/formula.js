// A formula fitted to rows by Adam, step by step, as the backend of the lab does it: backend/algorithms/gradient.py. The gradient of each formula is
// written out. backend/tests/browser/test_live_formula.py compares every step with the backend.

const ONE = 0.9, TWO = 0.999, TINY = 1e-8, FAR = 1e12;

/** For every formula its weights, what it answers, and how the answer changes with each weight. */
export const FORMULAS = {
  sine: { names: ["a", "b"], answer: ([a, b], x) => a * Math.sin(b * x), pulls: ([a, b], x) => [Math.sin(b * x), a * x * Math.cos(b * x)], said: ["sin(b x)", "a x cos(b x)"] },
  shifted: { names: ["a", "b", "c"], answer: ([a, b, c], x) => a * Math.sin(b * x) + c, pulls: ([a, b], x) => [Math.sin(b * x), a * x * Math.cos(b * x), 1], said: ["sin(b x)", "a x cos(b x)", "1"] },
  line: { names: ["a", "b"], answer: ([a, b], x) => a * x + b, pulls: (_, x) => [x, 1], said: ["x", "1"] },
};

/** What an error costs, and how that cost changes with it. */
export const LOSSES = {
  squared: { of: (off) => (off * off) / 2, pull: (off) => off },
  absolute: { of: Math.abs, pull: Math.sign },
};

/** The mean of what the errors cost. */
export const costOf = ({ answer }, weights, rows, { of } = LOSSES.squared) => rows.reduce((sum, [x, y]) => sum + of(answer(weights, x) - y), 0) / rows.length;

/** The gradient of that cost. */
export function gradientOf({ answer, pulls, names }, weights, rows, { pull } = LOSSES.squared) {
  const sum = names.map(() => 0);
  for (const [x, y] of rows) { const off = pull(answer(weights, x) - y), by = pulls(weights, x); for (let k = 0; k < sum.length; k++) sum[k] += off * by[k]; }
  return sum.map((v) => v / rows.length);
}

/** All steps of Adam from `start`: { path, cost, valid, slope, mean, size }. It ends where the cost gets out of hand. */
export function fit({ kind, rows, held = [], start, rate, steps, loss = "squared" }) {
  const formula = FORMULAS[kind], paid = LOSSES[loss], run = { path: [], cost: [], valid: [], slope: [], mean: [], size: [] };
  let w = [...start], m = w.map(() => 0), s = w.map(() => 0);
  for (let t = 0; t <= steps; t++) {
    const cost = costOf(formula, w, rows, paid), g = gradientOf(formula, w, rows, paid);
    if (!(cost < FAR)) break;
    run.path.push(w); run.cost.push(cost); run.slope.push(g);
    if (held.length) run.valid.push(costOf(formula, w, held, paid));
    m = m.map((v, k) => ONE * v + (1 - ONE) * g[k]);
    s = s.map((v, k) => TWO * v + (1 - TWO) * g[k] ** 2);
    run.mean.push(m.map((v) => v / (1 - ONE ** (t + 1)))); run.size.push(s.map((v) => v / (1 - TWO ** (t + 1))));
    w = w.map((v, k) => v - (rate * run.mean[t][k]) / (Math.sqrt(run.size[t][k]) + TINY));
  }
  return run;
}
