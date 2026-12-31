// The smallest model that learns: a line through points, y = w0 + w1 x. Everything on the first page is worked out here.

/** Numbers by chance that are the same on every visit (Park and Miller). */
function chance(seed) {
  return () => { seed = (seed * 48271) % 2147483647; return seed / 2147483647; };
}

const next = chance(7);
/** Thirty points around y = 0.4 + 0.9 x. */
export const POINTS = Array.from({ length: 30 }, () => {
  const x = 3 * next(), noise = Math.sqrt(-2 * Math.log(next())) * Math.cos(2 * Math.PI * next());
  return [x, 0.4 + 0.9 * x + 0.28 * noise];
});

const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
export const costOf = ([w0, w1]) => mean(POINTS.map(([x, y]) => (w0 + w1 * x - y) ** 2));
const slopeOf = ([w0, w1]) => [mean(POINTS.map(([x, y]) => 2 * (w0 + w1 * x - y))), mean(POINTS.map(([x, y]) => 2 * (w0 + w1 * x - y) * x))];

/** The best pair of numbers, from the formula for least squares. */
export const BEST = (() => {
  const x = mean(POINTS.map((p) => p[0])), y = mean(POINTS.map((p) => p[1]));
  const w1 = mean(POINTS.map((p) => (p[0] - x) * (p[1] - y))) / mean(POINTS.map((p) => (p[0] - x) ** 2));
  return [y - w1 * x, w1];
})();

/** Each rule takes the slope and what it kept from the last step, and gives the change of both numbers. */
export const RULES = {
  descent: (rate) => (slope) => slope.map((g) => -rate * g),
  momentum: (rate, keep = 0.9) => (slope, kept) => { kept.v = slope.map((g, k) => keep * (kept.v?.[k] ?? 0) - rate * g); return kept.v; },
  adam: (rate, one = 0.9, two = 0.999) => (slope, kept, t) => {
    kept.m = slope.map((g, k) => one * (kept.m?.[k] ?? 0) + (1 - one) * g);
    kept.s = slope.map((g, k) => two * (kept.s?.[k] ?? 0) + (1 - two) * g * g);
    return kept.m.map((m, k) => (-rate * (m / (1 - one ** t))) / (Math.sqrt(kept.s[k] / (1 - two ** t)) + 1e-8));
  },
};

export function walk(rule, start, steps) {
  const run = { w0: [], w1: [], cost: [], slope0: [], slope1: [] }, kept = {};
  let w = start;
  for (let t = 0; t <= steps; t++) {
    const slope = slopeOf(w);
    [run.w0, run.w1, run.cost, run.slope0, run.slope1].forEach((list, k) => list.push([w[0], w[1], costOf(w), ...slope][k]));
    const change = rule(slope, kept, t + 1);
    w = w.map((value, k) => value + change[k]);
  }
  return run;
}

/** The cost of every pair of numbers in a square. */
export function gridOf(range0, range1, side = 90) {
  const axis = ([from, to]) => Array.from({ length: side }, (_, k) => from + ((to - from) * k) / (side - 1));
  const w0 = axis(range0), w1 = axis(range1);
  return { w0, w1, cost: w1.map((b) => w0.map((a) => costOf([a, b]))) };
}
