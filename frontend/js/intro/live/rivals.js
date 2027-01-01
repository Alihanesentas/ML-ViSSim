// The comparison of the introduction, calculated in the page: every model learns on all folds but one and is measured on that one. The rules are
// those of backend/services/playground (fair_test.py and ready_models.py). None of these models needs chance, so the numbers are the same too.

export const truth = (x) => 2 * Math.sin(1.7 * x);
export const NOISE = 0.25; // of the recorded rows
const RIDGE = 1e-3; // of the polynomial in ready_models.py
const MISTAKES = 0.05; // how sure the interval is, as in fair_test.py

const mean = (list) => { let sum = 0; for (const v of list) sum += v; return sum / list.length; };
const spreadOf = (list) => { const middle = mean(list); let sum = 0; for (const v of list) sum += (v - middle) ** 2; return [middle, Math.sqrt(sum / list.length) || 1]; };

/** Which fold holds every row back. order: the rows as the backend has shuffled them. */
export function partsOf(order, folds) {
  const part = new Uint8Array(order.length);
  order.forEach((row, n) => { part[row] = n % folds; });
  return part;
}

// ---- The models. Each learns from two lists and gives back what it says at a place.

/** a sin(b x), the lowest squared cost: the best of many b with the a that belongs to it, then Gauss–Newton steps with the damping of Levenberg and Marquardt. */
export function sine(x, y) {
  const count = x.length, cost = (a, b) => { let sum = 0; for (let k = 0; k < count; k++) sum += (a * Math.sin(b * x[k]) - y[k]) ** 2; return sum; };
  let a = 0, b = 0.5, least = Infinity;
  for (let tried = 0.1; tried <= 4; tried += 0.1) {
    let up = 0, down = 1e-12, all = 0;
    for (let k = 0; k < count; k++) { const s = Math.sin(tried * x[k]); up += s * y[k]; down += s * s; all += y[k] * y[k]; }
    if (all - (up * up) / down < least) [least, a, b] = [all - (up * up) / down, up / down, tried];
  }
  least = cost(a, b);
  for (let step = 0, damp = 1e-3; step < 60 && damp < 1e9; step++) {
    let aa = 0, ab = 0, bb = 0, ga = 0, gb = 0;
    for (let k = 0; k < count; k++) {
      const s = Math.sin(b * x[k]), c = a * x[k] * Math.cos(b * x[k]), off = a * s - y[k];
      aa += s * s; ab += s * c; bb += c * c; ga += s * off; gb += c * off;
    }
    const p = aa * (1 + damp) + 1e-12, q = bb * (1 + damp) + 1e-12, whole = p * q - ab * ab, toA = (ab * gb - q * ga) / whole, toB = (ab * ga - p * gb) / whole, next = cost(a + toA, b + toB);
    if (!(next < least)) { damp *= 10; continue; }
    const small = Math.abs(toA) + Math.abs(toB) < 1e-10;
    [a, b, least, damp] = [a + toA, b + toB, next, damp / 10];
    if (small) break;
  }
  return Object.assign((at) => a * Math.sin(b * at), { weights: [a, b] });
}

/** The powers of x up to a degree, each with the mean 0 and the spread 1 over the rows to learn from, with a small ridge. */
export function polynomial(x, y, degree) {
  const count = x.length, [middle, wide] = spreadOf(x), [shift, size] = spreadOf(y), table = [], scales = [];
  for (let d = 1; d <= degree; d++) {
    const column = Float64Array.from(x, (v) => ((v - middle) / wide) ** d), [m, s] = spreadOf(column);
    scales.push([m, s]);
    table.push(column.map((v) => (v - m) / s));
  }
  // (XᵀX + αI) w = Xᵀy, solved by Cholesky
  const low = table.map(() => new Float64Array(degree)), w = new Float64Array(degree);
  for (let i = 0; i < degree; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = i === j ? RIDGE : 0;
      for (let k = 0; k < count; k++) sum += table[i][k] * table[j][k];
      for (let k = 0; k < j; k++) sum -= low[i][k] * low[j][k];
      low[i][j] = i === j ? Math.sqrt(Math.max(sum, 1e-14)) : sum / low[j][j];
    }
    let sum = 0;
    for (let k = 0; k < count; k++) sum += (table[i][k] * (y[k] - shift)) / size;
    for (let k = 0; k < i; k++) sum -= low[i][k] * w[k];
    w[i] = sum / low[i][i];
  }
  for (let i = degree - 1; i >= 0; i--) {
    for (let k = i + 1; k < degree; k++) w[i] -= low[k][i] * w[k];
    w[i] /= low[i][i];
  }
  return (at) => {
    const z = (at - middle) / wide;
    let sum = 0;
    for (let d = 0, power = z; d < degree; d++, power *= z) sum += (w[d] * (power - scales[d][0])) / scales[d][1];
    return sum * size + shift;
  };
}

/** The rows from the smallest x to the largest. */
function sorted(x, y) {
  const order = Array.from(x, (_, k) => k).sort((a, b) => x[a] - x[b] || a - b);
  return [Float64Array.from(order, (k) => x[k]), Float64Array.from(order, (k) => y[k])];
}
/** How many of them lie below a place. */
function below(list, at) {
  let low = 0, high = list.length;
  while (low < high) { const half = (low + high) >> 1; if (list[half] < at) low = half + 1; else high = half; }
  return low;
}

/** The mean of the k nearest rows. Of two that are equally far, the one with the smaller x counts first. */
export function neighbours(x, y, near) {
  const [xs, ys] = sorted(x, y), most = Math.min(near, xs.length);
  const whole = new Float64Array(xs.length + 1);
  ys.forEach((v, k) => { whole[k + 1] = whole[k] + v; });
  return (at) => {
    let left = below(xs, at), right = left;
    while (right - left < most) { if (right === xs.length || (left > 0 && at - xs[left - 1] <= xs[right] - at)) left--; else right++; }
    return (whole[right] - whole[left]) / most;
  };
}

/** A regression tree: it cuts where the squared errors on both sides are smallest together, until every leaf is pure. */
export function tree(x, y, deepest = Infinity) {
  const [xs, ys] = sorted(x, y), edges = [], leaves = [];
  (function grow(from, to, depth) {
    let whole = 0, pure = true;
    for (let k = from; k < to; k++) { whole += ys[k]; pure &&= ys[k] === ys[from]; }
    let cut = 0, best = -Infinity;
    if (!pure && depth < deepest) for (let k = from + 1, left = ys[from]; k < to; left += ys[k++]) {
      if (xs[k] - xs[k - 1] < 1e-7) continue;
      const gain = (left * left) / (k - from) + ((whole - left) ** 2) / (to - k);
      if (gain > best) [best, cut] = [gain, k];
    }
    if (!cut) return leaves.push(whole / (to - from));
    grow(from, cut, depth + 1);
    edges.push((xs[cut - 1] + xs[cut]) / 2);
    grow(cut, to, depth + 1);
  })(0, xs.length, 0);
  return (at) => leaves[below(edges, at)];
}

/** The straight line with the least squares. */
export function linear(x, y) {
  const [middle] = spreadOf(x), shift = mean(y);
  let up = 0, down = 0;
  for (let k = 0; k < x.length; k++) { up += (x[k] - middle) * (y[k] - shift); down += (x[k] - middle) ** 2; }
  const slope = down ? up / down : 0;
  return (at) => shift + slope * (at - middle);
}
export function guess(x, y) { const middle = mean(y); return () => middle; }

/** What is compared, in the order of the recorded errors. set: which slider belongs to it. */
export const RIVALS = [
  { name: "own", fit: sine },
  { name: "polynomial", fit: polynomial, set: "degree" },
  { name: "neighbours", fit: neighbours, set: "near" },
  { name: "tree", fit: tree },
  { name: "linear", fit: linear },
  { name: "guess", fit: guess },
];

// ---- The comparison

const rmse = (predict, x, y) => { let sum = 0; for (let k = 0; k < x.length; k++) sum += (predict(x[k]) - y[k]) ** 2; return Math.sqrt(sum / x.length); };

/** The rows of every fold: those to learn from and those that are held back. */
export function cutsOf(x, y, part, folds) {
  return Array.from({ length: folds }, (_, fold) => {
    const pick = (list, held) => Float64Array.from(list.filter((_v, k) => (part[k] === fold) === held));
    return { x: pick(x, false), y: pick(y, false), newX: pick(x, true), newY: pick(y, true) };
  });
}
/** One model on every fold: what it has learned, its error on the rows it has learned from, and on those held back. */
export function folded({ fit, set }, cuts, settings) {
  const fits = cuts.map((cut) => fit(cut.x, cut.y, settings[set]));
  return { fits, trained: fits.map((one, k) => rmse(one, cuts[k].x, cuts[k].y)), errors: fits.map((one, k) => rmse(one, cuts[k].newX, cuts[k].newY)) };
}

/**
 * How sure it is that the errors `others` differ from the errors `first`. The folds share rows, so the usual interval would be far too narrow:
 * this is the corrected one of Nadeau and Bengio (2003). share: rows held back for one that is learned from. rivals: how many are compared at once.
 */
export function judge(first, others, share, rivals) {
  const far = others.map((v, k) => v - first[k]), count = far.length, middle = mean(far), spread = far.reduce((sum, v) => sum + (v - middle) ** 2, 0) / (count - 1);
  const likely = quantile(1 - MISTAKES / rivals / 2, count - 1), wide = likely * Math.sqrt(spread * (1 / count + share));
  return { far, mean: middle, spread, likely, wide, low: middle - wide, high: middle + wide };
}

/** The quantile of Student's t. For whole degrees of freedom its distribution is a finite sum of cosines. */
export function quantile(chance, free) {
  const upTo = (t) => {
    const angle = Math.atan(t / Math.sqrt(free)), c = Math.cos(angle) ** 2;
    let sum = 0, term = free % 2 ? Math.cos(angle) : 1;
    for (let k = free % 2 ? 3 : 2; k <= free; k += 2) { sum += term; term *= (c * (k - 1)) / k; }
    return free % 2 ? 0.5 + (angle + Math.sin(angle) * sum) / Math.PI : 0.5 + (Math.sin(angle) * sum) / 2;
  };
  let low = 0, high = 1;
  while (upTo(high) < chance && high < 1e9) high *= 2;
  for (let k = 0; k < 80; k++) { const half = (low + high) / 2; if (upTo(half) < chance) low = half; else high = half; }
  return (low + high) / 2;
}
