// The three ways to find groups, step by step as in backend/services/clusters: cluster_steps.py, cluster_service.py and cluster_scores.py.
// Points and centres are flat rows of numbers: x₁ and x₂ of the first one, then of the second, and so on.
const { exp, log, sqrt, max, PI } = Math;
export const MOST = 100, SETTLED = 1e-7, NARROWEST = 0.03;

// ---- k-means

/** Gives every point to its nearest centre, and adds up the squared distances. */
export function join(x, centres, labels) {
  let sum = 0;
  for (let n = 0; n < labels.length; n++) {
    let best = 0, least = Infinity;
    for (let k = 0; k < centres.length; k += 2) {
      const u = x[2 * n] - centres[k], v = x[2 * n + 1] - centres[k + 1], far = u * u + v * v;
      if (far < least) { least = far; best = k / 2; }
    }
    labels[n] = best;
    sum += least;
  }
  return sum;
}
/** Every centre goes to the mean of its points. One without points stays where it is. */
function move(x, labels, centres) {
  const size = new Float64Array(centres.length / 2), sums = new Float64Array(centres.length);
  labels.forEach((k, n) => { size[k]++; sums[2 * k] += x[2 * n]; sums[2 * k + 1] += x[2 * n + 1]; });
  return sums.map((sum, k) => (size[k >> 1] ? sum / size[k >> 1] : centres[k]));
}
/** Lloyd's algorithm. Every frame: what it did, the centres, the group of every point, the inertia, and how many points have changed their group. */
export function means(x, starts, most = MOST) {
  let centres = Float64Array.from(starts), labels = new Uint8Array(x.length / 2), settled = false;
  const frames = [{ did: "start", score: join(x, centres, labels), centres, labels, changed: 0 }];
  for (let step = 0; step < most; step++) {
    centres = move(x, labels, centres);
    let score = 0, changed = 0;
    labels.forEach((k, n) => { score += (x[2 * n] - centres[2 * k]) ** 2 + (x[2 * n + 1] - centres[2 * k + 1]) ** 2; });
    frames.push({ did: "move", score, centres, labels, changed });
    const next = new Uint8Array(labels.length), sum = join(x, centres, next);
    next.forEach((k, n) => { changed += k !== labels[n]; });
    if (!changed) { settled = true; break; }
    labels = next;
    frames.push({ did: "join", score: sum, centres, labels, changed });
  }
  return { frames, settled };
}

// ---- A mixture of Gaussians. The spread of each is kept as three numbers: its variance along x₁, the covariance, and the variance along x₂.

/** What does not depend on the point: the inverse of every spread, and the logarithm of the share times the height of the Gaussian. */
export function ready({ centres, shares, spreads }) {
  return Array.from(shares, (share, k) => {
    const [a, b, c] = [spreads[3 * k], spreads[3 * k + 1], spreads[3 * k + 2]], det = a * c - b * b;
    return { x: centres[2 * k], y: centres[2 * k + 1], a: a / det, b: b / det, c: c / det, det, share, lead: log(share) - log(2 * PI) - 0.5 * log(det) };
  });
}
/** The squared Mahalanobis distance: how far a place is from a Gaussian, in widths of that Gaussian. */
export const away = (one, x, y) => { const u = x - one.x, v = y - one.y; return one.c * u * u - 2 * one.b * u * v + one.a * v * v; };

/** How much of every point belongs to each Gaussian, its most likely one, and the mean log-density of the points. */
function expect(x, mixture, parts, labels) {
  const all = ready(mixture), groups = all.length, count = labels.length;
  let sum = 0;
  for (let n = 0; n < count; n++) {
    let most = -Infinity, best = 0, total = 0;
    for (let k = 0; k < groups; k++) {
      const much = all[k].lead - 0.5 * away(all[k], x[2 * n], x[2 * n + 1]);
      parts[n * groups + k] = much;
      if (much > most) { most = much; best = k; }
    }
    // The largest part is taken out first, so that nothing far away becomes a sum of zeros.
    for (let k = 0; k < groups; k++) total += parts[n * groups + k] = exp(parts[n * groups + k] - most);
    for (let k = 0; k < groups; k++) parts[n * groups + k] /= total;
    labels[n] = best;
    sum += most + log(total);
  }
  return sum / count;
}
/** The most likely mixture for these memberships. No Gaussian becomes narrower than NARROWEST in any direction. */
function maximize(x, parts, before) {
  const groups = before.shares.length, count = x.length / 2, floor = NARROWEST ** 2;
  const shares = new Float64Array(groups), centres = Float64Array.from(before.centres), spreads = Float64Array.from(before.spreads);
  for (let k = 0; k < groups; k++) {
    let size = 0, sx = 0, sy = 0, a = 0, b = 0, c = 0;
    for (let n = 0; n < count; n++) { const part = parts[n * groups + k]; size += part; sx += part * x[2 * n]; sy += part * x[2 * n + 1]; }
    shares[k] = size / count;
    if (!(size > 0)) continue;
    const cx = sx / size, cy = sy / size;
    for (let n = 0; n < count; n++) { const part = parts[n * groups + k], u = x[2 * n] - cx, v = x[2 * n + 1] - cy; a += part * u * u; b += part * u * v; c += part * v * v; }
    a /= size; b /= size; c /= size;
    const middle = (a + c) / 2, half = Math.hypot((a - c) / 2, b), short = middle - half, long = middle + half;
    if (long <= floor) [a, b, c] = [floor, 0, floor];
    else if (short < floor) {
      // The narrow direction alone is widened.
      const more = (floor - short) / (long - short);
      [a, b, c] = [a + more * (long - a), b - more * b, c + more * (long - c)];
    }
    centres[2 * k] = cx; centres[2 * k + 1] = cy;
    spreads.set([a, b, c], 3 * k);
  }
  return { shares, centres, spreads };
}
/** EM from round Gaussians of equal shares. The score of a frame is the log-likelihood per point, which is high when it is good. */
export function mixture(x, starts, most = MOST) {
  const groups = starts.length / 2, count = x.length / 2, parts = new Float64Array(count * groups);
  const variance = (k) => { let sum = 0, squares = 0; for (let n = k; n < x.length; n += 2) sum += x[n]; for (let n = k; n < x.length; n += 2) squares += (x[n] - sum / count) ** 2; return squares / count; };
  const wide = max((variance(0) + variance(1)) / 2 / groups, NARROWEST ** 2);
  let now = { shares: new Float64Array(groups).fill(1 / groups), centres: Float64Array.from(starts), spreads: Float64Array.from({ length: 3 * groups }, (_, k) => (k % 3 === 1 ? 0 : wide)) };
  const frames = [];
  for (let step = 0; step <= most; step++) {
    if (step) now = maximize(x, parts, now);
    const labels = new Uint8Array(count), score = expect(x, now, parts, labels);
    frames.push({ did: step ? "fit" : "start", score, labels, ...now });
    if (step && score - frames[step - 1].score <= SETTLED) return { frames, settled: true };
  }
  return { frames, settled: false };
}

// ---- DBSCAN

/** The distance of every point to every other one. */
export function distances(x) {
  const count = x.length / 2, all = new Float64Array(count * count);
  for (let n = 0; n < count; n++) for (let m = 0; m < n; m++) {
    const u = x[2 * n] - x[2 * m], v = x[2 * n + 1] - x[2 * m + 1];
    all[n * count + m] = all[m * count + n] = sqrt(u * u + v * v);
  }
  return all;
}
/**
 * DBSCAN, with everything it does in the order in which it does it. Every event is [point, reached from, group, what]. What a point turned out to be:
 * "first" of a group, "core" (enough neighbours, the group goes on from it), "edge" (reached, but too few neighbours), or "stray" (too few).
 */
export function density(x, near, enough, far = distances(x)) {
  const count = x.length / 2, counts = new Uint16Array(count), labels = new Int16Array(count).fill(-1), events = [], waiting = new Uint16Array(count);
  for (let n = 0; n < count; n++) for (let m = n * count, end = m + count; m < end; m++) if (far[m] <= near) counts[n]++;
  let group = -1;
  for (let first = 0; first < count; first++) {
    if (labels[first] >= 0) continue;
    if (counts[first] < enough) { events.push([first, -1, -1, "stray"]); continue; }
    labels[first] = ++group;
    events.push([first, -1, group, "first"]);
    waiting[0] = first;
    for (let at = 0, last = 1; at < last; at++) {
      const from = waiting[at], row = from * count;
      for (let n = 0; n < count; n++) if (far[row + n] <= near && labels[n] < 0) {
        const core = counts[n] >= enough;
        labels[n] = group;
        events.push([n, from, group, core ? "core" : "edge"]);
        if (core) waiting[last++] = n;
      }
    }
  }
  return { events, labels, counts, groups: group + 1 };
}

// ---- How good groups are

/** The adjusted Rand index: 1 for the same groups, about 0 for chance. Only points whose group is known count, and those left over are a group of their own. */
export function agreement(made, labels) {
  const known = [];
  made.forEach((one, n) => { if (one >= 0) known.push(n); });
  if (new Set(known.map((n) => made[n])).size < 2) return null;
  const table = new Map(), rows = new Map(), columns = new Map(), add = (to, key) => to.set(key, (to.get(key) ?? 0) + 1);
  for (const n of known) { add(table, made[n] * 65536 + labels[n] + 1); add(rows, made[n]); add(columns, labels[n]); }
  const pairs = (counts) => { let sum = 0; for (const size of counts.values()) sum += (size * (size - 1)) / 2; return sum; };
  const both = pairs(table), a = pairs(rows), b = pairs(columns), chance = (a * b) / max((known.length * (known.length - 1)) / 2, 1), most = (a + b) / 2;
  return most === chance ? 1 : (both - chance) / (most - chance);
}
