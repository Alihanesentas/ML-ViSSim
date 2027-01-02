// Two runs on the cost of p = a sin(b x), calculated in the page: a method that follows the gradient, and a particle swarm.
// The steps are those of backend/algorithms/gradient_descent.py, adaptive.py and populations.py, and a run ends where
// backend/services/playground/walks.py ends it. tests/browser/test_live_surface.py compares all of it with the backend.

export const STEPS = 120;
const LARGEST = 1e30, FAR = 1e12, FLAT = 1e-12;
const TINY = 1e-8, BETA2 = 0.999;
const REACH = 2, PULL = 1.5, SEED = 0;

/** What the chips offer. memory: how much of the past a step keeps, with the name of this setting in the backend. */
export const METHODS = {
  adam: { name: "Adam", label: "Adam", memory: "beta1" },
  momentum: { name: "Momentum", label: "Momentum", memory: "momentum" },
  descent: { name: "GradientDescent", label: "Gradient descent", memory: null },
};

/** Pairs of x and y as two lists of numbers, which are quicker to go through. */
export const tableOf = (rows) => ({ x: Float64Array.from(rows, ([x]) => x), y: Float64Array.from(rows, ([, y]) => y) });

export function costAt({ x, y }, a, b) {
  let sum = 0;
  for (let k = 0; k < x.length; k++) { const off = a * Math.sin(b * x[k]) - y[k]; sum += off * off; }
  return sum / 2 / x.length;
}

/** The gradient of the cost with respect to a and b, and the cost itself. */
export function slopeAt({ x, y }, a, b) {
  const n = x.length;
  let da = 0, db = 0, sum = 0;
  for (let k = 0; k < n; k++) {
    const angle = b * x[k], sine = Math.sin(angle), off = a * sine - y[k];
    da += off * sine;
    db += off * a * x[k] * Math.cos(angle);
    sum += off * off;
  }
  return [da / n, db / n, sum / 2 / n];
}

/** Writes down where a run is, and says why it ends here if it does. */
function arrives(rows, run, w) {
  const [da, db, cost] = slopeAt(rows, ...w), steep = Math.hypot(da, db);
  if (!(cost < LARGEST && steep < LARGEST && Math.abs(w[0]) < FAR && Math.abs(w[1]) < FAR)) return "diverged";
  run.path.push(w);
  run.cost.push(cost);
  run.slope.push([da, db]);
  return steep <= FLAT * Math.max(1, cost) ? "flat" : "";
}

/**
 * A method that follows the gradient, from `start` = [a, b]. moved[k] holds what the step from place k on is made of: the running means m and s that
 * Adam keeps (or the velocity as m), and the way of the step. The last place has one too, which is not gone any more.
 * stop: "steps", "flat" where the gradient is 0, or "diverged"
 */
export function descend(rows, { method, rate, memory = 0 }, start, steps = STEPS) {
  const run = { path: [], cost: [], slope: [], moved: [], stop: "steps" };
  let w = start, m = [0, 0], s = [0, 0];
  for (let k = 0; k <= steps; k++) {
    const end = arrives(rows, run, w);
    if (end === "diverged") { run.stop = end; break; }
    const g = run.slope[k];
    let way;
    if (method === "adam") {
      m = m.map((v, i) => memory * v + (1 - memory) * g[i]);
      s = s.map((v, i) => BETA2 * v + (1 - BETA2) * g[i] ** 2);
      // Both means begin at 0 and are too small at first, which is made up for here.
      const [lessM, lessS] = [1 - memory ** (k + 1), 1 - BETA2 ** (k + 1)];
      way = m.map((v, i) => -rate * (v / lessM / (Math.sqrt(s[i] / lessS) + TINY)));
    } else if (method === "momentum") way = m = m.map((v, i) => memory * v - rate * g[i]);
    else way = g.map((v) => -rate * v);
    run.moved.push({ m, s, way });
    if (end) { run.stop = end; break; }
    w = [w[0] + way[0], w[1] + way[1]];
  }
  return run;
}

/** A particle swarm. places holds all particles after every step, two numbers for each. Before the first step there are none. */
export function fly(rows, { count, inertia = 0.72 }, start, steps = STEPS) {
  const run = { path: [], cost: [], slope: [], stop: "steps", count, places: new Float32Array(2 * count * (steps + 1)).fill(NaN) };
  const at = new Float64Array(2 * count), way = new Float64Array(2 * count), best = new Float64Array(2 * count), lowest = new Float64Array(count);
  const costOf = (list, k) => { const cost = costAt(rows, list[2 * k], list[2 * k + 1]); return Number.isFinite(cost) ? cost : Infinity; };
  const leader = () => { let found = 0; for (let k = 1; k < count; k++) if (lowest[k] < lowest[found]) found = k; return found; };
  let w = start;
  for (let step = 0; step <= steps; step++) {
    const end = arrives(rows, run, w);
    if (end) { run.stop = end; break; }
    if (step === steps) break;
    const luck = chance(step, (step ? 4 : 8) * count), own = step ? 0 : 4 * count, all = own + 2 * count;
    if (!step) {
      for (let i = 0; i < 2 * count; i++) {
        at[i] = best[i] = i < 2 ? start[i] : start[i % 2] + REACH * (2 * luck[i] - 1);
        way[i] = 0.3 * REACH * (2 * luck[2 * count + i] - 1);
      }
      for (let k = 0; k < count; k++) lowest[k] = costOf(best, k);
    }
    const first = 2 * leader(), lead = [best[first], best[first + 1]];
    for (let i = 0; i < 2 * count; i++) {
      way[i] = inertia * way[i] + PULL * luck[own + i] * (best[i] - at[i]) + PULL * luck[all + i] * (lead[i % 2] - at[i]);
      at[i] += way[i];
    }
    for (let k = 0; k < count; k++) {
      const cost = costOf(at, k);
      if (cost < lowest[k]) { lowest[k] = cost; best[2 * k] = at[2 * k]; best[2 * k + 1] = at[2 * k + 1]; }
    }
    run.places.set(at, 2 * count * (step + 1));
    const now = 2 * leader();
    w = [best[now], best[now + 1]];
  }
  return run;
}

// ---- The random numbers of NumPy, so that the swarm flies as it does in the backend: default_rng([seed, step]).random()

const known = [];
/** So many numbers from 0 to 1 for a step. They do not depend on where the swarm starts, so they are made once. */
function chance(step, count) {
  if (!(known[step]?.length >= count)) known[step] = randoms([SEED, step], count);
  return known[step];
}

const LOW = (1n << 64n) - 1n, ALL = (1n << 128n) - 1n, GROW = 0x2360ed051fc65da44385df649fccf645n;

/** PCG64, whose state has 128 bits, as in numpy/random/src/pcg64. */
export function randoms(words, count) {
  const [a, b, c, d] = seeds(words), more = ((((c << 64n) | d) << 1n) | 1n) & ALL, next = (v) => (v * GROW + more) & ALL;
  let state = next((next(0n) + ((a << 64n) | b)) & ALL);
  return Float64Array.from({ length: count }, () => {
    state = next(state);
    const mixed = (state >> 64n) ^ (state & LOW), turn = state >> 122n;
    return Number((((mixed >> turn) | (mixed << (64n - turn))) & LOW) >> 11n) / 2 ** 53;
  });
}

/** SeedSequence: a few whole numbers are mixed into four of 64 bits. */
function seeds(words) {
  const { imul } = Math, blend = (v) => v ^ (v >>> 16);
  let salt = 0x43b0d7e5;
  const hash = (v) => { v ^= salt; salt = imul(salt, 0x931e8875); return blend(imul(v, salt)); };
  const pool = [0, 1, 2, 3].map((k) => hash(words[k] ?? 0));
  for (let from = 0; from < 4; from++) for (let to = 0; to < 4; to++) if (from !== to) pool[to] = blend(imul(pool[to], 0xca01f9dd) - imul(hash(pool[from]), 0x4973f715));
  salt = 0x8b51f9dd;
  const found = Array.from({ length: 8 }, (_, k) => { const v = pool[k % 4] ^ salt; salt = imul(salt, 0x58f38ded); return BigInt(blend(imul(v, salt)) >>> 0); });
  return [0, 2, 4, 6].map((k) => (found[k + 1] << 32n) | found[k]);
}
