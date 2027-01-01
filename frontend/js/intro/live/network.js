// A small network with tanh inside and its training, in the page: the calculation of backend/services/networks/training_service.py and its Adam,
// number by number and with the random numbers of NumPy. backend/tests/browser/test_live_network.py compares both.

const BETA1 = 0.9, BETA2 = 0.999, TINY = 1e-8;
const GONE = 1e8; // a weight beyond this has diverged, as in the backend

// ---- Random numbers

const MANY = 47026247687942121848144207491837523525n, WHOLE = (1n << 128n) - 1n, HALF = (1n << 64n) - 1n; // of PCG64

/** NumPy's default generator: it decides in which order an epoch reads the points. */
export class Random {
  constructor(state, inc, spare = -1) { this.state = BigInt(state); this.inc = BigInt(inc); this.spare = spare; }
  copy() { return new Random(this.state, this.inc, this.spare); }
  step() { this.state = (this.state * MANY + this.inc) & WHOLE; }
  /** 32 random bits. One step of the generator gives 64 of them, the lower half first. */
  bits() {
    if (this.spare >= 0) { const kept = this.spare; this.spare = -1; return kept; }
    this.step();
    const mixed = (this.state >> 64n) ^ (this.state & HALF), turn = this.state >> 122n, both = ((mixed >> turn) | (mixed << (64n - turn))) & HALF;
    this.spare = Number(both >> 32n);
    return Number(both & 0xffffffffn);
  }
  /** A whole number from 0 to `most`. */
  upTo(most) {
    const mask = 2 ** (32 - Math.clz32(most)) - 1;
    for (;;) { const found = (this.bits() & mask) >>> 0; if (found <= most) return found; }
  }
  /** All whole numbers below `count` in a random order. */
  order(count) {
    const all = Uint16Array.from({ length: count }, (_, k) => k);
    for (let i = count - 1; i > 0; i--) { const j = this.upTo(i), kept = all[i]; all[i] = all[j]; all[j] = kept; }
    return all;
  }
}

/**
 * How a training begins in the backend: Xavier weights, no shifts, and the generator as it is after them.
 * draws: assets/intro/draws.json with its normal numbers as a Float64Array
 */
export function begin(net, { state, inc, normals, more }) {
  const w = new Float64Array(net.count), random = new Random(state, inc);
  let used = 0;
  for (const { into, out, weights } of net.layers) {
    const size = Math.sqrt(2 / (into + out));
    for (let n = 0; n < into * out; n++) w[weights + n] = normals[used++] * size;
  }
  for (let n = more.reduce((sum, [k, extra]) => sum + (k < used ? extra : 0), used); n > 0; n--) random.step();
  return { w, random };
}

// ---- The network

/** Its weights stand in one row, layer by layer: first the weights (into × out), then the shifts. */
export class Net {
  constructor(sizes) {
    this.sizes = sizes;
    this.layers = [];
    let at = 0;
    for (let k = 1; k < sizes.length; k++) {
      const into = sizes[k - 1], out = sizes[k];
      this.layers.push({ into, out, weights: at, shifts: at + into * out });
      at += into * out + out;
    }
    this.count = at;
    /** What goes into every layer, and at last the logit, for the place that was asked last. */
    this.held = sizes.map((size) => new Float64Array(size));
    this.back = sizes.map((size) => new Float64Array(size));
  }

  /** Follows a place through the network, or only up to one layer: `held` has what every layer gives. Comes back with the logit, and above 0 means class 1. */
  logit(w, a, b, depth = this.layers.length) {
    const { layers, held } = this, last = layers.length - 1;
    held[0][0] = a; held[0][1] = b;
    for (let k = 0; k < depth; k++) {
      const { into, out, weights, shifts } = layers[k], given = held[k], made = held[k + 1];
      for (let j = 0; j < out; j++) made[j] = w[shifts + j];
      for (let i = 0, at = weights; i < into; i++) { const v = given[i]; for (let j = 0; j < out; j++) made[j] += v * w[at++]; }
      if (k < last) for (let j = 0; j < out; j++) made[j] = Math.tanh(made[j]);
    }
    return held[last + 1][0];
  }

  /** The slope of the mean loss of some rows in every direction, by backpropagation. rows: which ones, from `from` up to `to` */
  slope(w, { x, y }, rows, from, to, slope) {
    const { layers, held, back } = this, share = 1 / (to - from);
    slope.fill(0);
    for (let n = from; n < to; n++) {
      const row = rows[n];
      back[layers.length][0] = (sigmoid(this.logit(w, x[2 * row], x[2 * row + 1])) - y[row]) * share;
      for (let k = layers.length - 1; k >= 0; k--) {
        const { into, out, weights, shifts } = layers[k], given = held[k], above = back[k + 1], below = back[k];
        for (let j = 0; j < out; j++) slope[shifts + j] += above[j];
        for (let i = 0, at = weights; i < into; i++) {
          const v = given[i];
          let sum = 0;
          for (let j = 0; j < out; j++, at++) { slope[at] += v * above[j]; sum += w[at] * above[j]; }
          below[i] = sum * (1 - v * v);
        }
      }
    }
    return slope;
  }

  /** The mean cross-entropy of all rows, and the share of them on the right side. */
  score(w, { x, y }) {
    let loss = 0, right = 0;
    for (let row = 0; row < y.length; row++) {
      const z = this.logit(w, x[2 * row], x[2 * row + 1]);
      loss += lossOf(z, y[row]);
      right += z > 0 === (y[row] === 1);
    }
    return { loss: loss / y.length, right: right / y.length };
  }
}

export const sigmoid = (z) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
/** −ln p for a point of class 1, and −ln(1 − p) for one of class 0, without an overflow. */
export function lossOf(z, kind) { const wrong = kind === 1 ? -z : z; return Math.max(wrong, 0) + Math.log1p(Math.exp(-Math.abs(wrong))); }

// ---- The training

/** The state of a training after an epoch. Everything that goes on from it makes a copy. */
export const first = ({ w, random }) => ({ epoch: 0, taken: 0, w, speed: new Float64Array(w.length), size: new Float64Array(w.length), random });

/**
 * One epoch of Adam: every point once, in a new random order. Gives the state after it, or null if it has diverged.
 * penalty: that of the weights, as half of it times their squares in the loss
 */
export function epoch(net, { epoch: done, taken, w, speed, size, random }, points, { rate, penalty = 0, batch = 32 }, slope = new Float64Array(net.count)) {
  const next = { epoch: done + 1, taken, w: w.slice(), speed: speed.slice(), size: size.slice(), random: random.copy() }, rows = points.y.length, order = next.random.order(rows);
  for (let from = 0; from < rows; from += batch) step(net, next, points, order, from, Math.min(from + batch, rows), rate, penalty, slope);
  return next.w.every((v) => Math.abs(v) <= GONE) ? next : null;
}

/** One step of Adam, in place. */
export function step(net, state, points, order, from, to, rate, penalty, slope) {
  const { w, speed, size } = state;
  net.slope(w, points, order, from, to, slope);
  if (penalty) for (const { weights, shifts } of net.layers) for (let n = weights; n < shifts; n++) slope[n] += penalty * w[n];
  state.taken++;
  const fast = 1 - BETA1 ** state.taken, slow = 1 - BETA2 ** state.taken;
  for (let n = 0; n < w.length; n++) {
    speed[n] = BETA1 * speed[n] + (1 - BETA1) * slope[n];
    size[n] = BETA2 * size[n] + (1 - BETA2) * slope[n] * slope[n];
    w[n] -= (rate * speed[n]) / fast / (Math.sqrt(size[n] / slow) + TINY);
  }
}

// ---- A run: all epochs of a training

/** The epochs that are scored: more of them at the beginning, where most happens. As frames_of in backend/tests/unit/record_slides.py. */
export const scored = (last, count = 60) => new Set(Array.from({ length: count }, (_, k) => Math.round(last * (k / (count - 1)) ** 1.6)));
const AFTER = 3; // epochs from one score to the next, after something was changed in the middle of a run

/** A training that keeps every epoch, so that one can go back in it, and go on from there with other points. */
export class Run {
  /**
   * plan: { sizes, rate, penalty, batch }. points, fresh: those it learns and new ones, as { x: two numbers for every row, y: 0 or 1 }
   * goal: the epoch at which it ends, and planned: without a change on the way. recorded: { epochs, path, loss, valid, right } of the same run, until the page has calculated it again
   */
  constructor({ plan, points, fresh, states, goal, scores, planned = goal, recorded = null, cut = null }) {
    Object.assign(this, { plan, points, fresh, states, goal, planned, recorded, cut, net: new Net(plan.sizes), gone: false });
    this.slope = new Float64Array(this.net.count);
    this.due = scored(goal);
    /** epochs: which ones have a score. loss, valid: the cross-entropy of its own and of new points. right: the share of new points on the right side */
    this.scores = scores ?? { epochs: [], loss: [], valid: [], right: [] };
    if (!recorded) this.#score();
  }
  /** The newest epoch. */
  get last() { return this.states.length - 1; }
  get done() { return this.gone || this.last >= this.goal; }
  /** The newest epoch that can be seen. */
  get reach() { return this.recorded ? this.goal : this.last; }

  /** Goes on until a time in ms, or an epoch. */
  grow(until = Infinity, most = Infinity) {
    while (!this.done && this.last < most) {
      const next = epoch(this.net, this.states[this.last], this.points, this.plan, this.slope);
      if (!next) this.gone = true; else this.states.push(next);
      if (!this.recorded && (this.done || (this.cut === null ? this.due.has(this.last) : (this.last - this.cut) % AFTER === 0))) this.#score();
      if (performance.now() > until) break;
    }
    if (this.done) this.recorded = null;
  }
  #score() {
    const { scores: all, last, net } = this, { w } = this.states[last], mine = net.score(w, this.points), other = net.score(w, this.fresh), at = all.epochs.at(-1) === last ? all.epochs.length - 1 : all.epochs.length;
    all.epochs[at] = last; all.loss[at] = mine.loss; all.valid[at] = other.loss; all.right[at] = other.right;
  }
  /** Another run with the same beginning up to an epoch. From there it learns other points. */
  branch(at, points, more) {
    const cut = Math.min(Math.round(at), this.last), { epochs } = this.scores, count = epochs.findLastIndex((one) => one <= cut) + 1;
    return new Run({ plan: this.plan, points, fresh: this.fresh, states: this.states.slice(0, cut + 1), goal: Math.max(this.planned, cut + more), planned: this.planned, cut, scores: Object.fromEntries(Object.entries(this.scores).map(([name, all]) => [name, all.slice(0, count)])) });
  }

  /** The weights at a moment, also between two epochs. */
  weights(time, into) {
    const { states, last, recorded } = this, k = Math.floor(time);
    if (time <= last || !recorded) return mix(states[Math.min(k, last)].w, states[Math.min(k + 1, last)].w, k < last ? time - k : 0, into);
    const { epochs, path } = recorded, { length } = into, n = Math.min(epochs.findLastIndex((one) => one <= time), epochs.length - 2), from = path.subarray(n * length, (n + 1) * length);
    return mix(from, path.subarray((n + 1) * length, (n + 2) * length), (time - epochs[n]) / (epochs[n + 1] - epochs[n]), into);
  }
  /** Which score belongs to an epoch: the last one that was known then. */
  scoreAt(time) { return Math.max(this.scores.epochs.findLastIndex((one) => one <= time + 0.5), 0); }
}
function mix(a, b, part, into) { for (let n = 0; n < into.length; n++) into[n] = a[n] + (b[n] - a[n]) * part; return into; }
