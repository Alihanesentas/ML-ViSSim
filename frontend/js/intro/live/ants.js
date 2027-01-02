// The ant system of the introduction, calculated in the page with the rules of backend/labs/ants.py and the same random numbers as NumPy. So the
// run that somebody sees first is the one of the lab, and after a change the same chances meet other ways.

// ---- The random numbers of numpy.random.default_rng (PCG64): a state of 128 bits, here four times 32, the lowest first

const MULTIPLIER = [0x9fccf645, 0x4385df64, 0x1fc65da4, 0x2360ed05], WORD = 2 ** 32;
const low = (a, b) => Math.imul(a, b) >>> 0;
const high = (a, b) => {
  const al = a & 0xffff, ah = a >>> 16, bl = b & 0xffff, bh = b >>> 16, across = ah * bl, up = al * bh;
  return ah * bh + Math.floor(across / 65536) + Math.floor(up / 65536) + Math.floor((Math.floor((al * bl) / 65536) + (across % 65536) + (up % 65536)) / 65536);
};

export class Chance {
  constructor(seeds) {
    const w = seedWords(seeds, 8), state = [w[2], w[3], w[0], w[1]], step = [w[6], w[7], w[4], w[5]];
    this.step = step.map((v, k) => ((v << 1) | (k ? step[k - 1] >>> 31 : 1)) >>> 0);
    this.state = [0, 0, 0, 0];
    this.kept = null;
    this.#go();
    let over = 0;
    this.state = this.state.map((v, k) => { const sum = v + state[k] + over; over = sum >= WORD ? 1 : 0; return sum % WORD; });
    this.#go();
  }
  #go() {
    const { state: q, step } = this, [a, b, c, d] = q, [m, n, o, p] = MULTIPLIER;
    const r0 = low(a, m) + step[0], r1 = high(a, m) + low(a, n) + low(b, m) + step[1] + Math.floor(r0 / WORD);
    const r2 = high(a, n) + high(b, m) + low(a, o) + low(b, n) + low(c, m) + step[2] + Math.floor(r1 / WORD);
    const r3 = high(a, o) + high(b, n) + high(c, m) + low(a, p) + low(b, o) + low(c, n) + low(d, m) + step[3] + Math.floor(r2 / WORD);
    q[0] = r0 % WORD; q[1] = r1 % WORD; q[2] = r2 % WORD; q[3] = r3 % WORD;
  }
  /** The next 64 bits as two halves, the lower one first. */
  #next() {
    this.#go();
    const [a, b, c, d] = this.state, by = (d >>> 26) & 31, less = (a ^ c) >>> 0, more = (b ^ d) >>> 0, [x, y] = d >>> 31 ? [more, less] : [less, more];
    return by ? [((x >>> by) | (y << (32 - by))) >>> 0, ((y >>> by) | (x << (32 - by))) >>> 0] : [x, y];
  }
  /** Between 0 and 1. */
  random() { const [less, more] = this.#next(); return (more * 2 ** 21 + (less >>> 11)) / 2 ** 53; }
  #half() {
    if (this.kept !== null) { const v = this.kept; this.kept = null; return v; }
    const [less, more] = this.#next();
    this.kept = more;
    return less;
  }
  /** A whole number from 0 to most, every one as likely as the others: as many bits as `most` has, and again while they are more. */
  #upTo(most) {
    const mask = 2 ** (32 - Math.clz32(most)) - 1;
    let v;
    do v = (this.#half() & mask) >>> 0; while (v > most);
    return v;
  }
  shuffled(list) {
    const found = [...list];
    for (let k = found.length - 1; k > 0; k--) { const n = this.#upTo(k); [found[k], found[n]] = [found[n], found[k]]; }
    return found;
  }
}
/** NumPy's SeedSequence: a few small seeds become many bits. */
function seedWords(seeds, count) {
  const mixed = (v) => (v ^ (v >>> 16)) >>> 0, pool = [];
  let constant = 0x43b0d7e5;
  const hashed = (v) => { const one = (v ^ constant) >>> 0; constant = low(constant, 0x931e8875); return mixed(low(one, constant)); };
  for (let k = 0; k < 4; k++) pool.push(hashed(seeds[k] ?? 0));
  for (let from = 0; from < 4; from++) for (let to = 0; to < 4; to++) if (from !== to) pool[to] = mixed((low(pool[to], 0xca01f9dd) - low(hashed(pool[from]), 0x4973f715)) >>> 0);
  constant = 0x8b51f9dd;
  return Array.from({ length: count }, (_, k) => { const one = (pool[k % 4] ^ constant) >>> 0; constant = low(constant, 0x58f38ded); return mixed(low(one, constant)); });
}

// ---- Ways and tours

/** The distances between all places, row by row. */
export function distances(places) {
  const n = places.length, table = new Float64Array(n * n);
  for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) { const x = places[a][0] - places[b][0], y = places[a][1] - places[b][1]; table[a * n + b] = Math.sqrt(x * x + y * y); }
  return table;
}
export function lengthOf(table, tour) {
  let sum = 0;
  for (let k = 0, n = tour.length; k < n; k++) sum += table[tour[k] * n + tour[(k + 1) % n]];
  return sum;
}
/** Always to the nearest place that was not visited yet. */
function greedy(table, n) {
  const tour = [0], left = new Set(Array.from({ length: n - 1 }, (_, k) => k + 1));
  while (left.size) { const row = tour.at(-1) * n, next = [...left].reduce((a, b) => (table[row + b] < table[row + a] ? b : a)); left.delete(next); tour.push(next); }
  return tour;
}

// ---- The colony

/** Before the first iteration every way has the same pheromone: what the ants would leave on a greedy tour. */
export function begun(places, ants) {
  const n = places.length, table = distances(places);
  return { scent: new Float64Array(n * n).fill(ants / lengthOf(table, greedy(table, n))), best: null, tall: Infinity, mean: NaN };
}
/** What draws an ant from a place to every other one: τ · (1/d)^β. */
export function wishes(scent, table, beta) {
  const n = Math.sqrt(table.length);
  return scent.map((v, k) => (k % (n + 1) ? v * (1 / (table[k] + 1e-9)) ** beta : 0));
}
/** All chances of one iteration: where the ants start, and a number for every move. They do not depend on the ways. */
export function chancesOf(chance, n, ants) {
  const first = chance.shuffled(Array.from({ length: n }, (_, k) => k)), starts = chance.shuffled(Array.from({ length: ants }, (_, k) => first[k % n]));
  return { starts, rolls: Float64Array.from({ length: (n - 1) * ants }, () => chance.random()) };
}
/** One iteration: every ant goes round once, then a part of the pheromone evaporates, and every tour leaves 1/L on its ways, the best one `elite` times more. */
export function iterate({ scent, best, tall }, table, { starts, rolls }, { beta, fade, elite }) {
  const n = Math.sqrt(table.length), ants = starts.length, wish = wishes(scent, table, beta), tours = [], grown = new Float64Array(n);
  for (let ant = 0; ant < ants; ant++) {
    const tour = new Uint8Array(n), left = new Uint8Array(n).fill(1);
    tour[0] = starts[ant];
    left[tour[0]] = 0;
    for (let k = 1; k < n; k++) {
      const row = tour[k - 1] * n;
      let sum = 0, next = 0;
      for (let b = 0; b < n; b++) { if (left[b]) sum += wish[row + b]; grown[b] = sum; }
      const mark = rolls[(k - 1) * ants + ant] * sum;
      while (next < n && grown[next] < mark) next++;
      // Rounding may lead one too far. Then it is the likeliest place.
      if (!left[next]) { next = left.indexOf(1); for (let b = next; b < n; b++) if (left[b] && wish[row + b] > wish[row + next]) next = b; }
      tour[k] = next;
      left[next] = 0;
    }
    tours.push(tour);
  }
  const talls = tours.map((tour) => lengthOf(table, tour)), least = Math.min(...talls);
  if (least < tall - 1e-12) [best, tall] = [tours[talls.indexOf(least)], least];
  const after = scent.map((v) => v * (1 - fade));
  const leave = (tour, amount) => { for (let k = 0; k < n; k++) { const a = tour[k], b = tour[(k + 1) % n]; after[a * n + b] += amount; after[b * n + a] += amount; } };
  tours.forEach((tour, k) => leave(tour, 1 / talls[k]));
  if (elite) leave(best, elite / tall);
  return { scent: after, best, tall, mean: talls.reduce((a, b) => a + b, 0) / ants };
}
