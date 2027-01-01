// A drawn digit becomes a row of 64 numbers, made the way the data were, and then a place among the others: along the two
// main directions, or between its nearest neighbours. Nothing here knows of the page.
export const SIDE = 8, PIXELS = 64, FULL = 16;

// The data came from forms of the NIST: every digit was brought to 20 × 32 dots, its slant was taken out, and it was set in the middle of
// 32 × 32 dots. A pixel counts the dots of ink in its 4 × 4.
const FINE = 32, TALL = 32, WIDE = 20, MIDDLE = 16.3;
const INK = 313;        // dots of ink in a digit of the data: thin and thick pens were made alike
const THIN = 1.2, THICK = 5;
const SLIM = 0.5;       // what is slimmer than this keeps its shape, as a 1
const SLANT = 0.8, MOST_SLANT = 0.4;

const clamp = (v, low, high) => Math.min(Math.max(v, low), high);

/** How far a place is from a piece of a stroke, squared. */
function away(x, y, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay, long = dx * dx + dy * dy, part = long ? clamp(((x - ax) * dx + (y - ay) * dy) / long, 0, 1) : 0;
  return (x - ax - part * dx) ** 2 + (y - ay - part * dy) ** 2;
}

/** How far a place moves to the right for one downwards, by all pieces of the strokes as they are long. */
function slantOf(strokes) {
  const pieces = strokes.flatMap((one) => one.slice(1).map(([x, y], k) => [(x + one[k][0]) / 2, (y + one[k][1]) / 2, Math.hypot(x - one[k][0], y - one[k][1])]));
  const sum = (what) => pieces.reduce((all, one) => all + what(one) * one[2], 0), long = sum(() => 1);
  if (!long) return 0;
  const mx = sum(([x]) => x) / long, my = sum(([, y]) => y) / long, tall = sum(([, y]) => (y - my) ** 2);
  return tall ? clamp((SLANT * sum(([x, y]) => (x - mx) * (y - my))) / tall, -MOST_SLANT, MOST_SLANT) : 0;
}

/**
 * The 64 pixels of strokes, each a list of [x, y] in any unit with y downwards, made the way the data were made.
 * lines: the same strokes where they then lie on the 32 × 32 dots, pen: half the width of their lines there
 */
export function drawn(strokes) {
  const pixels = new Float32Array(PIXELS);
  if (!strokes.some((one) => one.length)) return { pixels, lines: [], pen: 0 };
  const slant = slantOf(strokes), upright = strokes.map((one) => one.map(([x, y]) => [x - slant * y, y])), all = upright.flat();
  const xs = all.map(([x]) => x), ys = all.map(([, y]) => y), x0 = Math.min(...xs), y0 = Math.min(...ys), w = Math.max(...xs) - x0, h = Math.max(...ys) - y0;
  const far = new Float32Array(FINE * FINE);
  let pen = 2.4, lines;
  // The pen takes room as well, and how much is known only when the size is. Three rounds are enough.
  for (let round = 0; round < 3; round++) {
    const wide = WIDE - 2 * pen + 2, lying = h < 0.18 * w, up = lying ? wide / w : (TALL - 2 * pen) / (h || 1), across = lying || w < SLIM * h ? up : wide / w;
    lines = upright.map((one) => one.map(([x, y]) => [MIDDLE + (x - x0 - w / 2) * across, TALL / 2 + (y - y0 - h / 2) * up]));
    far.fill(1e9);
    for (const one of lines) for (let k = 0; k < one.length; k++) {
      const [ax, ay] = one[Math.max(k - 1, 0)], [bx, by] = one[k];
      for (let n = 0; n < far.length; n++) { const d = away((n % FINE) + 0.5, (n >> 5) + 0.5, ax, ay, bx, by); if (d < far[n]) far[n] = d; }
    }
    pen = clamp(Math.sqrt(Float32Array.from(far).sort()[INK - 1]), THIN, THICK);
  }
  for (let n = 0; n < far.length; n++) if (far[n] <= pen * pen) pixels[(n >> 7) * SIDE + ((n % FINE) >> 2)]++;
  return { pixels, lines, pen };
}

/** Where a row lies along a direction, and what every pixel adds to that: z = Σ p (x − x̄), with the pixels from 0 to 1. */
export function along(row, mean, way) {
  const terms = new Float64Array(PIXELS);
  let sum = 0;
  for (let j = 0; j < PIXELS; j++) { terms[j] = way[j] * (row[j] / FULL - mean[j]); sum += terms[j]; }
  return { sum, terms };
}

/** The `k` rows nearest to this one among `rows`, in all 64 pixels: [{ n, d }], the nearest first. `but` is left out. */
export function nearest(row, rows, k, but = -1) {
  const count = rows.length / PIXELS, found = [];
  for (let n = 0; n < count; n++) {
    if (n === but) continue;
    const worst = found.length < k ? Infinity : found[k - 1].d;
    let d = 0;
    for (let j = 0, at = n * PIXELS; j < PIXELS && d < worst; j++, at++) d += (row[j] - rows[at]) ** 2;
    if (d >= worst) continue;
    let place = found.length;
    while (place && found[place - 1].d > d) place--;
    found.splice(place, 0, { n, d });
    if (found.length > k) found.pop();
  }
  return found.map(({ n, d }) => ({ n, d: Math.sqrt(d) / FULL }));
}

/** What most of the neighbours are. Of two that are as many, the one that is nearer. */
export function vote(near, digit) {
  const votes = new Map();
  for (const { n } of near) votes.set(digit[n], (votes.get(digit[n]) ?? 0) + 1);
  let best = null;
  for (const [what, many] of votes) if (!best || many > best.many) best = { what, many };
  return best ?? { what: "", many: 0 };
}

/** How strongly a new row is tied to its neighbours, as in UMAP: 1 for the nearest, and log2(k) for all of them together. */
export function ties(near) {
  const over = near.map(({ d }) => d - near[0].d), wanted = Math.log2(near.length);
  if (near.length < 3) return { width: null, ties: over.map(() => 1) };
  let low = 1e-9, high = 1e3 * Math.max(over.at(-1), 1e-9), width = 1;
  for (let round = 0; round < 80; round++) {
    width = Math.sqrt(low * high);
    if (over.reduce((sum, d) => sum + Math.exp(-d / width), 0) > wanted) high = width; else low = width;
  }
  return { width, ties: over.map((d) => Math.exp(-d / width)) };
}

/** Between the neighbours on the map, the strongest ties counting most. This is where the transform of UMAP begins with a new row. */
export function between(near, ties, places) {
  let x = 0, y = 0, all = 0;
  near.forEach(({ n }, k) => { x += ties[k] * places[2 * n]; y += ties[k] * places[2 * n + 1]; all += ties[k]; });
  return [x / all, y / all];
}

/** For k from 1 to `most`: how many of the recorded digits would be named wrongly by the k others that are nearest. */
export function wrong(rows, digit, most) {
  const count = rows.length / PIXELS, off = new Float64Array(most + 1);
  for (let n = 0; n < count; n++) {
    const near = nearest(rows.subarray(n * PIXELS, (n + 1) * PIXELS), rows, most, n);
    for (let k = 1; k <= most; k++) if (vote(near.slice(0, k), digit).what !== digit[n]) off[k] += 1 / count;
  }
  return off;
}
