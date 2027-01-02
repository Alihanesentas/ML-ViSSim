// The moments of a run that are worth going to, found in the values that the bar of the player shows. Every value is
// low when it is good, as in the bar. Nothing here is a guess: each kind has one definition, and its words say no more than that.

import { short } from "./format.js";

/** These are parts of the range of the run, from its lowest to its highest value. */
export const SETTLED = 0.01, JUMP = 0.25;
/** A validation loss that ends this much above its lowest value has risen. */
export const RISEN = 1.1;
/** So much higher than at the start, and never again below it, is no run that goes down. */
export const LOST = 10;
/** More marks than this are no help. The kinds stand in the order of their weight. */
const MOST = 8, KINDS = ["overfits", "diverges", "lowest", "highest", "jumps", "settles"];

const upper = (name) => name[0].toUpperCase() + name.slice(1);

/**
 * rows: the values of every strip, one for each place of the bar
 * names: what the numbers of each strip are, such as "validation loss"
 * held: the strip with the points that are not learned from, if there is one. The first strip is then the training.
 * scale: the scale of the colours, for example a logarithm
 * either: nobody has said whether low or high is good, so the highest value counts as well, and growing is no failure
 * Gives [{ at, kind, row, value, words }], from the first to the last. `at` is the place.
 */
export function momentsOf(rows, { names = [], held = -1, scale = (v) => v, either = false } = {}) {
  const found = [];
  rows.forEach((row, r) => {
    const places = row.flatMap((v, k) => (v !== null && Number.isFinite(v) ? [k] : []));
    if (places.length < 3) return;
    const f = places.map((k) => scale(row[k])), low = Math.min(...f), high = Math.max(...f), range = high - low;
    if (!(range > 1e-12 * Math.max(Math.abs(low), Math.abs(high), 1e-300))) return;
    const name = names[r] ?? "value", add = (i, kind, words) => found.push({ at: places[i], kind, row: r, value: row[places[i]], words });
    // The colours do not tell very small values apart, but the lowest one is the lowest.
    const v = places.map((k) => row[k]), last = places.length - 1, best = v.indexOf(v.reduce((a, b) => Math.min(a, b))), first = v[0];
    const room = v.reduce((a, b) => Math.max(a, b)) - v[best];
    // The lowest value. At the very end there is nothing behind it, and at the start the run has not begun.
    const training = held === r && r > 0 ? rows[0] : null;
    if (best > 0 && best < last) {
      const end = row[places[last]], least = row[places[best]];
      const over = training && least > 0 && end > RISEN * least && training[places[last]] < training[places[best]];
      if (over) add(best, "overfits", `Lowest ${name}, ${short(least)}. After it the ${name} rises while the ${names[0] ?? "training loss"} falls: overfitting`);
      else add(best, "lowest", `Lowest ${name}, ${short(least)}`);
    }
    const most = v.indexOf(v.reduce((a, b) => Math.max(a, b)));
    if (either && most > 0 && most < last) add(most, "highest", `Highest ${name}, ${short(row[places[most]])}`);
    // From here on it stays close to where it ends, both on the scale of the colours and in plain numbers.
    let calm = last;
    while (calm > 0 && Math.abs(f[calm - 1] - f[last]) <= SETTLED * range && Math.abs(v[calm - 1] - v[last]) <= SETTLED * room) calm--;
    if (calm > 0 && calm <= 0.9 * last) add(calm, "settles", `${upper(name)} settles at ${short(row[places[last]])}: from here on it changes by less than ${100 * SETTLED} % of its range`);
    // The largest rise within one step, on the scale of the colours.
    let rise = 1;
    for (let i = 2; i <= last; i++) if (f[i] - f[i - 1] > f[rise] - f[rise - 1]) rise = i;
    if (f[rise] - f[rise - 1] >= JUMP * range) add(rise, "jumps", `${upper(name)} rises from ${short(v[rise - 1])} to ${short(v[rise])} in one step`);
    // The place from which on it is never again below ten times its first value.
    if (!either && first > 0 && row[places[last]] > LOST * first) {
      let lost = last;
      while (lost > 0 && row[places[lost - 1]] > LOST * first) lost--;
      add(lost, "diverges", `${upper(name)} diverges: from here on more than ${LOST} times its first value`);
    }
  });
  const kept = found.sort((a, b) => KINDS.indexOf(a.kind) - KINDS.indexOf(b.kind) || a.row - b.row).slice(0, MOST), places = new Map();
  for (const one of kept) places.set(one.at, [...(places.get(one.at) ?? []), one]);
  return [...places].sort(([a], [b]) => a - b).map(([at, all]) => ({ ...all[0], at, words: all.map(({ words }) => words).join(". ") }));
}
