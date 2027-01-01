// How a result depends on a setting: which values are tried, what is read out of a run, and the colours that say it on a slider.
// Nothing here runs anything. `setting` is a number that can be set, as `slider` in slider.js gets it.
import { scale } from "./slider.js";
import { cssLight } from "./spectrum.js";

/** So many values go over the whole range, and so many more go where the curve bends most. */
export const GRID = 13, MORE = 6;
/** When all settings are compared, each one moves by this part of its slider. */
export const MOVED = 0.1;
/** From this ratio between the highest and the lowest value on, they are compared by their powers of ten, as in course.js. */
const WIDE = 50;
/** Two values that are nearer to each other than this part of the slider are one. */
const NEAR = 1 / (4 * (GRID - 1));

// ---- Values to try

/** Evenly spaced on the slider, so that a fine scale stays a fine one. */
export function gridOf(setting) {
  const { low, high, whole } = setting, at = scale(setting), count = whole ? Math.min(GRID, high - low + 1) : GRID;
  return [...new Set(Array.from({ length: count }, (_, k) => at.value(count > 1 ? k / (count - 1) : 0)))];
}

/** The ends first, then the middle, then the middles of both halves: so the whole curve is there early. */
export function coarseFirst(list) {
  const order = new Set([0, list.length - 1].filter((k) => k >= 0));
  for (let gap = list.length - 1; gap > 1; gap /= 2) for (let at = gap / 2; at < list.length - 1; at += gap) order.add(Math.round(at));
  return [...order, ...list.keys()].filter((k, i, all) => all.indexOf(k) === i).map((k) => list[k]);
}

/**
 * Up to `count` further values, in the gaps beside which the curve bends most. Between a value that works and one that
 * fails lies a limit, and nothing bends more than that.
 * points: [value, result or null], from the lowest value to the highest
 */
export function finer(setting, points, count) {
  const at = scale(setting), know = new Set(points.map(([value]) => value)), { f, low, high } = common(points.map(([, y]) => y));
  const parts = points.map(([value]) => at.part(value)), ys = points.map(([, y]) => (Number.isFinite(y) ? (f(y) - low) / (high - low || 1) : null));
  const bends = ys.map((y, k) => {
    if (k === 0 || k === ys.length - 1 || y === null || ys[k - 1] === null || ys[k + 1] === null) return 0;
    const share = (parts[k] - parts[k - 1]) / (parts[k + 1] - parts[k - 1]);
    return Math.abs(y - ys[k - 1] - share * (ys[k + 1] - ys[k - 1]));
  });
  return ys.slice(1).map((y, k) => {
    const middle = at.value((parts[k] + parts[k + 1]) / 2), wide = parts[k + 1] - parts[k];
    const limit = (y === null) !== (ys[k] === null);
    return { middle, size: limit ? 2 : Math.max(bends[k], bends[k + 1]) * wide * (GRID - 1), fits: !know.has(middle) && wide > NEAR };
  }).filter(({ size, fits }) => fits && size > 0.01).sort((a, b) => b.size - a.size).slice(0, count).map(({ middle }) => middle);
}

/** The values a tenth of the slider below and above this one, or null where the slider ends. A whole number moves by at least 1. */
export function beside(setting, value, by = MOVED) {
  const { low, high, whole } = setting, at = scale(setting), part = at.part(value);
  return [-1, 1].map((way) => {
    let next = at.value(Math.min(Math.max(part + way * by, 0), 1));
    if (whole && next === value) next = Math.min(Math.max(value + way, low), high);
    return next === value ? null : next;
  });
}

// ---- What is read out of a run

const HIGH = /accuracy|likelihood|fitness|hypervolume|silhouette|neighbours kept|variance explained|best arm|correct pattern|percent of the optimum|ROC AUC|expected return|^right$/i;
const LOW = /error|loss|cost|regret|unexplained|residual|KL divergence|cross-entropy|distance to the (points|true function|Pareto front|goal)|still differ|misplaced|misclassified|fails|above the best known|angle|size of the curve/i;

/** Whether a low or a high value of an outcome is the good one: "low", "high", or null where neither is. */
export const goodSide = (title, line) => {
  const words = line && /^distance$/i.test(title) ? `${title} ${line}` : title;
  return HIGH.test(words) ? "high" : LOW.test(words) ? "low" : null;
};

/** Every number that the charts of a run follow: { title, line }. `line` is null where a chart has only one. */
export function outcomesOf(frames) {
  const found = new Map(), take = (title, line, value) => { if (Number.isFinite(value)) found.set(JSON.stringify([title, line]), { title, line }); };
  for (const { marks } of frames) for (const [title, mark] of Object.entries(marks)) {
    if (mark && typeof mark === "object") for (const [line, value] of Object.entries(mark)) take(title, line, value);
    else take(title, null, mark);
  }
  return [...found.values()];
}

/**
 * One number of a run, as `lab_numbers` tells them, or null where it is not finite.
 * when: "last" time it was there, the newest one "shown" up to `step`, or the "low"est or "high"est of the run
 */
export function readOut(frames, { title, line, when }, step = Infinity) {
  const all = [];
  for (const { step: at, marks } of frames) {
    const mark = marks[title], value = line === null ? mark : mark?.[line];
    if (value !== undefined && (when !== "shown" || at <= step)) all.push(value);
  }
  if (when === "last" || when === "shown") return all.at(-1) ?? null;
  const finite = all.filter(Number.isFinite);
  return finite.length ? finite.reduce((a, b) => ((when === "low") === b < a ? b : a)) : null;
}

// ---- How good a result is among others

/** The scale that some results share: by their powers of ten where they are far apart. */
export function common(results) {
  const all = results.filter(Number.isFinite), least = Math.min(...all), most = Math.max(...all), log = least > 0 && most / least > WIDE, f = log ? Math.log10 : (v) => v;
  return { f, log, low: f(least), high: f(most) };
}

/** From 0 (red, the worst) to 1 (violet, the best) for a result among others. Where no side is the good one, red is the highest. */
export function depthOf(results, side) {
  const { f, low, high } = common(results), room = high - low;
  return (v) => { const part = room ? (f(v) - low) / room : 0.5; return side === "high" ? part : 1 - part; };
}

/** What the two ends of the colours stand for. */
export const colourWords = (side) => (side === "high" ? "Red is the lowest value, violet the highest." : "Red is the highest value, violet the lowest.");

/** The colours of a curve for the track of its slider. Where a run has no result there is no colour. points: as for `finer` */
export function trackOf(setting, points, side) {
  const at = scale(setting), depth = depthOf(points.map(([, y]) => y), side), stops = [];
  points.forEach(([value, y], k) => {
    const color = Number.isFinite(y) ? cssLight(depth(y)) : "transparent", part = (v) => `${(100 * v).toFixed(2)}%`, here = at.part(value), before = points[k - 1];
    // The colour ends halfway between a value that works and one that does not.
    if (before && Number.isFinite(before[1]) !== Number.isFinite(y)) {
      const middle = (here + at.part(before[0])) / 2;
      stops.push(`${stops.at(-1).split(" @")[0]} @${part(middle)}`, `${color} @${part(middle)}`);
    }
    stops.push(`${color} @${part(here)}`);
  });
  return `linear-gradient(90deg, ${stops.map((stop) => stop.replace(" @", " ")).join(", ")})`;
}
