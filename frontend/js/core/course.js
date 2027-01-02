// The bar of the player as a spectrum of the run: every step has the colour of its cost, as on the surface. Red is the
// highest value of the run and violet the lowest. Below it stands a ruler with the steps.
import { momentsOf } from "./moments.js";
import { cssLight } from "./spectrum.js";
import { onTheme } from "./theme.js";

/** More colours than this beside each other are not seen. */
const STOPS = 96;
/** From this ratio between the highest and the lowest value on, the colours follow its powers of ten. */
const WIDE = 50, FINEST = 1e-6;
const painted = new Map();

/** A round number of steps between two long marks of the ruler. */
function roundStep(steps) {
  const rough = Math.max(steps / 12, 1), unit = 10 ** Math.floor(Math.log10(rough));
  return unit * [1, 2, 5, 10].find((n) => n * unit >= rough);
}

/** rows: for every strip a function that tells the depth, from 0 (red) to 1 (violet), at a part of the bar, or null where there is nothing yet */
export function paintCourse(bar, rows, { what = "", ruler = true } = {}) {
  painted.set(bar, { rows, what, ruler });
  bar.classList.toggle("course", rows.length > 0);
  bar.title = rows.length ? what : "";
  if (!rows.length) return;
  const high = 100 / rows.length, steps = Number(bar.max) - Number(bar.min);
  bar.style.setProperty("--course", rows.map((depthAt, k) => {
    const stops = Array.from({ length: STOPS + 1 }, (_, i) => { const depth = depthAt(i / STOPS); return depth === null ? "transparent" : cssLight(depth); });
    return `linear-gradient(90deg, ${stops.join(", ")}) 0 ${rows.length > 1 ? (100 * k) / (rows.length - 1) : 0}% / 100% ${rows.length > 1 ? `calc(${high}% - 1px)` : "100%"} no-repeat`;
  }).join(", "));
  const long = roundStep(steps), short = long >= 5 ? long / 5 : 1;
  bar.style.setProperty("--long", ruler ? `${(100 * long) / steps}%` : "200%");
  bar.style.setProperty("--short", ruler && steps / short <= 130 ? `${(100 * short) / steps}%` : "200%");
}

let told = null;
/** The one who shows the moments of a run that are worth going to, see `travel.js`. */
export const onMoments = (show) => { told = show; };

/**
 * Finds the moments of a run and hands them on, see `moments.js`.
 * steps: the number of the step at every place, if it is another one than the number of the place
 * unit: what such a step is called
 */
export function showMoments(bar, rows, { places = Math.max(0, ...rows.map((row) => row.length)), steps, unit = "step", scale = scaleOf(rows).f, ...how } = {}) {
  told?.(bar, rows.length ? momentsOf(rows, { scale, ...how }) : [], { last: Math.max(places - 1, 1), steps, unit });
}

/** One scale for all rows, which is logarithmic when they span much: the function, the lowest value that it tells apart, and the highest. */
function scaleOf(rows) {
  const all = rows.flat().filter(Number.isFinite), high = all.reduce((a, b) => Math.max(a, b), -Infinity), least = all.reduce((a, b) => Math.min(a, b), Infinity);
  // A gap that has become zero has no logarithm. It is as good as the smallest one that is told apart.
  const above = Math.max(all.reduce((a, b) => (b > 0 ? Math.min(a, b) : a), Infinity), high * FINEST), powers = least >= 0 && high / above > WIDE, low = powers ? above : least;
  return { f: powers ? (v) => Math.log(Math.max(v, low)) : (v) => v, low, high };
}

/**
 * rows: for every strip its values, one for each place of the bar. All strips share one scale.
 * what: what the colour stands for
 * places: how many places the bar has, if some of them are still to come
 * names, held, steps, unit: for the moments of the run, see `showMoments`
 */
export function showCourse(bar, rows, { what, places, ruler, ...moments } = {}) {
  const kept = rows.filter((row) => row.some(Number.isFinite)), { f, low, high } = scaleOf(kept), room = f(high) - f(low) || 1;
  showMoments(bar, rows, { places, scale: f, ...moments });
  paintCourse(bar, kept.map((row) => {
    const last = Math.max((places ?? row.length) - 1, 1);
    return (part) => {
      const at = Math.round(part * last);
      if (at >= row.length && places) return null;
      const value = row[Math.min(at, row.length - 1)];
      // A run that has diverged is as far from the minimum as can be.
      return Number.isFinite(value) ? 1 - (f(value) - f(low)) / room : 0;
    };
  }), { what: what && `Colour of the bar: ${what}. Red is the highest value, violet the lowest.`, ruler });
}

onTheme(() => { for (const [bar, { rows, ...rest }] of painted) paintCourse(bar, rows, rest); });
