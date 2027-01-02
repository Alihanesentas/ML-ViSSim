// What is pointed at on a page. Every view says it here and shows what the others say: the charts (core/plot.js), the equations
// of the step (core/math-beside.js, and the screen Math of the lab), and the picture. Nobody needs to know the others.

import { element } from "./format.js";

let now = null;
const views = new Set();
const sign = (mark) => (mark ? JSON.stringify([mark.line, mark.at, mark.row, mark.part]) : "");

/**
 * mark: null, or what belongs to what is pointed at, as far as it is known: {
 *   line: the name of a line in the charts,
 *   at: [[x, y], ...], places in the picture,
 *   part: what the page calls a part of its picture, such as { group: 2 },
 *   row: the key of a line of the equations
 * }
 * from: who says it: "chart", "picture" or "equations"
 */
export function point(mark, from) {
  if (sign(mark) === sign(now)) return;
  now = mark;
  for (const view of views) view(mark, from);
}
export const pointed = () => now;

/** show(mark, from) is called with everything that is pointed at from now on. */
export function onPointed(show) {
  views.add(show);
  return () => views.delete(show);
}

/** Whether both speak of the same line of a chart, part or place of the picture. Places come rounded to four digits. */
export function belongs(one, other) {
  if (!one || !other) return false;
  if (one.line !== undefined && one.line === other.line) return true;
  if (one.part && other.part && JSON.stringify(one.part) === JSON.stringify(other.part)) return true;
  return !!one.at?.some((a) => other.at?.some((b) => a.every((v, i) => Math.abs(v - b[i]) < 1e-4)));
}
// The lab shows the equations of a page in a window of its own, and asks here.
Object.assign(globalThis, { linked: { point, pointed, onPointed } });

/**
 * Rings over a flat picture, around the places that are pointed at in another view. `at` tells where a place lies on the canvas, and may
 * say null. `of` tells which places a mark has, if they are not those of the plane, and `size` how wide a ring is. Gives a function that
 * puts them in their place again, for when the picture has changed.
 */
export function ringsOver(canvas, at, { of = (mark) => mark.at, size = () => 20 } = {}) {
  const layer = element("div", { class: "rings", "aria-hidden": "true" });
  canvas.after(layer);
  const show = () => layer.replaceChildren(...((now && of(now)) ?? []).flatMap((place) => { const spot = at(place); return spot ? [element("i", { style: `left:${spot[0].toFixed(1)}px;top:${spot[1].toFixed(1)}px;--wide:${size()}px` })] : []; }));
  onPointed(show);
  return show;
}

/**
 * The charts over the steps of a run lead the page. While a step is pointed at, all of the page shows it, and without the pointer the page
 * goes back to where it was. A click, a drag or a key stays. Gives a function: the steps that have a picture, in their order, become
 * what `plot` takes as `time`.
 *
 * now: what setFrame needs to come back to this moment
 * run: what the steps belong to. Nobody goes back to a step of another run
 */
export function chartTime({ state, play, setFrame, now: where = () => [state.frame], run = () => state.run }) {
  let before = null;
  const go = (k, stays) => {
    // What is playing goes on, unless somebody clicks.
    if (state.playing && !stays) { before = null; return false; }
    if (k === null) {
      const back = before;
      before = null;
      if (back && back.run === run()) setFrame(...back.at);
      return true;
    }
    // Where somebody goes on purpose, there is nothing to come back to.
    if (stays) { play(false); before = null; }
    else if (before?.run !== run()) before = { run: run(), at: where() };
    setFrame(k);
    return true;
  };
  return (places) => (places?.length > 1 ? { places, go } : undefined);
}

/** The number of the place that is nearest to `x`. */
export function nearest(places, x) {
  let best = 0;
  for (let k = 1; k < places.length; k++) if (Math.abs(places[k] - x) < Math.abs(places[best] - x)) best = k;
  return best;
}
