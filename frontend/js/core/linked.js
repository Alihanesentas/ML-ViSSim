// What is pointed at on a page. Every view says it here and shows what the others say: the charts (core/plot.js), the equations
// of the step (core/math-beside.js, and the screen Math of the lab), and the picture. Nobody needs to know the others.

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
 * The charts over the steps of a run lead the page. While a step is pointed at, all of the page shows it, and without the pointer the page
 * goes back to where it was. A click, a drag or a key stays. Gives a function: the steps that have a picture, in their order, become
 * what `plot` takes as `time`.
 */
export function chartTime({ state, play, setFrame }) {
  let before = null;
  const go = (k, stays) => {
    // What is playing goes on, unless somebody clicks.
    if (state.playing && !stays) { before = null; return false; }
    if (k === null) {
      const back = before;
      before = null;
      if (back && back.run === state.run) setFrame(back.frame);
      return true;
    }
    if (stays) play(false);
    if (stays || before?.run !== state.run) before = { run: state.run, frame: stays ? k : state.frame };
    setFrame(k);
    return true;
  };
  return (places) => ({ places, go });
}

/** The number of the place that is nearest to `x`. */
export function nearest(places, x) {
  let best = 0;
  for (let k = 1; k < places.length; k++) if (Math.abs(places[k] - x) < Math.abs(places[best] - x)) best = k;
  return best;
}
