// The model of the lab beside the method of a page, where both learn y from the same rows: core/context.js brings the rows, and this the model.
// The lab puts a function `mine` on the frame, and calls the event "mine" in the page whenever the model, its step or a fixed feature is another one.
import { context } from "./context.js";
import { contour, joined } from "./contour.js";
import { rgba } from "./paper.js";

/** { step, last, says(columns): what it says at places of the columns of the page }, or nothing. */
export function mine() {
  try { return window.frameElement?.mine?.() ?? null; } catch { return null; /* Another site has framed this page. */ }
}
export const onMine = (draw) => window.addEventListener("mine", () => draw());
/** What its line is called in a legend. */
export const wordsOfMine = () => { const own = mine(); return own && `your model, step ${own.step} of ${own.last}`; };

/** From the numbers of a column to the field of a page, and back, as services/data/given.py scales them. */
function scaleOf(values, edge) {
  const low = values.reduce((a, b) => Math.min(a, b), Infinity), high = values.reduce((a, b) => Math.max(a, b), -Infinity), middle = (low + high) / 2, half = (high - low) / 2 || 1;
  return { into: (v) => ((v - middle) / half) * edge, back: (v) => middle + (v / edge) * half };
}

const kept = new WeakMap();
/** The same model at the same step is asked only once, however often its picture is drawn. */
function once(own, sign, make) {
  const lines = kept.get(own) ?? kept.set(own, new Map()).get(own);
  if (!lines.has(sign)) lines.set(sign, make());
  return lines.get(sign);
}

/** Its curve over one feature, in a picture whose rows go from -across to across, and their y from -up to up. */
export function myCurve({ across, up, from = -across, to = across }, count = 201) {
  const own = mine(), given = own && context();
  if (!given?.y || given.names.length !== 1) return null;
  return once(own, `${across} ${up} ${from} ${to}`, () => {
    const x = scaleOf(given.rows.map(([v]) => v), across), y = scaleOf(given.y, up), places = Array.from({ length: count }, (_, k) => from + ((to - from) * k) / (count - 1)), said = own.says([Float64Array.from(places, x.back)]);
    return [places.map((at, k) => [at, y.into(said[k])]).filter(([, v]) => Number.isFinite(v))];
  });
}

/** Where its answer changes from one class to the other, in a picture from -reach to reach whose rows go from -edge to edge. */
export function myBorder({ edge, reach }, side = 91) {
  const own = mine(), given = own && context();
  if (!given?.y || given.names.length !== 2) return null;
  return once(own, `${edge} ${reach}`, () => {
    const scales = [0, 1].map((k) => scaleOf(given.rows.map((row) => row[k]), edge)), place = ([column, row]) => [reach * ((2 * column) / (side - 1) - 1), reach * (1 - (2 * row) / (side - 1))];
    const all = Array.from({ length: side * side }, (_, i) => place([i % side, Math.floor(i / side)])), said = own.says(scales.map(({ back }, k) => Float64Array.from(all, (at) => back(at[k]))));
    return joined(contour(Array.from(said, (v) => v - 0.5), side, 0)).map((line) => line.map(place));
  });
}

/** Dashed, so that nobody takes it for the line of the method, and with a rim that parts it from what is below. */
export function drawMine(pen, lines, at, { ink, stage }) {
  if (!lines?.length) return;
  pen.save();
  pen.lineCap = "butt";
  pen.lineJoin = "round";
  pen.beginPath();
  for (const line of lines) line.forEach((place, k) => pen[k ? "lineTo" : "moveTo"](...at(place)));
  for (const [color, width] of [[rgba(stage, 0.7), 5], [rgba(ink), 2.2]]) { pen.setLineDash([9, 6]); Object.assign(pen, { strokeStyle: color, lineWidth: width }); pen.stroke(); }
  pen.restore();
}
