// Small things that several screens need.
import { short } from "../core/format.js";
import { prepare } from "../core/neurons.js";
import { drawAxes, rgba } from "../core/paper.js";
import { cssLight } from "../core/spectrum.js";
import { cssColor } from "../core/theme.js";
import { phone } from "./phone.js";

/** Above the frame stands the name of the axis that goes up, below it are the numbers. */
const ABOVE = 24, BELOW = 24, AFTER = 12, LEAST = 30, SCALE = { wide: 10, gap: 10, room: 44 };

/**
 * A picture with the axes of a figure. x and y tell where a number lies on it and `place` which numbers lie at a place of it. Call axes() last:
 * it draws the frame and cuts off what reaches beyond it.
 *
 * across, up: [lowest, highest]. names: of both axes. equal: a step is as long on one axis as on the other, and the frame shows more of one of them
 * left: room for words in place of numbers. ticks: which axes have any. scale: { high, low } beside the picture, for dots in the colours of the spectrum
 */
export function axed(canvas, across, up, names, { equal = false, left: beside, after = AFTER, ticks, scale } = {}) {
  const { pen, width, height } = prepare(canvas), style = getComputedStyle(canvas), font = style.fontFamily, size = phone.matches ? 13 : 12;
  pen.font = `${size}px ${font}`;
  const shown = scale && width > 260, left = beside ?? Math.max(...up.map((v) => pen.measureText(short(v, 3)).width), LEAST - 9) + 11, right = width - (shown ? SCALE.wide + SCALE.gap + SCALE.room : after), top = ABOVE, bottom = height - BELOW;
  let [[low0, high0], [low1, high1]] = [across, up];
  const units = [(right - left) / (high0 - low0 || 1), (bottom - top) / (high1 - low1 || 1)];
  if (equal) {
    const unit = Math.min(...units), half = [(right - left) / unit / 2, (bottom - top) / unit / 2], middle = [(low0 + high0) / 2, (low1 + high1) / 2];
    [[low0, high0], [low1, high1]] = middle.map((v, k) => [v - half[k], v + half[k]]);
    units.fill(unit);
  }
  const x = (v) => left + (v - low0) * units[0], y = (v) => bottom - (v - low1) * units[1];
  return {
    pen, width, height, left, right, top, bottom, x, y, ok: right - left > 40 && bottom - top > 30,
    at: ([a, b]) => [x(a), y(b)], place: (a, b) => [low0 + (a - left) / units[0], low1 + (bottom - b) / units[1]],
    /** Inside the frame, also if the number is not. */
    within: (v, room = 4) => Math.min(Math.max(y(v), top + room), bottom - room),
    axes() {
      drawAxes(pen, { left, top, right, bottom, width, height, at: this.at, place: this.place, font, serif: style.getPropertyValue("--large"), soft: cssColor("--soft"), names, size, ...(ticks ? { ticks } : {}) });
      if (shown) spectrumBeside(pen, scale, { from: right + SCALE.gap, top, bottom, font: `${size}px ${font}` });
    },
  };
}

/** The colour scale beside a figure: framed, red for the highest number and violet for the lowest. */
function spectrumBeside(pen, { high, low }, { from, top, bottom, font }) {
  const colors = pen.createLinearGradient(0, top, 0, bottom), soft = cssColor("--soft");
  for (let k = 0; k <= 24; k++) colors.addColorStop(k / 24, cssLight(k / 24));
  Object.assign(pen, { fillStyle: colors, strokeStyle: rgba(soft, 0.75), lineWidth: 1, globalAlpha: 1 });
  pen.fillRect(from, top, SCALE.wide, bottom - top);
  pen.strokeRect(Math.round(from) + 0.5, Math.round(top) + 0.5, SCALE.wide - 1, Math.round(bottom - top) - 1);
  Object.assign(pen, { fillStyle: rgba(soft, 0.95), font, textAlign: "left" });
  for (const part of [0, 0.5, 1]) {
    const at = Math.round(top + part * (bottom - top - 1)) + 0.5;
    pen.beginPath(); pen.moveTo(from + SCALE.wide, at); pen.lineTo(from + SCALE.wide + 4, at); pen.stroke();
    pen.fillText(short(high + part * (low - high), 2), from + SCALE.wide + 7, at + (part === 0 ? 8 : part === 1 ? 0 : 4));
  }
}

/** Predicted over true values. On the line a prediction is right. */
export function againstTruth(canvas, span, draw) {
  const sheet = axed(canvas, span, span, ["true y", "predicted"]), { pen, x, y } = sheet;
  if (!sheet.ok) return;
  Object.assign(pen, { strokeStyle: `rgb(${cssColor("--soft")})`, lineWidth: 1, globalAlpha: 0.7 });
  pen.beginPath(); pen.moveTo(x(span[0]), y(span[0])); pen.lineTo(x(span[1]), y(span[1])); pen.stroke();
  pen.globalAlpha = 1;
  draw(sheet);
  sheet.axes();
}

/** Dots at [x, y] of the picture. */
export function spots(pen, list, color, radius, alpha = 0.8) {
  Object.assign(pen, { fillStyle: color, globalAlpha: alpha });
  for (const at of list) { pen.beginPath(); pen.arc(...at, radius, 0, 7); pen.fill(); }
  pen.globalAlpha = 1;
}

/** The heights a chart of y goes over, with some room. */
export function heights(ys) {
  const low = ys.reduce((a, b) => Math.min(a, b), Infinity), high = ys.reduce((a, b) => Math.max(a, b), -Infinity), room = 0.06 * (high - low || 1);
  return [low - room, high + room];
}

const known = new WeakMap();

/** The middle and the width of every column of the table itself. Whatever compares columns first takes both away, as the backend does. */
export function widths(table) {
  if (!known.has(table)) known.set(table, Object.fromEntries(table.own.map((name) => [name, table.columns[name]]).map(([name, xs]) => {
    const middle = xs.reduce((a, b) => a + b, 0) / xs.length, wide = Math.sqrt(xs.reduce((sum, v) => sum + (v - middle) ** 2, 0) / xs.length);
    return [name, { middle, wide: wide || 1 }];
  })));
  return known.get(table);
}

/** One row in these units. */
export const evenRow = (table, row) => Object.entries(widths(table)).map(([name, { middle, wide }]) => [name, (table.columns[name][row] - middle) / wide]);

/**
 * How good answers are. With numbers it is R², the share of the ups and downs of y that is explained: 1 - left / all.
 * With two classes it is the share that is right, if everything above one half counts as a 1.
 */
export function goodness(ys, said, classes) {
  if (classes) return { share: ys.reduce((sum, v, i) => sum + ((said[i] > 0.5) === (v === 1) ? 1 : 0), 0) / ys.length };
  const mean = ys.reduce((a, b) => a + b, 0) / ys.length, left = ys.reduce((sum, v, i) => sum + (v - said[i]) ** 2, 0), all = ys.reduce((sum, v) => sum + (v - mean) ** 2, 0);
  return { left, all, share: 1 - left / all };
}

/** The same in words. */
export const goodnessOf = (share, classes) => (classes ? `${(100 * share).toFixed(1)} % right` : `R² ${share < -9 ? "far below 0" : (Math.round(100 * share) / 100 || 0).toFixed(2).replace("-", "−")}`);

/** Where the rows lie in two dimensions. One column needs no projection: its rows are drawn as y over x. */
export async function placesOf(desk, table, kind) {
  // Only the two directions of PCA are axes. UMAP and t-SNE keep who is near whom, and their numbers say nothing.
  if (table.own.length > 1) return { ...(await desk.ask("map_rows", { kind })), ...(kind === "pca" ? { names: ["PC 1", "PC 2"] } : {}) };
  const xs = table.columns[table.own[0]];
  return { places: table.y.map((y, i) => [xs[i], y]), names: [table.own[0], "y"], plain: true };
}

/** The first rows as the backend has sent them. */
export const firstOf = (list, some) => (list.length > some.length ? list.slice(0, some.length) : list);
