// The rows of a table as dots on a plane, near each other where they are alike. A click chooses one of them.
import { prepare } from "../core/neurons.js";
import { readPlaces, withoutAxes } from "../core/paper.js";
import { cssLight } from "../core/spectrum.js";
import { cssColor } from "../core/theme.js";
import { axed } from "../screens/shared.js";

const EDGE = 14, NEAR = 18, COLORS = ["--run-1", "--run-2", "--run-3", "--run-4", "--run-5", "--run-6"];

/** From too low over right to too high: blue, grey and orange. The middle can be seen as well, because a dot lies alone on the ground. */
function tones() {
  const [low, middle, high] = ["--run-1", "--soft", "--run-2"].map(cssColor);
  return Array.from({ length: 33 }, (_, k) => { const p = k / 16 - 1, end = p < 0 ? low : high; return `rgb(${middle.map((none, c) => Math.round(none + (end[c] - none) * Math.abs(p) ** 0.8))})`; });
}

export class RowMap {
  /** onpick(i): somebody has chosen a row. onpoint(i or null): somebody points at one */
  constructor(canvas, { onpick, onpoint }) {
    this.canvas = canvas;
    readPlaces(canvas);
    let there = null;
    const point = (row) => { if (row !== there) onpoint?.(there = row); };
    canvas.addEventListener("pointermove", (event) => { const box = canvas.getBoundingClientRect(); if (event.pointerType !== "touch") point(this.#nearest(event.clientX - box.left, event.clientY - box.top)); });
    canvas.addEventListener("pointerleave", () => point(null));
    canvas.addEventListener("click", (event) => {
      const box = canvas.getBoundingClientRect(), row = this.#nearest(event.clientX - box.left, event.clientY - box.top);
      if (row !== null) onpick(row);
    });
  }

  /**
   * places: [[x, y], ...], chosen: the row that is marked
   * parts: for every row where its colour lies, from 0 to 1, or groups: the number of its group
   * scale: { high, low }, the numbers at both ends of the spectrum. Without it the parts are signed, and their middle is zero
   * lit: only the rows of this group stand out
   * names: of the two axes, if these have a meaning. plain: each is stretched by itself. curve: { points, color } lies over the rows
   * ways: { column: [x, y] }, how far one step of a column leads. Only a straight map has them.
   */
  show(now) {
    this.now = now;
    this.draw();
  }

  #nearest(left, top) {
    let best = null, least = NEAR;
    this.at?.forEach(([x, y], i) => { const far = Math.hypot(x - left, y - top); if (far < least) [best, least] = [i, far]; });
    return best;
  }

  draw() {
    if (!this.now || !this.canvas.isConnected) return;
    const { places, parts, groups, scale, lit = null, chosen, ways, names, plain, curve } = this.now;
    const ends = [0, 1].map((k) => places.reduce(([low, high], at) => [Math.min(low, at[k]), Math.max(high, at[k])], [Infinity, -Infinity])).map(([low, high]) => { const room = 0.05 * (high - low || 1); return [low - room, high + room]; });
    const sheet = names ? axed(this.canvas, ...ends, names, { equal: !plain, scale }) : this.#free(ends), { pen, width, height } = sheet, place = sheet.at;
    if (width < 40 || height < 40 || sheet.ok === false) return;
    this.at = places.map(place);
    const radius = Math.min(Math.max(Math.sqrt((width * height) / places.length) / 9, 2), 4.5);
    const colors = groups ? COLORS.map((name) => `rgb(${cssColor(name)})`) : scale ? Array.from({ length: 33 }, (_, k) => cssLight(1 - k / 32)) : tones();
    pen.strokeStyle = `rgb(${cssColor("--stage")})`;
    pen.lineWidth = 0.75;
    this.at.forEach(([x, y], i) => {
      pen.beginPath();
      pen.arc(x, y, radius, 0, 7);
      pen.fillStyle = groups?.[i] < 0 ? `rgb(${cssColor("--soft")})` : colors[groups ? groups[i] % colors.length : Math.round(32 * Math.min(Math.max(parts[i], 0), 1))];
      pen.globalAlpha = lit === null || groups[i] === lit ? 1 : 0.18;
      pen.fill();
      pen.stroke();
    });
    pen.globalAlpha = 1;
    const ink = `rgb(${cssColor("--ink")})`;
    if (ways) this.#ways(pen, ways, place, Math.min(width, height) * 0.36, ink);
    if (curve) {
      Object.assign(pen, { strokeStyle: `rgb(${cssColor(curve.color)})`, lineWidth: 2.5, lineJoin: "round" });
      pen.beginPath();
      for (const at of curve.points) if (Number.isFinite(at[1])) pen.lineTo(...place(at));
      pen.stroke();
    }
    if (chosen !== null && this.at[chosen]) {
      pen.beginPath();
      pen.arc(...this.at[chosen], radius + 4, 0, 7);
      Object.assign(pen, { strokeStyle: ink, lineWidth: 1.75 });
      pen.stroke();
    }
    sheet.axes?.();
  }

  /** A map whose numbers say nothing fills the picture and has no axes. */
  #free([[left, right], [bottom, top]]) {
    withoutAxes(this.canvas);
    const { pen, width, height } = prepare(this.canvas), unit = Math.min((width - 2 * EDGE) / (right - left), (height - 2 * EDGE) / (top - bottom));
    return { pen, width, height, at: ([x, y]) => [width / 2 + (x - (left + right) / 2) * unit, height / 2 - (y - (bottom + top) / 2) * unit] };
  }

  /** From the middle of all rows, where each column leads. Short ones have hardly a say in this picture. */
  #ways(pen, ways, place, long, ink) {
    const [x0, y0] = place([0, 0]), most = Math.max(...Object.values(ways).map(([x, y]) => Math.hypot(x, y))), told = [];
    Object.assign(pen, { font: "12px Barlow, system-ui, sans-serif", lineWidth: 1 });
    for (const [name, [x, y]] of Object.entries(ways).sort(([, a], [, b]) => Math.hypot(...b) - Math.hypot(...a))) {
      const size = Math.hypot(x, y) / most;
      if (size < 0.35) break;
      const end = [x0 + (x / most) * long, y0 - (y / most) * long], at = [end[0] + (x < 0 ? -6 : 6), end[1] + 4];
      Object.assign(pen, { strokeStyle: ink, fillStyle: ink, globalAlpha: 0.75 });
      pen.beginPath(); pen.moveTo(x0, y0); pen.lineTo(...end); pen.stroke();
      pen.globalAlpha = 1;
      if (told.some(([a, b]) => Math.abs(a - at[0]) < 40 && Math.abs(b - at[1]) < 13)) continue;
      told.push(at);
      pen.textAlign = x < 0 ? "right" : "left";
      Object.assign(pen, { strokeStyle: `rgb(${cssColor("--stage")})`, lineWidth: 3 });
      pen.strokeText(name, ...at);
      pen.fillText(name, ...at);
      pen.lineWidth = 1;
    }
  }
}
