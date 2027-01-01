// A small chart for every column: what the model says along it, while all others stay where one row has them.
import { element, short } from "../core/format.js";
import { prepare } from "../core/neurons.js";
import { cssColor } from "../core/theme.js";
import { phone } from "../screens/phone.js";

const PLACES = 61, GAP = 14, HEAD = 20, FOOT = 5;
/** How wide a chart should be, as a part of its height. */
const SHAPE = 1.7;
/** On a phone two stand beside each other at most, on its side twice as many, each at least this high. More than fit are scrolled. */
const LOWEST = 79;

/** As many charts beside each other as makes them come nearest to that shape. */
export function gridOf(count, width, height, most = count) {
  let best = { across: 1, off: Infinity };
  for (let across = 1; across <= Math.min(count, most); across++) {
    const down = Math.ceil(count / across), off = Math.abs(Math.log(width / across / (height / down) / SHAPE)) + 0.25 * (across * down - count) / count;
    if (off < best.off) best = { across, down, off };
  }
  return best;
}

export class Profiles {
  /** onmove(name, value): somebody drags the value of a column. onpoint(name or null): somebody points at its chart */
  constructor(host, { onmove, onpoint = () => {} }) {
    Object.assign(this, { host, onmove, onpoint, names: [], before: null });
    this.canvas = element("canvas", { "aria-hidden": "true" });
    host.classList.add("profiles");
    host.append(this.canvas);
  }

  /**
   * columns: [{ name, low, high }], at: the value of every column that the others are held at
   * lines: [{ color, predict(values, count), dashed, faint, band }], heights: [lowest, highest] of the charts
   */
  show(now) {
    // marked: the column that is spoken of elsewhere
    this.now = now;
    const names = now.columns.map(({ name }) => name);
    if (names.join("\n") !== this.names.join("\n")) this.#sliders(names);
    this.draw();
  }

  /** The sliders lie unseen over the charts, so keys, fingers and screen readers all work as with any other. */
  #sliders(names) {
    this.names = names;
    this.sliders = names.map((name, k) => {
      const slider = element("input", { type: "range", step: "any", "aria-label": name });
      slider.addEventListener("pointerenter", ({ pointerType }) => { if (pointerType !== "touch") this.onpoint(name); });
      slider.addEventListener("pointerleave", ({ pointerType }) => { if (pointerType !== "touch") this.onpoint(null); });
      const keep = () => { this.before ??= { ...this.now.at }; };
      slider.addEventListener("input", () => { keep(); this.held = name; this.onmove(name, slider.valueAsNumber); });
      for (const kind of ["change", "pointerup", "blur"]) slider.addEventListener(kind, () => { this.before = this.held = null; this.draw(); });
      for (const kind of ["focus", "blur"]) slider.addEventListener(kind, () => { this.focus = kind === "focus" && slider.matches(":focus-visible") ? k : null; this.draw(); });
      return slider;
    });
    this.host.replaceChildren(this.canvas, ...this.sliders);
  }

  draw() {
    if (!this.now || !this.canvas.isConnected) return;
    const small = phone.matches, most = small ? (innerWidth > 640 ? 4 : 2) : undefined, words = `${small ? 13 : 12}px Barlow, system-ui, sans-serif`;
    this.canvas.style.height = small ? `${Math.max(this.host.clientHeight, LOWEST * Math.ceil(this.now.columns.length / most))}px` : "";
    const { columns, at, lines, heights: [low, high], marked } = this.now, { pen, width, height } = prepare(this.canvas);
    if (width < 80 || height < 60) return;
    const [ink, soft, grid] = ["--ink", "--soft", "--grid"].map((name) => `rgb(${cssColor(name)})`), left = 34;
    const { across, down } = gridOf(columns.length, width - left, height, most), wide = (width - left + GAP) / across - GAP, tall = height / down;
    const large = tall > 150, foot = large ? 22 : FOOT;
    pen.font = words;
    pen.lineJoin = "round";
    columns.forEach(({ name, low: from, high: to }, k) => {
      const x0 = left + (k % across) * (wide + GAP), y0 = Math.floor(k / across) * tall + HEAD, h = tall - HEAD - foot - 6;
      const x = (v) => x0 + (wide * (v - from)) / (to - from || 1), y = (v) => y0 + h * (1 - (v - low) / (high - low || 1));
      const slider = this.sliders[k];
      Object.assign(slider, { min: from, max: to });
      if (slider.valueAsNumber !== at[name]) slider.value = at[name];
      slider.setAttribute("aria-valuetext", `${name} ${short(at[name], 3)}`);
      Object.assign(slider.style, { left: `${x0}px`, top: `${y0 - HEAD}px`, width: `${wide}px`, height: `${tall - 4}px` });
      // Only as many lines as one needs to compare the heights.
      pen.lineWidth = 1;
      pen.strokeStyle = grid;
      for (const v of ticks(low, high)) { pen.beginPath(); pen.moveTo(x0, Math.round(y(v)) + 0.5); pen.lineTo(x0 + wide, Math.round(y(v)) + 0.5); pen.stroke(); }
      if (k % across === 0) { pen.fillStyle = soft; pen.textAlign = "right"; let last = Infinity; for (const v of ticks(low, high)) if (last - y(v) > 13) { last = y(v); pen.fillText(short(v, 2), x0 - 6, last + 4); } }
      pen.save();
      pen.beginPath();
      pen.rect(x0, y0 - 2, wide, h + 4);
      pen.clip();
      const places = Float64Array.from({ length: PLACES }, (_, i) => from + ((to - from) * i) / (PLACES - 1));
      const line = ({ predict, color, dashed }, others, alpha) => {
        const said = predict({ ...others, [name]: places }, PLACES);
        pen.beginPath();
        places.forEach((v, i) => { if (Number.isFinite(said[i])) pen.lineTo(x(v), Math.min(Math.max(y(said[i]), -1e4), 1e4)); });
        Object.assign(pen, { strokeStyle: color, lineWidth: dashed ? 1.25 : 2, globalAlpha: alpha });
        pen.setLineDash(dashed ? [4, 4] : []);
        pen.stroke();
      };
      // A band around a line: { places, low, high } for every column.
      for (const { band, color } of lines) {
        const { places: at, low: below, high: above } = band?.[name] ?? {};
        if (!at) continue;
        pen.beginPath();
        at.forEach((v, i) => pen.lineTo(x(v), y(above[i])));
        for (let i = at.length - 1; i >= 0; i--) pen.lineTo(x(at[i]), y(below[i]));
        pen.closePath();
        Object.assign(pen, { fillStyle: color, globalAlpha: 0.2 });
        pen.fill();
      }
      // While one column is dragged, the others keep a trace of where they were.
      if (this.before && name !== this.held) for (const one of lines) if (!one.dashed && !one.faint) line(one, this.before, 0.32);
      for (const one of lines) line(one, at, one.dashed ? 0.9 : one.faint ? 0.4 : 1);
      pen.setLineDash([]);
      pen.globalAlpha = 1;
      pen.restore();
      const held = Math.min(Math.max(x(at[name]), x0), x0 + wide);
      Object.assign(pen, { strokeStyle: ink, lineWidth: 1, globalAlpha: 0.55 });
      pen.beginPath(); pen.moveTo(held, y0 - 2); pen.lineTo(held, y0 + h + 2); pen.stroke();
      pen.globalAlpha = 1;
      const [first] = lines, here = first.predict({ ...at }, 1)[0];
      if (here >= low && here <= high) { pen.beginPath(); pen.arc(held, y(here), 3.5, 0, 7); pen.fillStyle = first.color; pen.fill(); }
      pen.fillStyle = ink;
      pen.textAlign = "left";
      pen.font = `${this.focus === k ? "600 " : ""}13px Barlow, system-ui, sans-serif`;
      pen.fillText(cut(pen, name, wide - 44), x0, y0 - 7);
      pen.font = words;
      pen.fillStyle = soft;
      pen.textAlign = "right";
      pen.fillText(short(at[name], 3), x0 + wide, y0 - 7);
      if (large) { pen.textAlign = "left"; pen.fillText(short(from, 3), x0, y0 + h + 18); pen.textAlign = "right"; pen.fillText(short(to, 3), x0 + wide, y0 + h + 18); }
      if (marked === name) { pen.fillStyle = ink; pen.fillRect(x0, y0 - 3, Math.min(pen.measureText(name).width, wide - 44) + 2, 1); }
      if (this.focus === k) { pen.strokeStyle = ink; pen.strokeRect(x0 - 4.5, y0 - HEAD + 0.5, wide + 9, tall - 6); }
    });
  }
}

function cut(pen, text, room) {
  if (pen.measureText(text).width <= room) return text;
  while (text.length > 1 && pen.measureText(`${text}…`).width > room) text = text.slice(0, -1);
  return `${text}…`;
}

/** Two or three round heights. */
function ticks(low, high) {
  const rough = (high - low) / 2, unit = 10 ** Math.floor(Math.log10(rough)), step = [1, 2, 5, 10].map((n) => n * unit).findLast((n) => n <= rough) ?? unit, found = [];
  if (!(rough > 0)) return [low];
  for (let v = Math.ceil(low / step) * step; v <= high + 1e-9 * step; v += step) found.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return found.length > 4 ? found.filter((_, i) => i % 2 === 0) : found;
}

/** The row that lies nearest to the middle of all columns: a real one, and an ordinary one. */
export function middleRow(columns, count) {
  const lists = Object.values(columns).map((xs) => {
    const sorted = [...xs].sort((a, b) => a - b), middle = sorted[count >> 1], wide = sorted[Math.floor(0.75 * (count - 1))] - sorted[Math.floor(0.25 * (count - 1))] || 1;
    return (i) => ((xs[i] - middle) / wide) ** 2;
  });
  let best = 0, least = Infinity;
  for (let i = 0; i < count; i++) {
    const far = lists.reduce((sum, one) => sum + one(i), 0);
    if (far < least) [best, least] = [i, far];
  }
  return best;
}
