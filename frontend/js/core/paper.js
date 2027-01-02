// The plane as a sheet with rules: where a place is on the picture, and what several pages draw on it.
import { element, short } from "./format.js";
import { isLight } from "./theme.js";

const EDGE = { top: 60, side: 18 };

/** A colour of the page as [red, green, blue]. */
export function readColor(host, name) {
  const probe = element("i", { style: `color:var(${name})` });
  host.append(probe);
  const color = getComputedStyle(probe).color.match(/[\d.]+/g).slice(0, 3).map(Number);
  probe.remove();
  return color;
}

export const rgba = (color, alpha = 1) => `rgba(${color.map(Math.round)}, ${alpha})`;

/** Between two colours. */
export const blend = (a, b, part) => a.map((v, i) => v + (b[i] - v) * part);

/**
 * The colours of a field, from nothing to its strongest place, as 256 times three bytes. Halfway a colour does not only
 * get darker, it also turns a little: an orange that is only dimmed would be brown.
 */
export function glowing(color, base) {
  // On paper a colour does not glow. It is put on ever thicker.
  if (isLight()) return Uint8ClampedArray.from({ length: 3 * 256 }, (_, i) => base[i % 3] + (color[i % 3] - base[i % 3]) * (Math.floor(i / 3) / 255) ** 1.15);
  const [red, green, blue] = color, warm = red > blue;
  const deep = warm ? [74, 40, 38] : [28, 50, 88], middle = warm ? [red * 0.72, green * 0.62, blue * 0.78] : [red * 0.6, green * 0.72, blue * 0.78];
  const stops = [base, blend(base, deep, 0.85), middle, color], table = new Uint8ClampedArray(3 * 256);
  for (let k = 0; k < 256; k++) {
    const at = (k / 255) * (stops.length - 1), low = Math.min(Math.floor(at), stops.length - 2);
    table.set(blend(stops[low], stops[low + 1], at - low), 3 * k);
  }
  return table;
}

/** Numbers as far apart as they can be read, for a distance that is `wide` from one end to the other: 1, 2 or 5 times a power of ten. */
const gapOf = (wide, most) => { const power = 10 ** Math.floor(Math.log10(wide / most)); return power * [1, 2, 5, 10].find((n) => n * power * most >= wide); };
/** The next smaller one. */
const finer = (gap) => gap / (Math.round(gap / 10 ** Math.floor(Math.log10(gap) + 1e-9)) === 5 ? 2.5 : 2);
/** How many short ticks lie between two long ones: every one of them stands at a round number too. */
const partsOf = (gap) => (Math.round(gap / 10 ** Math.floor(Math.log10(gap) + 1e-9)) === 2 ? 4 : 5);

/** The round numbers between two ends, at most so many gaps of them, and the places of the short ticks between them. */
export function marksOf(from, to, most) {
  if (!(to > from)) return [];
  let gap = gapOf(to - from, most);
  // One number alone says nothing about the distances.
  while (Math.floor(to / gap + 1e-9) - Math.ceil(from / gap - 1e-9) < 1) gap = finer(gap);
  const parts = partsOf(gap), found = [];
  for (let k = Math.ceil((from * parts) / gap - 1e-6); (k * gap) / parts <= to + 1e-9 * gap; k++) found.push({ value: (k * gap) / parts, long: k % parts === 0 });
  return found;
}

/** How many gaps there are on a side that is so many pixels long. */
export const ACROSS = (wide) => Math.max(wide / 90, 3), UP = (high) => Math.max(high / 60, 3);
const text = (v) => (Math.abs(v) >= 1e5 ? short(v, 3) : String(Number(v.toPrecision(6))).replace("-", "−"));

/**
 * The axes of a figure around a flat picture: a closed frame with ticks that point inwards, the numbers outside it, and
 * nothing of the picture beyond it.
 *
 * frame: { left, top, right, bottom } on the picture
 * at, place: from the plane to the picture, and back
 * names: what stands at the ends of both axes
 * ticks, numbers: whether the axis across and the one that goes up have them
 * size: of the numbers
 * alone: whether the picture has only these axes. Otherwise nothing around them is cleared
 */
export function drawAxes(pen, { left, top, right, bottom, width, height, at, place, font, serif, soft, names = [], ticks = [true, true], numbers = ticks, alone = true, size = 12 }) {
  if (alone) for (const box of [[0, 0, width, top], [0, bottom, width, height - bottom], [0, 0, left, height], [right, 0, width - right, height]]) pen.clearRect(...box);
  const [low, up] = place(left, top), [high, down] = place(right, bottom);
  const marks = [
    marksOf(low, high, ACROSS(right - left)).map((one) => ({ ...one, x: at([one.value, down])[0] })),
    marksOf(down, up, UP(bottom - top)).map((one) => ({ ...one, x: at([low, one.value])[1] })),
  ].map((found, k) => (ticks[k] ? found : []));
  pen.save();
  pen.setLineDash([]);
  pen.globalAlpha = 1;
  pen.lineWidth = 1;
  pen.lineCap = "butt";
  pen.strokeStyle = rgba(soft, 0.75);
  pen.beginPath();
  pen.rect(Math.round(left) + 0.5, Math.round(top) + 0.5, Math.round(right - left) - 1, Math.round(bottom - top) - 1);
  const tick = (x, y, dx, dy) => { pen.moveTo(x, y); pen.lineTo(x + dx, y + dy); };
  for (const { x, long } of marks[0]) for (const [y, way] of [[bottom, -1], [top, 1]]) if (x > left + 2 && x < right - 2) tick(Math.round(x) + 0.5, y, 0, way * (long ? 7 : 4));
  for (const { x: y, long } of marks[1]) for (const [x, way] of [[left, 1], [right, -1]]) if (y > top + 2 && y < bottom - 2) tick(x, Math.round(y) + 0.5, way * (long ? 7 : 4), 0);
  pen.stroke();
  pen.font = `italic 15px ${serif}`;
  // A name that is longer than the numbers stands above the frame, or takes the place of the last numbers.
  const [end, start] = [0, 1].map((k) => (names[k] ? pen.measureText(names[k]).width : 0)), above = start > left - 9;
  pen.fillStyle = rgba(soft, 0.95);
  pen.textAlign = "right";
  if (names[0]) pen.fillText(names[0], right, bottom + 17);
  if (names[1] && !above) pen.fillText(names[1], left - 7, top + 12);
  pen.textAlign = "left";
  if (names[1] && above) pen.fillText(names[1], 2, top - 8);
  pen.font = `${size}px ${font}`;
  pen.textAlign = "center";
  if (numbers[0]) for (const { value, x, long } of marks[0]) {
    const half = pen.measureText(text(value)).width / 2;
    if (long && x - half > left - 12 && x + half < (names[0] ? right - end - 6 : Math.min(right + 14, width - 2))) pen.fillText(text(value), x, bottom + 16);
  }
  pen.textAlign = "right";
  if (numbers[1]) for (const { value, x: y, long } of marks[1]) if (long && y > top + (names[1] && !above ? 24 : -2) && y < bottom + 2) pen.fillText(text(value), Math.max(left - 7, pen.measureText(text(value)).width + 2), y + 4);
  pen.restore();
  if (alone) framed.set(pen.canvas, { left, top, right, bottom, width, height, place, names });
}

/** The axes that every picture has at this moment. */
const framed = new WeakMap();
export const withoutAxes = (canvas) => framed.delete(canvas);

/** Says in the corner of the axes which place the pointer is at, as exactly as a pixel can tell it. The pointer may belong to what lies around the canvas. */
export function readPlaces(canvas, host = canvas) {
  const told = element("output", { class: "place", hidden: true, "aria-hidden": "true" });
  canvas.after(told);
  host.addEventListener("pointerleave", () => { told.hidden = true; });
  host.addEventListener("pointermove", ({ clientX, clientY, pointerType }) => {
    const axes = framed.get(canvas), box = canvas.getBoundingClientRect(), x = clientX - box.left, y = clientY - box.top;
    told.hidden = !axes || pointerType === "touch" || x < axes.left || x > axes.right || y < axes.top || y > axes.bottom;
    if (told.hidden) return;
    const here = axes.place(x, y), next = axes.place(x + 1, y + 1);
    const words = here.map((v, i) => v.toFixed(Math.min(Math.max(Math.ceil(-Math.log10(Math.abs(next[i] - v))), 0), 6)).replace("-", "−"));
    told.replaceChildren(...words.map((word, i) => element("span", {}, element("i", {}, axes.names[i] ?? ["x", "y"][i]), ` ${word}`)));
    Object.assign(told.style, { right: `${axes.width - axes.right + 10}px`, bottom: `${axes.height - axes.bottom + 8}px` });
  });
}

export class Paper {
  constructor(canvas) {
    this.canvas = canvas;
    this.reach = 2;
  }

  /** Clears the sheet and measures it. Says whether there is room to draw. */
  prepare() {
    const { canvas } = this, { clientWidth: width, clientHeight: height } = canvas, sharp = Math.min(devicePixelRatio, 2);
    const size = [Math.round(width * sharp), Math.round(height * sharp)];
    if (canvas.width !== size[0] || canvas.height !== size[1]) [canvas.width, canvas.height] = size;
    this.pen = canvas.getContext("2d");
    this.pen.setTransform(sharp, 0, 0, sharp, 0, 0);
    this.pen.clearRect(0, 0, width, height);
    // On a phone the bar for playing is higher.
    const bottom = document.getElementById("player").offsetHeight + 30, room = Math.min(width - 2 * EDGE.side, height - EDGE.top - bottom);
    Object.assign(this, { width, height, sharp, bottom, unit: room / (2 * this.reach), middle: [width / 2, EDGE.top + (height - EDGE.top - bottom) / 2] });
    return room > 40;
  }

  /** From the plane to the picture, and back. */
  at([a, b]) { return [this.middle[0] + a * this.unit, this.middle[1] - b * this.unit]; }
  place(x, y) { return [(x - this.middle[0]) / this.unit, (this.middle[1] - y) / this.unit]; }

  /** Thin rules at whole numbers, so that places can be read off. */
  rules(colors) {
    const { pen, width, height } = this, [low] = this.place(0, 0), high = -low;
    pen.strokeStyle = rgba(colors.soft, 0.13);
    pen.lineWidth = 1;
    const line = (...ends) => { pen.beginPath(); pen.moveTo(ends[0], ends[1]); pen.lineTo(ends[2], ends[3]); pen.stroke(); };
    for (let v = Math.ceil(low); v <= high; v++) { const [x] = this.at([v, 0]); line(x, 0, x, height); }
    for (let v = Math.ceil(this.place(0, height)[1]); v <= this.place(0, 0)[1]; v++) { const y = this.at([0, v])[1]; line(0, y, width, y); }
  }

  /** The axes around the sheet. They are drawn last, over everything that reaches too far. */
  axes({ soft }) {
    const { pen, width, height } = this, style = getComputedStyle(this.canvas);
    drawAxes(pen, {
      left: 36, top: EDGE.top - 10, right: width - 14, bottom: height - this.bottom + 8, width, height, soft, names: ["x₁", "x₂"],
      at: (one) => this.at(one), place: (x, y) => this.place(x, y), font: style.fontFamily, serif: style.getPropertyValue("--large"),
    });
  }

  /** Gaussians as soft clouds of their own shape, with lines at one and two standard deviations.
   * each: { centre, spread, color, strong } */
  clouds(list) {
    const { pen, unit } = this;
    const each = list.map(({ centre, spread: [[a, b], [, c]], ...rest }) => {
      const l = Math.sqrt(a), m = b / l, n = Math.sqrt(Math.max(c - m * m, 0)), [x, y] = this.at(centre);
      return { ...rest, turn: [l * unit, -m * unit, 0, -n * unit, x, y] };
    });
    for (const { color, strong, turn } of each) {
      pen.save();
      pen.transform(...turn);
      const cloud = pen.createRadialGradient(0, 0, 0, 0, 0, 3);
      for (let r = 0; r <= 3; r += 0.25) cloud.addColorStop(r / 3, rgba(color, 0.42 * strong * (Math.exp((-r * r) / 2) - Math.exp(-4.5))));
      pen.fillStyle = cloud;
      pen.beginPath();
      pen.arc(0, 0, 3, 0, 7);
      pen.fill();
      pen.restore();
    }
    for (const { color, strong, turn } of each) {
      for (const [r, alpha] of [[1, 0.75], [2, 0.4]]) {
        pen.save();
        pen.transform(...turn);
        pen.beginPath();
        pen.arc(0, 0, r, 0, 2 * Math.PI);
        pen.restore();
        pen.strokeStyle = rgba(color, alpha * strong);
        pen.lineWidth = 1.25;
        pen.stroke();
      }
    }
  }

  cross(place, colors) {
    const { pen } = this, [x, y] = this.at(place);
    pen.strokeStyle = rgba(colors.ink, 0.8);
    pen.lineWidth = 1.25;
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      pen.beginPath();
      pen.moveTo(x + 4 * dx, y + 4 * dy);
      pen.lineTo(x + 12 * dx, y + 12 * dy);
      pen.stroke();
    }
  }
}
