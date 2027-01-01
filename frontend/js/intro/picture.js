// What all pictures of the introduction are drawn with: a canvas as large as its frame, the colours of the page, and axes.
import { bytes } from "../core/page.js";
import { drawAxes, readPlaces } from "../core/paper.js";
import { cssColor, onTheme } from "../core/theme.js";

const MOST = 2; // pixels of the canvas for one of the page. More is not seen, and a phone has to draw them all.
let known = new Map();
onTheme(() => { known = new Map(); });

/** A colour of the page by its name, as the canvas wants it. */
export function ink(name, alpha = 1) {
  if (!known.has(name)) known.set(name, cssColor(name).join(" "));
  return `rgb(${known.get(name)} / ${alpha})`;
}
/** The same as three numbers. */
export const rgb = (name) => (ink(name), known.get(name).split(" ").map(Number));
/** Ten colours for ten groups, and the first ones are those of the runs in the lab. */
export const GROUPS = ["--run-1", "--run-2", "--run-3", "--run-4", "--run-5", "--run-6", "--way-1", "--way-6", "--way-5", "--violet"];

/** A canvas that fills a frame. `draw` is called again whenever the frame has another size. */
export function flat(frame, draw) {
  const canvas = document.createElement("canvas"), pen = canvas.getContext("2d"), sheet = { canvas, pen, wide: 0, high: 0, top: 0 };
  frame.append(canvas);
  readPlaces(canvas);
  sheet.fit = () => {
    const { clientWidth: wide, clientHeight: high } = frame, sharp = Math.min(devicePixelRatio || 1, MOST);
    if (wide === sheet.wide && high === sheet.high) return;
    const style = getComputedStyle(frame), room = (name) => parseFloat(style.getPropertyValue(name)) || 0;
    // What lies over the picture at its upper edge leaves the rest free.
    Object.assign(sheet, { wide, high, top: room("--over") });
    Object.assign(canvas, { width: Math.round(wide * sharp), height: Math.round(high * sharp) });
    pen.setTransform(sharp, 0, 0, sharp, 0, 0);
  };
  sheet.clear = () => pen.clearRect(0, 0, sheet.wide, sheet.high);
  sheet.dot = (x, y, radius) => { pen.beginPath(); pen.arc(x, y, radius, 0, 7); pen.fill(); };
  new ResizeObserver(() => { sheet.fit(); draw(); }).observe(frame);
  sheet.fit();
  return sheet;
}

/** Numbers that were kept as two bytes each, see backend/tests/unit/record_slides.py. */
export function unpacked({ most, values }) {
  const raw = bytes(values);
  return Float32Array.from(new Int16Array(raw.buffer, raw.byteOffset, raw.length / 2), (v) => (v / 32767) * most);
}
export const between = (a, b, part) => a + (b - a) * part;
export const inside = (v, low = 0, high = 1) => Math.min(Math.max(v, low), high);
/** From 0 to 1, slow at both ends. */
export const gentle = (v) => { const t = inside(v); return t * t * (3 - 2 * t); };

/**
 * The axes of a figure, as on every page of the lab. x, y: from where to where they go. Without y, both have the same scale, and x says how
 * far it is from the middle to the nearer edge. Gives back where a pair of numbers lies, and frame(), which comes last: it clears what reaches too far.
 */
export function axes(sheet, { x, y, names }) {
  const { pen, wide, high, top, canvas } = sheet, roomy = wide > 620;
  const left = roomy ? 52 : 38, right = wide - (roomy ? 28 : 16), bottom = high - (roomy ? 36 : 28), above = top + 6, middle = [(left + right) / 2, (above + bottom) / 2];
  const scale = Math.min(right - left, bottom - above) / 2 / (y ? 1 : x), [x0, x1] = y ? x : [-1, 1].map((way) => (way * (right - left)) / 2 / scale), [y0, y1] = y ?? [-1, 1].map((way) => (way * (bottom - above)) / 2 / scale);
  const px = (v) => left + ((right - left) * (v - x0)) / (x1 - x0), py = (v) => bottom - ((bottom - above) * (v - y0)) / (y1 - y0);
  const frame = () => {
    const style = getComputedStyle(canvas);
    drawAxes(pen, {
      left, top: above, right, bottom, width: wide, height: high, soft: rgb("--soft"), names, font: style.fontFamily, serif: style.getPropertyValue("--large"),
      at: ([a, b]) => [px(a), py(b)], place: (a, b) => [x0 + ((a - left) * (x1 - x0)) / (right - left), y0 + ((bottom - b) * (y1 - y0)) / (bottom - above)],
    });
  };
  return { px, py, left, right, top: above, bottom, middle, scale, frame };
}
export function line(pen, points, color, width = 2, dash = []) {
  pen.strokeStyle = color; pen.lineWidth = width; pen.lineJoin = "round"; pen.setLineDash(dash);
  pen.beginPath();
  points.forEach(([x, y], k) => (k ? pen.lineTo(x, y) : pen.moveTo(x, y)));
  pen.stroke();
  pen.setLineDash([]);
}

/** A field of colours behind the points: `color(x, y)` gives red, green, blue and how strong, for every few pixels. */
export function field(sheet, { middle, scale, step, soft }, color) {
  const { pen, wide, high } = sheet, columns = Math.ceil(wide / step), rows = Math.ceil(high / step);
  const small = (sheet.small ??= document.createElement("canvas")), draft = small.getContext("2d");
  if (small.width !== columns || small.height !== rows) Object.assign(small, { width: columns, height: rows });
  const image = draft.createImageData(columns, rows);
  for (let j = 0, at = 0; j < rows; j++) for (let i = 0; i < columns; i++, at += 4) color(((i + 0.5) * step - middle[0]) / scale, (middle[1] - (j + 0.5) * step) / scale, image.data, at);
  draft.putImageData(image, 0, 0);
  pen.imageSmoothingEnabled = soft;
  pen.imageSmoothingQuality = "high";
  pen.drawImage(small, 0, 0, columns * step, rows * step);
  pen.imageSmoothingEnabled = true;
}
