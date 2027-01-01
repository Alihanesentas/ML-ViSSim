// What all pictures of the introduction are drawn with: a canvas as large as its frame, the colours of the page, and axes.
import { bytes } from "../core/page.js";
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
  const canvas = document.createElement("canvas"), pen = canvas.getContext("2d"), sheet = { canvas, pen, wide: 0, high: 0, top: 0, tall: 0 };
  frame.append(canvas);
  sheet.fit = () => {
    const { clientWidth: wide, clientHeight: high } = frame, sharp = Math.min(devicePixelRatio || 1, MOST);
    if (wide === sheet.wide && high === sheet.tall) return;
    const style = getComputedStyle(frame), room = (name) => parseFloat(style.getPropertyValue(name)) || 0;
    // What lies over the picture at its upper and lower edge leaves the middle free: from top to high. tall is the whole of it.
    Object.assign(sheet, { wide, tall: high, top: room("--over"), high: high - room("--under") });
    Object.assign(canvas, { width: Math.round(wide * sharp), height: Math.round(high * sharp) });
    pen.setTransform(sharp, 0, 0, sharp, 0, 0);
  };
  sheet.clear = () => pen.clearRect(0, 0, sheet.wide, sheet.tall);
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

/** Axes as quiet lines over the whole picture. Gives back where a pair of numbers lies. */
export function axes(sheet, { x: [x0, x1], y: [y0, y1], across, up, names: [nameX, nameY] }) {
  const { pen, wide, high, top } = sheet, edge = { left: wide > 620 ? 64 : 34, right: wide > 620 ? 48 : 16, top: top + 22, bottom: 34 };
  const px = (x) => edge.left + ((wide - edge.left - edge.right) * (x - x0)) / (x1 - x0), py = (y) => high - edge.bottom - ((high - edge.top - edge.bottom) * (y - y0)) / (y1 - y0);
  pen.lineWidth = 1;
  pen.font = "12px Barlow, sans-serif";
  pen.textBaseline = "middle";
  const text = (v) => String(+v.toFixed(2)).replace("-", "−");
  for (const y of up) {
    pen.strokeStyle = ink("--grid", y === 0 ? 1 : 0.7);
    pen.beginPath(); pen.moveTo(edge.left, py(y)); pen.lineTo(wide - edge.right, py(y)); pen.stroke();
    pen.fillStyle = ink("--soft"); pen.textAlign = "right"; pen.fillText(text(y), edge.left - 8, py(y));
  }
  pen.textAlign = "center";
  for (const x of across) pen.fillText(text(x), px(x), high - edge.bottom + 16);
  pen.font = 'italic 16px "STIX Two Text", serif';
  pen.fillStyle = ink("--ink");
  pen.fillText(nameX, wide - edge.right, high - edge.bottom - 12);
  pen.textAlign = "left";
  pen.fillText(nameY, edge.left + 2, edge.top - 12);
  return { px, py, edge };
}
export function line(pen, points, color, width = 2, dash = []) {
  pen.strokeStyle = color; pen.lineWidth = width; pen.lineJoin = "round"; pen.setLineDash(dash);
  pen.beginPath();
  points.forEach(([x, y], k) => (k ? pen.lineTo(x, y) : pen.moveTo(x, y)));
  pen.stroke();
  pen.setLineDash([]);
}

/** A field of colours behind the points: `color(x, y)` gives red, green, blue and how strong, for every few pixels. */
export function field(sheet, { scale, step, soft }, color) {
  const { pen, wide, high, top, tall } = sheet, columns = Math.ceil(wide / step), rows = Math.ceil(tall / step);
  const small = (sheet.small ??= document.createElement("canvas")), draft = small.getContext("2d");
  if (small.width !== columns || small.height !== rows) Object.assign(small, { width: columns, height: rows });
  const image = draft.createImageData(columns, rows), middle = [wide / 2, top + (high - top) / 2];
  for (let j = 0, at = 0; j < rows; j++) for (let i = 0; i < columns; i++, at += 4) color(((i + 0.5) * step - middle[0]) / scale, (middle[1] - (j + 0.5) * step) / scale, image.data, at);
  draft.putImageData(image, 0, 0);
  pen.imageSmoothingEnabled = soft;
  pen.imageSmoothingQuality = "high";
  pen.drawImage(small, 0, 0, columns * step, rows * step);
  pen.imageSmoothingEnabled = true;
  return middle;
}
