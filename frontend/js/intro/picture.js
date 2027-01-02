// What all pictures of the introduction are drawn with: a canvas as large as its frame, the colours of the page, and axes.
import { bytes } from "../core/page.js";
import { ACROSS, drawAxes, marksOf, readPlaces, UP, withoutAxes } from "../core/paper.js";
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

/** A canvas that fills a frame. `draw` is called again whenever the frame has another size. view: how the picture is held, see view.js */
export function flat(frame, draw, view = null) {
  const canvas = document.createElement("canvas"), pen = canvas.getContext("2d"), sheet = { canvas, pen, view, redraw: draw, wide: 0, high: 0, top: 0 };
  frame.append(canvas);
  readPlaces(canvas, frame);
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
 * The space of a picture around its middle. at(right, up, height) says where a place is on the sheet and how near it is to the viewer: the first
 * two in pixels, as seen from the front and not brought nearer, and the height from 0 to 1.
 */
export function spaceOf(sheet, middle = [sheet.wide / 2, sheet.top + (sheet.high - sheet.top) / 2]) {
  const { view, wide, high, top } = sheet, rise = Math.min(wide, high - top) * 0.42;
  if (!view) return { middle, rise, size: 1, bold: 1, lift: 0, flat: true, at: (x, y) => [middle[0] + x, middle[1] - y, 0] };
  view.middle = middle;
  // A height stands on its plane. What stands upright has the steps of the run behind each other.
  const at = (x, y, height = 0) => { const [a, b, near] = view.see(x, y, (height - 0.5) * rise * (view.up === "z" ? 1 : DEEP)); return [middle[0] + a, middle[1] - b, near]; };
  return { middle, rise, size: view.size, bold: view.bold, lift: view.lift, flat: view.flat, at };
}
const DEEP = 1.7; // how much deeper the time is than a height is high

/**
 * The axes of a figure, as on every page of the lab. x, y: from where to where they go. Without y, both have the same scale, and x says how
 * far it is from the middle to the nearer edge. tall: { name, marks: [[height, word], ...] } for the third axis, which shows when the picture is turned.
 * Gives back where a pair of numbers lies, at(x, y, height) for a turned one, place(x, y) for the way back from pixels (null if it is turned), and
 * frame(), which comes last: it clears what reaches too far.
 */
export function axes(sheet, { x, y, names, tall }) {
  const { pen, wide, high, top, canvas, view } = sheet, roomy = wide > 620;
  const left = roomy ? 52 : 38, right = wide - (roomy ? 28 : 16), bottom = high - (roomy ? 36 : 28), above = top + 6, middle = [(left + right) / 2, (above + bottom) / 2];
  const scale = Math.min(right - left, bottom - above) / 2 / (y ? 1 : x), [x0, x1] = y ? x : [-1, 1].map((way) => (way * (right - left)) / 2 / scale), [y0, y1] = y ?? [-1, 1].map((way) => (way * (bottom - above)) / 2 / scale);
  // So many pixels are one of the axis, before the picture is brought nearer.
  const [sx, sy] = [(right - left) / (x1 - x0), (bottom - above) / (y1 - y0)], [cx, cy] = [(x0 + x1) / 2, (y0 + y1) / 2];
  const space = spaceOf(sheet, middle), at = (a, b, height) => space.at((a - cx) * sx, (b - cy) * sy, height);
  const { size } = space, [ox, oy] = at(cx, cy), px = (v) => ox + (v - cx) * sx * size, py = (v) => oy - (v - cy) * sy * size;
  const place = (a, b) => [cx + (a - ox) / sx / size, cy - (b - oy) / sy / size], range = { x: [x0, x1], y: [y0, y1] };
  const frame = () => {
    if (!space.flat) {
      withoutAxes(canvas);
      return cage(sheet, space, [
        { ends: [(x0 - cx) * sx, (x1 - cx) * sx], name: names[0], marks: marksOf(x0, x1, ACROSS(right - left) / 1.6).filter(({ long }) => long).map(({ value }) => [(value - cx) * sx, value]) },
        { ends: [(y0 - cy) * sy, (y1 - cy) * sy], name: names[1], marks: marksOf(y0, y1, UP(bottom - above) / 1.4).filter(({ long }) => long).map(({ value }) => [(value - cy) * sy, value]) },
        { ends: [0, 1], name: tall?.name ?? "", marks: tall?.marks ?? [] },
      ]);
    }
    const style = getComputedStyle(canvas);
    drawAxes(pen, {
      left, top: above, right, bottom, width: wide, height: high, soft: rgb("--soft"), names, font: style.fontFamily, serif: style.getPropertyValue("--large"),
      at: ([a, b]) => [px(a), py(b)], place,
    });
  };
  return { ...space, middle: [px(0), py(0)], px, py, at, place: (a, b) => (space.flat ? place(a, b) : null), range, left, right, top: above, bottom, scale: scale * size, frame };
}

/** The axes of a turned picture: the plane it stands on with its numbers at the nearer edges, and the upright one at the left. */
export function cage(sheet, { at }, sides) {
  const { pen, canvas, view } = sheet, style = getComputedStyle(canvas), serif = style.getPropertyValue("--large"), upright = view.up === "z" ? 2 : 1, ground = [0, 1, 2].filter((k) => k !== upright);
  const corner = (...where) => { const place = [0, 0, 0]; where.forEach(([k, v]) => { place[k] = v; }); return at(...place); };
  const low = sides[upright].ends[0], [one, other] = ground, [seen] = spread(at);
  const word = (v) => (typeof v === "number" ? String(Number(v.toPrecision(6))).replace("-", "−") : v);
  const stroke = (a, b, alpha) => { pen.strokeStyle = ink("--soft", alpha); pen.lineWidth = 1; pen.beginPath(); pen.moveTo(a[0], a[1]); pen.lineTo(b[0], b[1]); pen.stroke(); };
  const write = (said, [x, y], [dx, dy], far, name) => {
    pen.font = name ? `italic 16px ${serif}` : `12px ${style.fontFamily}`;
    pen.fillStyle = ink(name ? "--ink" : "--soft"); pen.textAlign = "center"; pen.textBaseline = "middle";
    const half = pen.measureText(word(said)).width / 2;
    // A narrow picture has no room beside it.
    pen.fillText(word(said), inside(x + dx * (far + (name ? half : 0)), half + 3, sheet.wide - half - 3), y + dy * far);
  };
  pen.save();
  for (const [k, across] of [[one, other], [other, one]]) {
    const { ends, marks, name } = sides[k], rims = sides[across].ends;
    // The nearer one of the two edges has the numbers.
    const middle = (ends[0] + ends[1]) / 2, [a, b] = rims.map((rim) => corner([k, middle], [across, rim], [upright, low])), near = a[2] > b[2] ? 0 : 1, rim = rims[near], [from, to] = near ? [a, b] : [b, a];
    const long = Math.hypot(to[0] - from[0], to[1] - from[1]) || 1, out = [(to[0] - from[0]) / long, (to[1] - from[1]) / long];
    for (const edge of rims) stroke(corner([k, ends[0]], [across, edge], [upright, low]), corner([k, ends[1]], [across, edge], [upright, low]), 0.6);
    for (const [v, said] of marks) {
      const foot = corner([k, v], [across, rim], [upright, low]);
      stroke(foot, corner([k, v], [across, rims[1 - near]], [upright, low]), 0.12);
      stroke(foot, [foot[0] + out[0] * 5, foot[1] + out[1] * 5], 0.6);
      write(said, foot, out, 17);
    }
    if (name) write(name, corner([k, middle], [across, rim], [upright, low]), out, 40, true);
  }
  const { ends, marks, name } = sides[upright], corners = sides[one].ends.flatMap((a) => sides[other].ends.map((b) => [[one, a], [other, b]]));
  const edge = corners.reduce((best, now) => (corner(...now, [upright, low])[0] < corner(...best, [upright, low])[0] ? now : best));
  if (seen && marks.length) {
    stroke(corner(...edge, [upright, ends[0]]), corner(...edge, [upright, ends[1]]), 0.6);
    for (const [v, said] of marks) { const foot = corner(...edge, [upright, v]); stroke(foot, [foot[0] - 5, foot[1]], 0.6); write(said, foot, [-1, 0], 18); }
    if (name) write(name, corner(...edge, [upright, ends[1]]), [0, -1], 16, true);
  }
  pen.restore();
}
/** How many pixels a height is high on the sheet, if it can be told apart at all. */
const spread = (at) => { const a = at(0, 0, 0), b = at(0, 0, 1); return [Math.hypot(a[0] - b[0], a[1] - b[1]) > 24]; };

const COARSER = [1, 0.7, 0.5], SLOW = 26; // ms between two pictures
/** How fine the field may be: a computer that cannot keep up gets fewer pieces while something moves, and all of them at rest. */
function fineness(sheet) {
  const now = performance.now(), passed = now - (sheet.before ?? -1e9);
  sheet.before = now;
  if (passed < 200) sheet.slow = Math.max((sheet.slow ?? 0) + (passed > SLOW ? 1 : -1), 0);
  if (sheet.slow > 5 && (sheet.rough ?? 0) < COARSER.length - 1) Object.assign(sheet, { rough: (sheet.rough ?? 0) + 1, slow: 0 });
  clearTimeout(sheet.sharpen);
  if (!sheet.rough || sheet.rests) return 1;
  sheet.sharpen = setTimeout(() => { sheet.rests = true; sheet.redraw(); sheet.rests = false; }, 180);
  return COARSER[sheet.rough];
}

/**
 * A hilly field in a turned picture. tell(x, y) gives its height from 0 to 1 and its colour. What is nearer is drawn later and hides what is behind it.
 * dots: [{ x, y, draw() }], each drawn when its place on the field is reached
 */
export function hills(sheet, { at, range }, most, tell, dots = []) {
  const fine = fineness(sheet), [columns, rows] = most.map((count) => Math.round(count * fine)), { pen, view } = sheet, [x0, x1] = range.x, [y0, y1] = range.y, dx = (x1 - x0) / columns, dy = (y1 - y0) / rows, [, , toward] = view.ways;
  const all = Array.from({ length: (columns + 1) * (rows + 1) }, (_, n) => { const x = x0 + (n % (columns + 1)) * dx, y = y0 + Math.floor(n / (columns + 1)) * dy, [height, color] = tell(x, y); return { height, color, spot: at(x, y, height) }; });
  const waiting = new Map();
  for (const dot of dots) {
    const i = inside(Math.floor((dot.x - x0) / dx), 0, columns - 1), j = inside(Math.floor((dot.y - y0) / dy), 0, rows - 1), key = j * columns + i;
    waiting.has(key) ? waiting.get(key).push(dot) : waiting.set(key, [dot]);
  }
  const order = (count, way) => Array.from({ length: count }, (_, k) => (way >= 0 ? k : count - 1 - k)), acrosses = order(columns, toward[0]);
  pen.save();
  pen.lineWidth = 0.8; pen.lineJoin = "round";
  for (const j of order(rows, toward[1])) for (const i of acrosses) {
    const n = j * (columns + 1) + i, a = all[n], b = all[n + 1], c = all[n + columns + 2], d = all[n + columns + 1];
    // Light from the left and behind, so that a slope is seen as one.
    const light = 1 + inside((a.height + d.height - b.height - c.height) * 0.9 + (a.height + b.height - c.height - d.height) * 0.5, -0.35, 0.35);
    const tone = [0, 1, 2].map((k) => Math.min(((a.color[k] + b.color[k] + c.color[k] + d.color[k]) / 4) * light, 255) | 0);
    pen.fillStyle = pen.strokeStyle = `rgb(${tone[0]} ${tone[1]} ${tone[2]})`;
    pen.beginPath(); pen.moveTo(a.spot[0], a.spot[1]); pen.lineTo(b.spot[0], b.spot[1]); pen.lineTo(c.spot[0], c.spot[1]); pen.lineTo(d.spot[0], d.spot[1]); pen.closePath();
    pen.fill(); pen.stroke();
    for (const dot of waiting.get(j * columns + i) ?? []) dot.draw();
  }
  pen.restore();
}
/** A colour over the ground of the picture, as strong as `much` says. */
export const over = (color, ground, much) => color.map((v, k) => between(ground[k], v, much));

export function line(pen, points, color, width = 2, dash = []) {
  pen.strokeStyle = color; pen.lineWidth = width; pen.lineJoin = "round"; pen.setLineDash(dash);
  pen.beginPath();
  // Where a place is missing, the line begins again behind it.
  points.forEach((one, k) => { if (one) pen[k && points[k - 1] ? "lineTo" : "moveTo"](one[0], one[1]); });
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
