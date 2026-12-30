// Many small maps of the same surface, each with the way of one algorithm.
import { prepare } from "../core/neurons.js";
import { isLight } from "../core/theme.js";

const GAP = 10, WORDS = 46, LEAST = 104, LEVELS = 9;

/** Where the maps lie. All of them are seen at once if they do not get too small for that. */
export function layOut(width, height, count) {
  const sizes = Array.from({ length: count }, (_, k) => {
    const columns = k + 1, across = (width - (columns - 1) * GAP) / columns, rows = Math.ceil(count / columns);
    return { columns, across, size: Math.min(across, height / rows - WORDS - GAP) };
  });
  const best = sizes.reduce((a, b) => (b.size > a.size ? b : a));
  const columns = best.size >= LEAST ? best.columns : Math.max(Math.floor((width + GAP) / (LEAST + GAP)), 2);
  const size = best.size >= LEAST ? best.size : (width - (columns - 1) * GAP) / columns;
  const left = (width - columns * size - (columns - 1) * GAP) / 2, down = size + WORDS + GAP;
  return { size, height: Math.ceil(count / columns) * down, at: (i) => [left + (i % columns) * (size + GAP), Math.floor(i / columns) * down] };
}

/** The surface from above. Its colours follow the order of the heights, with lines of equal height. */
export function groundOf({ cost }) {
  const n = cost.length, colors = ["--depth-0", "--depth-1", "--depth-2", "--depth-3", "--depth-4"].map(colorOf);
  const sorted = Float64Array.from(cost.flat()).sort();
  const rank = (value) => {
    let low = 0, high = sorted.length;
    while (low < high) { const middle = (low + high) >> 1; if (sorted[middle] < value) low = middle + 1; else high = middle; }
    return low / (sorted.length - 1);
  };
  const canvas = new OffscreenCanvas(n, n), pen = canvas.getContext("2d"), image = pen.createImageData(n, n);
  const ranks = cost.map((row) => row.map(rank));
  ranks.forEach((row, i) => row.forEach((part, j) => {
    const place = Math.min(part, 1) * (colors.length - 1), k = Math.min(Math.floor(place), colors.length - 2);
    const level = Math.floor(part * LEVELS), edge = level !== Math.floor((row[j + 1] ?? part) * LEVELS) || level !== Math.floor((ranks[i + 1]?.[j] ?? part) * LEVELS);
    // The ways have to stand out, so the ground steps back towards the page.
    const rgb = colors[k].map((from, c) => { const full = from + (place - k) * (colors[k + 1][c] - from); return isLight() ? 255 - (255 - full) * (edge ? 1.05 : 0.8) : full * (edge ? 0.56 : 0.78); });
    image.data.set([...rgb, 255], 4 * ((n - 1 - i) * n + j));
  }));
  pen.putImageData(image, 0, 0);
  return canvas;
}

function colorOf(name) {
  const text = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return [1, 3, 5].map((k) => parseInt(text.slice(k, k + 2), 16));
}

const partOf = (axis, w) => (w - axis[0]) / (axis.at(-1) - axis[0]);

export function drawMaps(canvas, { size, at }, { grid, ground, runs, start, facts }, steps, chosen) {
  const { pen } = prepare(canvas), style = getComputedStyle(document.documentElement), colors = new Map();
  const paint = (name) => colors.get(name) ?? colors.set(name, style.getPropertyValue(name)).get(name);
  runs.forEach((run, i) => {
    const [left, top] = at(i), k = steps[i];
    const place = (w0, w1) => [left + size * partOf(grid.w0, w0), top + size * (1 - partOf(grid.w1, w1))];
    const dot = ([x, y], radius, color) => { pen.beginPath(); pen.arc(x, y, radius, 0, 7); pen.fillStyle = color; pen.fill(); };
    pen.save();
    pen.beginPath();
    pen.roundRect(left, top, size, size, 2);
    pen.clip();
    pen.drawImage(ground, left, top, size, size);
    for (const [w0, w1] of facts.minimum.places) {
      const [x, y] = place(w0, w1);
      Object.assign(pen, { strokeStyle: paint("--strong"), lineWidth: 1.2 });
      pen.beginPath();
      pen.moveTo(x - 4, y); pen.lineTo(x + 4, y); pen.moveTo(x, y - 4); pen.lineTo(x, y + 4);
      pen.stroke();
    }
    drawOthers(pen, run, k, place, paint(run.color), dot);
    pen.beginPath();
    for (let step = 0; step <= k; step++) pen.lineTo(...place(run.w0[step], run.w1[step]).map(near));
    Object.assign(pen, { lineJoin: "round", strokeStyle: paint("--rim"), lineWidth: 3.6 });
    pen.stroke();
    Object.assign(pen, { strokeStyle: paint(run.color), lineWidth: 1.8 });
    pen.stroke();
    dot(place(...start), 2.5, paint("--strong"));
    dot(place(run.w0[k], run.w1[k]).map(near), 4.8, paint("--rim"));
    dot(place(run.w0[k], run.w1[k]).map(near), 3.4, paint(run.color));
    pen.restore();
    if (i !== chosen) return;
    pen.beginPath();
    pen.roundRect(left + 1, top + 1, size - 2, size - 2, 2);
    Object.assign(pen, { strokeStyle: paint("--strong"), lineWidth: 2 });
    pen.stroke();
  });
}

/** A canvas cannot draw to places without end. Far outside of its map nobody sees the difference. */
const near = (pixel) => Math.min(Math.max(pixel, -1e5), 1e5);

/** The other places the algorithm has in mind: a flock, or the corners of a figure. */
function drawOthers(pen, { others }, k, place, color, dot) {
  if (!others) return;
  const { count, places, shape } = others, seen = [];
  for (let n = 0; n < count; n++) {
    const [w0, w1] = places.subarray(2 * (k * count + n));
    if (Number.isFinite(w0)) seen.push(place(w0, w1).map(near));
  }
  if (!seen.length) return;
  if (shape !== "ring") return seen.forEach((at) => dot(at, 1.7, color));
  pen.beginPath();
  for (const at of seen) pen.lineTo(...at);
  pen.closePath();
  Object.assign(pen, { strokeStyle: color, lineWidth: 1.4 });
  pen.stroke();
}

/** The place on the surface under a point of the canvas, or null between the maps. */
export function placeAt({ size, at }, { grid, runs }, x, y) {
  for (let i = 0; i < runs.length; i++) {
    const [left, top] = at(i), u = (x - left) / size, v = 1 - (y - top) / size;
    if (u >= 0 && u <= 1 && v >= 0 && v <= 1) return [grid.w0, grid.w1].map((axis, k) => axis[0] + [u, v][k] * (axis.at(-1) - axis[0]));
  }
  return null;
}
