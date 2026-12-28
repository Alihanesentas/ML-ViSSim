// What a model says everywhere over two columns, with the rows of the data on it in the same colours.
import { short } from "../core/format.js";
import { prepare } from "../core/neurons.js";

const SIDE = 72, STEPS = 14;
const MIX = [[51, 140, 237], [44, 50, 54], [231, 102, 36]];

/** From blue over grey to orange, in steps, so that lines of the same height can be seen. */
function colorOf(part) {
  const p = (Math.min(Math.floor(Math.min(Math.max(part, 0), 1) * STEPS), STEPS - 1) + 0.5) / STEPS * 2 - 1, end = p < 0 ? MIX[0] : MIX[2];
  return MIX[1].map((none, c) => Math.round(none + (end[c] - none) * Math.abs(p) ** 0.8));
}

/**
 * rows: { columns, y }, names: the two columns that are shown
 * predict: gives a list of predictions for the values of every column
 */
export function drawMap(canvas, { rows, names, used, predict }) {
  const { pen, width, height } = prepare(canvas), [a, b] = names, edge = { left: 46, right: 12, top: 8, bottom: 34 };
  const spans = names.map((name) => { const xs = rows.columns[name], low = Math.min(...xs), high = Math.max(...xs), room = 0.04 * (high - low || 1); return [low - room, high + room]; });
  const wide = width - edge.left - edge.right, tall = height - edge.top - edge.bottom;
  if (wide < 40 || tall < 40) return;
  const place = (k, i) => spans[k][0] + ((spans[k][1] - spans[k][0]) * (i + 0.5)) / SIDE, count = SIDE * SIDE;
  const grid = Object.fromEntries(used.map((name) => { const xs = rows.columns[name]; return [name, xs.reduce((sum, x) => sum + x, 0) / xs.length]; }));
  grid[a] = Float64Array.from({ length: count }, (_, i) => place(0, i % SIDE));
  grid[b] = Float64Array.from({ length: count }, (_, i) => place(1, SIDE - 1 - Math.floor(i / SIDE)));
  const found = predict(grid, count), low = Math.min(...rows.y), high = Math.max(...rows.y), part = (v) => (v - low) / (high - low || 1);
  const sheet = new OffscreenCanvas(SIDE, SIDE), ink = sheet.getContext("2d"), image = ink.createImageData(SIDE, SIDE);
  found.forEach((v, i) => { const color = Number.isFinite(v) ? colorOf(part(v)) : [16, 20, 21]; image.data.set([...color, 215], 4 * i); });
  ink.putImageData(image, 0, 0);
  pen.clearRect(0, 0, width, height);
  pen.imageSmoothingEnabled = false;
  pen.drawImage(sheet, edge.left, edge.top, wide, tall);
  const x = (v) => edge.left + (wide * (v - spans[0][0])) / (spans[0][1] - spans[0][0]), y = (v) => edge.top + tall * (1 - (v - spans[1][0]) / (spans[1][1] - spans[1][0]));
  rows.y.forEach((v, i) => {
    pen.beginPath();
    pen.arc(x(rows.columns[a][i]), y(rows.columns[b][i]), 4, 0, 7);
    pen.fillStyle = `rgb(${colorOf(part(v))})`;
    pen.strokeStyle = "#efefef";
    pen.fill();
    pen.stroke();
  });
  pen.fillStyle = "#a0a7a9";
  pen.font = "12px system-ui, sans-serif";
  for (const [k, name] of names.entries()) {
    const [from, to] = spans[k];
    pen.textAlign = k ? "right" : "center";
    for (const q of [0.05, 0.5, 0.95]) {
      const v = from + (to - from) * q;
      if (k) pen.fillText(short(v, 2), edge.left - 6, y(v) + 4);
      else pen.fillText(short(v, 2), x(v), height - 18);
    }
    pen.fillStyle = "#efefef";
    if (k) { pen.save(); pen.translate(12, edge.top + tall / 2 - 26); pen.rotate(-Math.PI / 2); pen.fillText(name, 0, 0); pen.restore(); } else pen.fillText(name, edge.left + wide / 2, height - 3);
    pen.fillStyle = "#a0a7a9";
  }
  return { low, high };
}
