// What a model says everywhere over two columns, with the rows of the data on it in the same colours.
import { short } from "../core/format.js";
import { prepare } from "../core/neurons.js";
import { cssColor, onTheme } from "../core/theme.js";

const SIDE = 72, STEPS = 14;
const MIX = [[], [], []];
const mix = () => ["--run-1", "--none", "--run-2"].forEach((name, k) => MIX[k].splice(0, 3, ...cssColor(name)));
mix();
onTheme(mix);

/** From blue over grey to orange, in steps, so that lines of the same height can be seen. */
export function colorOf(part) {
  const p = (Math.min(Math.floor(Math.min(Math.max(part, 0), 1) * STEPS), STEPS - 1) + 0.5) / STEPS * 2 - 1, end = p < 0 ? MIX[0] : MIX[2];
  return MIX[1].map((none, c) => Math.round(none + (end[c] - none) * Math.abs(p) ** 0.8));
}

/**
 * One or more maps beside each other, or below each other where it is narrow.
 * maps: [{ title, predict, ends: gives the values of the two colours, or nothing for those of the data }]
 * rows: { columns, y }, names: the two columns that are shown, dots: whether the rows stand on it
 * still: where the columns that are not shown stay, if not in their middle, and mark: a place to be marked
 * ranges: the lowest and the highest value of a column, if it is not only the rows that say so
 * borders: lines across the map, each { name, at }
 * predict: gives a list of predictions for the values of every column
 */
export function drawMaps(canvas, { maps, ...all }) {
  const { pen, width, height } = prepare(canvas), upright = width < 560, count = maps.length;
  maps.forEach((map, k) => drawOne(pen, upright ? { across: 0, down: (k * height) / count, width, height: height / count } : { across: (k * width) / count, down: 0, width: width / count, height }, { ...all, ...map }));
}

function drawOne(pen, { across, down, width, height }, { rows, names, used, predict, title, ends, ranges, dots = true, still, mark, borders = [] }) {
  const [a, b] = names, edge = { left: 46, right: 12, top: title ? 24 : 8, bottom: 34 };
  const spans = names.map((name) => { if (ranges?.[name]) return ranges[name]; const xs = rows.columns[name], low = Math.min(...xs), high = Math.max(...xs), room = 0.04 * (high - low || 1); return [low - room, high + room]; });
  const wide = width - edge.left - edge.right, tall = height - edge.top - edge.bottom;
  if (wide < 40 || tall < 40) return;
  pen.save();
  pen.translate(across, down);
  const place = (k, i) => spans[k][0] + ((spans[k][1] - spans[k][0]) * (i + 0.5)) / SIDE, count = SIDE * SIDE;
  const grid = Object.fromEntries(used.map((name) => { const xs = rows.columns[name]; return [name, still?.[name] ?? xs.reduce((sum, x) => sum + x, 0) / xs.length]; }));
  grid[a] = Float64Array.from({ length: count }, (_, i) => place(0, i % SIDE));
  grid[b] = Float64Array.from({ length: count }, (_, i) => place(1, SIDE - 1 - Math.floor(i / SIDE)));
  const found = predict(grid, count), [low, high] = ends?.(found) ?? [Math.min(...rows.y), Math.max(...rows.y)], part = (v) => (v - low) / (high - low || 1);
  const [page, strong, soft] = ["--page", "--strong", "--soft"].map(cssColor);
  const sheet = new OffscreenCanvas(SIDE, SIDE), ink = sheet.getContext("2d"), image = ink.createImageData(SIDE, SIDE);
  found.forEach((v, i) => { const color = Number.isFinite(v) ? colorOf(part(v)) : page; image.data.set([...color, 215], 4 * i); });
  ink.putImageData(image, 0, 0);
  pen.imageSmoothingEnabled = false;
  pen.drawImage(sheet, edge.left, edge.top, wide, tall);
  const x = (v) => edge.left + (wide * (v - spans[0][0])) / (spans[0][1] - spans[0][0]), y = (v) => edge.top + tall * (1 - (v - spans[1][0]) / (spans[1][1] - spans[1][0]));
  pen.strokeStyle = `rgb(${strong})`;
  pen.setLineDash([5, 4]);
  for (const { name, at } of borders) {
    pen.beginPath();
    if (name === a) { pen.moveTo(x(at), edge.top); pen.lineTo(x(at), edge.top + tall); } else { pen.moveTo(edge.left, y(at)); pen.lineTo(edge.left + wide, y(at)); }
    pen.stroke();
  }
  pen.setLineDash([]);
  if (dots) rows.y.forEach((v, i) => {
    pen.beginPath();
    pen.arc(x(rows.columns[a][i]), y(rows.columns[b][i]), 4, 0, 7);
    pen.fillStyle = `rgb(${colorOf(part(v))})`;
    pen.strokeStyle = `rgb(${strong})`;
    pen.fill();
    pen.stroke();
  });
  if (mark) {
    pen.beginPath();
    pen.arc(x(mark[a]), y(mark[b]), 5, 0, 7);
    pen.strokeStyle = `rgb(${strong})`;
    pen.lineWidth = 1.5;
    pen.stroke();
  }
  pen.fillStyle = `rgb(${soft})`;
  pen.font = "12px system-ui, sans-serif";
  for (const [k, name] of names.entries()) {
    const [from, to] = spans[k];
    pen.textAlign = k ? "right" : "center";
    for (const q of [0.05, 0.5, 0.95]) {
      const v = from + (to - from) * q;
      if (k) pen.fillText(short(v, 2), edge.left - 6, y(v) + 4);
      else pen.fillText(short(v, 2), x(v), height - 18);
    }
    pen.fillStyle = `rgb(${strong})`;
    if (k && name.length > 2) { pen.save(); pen.translate(12, edge.top + tall / 2 - 26); pen.rotate(-Math.PI / 2); pen.fillText(name, 0, 0); pen.restore(); } else if (k) { pen.textAlign = "left"; pen.fillText(name, 4, edge.top + tall / 4 + 4); } else { pen.textAlign = "center"; pen.fillText(name, edge.left + wide / 2, height - 3); }
    pen.fillStyle = `rgb(${soft})`;
  }
  if (title) {
    pen.fillStyle = `rgb(${strong})`;
    pen.textAlign = "left";
    pen.fillText(typeof title === "function" ? title(found) : title, edge.left, 15);
  }
  pen.restore();
}
