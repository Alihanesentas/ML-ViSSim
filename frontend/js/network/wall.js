// Many networks next to each other. They follow the same plan and differ in one thing only: in the numbers
// they began with, so the wall shows how much was luck, or in the algorithm that trains them.
import { TONES, picture, prepare } from "../core/neurons.js";

const FOUND = 0.95; // so many new points right, and a network has found the rule
const TOP = 96, GAP = 12, LINE = 16;

/** How many networks have found the rule after a frame. */
export const found = ({ right_unseen: right }, k) => right[k].filter((share) => share > FOUND).length;

/** The newest frame that is not after this epoch. */
export const frameAt = ({ epochs }, epoch) => Math.max(epochs.findLastIndex((e) => e <= epoch), 0);

/** Where every network stands: the square of its picture. The rows and columns are those with the largest ones. */
function places({ clientWidth: width, clientHeight: height }, count, words) {
  const bottom = document.getElementById("player").offsetHeight + 26, room = height - TOP - bottom;
  const sizes = [1, 2, 4, 5, 7, 8, 10, 16].map((columns) => {
    const rows = Math.ceil(count / columns);
    return { columns, rows, size: Math.min((width - 24 - (columns - 1) * GAP) / columns, room / rows - words - GAP / 2) };
  });
  const { columns, rows, size } = sizes.reduce((best, one) => (one.size > best.size ? one : best));
  const left = (width - columns * size - (columns - 1) * GAP) / 2, down = size + words + GAP / 2, top = TOP + (room - rows * down) / 2;
  return { size, at: (i) => [left + (i % columns) * (size + GAP), top + Math.floor(i / columns) * down] };
}

const wordsOf = (many) => LINE * (many.labels ? 2 : 1) + 4;
const countOf = (many) => (many.labels ?? many.seeds).length;

export function waiting(canvas, pen, who = "Sixteen networks are learning …") {
  const { color, fontFamily } = getComputedStyle(canvas);
  Object.assign(pen, { textAlign: "center", fillStyle: color, font: `14px ${fontFamily}`, globalAlpha: 0.7 });
  pen.fillText(who, canvas.clientWidth / 2, canvas.clientHeight / 2);
  pen.globalAlpha = 1;
}

/**
 * many: the answer of the backend, null while the networks still learn, or undefined when there is none.
 * With `labels` every network has a name. chosen: which one is marked, who: the words while they learn.
 */
export function drawWall(canvas, many, k, chosen, who) {
  const { pen, width } = prepare(canvas);
  if (many === undefined) return;
  if (!many) return waiting(canvas, pen, who);
  const { side, labels } = many, count = countOf(many), { size, at } = places(canvas, count, wordsOf(many));
  if (size < 16) return;
  const style = getComputedStyle(canvas), cells = side * side, corner = Math.min(10, size / 7), right = many.right_unseen[k];
  pen.textAlign = "center";
  pen.fillStyle = style.color;
  pen.font = `600 14px ${style.fontFamily}`;
  pen.fillText(`${found(many, k)} of ${count} have found the rule`, width / 2, TOP - 18);
  for (let i = 0; i < count; i++) {
    const [x, y] = at(i), rule = right[i] > FOUND;
    pen.save();
    pen.beginPath();
    pen.roundRect(x, y, size, size, corner);
    pen.clip();
    pen.drawImage(picture(many.pictures[k].subarray(i * cells, (i + 1) * cells), side, rule ? 0.95 : 0.5), x, y, size, size);
    pen.restore();
    pen.beginPath();
    pen.roundRect(x, y, size, size, corner);
    pen.strokeStyle = i === chosen ? "#fff" : `rgba(${rule ? "255, 255, 255, .45" : TONES[1]})`;
    pen.lineWidth = i === chosen ? 2.5 : 1;
    pen.stroke();
    pen.globalAlpha = rule ? 1 : 0.6;
    pen.font = `${rule ? 600 : 400} 12px ${style.fontFamily}`;
    pen.fillText(`${(100 * right[i]).toFixed(0)} %${many.ended[i] ? ", too large" : ""}`, x + size / 2, y + size + 15 + (labels ? LINE : 0));
    if (labels) pen.fillText(labels[i], x + size / 2, y + size + 15, size + GAP - 2);
    pen.globalAlpha = 1;
  }
}

/** The number of the network at a place of the canvas, or -1. */
export function networkAt(canvas, many, left, top) {
  const { size, at } = places(canvas, countOf(many), wordsOf(many));
  return Array.from({ length: countOf(many) }, (_, i) => i).findIndex((i) => { const [x, y] = at(i); return left >= x && left <= x + size && top >= y && top <= y + size; });
}
