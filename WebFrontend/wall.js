// Sixteen networks next to each other. They follow the same plan and differ only in the numbers they
// began with, so the wall shows how much of a training was luck.
import { TONES, picture, prepare } from "./neurons.js";

const FOUND = 0.95; // so many new points right, and a network has found the rule
const TOP = 96, GAP = 12, WORDS = 20;

/** How many networks have found the rule after a frame. */
export const found = ({ right_unseen: right }, k) => right[k].filter((share) => share > FOUND).length;

/** The newest frame that is not after this epoch. */
export const frameAt = ({ epochs }, epoch) => Math.max(epochs.findLastIndex((e) => e <= epoch), 0);

/** Where every network stands: the square of its picture. The rows and columns are those with the largest ones. */
function places({ clientWidth: width, clientHeight: height }, count) {
  const bottom = document.getElementById("player").offsetHeight + 26, room = height - TOP - bottom;
  const sizes = [1, 2, 4, 8, 16].map((columns) => {
    const rows = Math.ceil(count / columns);
    return { columns, rows, size: Math.min((width - 24 - (columns - 1) * GAP) / columns, room / rows - WORDS - GAP / 2) };
  });
  const { columns, rows, size } = sizes.reduce((best, one) => (one.size > best.size ? one : best));
  const left = (width - columns * size - (columns - 1) * GAP) / 2, down = size + WORDS + GAP / 2, top = TOP + (room - rows * down) / 2;
  return { size, at: (i) => [left + (i % columns) * (size + GAP), top + Math.floor(i / columns) * down] };
}

export function waiting(canvas, pen) {
  const { color, fontFamily } = getComputedStyle(canvas);
  Object.assign(pen, { textAlign: "center", fillStyle: color, font: `14px ${fontFamily}`, globalAlpha: 0.7 });
  pen.fillText("Sixteen networks are learning …", canvas.clientWidth / 2, canvas.clientHeight / 2);
  pen.globalAlpha = 1;
}

/** many: the answer of the backend, null while the networks still learn, or undefined when there is none. */
export function drawWall(canvas, many, k, seed) {
  const { pen, width } = prepare(canvas);
  if (many === undefined) return;
  if (!many) return waiting(canvas, pen);
  const { seeds, side } = many, { size, at } = places(canvas, seeds.length);
  if (size < 16) return;
  const style = getComputedStyle(canvas), cells = side * side, corner = Math.min(10, size / 7), right = many.right_unseen[k];
  pen.textAlign = "center";
  pen.fillStyle = style.color;
  pen.font = `600 14px ${style.fontFamily}`;
  pen.fillText(`${found(many, k)} of ${seeds.length} have found the rule`, width / 2, TOP - 18);
  seeds.forEach((one, i) => {
    const [x, y] = at(i), rule = right[i] > FOUND;
    pen.save();
    pen.beginPath();
    pen.roundRect(x, y, size, size, corner);
    pen.clip();
    pen.drawImage(picture(many.pictures[k].subarray(i * cells, (i + 1) * cells), side, rule ? 0.95 : 0.5), x, y, size, size);
    pen.restore();
    pen.beginPath();
    pen.roundRect(x, y, size, size, corner);
    pen.strokeStyle = one === seed ? "#fff" : `rgba(${rule ? "255, 255, 255, .45" : TONES[1]})`;
    pen.lineWidth = one === seed ? 2.5 : 1;
    pen.stroke();
    pen.globalAlpha = rule ? 1 : 0.6;
    pen.font = `${rule ? 600 : 400} 12px ${style.fontFamily}`;
    pen.fillText(`${(100 * right[i]).toFixed(0)} %${many.ended[i] ? ", too large" : ""}`, x + size / 2, y + size + 15);
    pen.globalAlpha = 1;
  });
}

/** The seed of the network at a place of the canvas, or undefined. */
export function seedAt(canvas, many, left, top) {
  const { size, at } = places(canvas, many.seeds.length);
  return many.seeds.find((_, i) => { const [x, y] = at(i); return left >= x && left <= x + size && top >= y && top <= y + size; });
}
