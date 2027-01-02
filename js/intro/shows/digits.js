// Handwritten digits: first as a sheet, then where PCA puts them, and then where UMAP moves them.
import { bytes } from "../../core/page.js";
import { hands, nearestTo } from "../hands.js";
import { between, cage, flat, gentle, GROUPS, ink, inside, rgb, spaceOf, unpacked } from "../picture.js";

const SIDE = 8, ROW = 25, NEAR = 5;

export const hold = { up: "z", height: "Height: share of the five nearest that are another digit", does: "Point at a digit to see its nearest ones", taps: "Tap a digit to see its nearest ones" };

export default async function digits({ frame, data, chosen, redraw, view }) {
  const kept = await data("digits"), { digit, steps } = kept, path = unpacked(kept.path), count = digit.length, pixels = bytes(kept.pixels), sheet = flat(frame, redraw, view);
  const places = (k) => path.subarray(2 * count * k, 2 * count * (k + 1)), reach = steps.map((_, k) => places(k).reduce((most, v) => Math.max(most, Math.abs(v)), 0));
  /** The digits that are nearest to one on the map. */
  const nearTo = (k, n) => { const now = places(k); return Array.from({ length: count }, (_, m) => [(now[2 * m] - now[2 * n]) ** 2 + (now[2 * m + 1] - now[2 * n + 1]) ** 2, m]).filter(([, m]) => m !== n).sort((a, b) => a[0] - b[0]).slice(0, NEAR).map(([, m]) => m); };
  /** For every digit, how many of those show another one. */
  const strays = [], straysAt = (k) => (strays[k] ??= Float32Array.from({ length: count }, (_, n) => nearTo(k, n).filter((m) => digit[m] !== digit[n]).length / NEAR));
  const movedAt = (part) => inside((part - 0.38) / 0.58);
  let method = "umap", sprites = null, told = "", spots = [], chosenOne = null;
  const choose = (x, y, far) => { const found = x === undefined ? null : nearestTo(spots, x, y, far); if (found !== chosenOne) { chosenOne = found; redraw(); } };
  hands(frame, { point: (x, y) => choose(x, y, 16), click: (x, y) => choose(x, y, 26) });
  if (chosen() === "pca") method = "pca";
  /** All digits side by side on one small canvas, each in the colour of its number. */
  const look = () => {
    sprites = Object.assign(document.createElement("canvas"), { width: SIDE * ROW, height: SIDE * Math.ceil(count / ROW) });
    const pen = sprites.getContext("2d"), image = pen.createImageData(sprites.width, sprites.height), tones = GROUPS.map(rgb);
    for (let n = 0; n < count; n++) for (let p = 0; p < 64; p++) {
      const pair = pixels[(64 * n + p) >> 1], much = p % 2 ? pair & 15 : pair >> 4, x = (n % ROW) * SIDE + (p % SIDE), y = Math.floor(n / ROW) * SIDE + Math.floor(p / SIDE), at = 4 * (y * sprites.width + x);
      image.data.set([...tones[+digit[n]], much * 17], at);
    }
    pen.putImageData(image, 0, 0);
  };
  look();
  /** One digit as large as its pixels can be seen, with lines to those that are nearest to it. */
  const enlarge = (n, near, size) => {
    const { pen, wide, high, top } = sheet, [x, y] = spots[n], side = wide > 620 ? 88 : 64, draw = (m, a, b, much) => pen.drawImage(sprites, (m % ROW) * SIDE, Math.floor(m / ROW) * SIDE, SIDE, SIDE, a, b, much, much);
    pen.strokeStyle = ink("--ink", 0.85); pen.lineWidth = 1.6;
    pen.beginPath(); for (const m of near) { pen.moveTo(x, y); pen.lineTo(...spots[m]); } pen.stroke();
    for (const m of near) { const [a, b] = spots[m]; pen.beginPath(); pen.arc(a, b, size * 0.62, 0, 7); pen.stroke(); }
    const row = near.length ? 30 : 0, left = Math.min(Math.max(x + (x > wide / 2 ? -side - size - 20 : size + 4), 8), wide - side - 24), above = Math.min(Math.max(y - side / 2, top + 8), high - side - row - 24);
    pen.fillStyle = ink("--panel"); pen.fillRect(left, above, side + 16, side + 16 + row); pen.lineWidth = 1; pen.strokeStyle = ink("--ink", 0.5); pen.strokeRect(left, above, side + 16, side + 16 + row);
    pen.imageSmoothingEnabled = false; draw(n, left + 8, above + 8, side); pen.imageSmoothingEnabled = true;
    near.forEach((m, k) => draw(m, left + 8 + (k * side) / NEAR, above + side + 16, side / NEAR - 2));
  };
  return {
    seconds: 9, choose(one) { method = one; }, look,
    at(part) {
      const { pen, wide, high, top } = sheet, room = [wide / 2 - 16, (high - top) / 2 - 16], middle = [wide / 2, top + (high - top) / 2];
      // The sheet opens in the first part of the time, and UMAP has the rest.
      const open = gentle(part / (method === "pca" ? 0.6 : 0.3)), moved = method === "pca" ? 0 : movedAt(part), time = moved * (steps.length - 1), k = Math.min(Math.floor(time), steps.length - 2), rest = time - k;
      const from = places(k), to = places(k + 1), most = between(reach[k], reach[k + 1], rest), rows = Math.ceil(count / ROW), cell = Math.min((2 * room[0]) / ROW, (2 * room[1]) / rows), size = between(cell * 0.86, Math.max(Math.min(wide, high - top) / 27, 13), open);
      const space = spaceOf(sheet, middle), { flat: front } = space, shown = [], sharp = size * space.size ** 0.55;
      const [before, after] = front ? [] : [straysAt(k), straysAt(k + 1)];
      sheet.clear();
      if (!front) cage(sheet, space, [{ ends: [-room[0], room[0]], marks: [] }, { ends: [-room[1], room[1]], marks: [] }, { ends: [0, 1], marks: [[0, "0"], [0.5, "0.5"], [1, "1"]] }]);
      pen.imageSmoothingEnabled = true;
      for (let n = 0; n < count; n++) {
        const x = (between(from[2 * n], to[2 * n], rest) / most) * room[0], y = (-between(from[2 * n + 1], to[2 * n + 1], rest) / most) * room[1];
        const sx = ((n % ROW) - (ROW - 1) / 2) * cell, sy = (Math.floor(n / ROW) - (rows - 1) / 2) * cell;
        shown.push([n, ...space.at(between(sx, x, open), -between(sy, y, open), front ? 0 : open * between(before[n], after[n], rest))]);
      }
      // What is nearer lies over the rest.
      if (!front) shown.sort((a, b) => a[3] - b[3]);
      for (const [n, x, y] of shown) pen.drawImage(sprites, (n % ROW) * SIDE, Math.floor(n / ROW) * SIDE, SIDE, SIDE, x - sharp / 2, y - sharp / 2, sharp, sharp);
      spots = []; for (const [n, x, y] of shown) spots[n] = [x, y];
      if (chosenOne !== null) enlarge(chosenOne, open < 0.5 ? [] : nearTo(Math.round(time), chosenOne), sharp);
      told = open < 0.5 ? `${count} digits, 64 pixels each` : moved ? `UMAP, step ${steps[Math.round(time)]}` : "PCA, the two main directions";
    },
    course: () => (method === "pca" ? {} : { what: "how often a near neighbour is another digit", rows: [(part) => kept.apart[Math.round(movedAt(part) * (steps.length - 1))]] }),
    told: () => told,
  };
}
