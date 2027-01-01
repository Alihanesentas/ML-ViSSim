// Handwritten digits: first as a sheet, then where PCA puts them, and then where UMAP moves them.
import { bytes } from "../../core/page.js";
import { between, flat, gentle, GROUPS, ink, inside, rgb, unpacked } from "../picture.js";

const SIDE = 8, ROW = 25;

export default async function digits({ frame, data, chosen, redraw }) {
  const kept = await data("digits"), { digit, steps } = kept, path = unpacked(kept.path), count = digit.length, pixels = bytes(kept.pixels), sheet = flat(frame, redraw);
  const places = (k) => path.subarray(2 * count * k, 2 * count * (k + 1)), reach = steps.map((_, k) => places(k).reduce((most, v) => Math.max(most, Math.abs(v)), 0));
  const movedAt = (part) => inside((part - 0.38) / 0.58);
  let method = "umap", sprites = null, told = "";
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
  return {
    seconds: 9, choose(one) { method = one; }, look,
    at(part) {
      const { pen, wide, high, top } = sheet, room = [wide / 2 - 16, (high - top) / 2 - 16], middle = [wide / 2, top + (high - top) / 2];
      // The sheet opens in the first part of the time, and UMAP has the rest.
      const open = gentle(part / (method === "pca" ? 0.6 : 0.3)), moved = method === "pca" ? 0 : movedAt(part), time = moved * (steps.length - 1), k = Math.min(Math.floor(time), steps.length - 2), rest = time - k;
      const from = places(k), to = places(k + 1), most = between(reach[k], reach[k + 1], rest), rows = Math.ceil(count / ROW), cell = Math.min((2 * room[0]) / ROW, (2 * room[1]) / rows), size = between(cell * 0.86, Math.max(Math.min(wide, high - top) / 27, 13), open);
      sheet.clear();
      pen.imageSmoothingEnabled = true;
      for (let n = 0; n < count; n++) {
        const x = (between(from[2 * n], to[2 * n], rest) / most) * room[0], y = (-between(from[2 * n + 1], to[2 * n + 1], rest) / most) * room[1];
        const sx = ((n % ROW) - (ROW - 1) / 2) * cell, sy = (Math.floor(n / ROW) - (rows - 1) / 2) * cell;
        pen.drawImage(sprites, (n % ROW) * SIDE, Math.floor(n / ROW) * SIDE, SIDE, SIDE, middle[0] + between(sx, x, open) - size / 2, middle[1] + between(sy, y, open) - size / 2, size, size);
      }
      told = open < 0.5 ? `${count} digits, 64 pixels each` : moved ? `UMAP, step ${steps[Math.round(time)]}` : "PCA, the two main directions";
    },
    course: () => (method === "pca" ? {} : { what: "how often a near neighbour is another digit", rows: [(part) => kept.apart[Math.round(movedAt(part) * (steps.length - 1))]] }),
    told: () => told,
  };
}
