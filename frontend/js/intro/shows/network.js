// What a network says at every place while it learns to tell two classes apart.
import { axes, between, field, flat, hills, ink, over, rgb, unpacked } from "../picture.js";

const REACH = 1.45;
const TALL = { name: "p", marks: [[0, "0"], [0.5, "0.5"], [1, "1"]] };

export const hold = { up: "z", height: "Height: probability of the orange class" };

/** The answer of a network with tanh inside, as a function of the place. Its weights stand in one row, layer by layer. */
export function networkOf(sizes, numbers) {
  const layers = [];
  let at = 0;
  for (let k = 1; k < sizes.length; k++) {
    const into = sizes[k - 1], out = sizes[k], weights = numbers.subarray(at, at + into * out);
    at += into * out;
    layers.push({ into, out, weights, shifts: numbers.subarray(at, at + out), held: new Float32Array(out) });
    at += out;
  }
  const first = new Float32Array(2);
  return (x, y) => {
    first[0] = x; first[1] = y;
    let given = first;
    for (const [k, { into, out, weights, shifts, held }] of layers.entries()) {
      for (let j = 0; j < out; j++) {
        let sum = shifts[j];
        for (let i = 0; i < into; i++) sum += given[i] * weights[i * out + j];
        held[j] = k === layers.length - 1 ? sum : Math.tanh(sum);
      }
      given = held;
    }
    return given[0];
  };
}

export default async function network({ frame, data, chosen, redraw, view }) {
  const all = await data("network"), paths = {}, sheet = flat(frame, redraw, view);
  let name = chosen(), seen = 0;
  const now = new Float32Array(400);
  return {
    seconds: 8, choose(one) { name = one; },
    at(part) {
      const { sizes, epochs, x, y, path: kept } = all[name], path = (paths[name] ??= unpacked(kept)), size = path.length / epochs.length;
      const time = part * (epochs.length - 1), k = Math.min(Math.floor(time), epochs.length - 2), rest = time - k;
      for (let n = 0; n < size; n++) now[n] = between(path[k * size + n], path[(k + 1) * size + n], rest);
      seen = Math.round(time);
      const says = networkOf(sizes, now), one = rgb("--run-1"), two = rgb("--run-2"), { pen, wide, high } = sheet, room = axes(sheet, { x: REACH, names: ["x₁", "x₂"], tall: TALL }), { px, py, middle, scale, bold, frame: close } = room;
      const dot = (x, y, kind) => { pen.lineWidth = 1.4; pen.strokeStyle = ink("--stage"); pen.fillStyle = ink(kind ? "--run-2" : "--run-1"); pen.beginPath(); pen.arc(x, y, 4 * bold, 0, 7); pen.fill(); pen.stroke(); };
      sheet.clear();
      if (!room.flat) {
        // Every place as high as the probability that the network gives the orange class there, and every point on top of it.
        const stage = rgb("--stage"), chance = (a, b) => 1 / (1 + Math.exp(-says(a, b)));
        close();
        return hills(sheet, room, wide > 620 ? [104, 80] : [56, 50], (a, b) => { const p = chance(a, b); return [p, over(p > 0.5 ? two : one, stage, 0.12 + 0.62 * Math.abs(2 * p - 1) ** 0.8)]; },
          x.map(([a, b], n) => ({ x: a, y: b, draw: () => { const [u, v] = room.at(a, b, chance(a, b)); dot(u, v - 2, y[n]); } })));
      }
      field(sheet, { middle, scale, step: wide * high > 4e5 ? 10 : 8, soft: true }, (a, b, to, at) => {
        const sure = Math.tanh(says(a, b) / 2), [r, g, blue] = sure > 0 ? two : one;
        to[at] = r; to[at + 1] = g; to[at + 2] = blue; to[at + 3] = 150 * Math.abs(sure) ** 0.8;
      });
      x.forEach(([a, b], n) => dot(px(a), py(b), y[n]));
      close();
    },
    course: () => ({ what: "the share of new points on the wrong side", rows: [(part) => 1 - all[name].right[Math.round(part * (all[name].epochs.length - 1))]] }),
    told: () => `Epoch ${all[name].epochs[seen]}, ${(100 * all[name].right[seen]).toFixed(1)} % right`,
  };
}
