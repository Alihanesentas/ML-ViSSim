// What a network says at every place while it learns to tell two classes apart.
import { hands, hillOf } from "../hands.js";
import { learner } from "../live.js";
import { axes, between, field, flat, hills, ink, over, rgb, unpacked } from "../picture.js";

const REACH = 1.45;
const MORE = 200, RATE = 0.01; // epochs that it goes on learning with a new point
const TALL = { name: "p", marks: [[0, "0"], [0.5, "0.5"], [1, "1"]] };

export const hold = { up: "z", height: "Height: probability of the orange class", does: "Click to add a point of the other colour", taps: "Tap to add a point of the other colour" };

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

export default async function network({ frame, data, chosen, redraw, replay, view }) {
  const all = await data("network"), paths = {}, sheet = flat(frame, redraw, view);
  let name = chosen(), seen = 0, room = null;
  const now = new Float32Array(400), own = {}; // own: the networks that somebody has given points to
  /** Goes on with a training, as far as the picture needs it: { x, y, kept: the weights after every epoch, wrong } */
  const learnt = (one, epochs) => {
    while (one.kept.length <= epochs) { one.learn(); count(one); }
    return one;
  };
  const count = (one) => {
    const weights = Float32Array.from(one.weights), says = networkOf(all[name].sizes, weights);
    one.kept.push(weights);
    one.wrong.push(one.x.reduce((sum, [a, b], n) => sum + ((says(a, b) > 0) !== (one.y[n] === 1)), 0));
  };
  hands(frame, { click(a, b) {
    const { sizes, epochs, x, y } = own[name] ?? all[name], says = networkOf(sizes, now), chance = (...place) => 1 / (1 + Math.exp(-says(...place)));
    const place = room && hillOf(room.at, a, b, chance);
    if (!place || [room.range.x, room.range.y].some(([low, high], k) => place[k] < low || place[k] > high)) return;
    // The new point belongs to the class that the network does not expect there, and training goes on from the weights that are shown.
    const weights = Float64Array.from(now.subarray(0, sizes.slice(1).reduce((sum, out, k) => sum + (sizes[k] + 1) * out, 0))), more = [...x, place], kinds = [...y, says(...place) > 0 ? 0 : 1], begin = own[name] ? own[name].begin + seen : epochs[seen];
    own[name] = { sizes, x: more, y: kinds, weights, learn: learner(sizes, more, kinds, weights, RATE), kept: [], wrong: [], begin };
    count(own[name]);
    view.changed(() => { for (const one in own) delete own[one]; replay(); });
    replay();
  } });
  return {
    get seconds() { return own[name] ? 5 : 8; }, choose(one) { name = one; },
    at(part) {
      const mine = own[name], { sizes, epochs, path: kept } = all[name], { x, y } = mine ?? all[name], path = (paths[name] ??= unpacked(kept)), size = path.length / epochs.length;
      if (mine) {
        seen = Math.round(part * MORE);
        now.set(learnt(mine, seen).kept[seen]);
      } else {
        const time = part * (epochs.length - 1), k = Math.min(Math.floor(time), epochs.length - 2), rest = time - k;
        for (let n = 0; n < size; n++) now[n] = between(path[k * size + n], path[(k + 1) * size + n], rest);
        seen = Math.round(time);
      }
      const says = networkOf(sizes, now), one = rgb("--run-1"), two = rgb("--run-2"), { pen, wide, high } = sheet;
      room = axes(sheet, { x: REACH, names: ["x₁", "x₂"], tall: TALL });
      const { px, py, middle, scale, bold, frame: close } = room;
      // What somebody has added has a dark ring.
      const dot = (x, y, kind, added) => { pen.lineWidth = added ? 2.2 : 1.4; pen.strokeStyle = ink(added ? "--ink" : "--stage"); pen.fillStyle = ink(kind ? "--run-2" : "--run-1"); pen.beginPath(); pen.arc(x, y, (added ? 5.5 : 4) * bold, 0, 7); pen.fill(); pen.stroke(); };
      sheet.clear();
      if (!room.flat) {
        // Every place as high as the probability that the network gives the orange class there, and every point on top of it.
        const stage = rgb("--stage"), chance = (a, b) => 1 / (1 + Math.exp(-says(a, b)));
        close();
        return hills(sheet, room, wide > 620 ? [104, 80] : [56, 50], (a, b) => { const p = chance(a, b); return [p, over(p > 0.5 ? two : one, stage, 0.12 + 0.62 * Math.abs(2 * p - 1) ** 0.8)]; },
          x.map(([a, b], n) => ({ x: a, y: b, draw: () => { const [u, v] = room.at(a, b, chance(a, b)); dot(u, v - 2, y[n], n >= all[name].x.length); } })));
      }
      field(sheet, { middle, scale, step: wide * high > 4e5 ? 10 : 8, soft: true }, (a, b, to, at) => {
        const sure = Math.tanh(says(a, b) / 2), [r, g, blue] = sure > 0 ? two : one;
        to[at] = r; to[at + 1] = g; to[at + 2] = blue; to[at + 3] = 150 * Math.abs(sure) ** 0.8;
      });
      x.forEach(([a, b], n) => dot(px(a), py(b), y[n], n >= all[name].x.length));
      close();
    },
    course: () => (own[name] ? { what: "the share of points on the wrong side", upto: (own[name].kept.length - 1) / MORE, rows: [(part) => own[name].wrong[Math.min(Math.round(part * MORE), own[name].wrong.length - 1)] / own[name].x.length] } : { what: "the share of new points on the wrong side", rows: [(part) => 1 - all[name].right[Math.round(part * (all[name].epochs.length - 1))]] }),
    told: () => (own[name] ? `Epoch ${own[name].begin + seen}, ${own[name].x.length - own[name].wrong[seen]} of ${own[name].x.length} points right` : `Epoch ${all[name].epochs[seen]}, ${(100 * all[name].right[seen]).toFixed(1)} % right`),
  };
}
