// Points on their way from noise to a heart, one place for every step of a trained network.
import { hands, placeOf } from "../hands.js";
import { chances, walked } from "../live.js";
import { between, cage, flat, ink, inside, spaceOf, unpacked } from "../picture.js";

const HANDFUL = 120, WIDE = 0.2; // the points of one click, and how far they lie apart
const REACH = 1.95, TRAIL = 2.6, MOVING = 0.86;

export const hold = { up: "z", height: "Height: step of the walk, from noise to the shape", does: "Click to drop more points", taps: "Tap to drop more points" };

export default async function noise({ frame, data, redraw, replay, view }) {
  const run = await data("noise"), { count, kept } = run, path = unpacked(run.path), last = kept.length - 1, sheet = flat(frame, redraw, view);
  const at = (time, n, axis) => { const k = Math.min(Math.floor(time), last - 1); return between(path[2 * (k * count + n) + axis], path[2 * ((k + 1) * count + n) + axis], time - k); };
  // Points that somebody has dropped. The trained network itself moves them, step by step, from the place where they fell.
  let more = [], seen = null, size = 1;
  const net = { ...run.network, numbers: unpacked(run.network.numbers) }, rnd = chances(9), normal = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  const ofMore = (time, way, n, axis) => { const k = Math.min(Math.floor(time), last - 1); return between(way[k][2 * n + axis], way[k + 1][2 * n + axis], time - k); };
  hands(frame, { click(x, y) {
    const place = seen && placeOf(seen, x, y);
    if (!place) return;
    const begin = Array.from({ length: 2 * HANDFUL }, (_, n) => place[n % 2] / size + WIDE * normal());
    more = [...more, walked(net, begin)].slice(-6);
    view.changed(() => { more = []; replay(); });
    replay();
  } });
  // The shape comes out in the last steps, so these have more of the time.
  const timeOf = (part) => last * Math.min(part / MOVING, 1) ** 0.5;
  let step = 0;
  return {
    seconds: 8,
    at(part) {
      // At the end the points stand still, and their trails run into them.
      const time = timeOf(part), before = Math.max(time - TRAIL * inside((1 - part) / (1 - MOVING)), 0), { pen, wide, high, top } = sheet, scale = (Math.min(wide, high - top) * 0.5) / REACH;
      const room = spaceOf(sheet), { bold, lift, flat: front } = room, place = (when, n) => room.at(at(when, n, 0) * scale, at(when, n, 1) * scale, when / last);
      step = Math.round(time); seen = room.at; size = scale;
      sheet.clear();
      if (!front) {
        // From the side a step is a height, so the way of every point is seen whole.
        const edge = 0.94 * REACH * scale;
        cage(sheet, room, [{ ends: [-edge, edge], name: "x₁", marks: [] }, { ends: [-edge, edge], name: "x₂", marks: [] }, { ends: [0, 1], name: "step", marks: [0, 10, 20, 30, 40].map((n) => [n / last, n]) }]);
        pen.strokeStyle = ink("--way-2", Math.min(0.5 * lift, 0.16)); pen.lineWidth = 1;
        pen.beginPath();
        for (let n = 0; n < count; n++) {
          for (let k = 0; k <= Math.floor(time); k++) { const [x, y] = place(k, n); k ? pen.lineTo(x, y) : pen.moveTo(x, y); }
          const [x, y] = place(time, n); pen.lineTo(x, y);
        }
        pen.stroke();
      }
      pen.strokeStyle = ink("--way-2", 0.32); pen.lineWidth = 1.4;
      pen.beginPath();
      for (let n = 0; n < count; n++) { const [a, b] = place(before, n), [c, d] = place(time, n); pen.moveTo(a, b); pen.lineTo(c, d); }
      pen.stroke();
      pen.fillStyle = ink("--way-2");
      for (let n = 0; n < count; n++) { const [x, y] = place(time, n); sheet.dot(x, y, 2.2 * bold); }
      for (const way of more) {
        const spot = (when, n) => room.at(ofMore(when, way, n, 0) * scale, ofMore(when, way, n, 1) * scale, when / last);
        pen.strokeStyle = ink("--way-1", 0.5); pen.fillStyle = ink("--way-1");
        pen.beginPath(); for (let n = 0; n < HANDFUL; n++) { pen.moveTo(...spot(before, n).slice(0, 2)); pen.lineTo(...spot(time, n).slice(0, 2)); } pen.stroke();
        for (let n = 0; n < HANDFUL; n++) { const [x, y] = spot(time, n); sheet.dot(x, y, 2.6 * bold); }
      }
    },
    course: () => ({ what: "how much of the points is noise", rows: [(part) => 1 - kept[Math.round(timeOf(part))]] }),
    told: () => `Step ${step} of ${last}, ${Math.round(100 * (1 - kept[step]))} % noise left`,
  };
}
