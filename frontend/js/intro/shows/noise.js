// Points on their way from noise to a butterfly, one place for every step of a trained network.
import { between, flat, ink, inside, unpacked } from "../picture.js";

const REACH = 1.4, TRAIL = 2.6;

export default async function noise({ frame, data, redraw }) {
  const run = await data("noise"), { count, kept } = run, path = unpacked(run.path), last = kept.length - 1, sheet = flat(frame, redraw);
  const at = (time, n, axis) => { const k = Math.min(Math.floor(time), last - 1); return between(path[2 * (k * count + n) + axis], path[2 * ((k + 1) * count + n) + axis], time - k); };
  let step = 0;
  return {
    seconds: 8,
    at(part) {
      // At the end the points stand still, and their trails run into them.
      const time = Math.min(part / 0.86, 1) * last, before = Math.max(time - TRAIL * inside((1 - part) / 0.14), 0), { pen, wide, high, top } = sheet, scale = (Math.min(wide, high - top) * 0.5) / REACH, px = (x) => wide / 2 + x * scale, py = (y) => top + (high - top) / 2 - y * scale;
      step = Math.round(time);
      sheet.clear();
      pen.strokeStyle = ink("--way-2", 0.32); pen.lineWidth = 1.4;
      pen.beginPath();
      for (let n = 0; n < count; n++) { pen.moveTo(px(at(before, n, 0)), py(at(before, n, 1))); pen.lineTo(px(at(time, n, 0)), py(at(time, n, 1))); }
      pen.stroke();
      pen.fillStyle = ink("--way-2");
      for (let n = 0; n < count; n++) sheet.dot(px(at(time, n, 0)), py(at(time, n, 1)), 2.2);
    },
    told: () => `Step ${step} of ${last}, ${Math.round(100 * (1 - kept[step]))} % noise left`,
  };
}
