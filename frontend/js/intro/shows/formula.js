// A formula on its way to the data: the curve, and how far every row is from it.
import { short } from "../../core/format.js";
import { cssLight } from "../../core/spectrum.js";
import { MODELS, rowsOf } from "../models.js";
import { axes, between, flat, ink, line } from "../picture.js";

const REACH = 3.1;

export const hold = { up: "y", height: "Behind it: every step before, in the colour of its cost" };

export default async function formula({ frame, data, chosen, redraw, view }) {
  const sine = await data("sine"), sheet = flat(frame, redraw, view);
  let model, rows, run, high, step = 0;
  function choose() {
    model = chosen('input[name="formula"]:checked');
    const sample = chosen('select[name="sample"]'), loss = chosen('select[name="loss"]');
    rows = rowsOf(sine, sample, "t");
    run = sine.bench[`${sample} ${model} ${loss}`];
    high = Math.max(3, Math.ceil(Math.max(...rows.map(([, y]) => Math.abs(y)))));
  }
  choose();
  // Most of it happens in the first steps, so these have more of the time.
  const timeOf = (part) => (run.path.length - 1) * part ** 2.2;
  return {
    seconds: 6.5, choose,
    at(part) {
      const { path } = run, time = timeOf(part), k = Math.min(Math.floor(time), path.length - 2), w = path[k].map((v, n) => between(v, path[k + 1][n], time - k)), { predict } = MODELS[model];
      step = Math.round(time);
      sheet.clear();
      const { pen } = sheet, last = path.length - 1, { at, bold, lift, flat: front, frame: close } = axes(sheet, { x: [-REACH, REACH], y: [-high, high], names: ["x", "y"], tall: { name: "step", marks: [20, 40, 60].map((n) => [n / last, n]) } });
      const now = time / last, curve = (weights, depth, count) => Array.from({ length: count + 1 }, (_, n) => { const x = REACH * ((2 * n) / count - 1), y = predict(weights, x); return front || Math.abs(y) <= high ? at(x, y, depth) : null; });
      if (!front) {
        // From the side, every step before this one stands behind it, in the colour of its cost.
        const costs = run.cost.map(Math.log), low = Math.min(...costs), room = Math.max(...costs) - low || 1;
        close();
        pen.globalAlpha = Math.min(1.6 * lift, 0.62);
        for (let n = 0; n <= k; n++) line(pen, curve(path[n], n / last, 72), cssLight(1 - (costs[n] - low) / room), 1.5);
        pen.globalAlpha = 1;
      }
      pen.strokeStyle = ink("--way-2", 0.45); pen.lineWidth = 1.2;
      pen.beginPath();
      for (const [x, y] of rows) { pen.moveTo(...at(x, y, now).slice(0, 2)); pen.lineTo(...at(x, predict(w, x), now).slice(0, 2)); }
      pen.stroke();
      line(pen, curve(w, now, 160), ink("--way-2"), 3.5 * bold);
      pen.fillStyle = ink("--ink");
      for (const [x, y] of rows) { const [a, b] = at(x, y, now); sheet.dot(a, b, 3.2 * bold); }
      if (front) close();
    },
    course: () => ({ what: "the cost", rows: [(part) => run.cost[Math.round(timeOf(part))]] }),
    told: () => `${MODELS[model].text(run.path[step])}, cost ${short(run.cost[step], 3)}`,
  };
}
