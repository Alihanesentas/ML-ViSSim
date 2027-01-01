// A formula on its way to the data: the curve, and how far every row is from it.
import { short } from "../../core/format.js";
import { MODELS, rowsOf } from "../models.js";
import { axes, between, flat, ink, line } from "../picture.js";

const REACH = 3.1;

export default async function formula({ frame, data, chosen, redraw }) {
  const sine = await data("sine"), rows = rowsOf(sine, "clean", "t"), sheet = flat(frame, redraw);
  let model = chosen(), step = 0;
  const run = () => sine.bench[`clean ${model} squared`];
  // Most of it happens in the first steps, so these have more of the time.
  const timeOf = (part) => (run().path.length - 1) * part ** 2.2;
  return {
    seconds: 6.5, choose(name) { model = name; },
    at(part) {
      const { path } = run(), time = timeOf(part), k = Math.min(Math.floor(time), path.length - 2), w = path[k].map((v, n) => between(v, path[k + 1][n], time - k)), { predict } = MODELS[model];
      step = Math.round(time);
      sheet.clear();
      const { pen } = sheet, { px, py, frame: close } = axes(sheet, { x: [-REACH, REACH], y: [-3, 3], names: ["x", "y"] });
      pen.strokeStyle = ink("--way-2", 0.45); pen.lineWidth = 1.2;
      pen.beginPath();
      for (const [x, y] of rows) { pen.moveTo(px(x), py(y)); pen.lineTo(px(x), py(predict(w, x))); }
      pen.stroke();
      line(pen, Array.from({ length: 161 }, (_, n) => { const x = REACH * (n / 80 - 1); return [px(x), py(predict(w, x))]; }), ink("--way-2"), 3.5);
      pen.fillStyle = ink("--ink");
      for (const [x, y] of rows) sheet.dot(px(x), py(y), 3.2);
      close();
    },
    course: () => ({ what: "the cost", rows: [(part) => run().cost[Math.round(timeOf(part))]] }),
    told: () => `${MODELS[model].text(run().path[step])}, cost ${short(run().cost[step], 3)}`,
  };
}
