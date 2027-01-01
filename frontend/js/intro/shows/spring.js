// A damped spring from twelve measurements: one network knows its equation, the other one does not.
import { short } from "../../core/format.js";
import { axes, between, flat, ink, line, unpacked } from "../picture.js";

export default async function spring({ frame, data, redraw }) {
  const run = await data("spring"), { t, truth, steps, seen, until, off } = run, sheet = flat(frame, redraw), long = t.length;
  const answers = { plain: unpacked(run.guesses.plain), physics: unpacked(run.guesses.physics) };
  let step = 0;
  return {
    seconds: 7.5,
    at(part) {
      const time = part * (steps.length - 1), k = Math.min(Math.floor(time), steps.length - 2), rest = time - k;
      step = Math.round(time);
      sheet.clear();
      const { pen, high, top } = sheet, { px, py, edge } = axes(sheet, { x: [0, 6], y: [-1.15, 1.35], across: [0, 1, 2, 3, 4, 5, 6], up: [-1, -0.5, 0, 0.5, 1], names: ["t", "u"] });
      // Behind the last measurement nobody has looked.
      pen.fillStyle = ink("--soft", 0.07);
      pen.fillRect(px(until), edge.top, px(6) - px(until), high - edge.bottom - edge.top);
      pen.fillStyle = ink("--soft"); pen.font = "13px Barlow, sans-serif"; pen.textAlign = "left";
      pen.fillText("no measurements", px(until) + 8, edge.top + 12);
      const points = (values) => t.map((x, n) => [px(x), py(values(n))]);
      line(pen, points((n) => truth[n]), ink("--soft", 0.8), 1.6, [5, 5]);
      for (const [name, color] of [["plain", "--run-2"], ["physics", "--run-1"]]) line(pen, points((n) => between(answers[name][k * long + n], answers[name][(k + 1) * long + n], rest)), ink(color), 3.2);
      pen.fillStyle = ink("--ink");
      seen[0].forEach((x, n) => sheet.dot(px(x), py(seen[1][n]), 4.5));
      pen.font = "600 13px Barlow, sans-serif";
      [["With the equation", "--run-1"], ["Without it", "--run-2"], ["Exact solution", "--soft"]].forEach(([name, color], n) => { pen.fillStyle = ink(color); pen.fillText(name, px(until) + 8, high - edge.bottom - 54 + 18 * n); });
      void top;
    },
    told: () => `Step ${steps[step]}, error after the last measurement ${short(off.physics[step], 2)} and ${short(off.plain[step], 2)}`,
  };
}
