// A damped spring from twelve measurements: one network knows its equation, the other one does not.
import { short } from "../../core/format.js";
import { axes, between, flat, ink, line, unpacked } from "../picture.js";

const HIGH = 1.35, LOW = -1.15;

export const hold = { up: "y", height: "Behind them: the answers of the steps before" };

export default async function spring({ frame, data, chosen, redraw, view }) {
  const run = await data("spring"), { t, truth, steps, seen, until, off } = run, sheet = flat(frame, redraw, view), long = t.length;
  const answers = { plain: unpacked(run.guesses.plain), physics: unpacked(run.guesses.physics) };
  const curves = [["physics", "--run-1", "With the equation"], ["plain", "--run-2", "Without it"]];
  let visible, step = 0;
  function choose() {
    const mode = chosen('select[name="constraint"]');
    visible = curves.filter(([name]) => mode === "both" || name === mode);
  }
  choose();
  return {
    seconds: 7.5, choose,
    at(part) {
      const time = part * (steps.length - 1), k = Math.min(Math.floor(time), steps.length - 2), rest = time - k;
      step = Math.round(time);
      sheet.clear();
      const { pen } = sheet, last = steps.at(-1), { at, px, left, top, bottom, bold, lift, flat: front, frame: close } = axes(sheet, { x: [0, 6], y: [LOW, HIGH], names: ["t", "u"], tall: { name: "step", marks: [100, 200, 300, 400].map((n) => [n / last, n]) } });
      const now = between(steps[k], steps[k + 1], rest) / last;
      const points = (values, depth) => t.map((x, n) => { const y = values(n); return front || (y <= HIGH && y >= LOW) ? at(x, y, depth) : null; });
      if (front) {
        // Behind the last measurement nobody has looked.
        pen.fillStyle = ink("--soft", 0.07);
        pen.fillRect(px(until), top, px(6) - px(until), bottom - top);
      } else {
        // From the side, the answers of the steps before stand behind these.
        close();
        pen.globalAlpha = Math.min(1.2 * lift, 0.3);
        for (let n = 0; n <= k; n++) for (const [name, color] of visible) line(pen, points((i) => answers[name][n * long + i], steps[n] / last), ink(color), 1.2);
        pen.globalAlpha = 1;
      }
      line(pen, points((n) => truth[n], now), ink("--soft", 0.8), 1.6, [5, 5]);
      for (const [name, color] of visible) line(pen, points((n) => between(answers[name][k * long + n], answers[name][(k + 1) * long + n], rest), now), ink(color), 3.2 * bold);
      pen.fillStyle = ink("--ink");
      seen[0].forEach((x, n) => { const [a, b] = at(x, seen[1][n], now); sheet.dot(a, b, 4.5 * bold); });
      // The words stay where they can be read, however the picture is held.
      const words = front && px(until) > left ? Math.min(px(until), sheet.wide - 170) + 12 : left + 34;
      pen.textAlign = "left"; pen.font = "13px Barlow, sans-serif"; pen.fillStyle = ink("--soft");
      if (front && px(until) > left) pen.fillText("no measurements", words, top + 24);
      pen.font = "600 13px Barlow, sans-serif";
      [...visible.map(([, color, label]) => [label, color]), ["Exact solution", "--soft"]].forEach(([name, color], n) => { pen.fillStyle = ink(color); pen.fillText(name, words, top + 46 + 18 * n); });
      if (front) close();
    },
    course: () => ({ what: "the error after the last measurement", rows: visible.map(([name]) => (part) => off[name][Math.round(part * (steps.length - 1))]) }),
    told: () => visible.map(([name, , label]) => `${label}: ${short(off[name][step], 2)}`).join(" · "),
  };
}
