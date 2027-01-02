// A damped spring from twelve measurements: one network knows its equation, the other one does not.
import { short } from "../../core/format.js";
import { hands, nearestTo, placeOf } from "../hands.js";
import { lbfgs, springAt, springLoss } from "../live.js";
import { axes, between, flat, ink, inside, line, unpacked } from "../picture.js";

const HIGH = 1.35, LOW = -1.15;

export const hold = { up: "y", height: "Behind them: the answers of the steps before", does: "Drag a measurement, both networks learn again", taps: "Hold a measurement and move it" };

export default async function spring({ frame, data, redraw, show, replay, view }) {
  const run = await data("spring"), { t, truth, steps, until } = run, sheet = flat(frame, redraw, view), long = t.length;
  const kept = { seen: run.seen, off: run.off, answers: { plain: unpacked(run.guesses.plain), physics: unpacked(run.guesses.physics) } };
  let step = 0, { seen, off, answers } = kept, spots = [], known = null, depth = 0, waiting = 0;
  /** Both trainings from their first step, on measurements that somebody has moved. */
  const trained = (seen) => {
    const answers = {}, off = {};
    for (const name of ["plain", "physics"]) {
      const loss = springLoss(seen, run.places, name === "physics"), all = (answers[name] = new Float32Array(steps.length * long));
      lbfgs(loss, run.start, steps).forEach((theta, k) => t.forEach((x, n) => { all[k * long + n] = springAt(theta, loss, x); }));
      const after = t.flatMap((x, n) => (x > until ? [n] : []));
      off[name] = steps.map((_, k) => Math.sqrt(after.reduce((sum, n) => sum + (all[k * long + n] - truth[n]) ** 2, 0) / after.length));
    }
    return { seen, answers, off };
  };
  hands(frame, {
    grab: (x, y, far) => nearestTo(spots, x, y, far),
    move(k, x, y) {
      const place = placeOf(known, x, y, depth);
      if (!place) return;
      const limits = [[0, until], [LOW, HIGH]];
      seen = seen.map((row, axis) => row.map((v, n) => (n === k ? inside(place[axis], ...limits[axis]) : v)));
      view.changed(() => { ({ seen, off, answers } = kept); replay(); });
      // Once for every picture, however often the mouse tells where it is.
      waiting ||= requestAnimationFrame(() => { waiting = 0; if (seen !== kept.seen) { ({ off, answers } = trained(seen)); show(); } });
    },
  });
  return {
    seconds: 7.5,
    at(part) {
      const time = part * (steps.length - 1), k = Math.min(Math.floor(time), steps.length - 2), rest = time - k;
      step = Math.round(time);
      sheet.clear();
      const { pen } = sheet, last = steps.at(-1), { at, px, left, top, bottom, bold, lift, flat: front, frame: close } = axes(sheet, { x: [0, 6], y: [LOW, HIGH], names: ["t", "u"], tall: { name: "step", marks: [100, 200, 300, 400].map((n) => [n / last, n]) } });
      const now = (depth = between(steps[k], steps[k + 1], rest) / last), both = [["plain", "--run-2"], ["physics", "--run-1"]];
      const points = (values, depth) => t.map((x, n) => { const y = values(n); return front || (y <= HIGH && y >= LOW) ? at(x, y, depth) : null; });
      if (front) {
        // Behind the last measurement nobody has looked.
        pen.fillStyle = ink("--soft", 0.07);
        pen.fillRect(px(until), top, px(6) - px(until), bottom - top);
      } else {
        // From the side, the answers of the steps before stand behind these.
        close();
        pen.globalAlpha = Math.min(1.2 * lift, 0.3);
        for (let n = 0; n <= k; n++) for (const [name, color] of both) line(pen, points((i) => answers[name][n * long + i], steps[n] / last), ink(color), 1.2);
        pen.globalAlpha = 1;
      }
      line(pen, points((n) => truth[n], now), ink("--soft", 0.8), 1.6, [5, 5]);
      for (const [name, color] of both) line(pen, points((n) => between(answers[name][k * long + n], answers[name][(k + 1) * long + n], rest), now), ink(color), 3.2 * bold);
      pen.fillStyle = ink("--ink");
      known = at; spots = seen[0].map((x, n) => at(x, seen[1][n], now));
      for (const [a, b] of spots) sheet.dot(a, b, 4.5 * bold);
      // The words stay where they can be read, however the picture is held.
      const words = front && px(until) > left ? Math.min(px(until), sheet.wide - 170) + 12 : left + 34;
      pen.textAlign = "left"; pen.font = "13px Barlow, sans-serif"; pen.fillStyle = ink("--soft");
      if (front && px(until) > left) pen.fillText("no measurements", words, top + 24);
      pen.font = "600 13px Barlow, sans-serif";
      [["With the equation", "--run-1"], ["Without it", "--run-2"], ["Exact solution", "--soft"]].forEach(([name, color], n) => { pen.fillStyle = ink(color); pen.fillText(name, words, top + 46 + 18 * n); });
      if (front) close();
    },
    course: () => ({ what: "the error after the last measurement, with the equation above and without it below", rows: [off.physics, off.plain].map((list) => (part) => list[Math.round(part * (steps.length - 1))]) }),
    told: () => `${innerWidth > 760 ? "In the grey part: error" : "Error"} ${short(off.physics[step], 2)}, without it ${short(off.plain[step], 2)}`,
  };
}
