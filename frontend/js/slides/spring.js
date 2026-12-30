// The same network trained with and without the equation of a spring, step by step.
import { short } from "../core/format.js";
import { plot } from "../core/plot.js";

const COLORS = { physics: "--run-1", plain: "--run-2" }, NAMES = { physics: "With the equation", plain: "Without it" };

export default async function spring(host) {
  const run = await host.data("spring"), svg = host.chart("Measurements, the true curve and the answer of both networks"), last = run.steps.length - 1;
  const line = (values) => run.t.map((t, i) => [t, values[i]]);
  return {
    last, pace: 160, whole: true,
    show(k) {
      plot(svg, {
        x: { title: "t", range: [run.t[0], run.t.at(-1)] }, y: { title: "u", range: [-1.1, 1.35] },
        references: [...run.gap.map((at, i) => ({ axis: "x", at, name: i ? "to" : "no data from", top: true })), { axis: "x", at: run.until, name: "last measurement" }],
        lines: [{ name: "True curve", color: "var(--ink)", faded: 0.5, points: line(run.truth) }, ...["plain", "physics"].map((name) => ({ name: NAMES[name], color: `var(${COLORS[name]})`, points: line(run.guesses[name][k]) }))],
        dots: [{ above: true, color: "var(--ink)", radius: 4, points: run.seen.t.map((t, i) => [t, run.seen.u[i]]) }],
      });
    },
    now: (k) => `Step ${run.steps[k]}`,
    // The error at the measurements, in the gap and after the last one. The last is what counts.
    facts: (k) => ["physics", "plain"].map((name) => [COLORS[name], NAMES[name], short(run.off[name][k][2], 2), ""]),
    unit: "error after the last measurement",
    stop() {},
  };
}
