// A model somebody typed in the playground: three neurons, ten weights, two optimizers. The curves and the costs on
// new rows are calculated here from the recorded weights.
import { short } from "../core/format.js";
import { plot } from "../core/plot.js";

const COLORS = ["--way-1", "--way-2"], REACH = 3;

export default async function own(host) {
  const run = await host.data("own"), svg = host.chart("The rows, and the curve of the model for both optimizers"), last = run.steps.length - 1;
  const line = Array.from({ length: 121 }, (_, k) => -REACH + (2 * REACH * k) / 120);
  const model = (weights) => {
    const w = Object.fromEntries(run.names.map((name, k) => [name, weights[k]]));
    return (x) => w.c + [1, 2, 3].reduce((sum, i) => sum + w[`v${i}`] * Math.tanh(w[`a${i}`] * x + w[`b${i}`]), 0);
  };
  const costOf = (p, { x, y }) => x.reduce((sum, at, i) => sum + (p(at) - y[i]) ** 2 / 2, 0) / x.length;
  return {
    last, pace: 75, whole: true,
    show(k) {
      plot(svg, {
        x: { title: "x", range: [-REACH, REACH] }, y: { title: "y", range: [-1.6, 1.6] },
        lines: run.runs.map(({ name, weights }, i) => { const p = model(weights[k]); return { name, color: `var(${COLORS[i]})`, points: line.map((x) => [x, p(x)]) }; }),
        dots: [{ color: "var(--soft)", radius: 2.2, opacity: 0.75, points: run.new.x.map((x, i) => [x, run.new.y[i]]) }],
      });
    },
    now: (k) => `Step ${run.steps[k]}`,
    facts: (k) => run.runs.map(({ name, weights }, i) => [COLORS[i], name, short(costOf(model(weights[k]), run.new), 3), ""]),
    unit: "cost on new rows",
    stop() {},
  };
}
