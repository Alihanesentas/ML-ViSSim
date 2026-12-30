// Three optimizers on a surface with four valleys. All of it is calculated here, so this slide waits for nothing.
//
// Every picture of a slide has this form: a function that gets the place to draw in and gives back
//   last: the number of the last frame, pace: milliseconds for one, whole: whether only whole frames can be shown
//   show(frame), now(frame): what stands beside the bar, facts(frame): [colour, name, value, more]
//   stop(): gives back what it holds, and the renderer if there is one. `host.changed()` tells the slide that there is something new to play.
import { short } from "../core/format.js";
import { Scene } from "../surface/scene.js";

const HALF = 4.5, SIDE = 110, STEPS = 120, START = [-2, 4.3];

// The surface of Styblinski and Tang, as in backend/models/landscapes.py
const cost = (w) => w.reduce((sum, v) => sum + v ** 4 - 16 * v ** 2 + 5 * v, 0) / 2;
const slope = (w) => w.map((v) => 2 * v ** 3 - 16 * v + 2.5);

/** Each gets the slope, the number of the step from 1 and a memory of its own, and gives back how far to go. */
const RULES = [
  ["Gradient descent", (g) => g.map((v) => -0.01 * v)],
  ["Momentum", (g, _, kept) => (kept.v = g.map((v, i) => 0.9 * (kept.v?.[i] ?? 0) - 0.01 * v))],
  ["Adam", (g, t, kept) => {
    kept.m = g.map((v, i) => 0.9 * (kept.m?.[i] ?? 0) + 0.1 * v);
    kept.s = g.map((v, i) => 0.999 * (kept.s?.[i] ?? 0) + 0.001 * v * v);
    return kept.m.map((m, i) => (-0.1 * m) / (1 - 0.9 ** t) / (Math.sqrt(kept.s[i] / (1 - 0.999 ** t)) + 1e-8));
  }],
];

export function walks(start) {
  return RULES.map(([name, rule], k) => {
    const kept = {}, places = [start];
    for (let t = 1; t <= STEPS; t++) {
      const w = places.at(-1), go = rule(slope(w), t, kept);
      places.push(w.map((v, i) => v + go[i]));
    }
    const slopes = places.map(slope);
    return { name, color: `--way-${k + 1}`, w0: places.map(([a]) => a), w1: places.map(([, b]) => b), cost: places.map(cost), slope0: slopes.map(([a]) => a), slope1: slopes.map(([, b]) => b) };
  });
}

/** The lowest place along one direction. Both directions are alike. */
function lowest() {
  let v = -3;
  for (let k = 0; k < 20; k++) v -= slope([v])[0] / (6 * v * v - 16);
  return [v, v];
}

export default function walk(host) {
  const scene = new Scene(host.canvas(), host.labels()), line = Array.from({ length: SIDE }, (_, k) => -HALF + (2 * HALF * k) / (SIDE - 1)), low = lowest();
  scene.setSurface({ w0: line, w1: line, cost: line.map((b) => line.map((a) => cost([a, b]))) }, { places: [low], cost: cost(low) }, null, false);
  let runs;
  const begin = (start) => { runs = walks(start); scene.setRuns(runs); };
  begin(START);
  host.onclick((event) => {
    const at = scene.cameras.under(event);
    if (!at) return;
    begin([at.x * HALF, -at.z * HALF]);
    host.changed();
  });
  // What a walk has reached: the lowest place, another valley, or neither yet.
  const where = (run, k) => {
    const flat = Math.hypot(run.slope0[k], run.slope1[k]) < 1;
    return !flat ? "" : run.cost[k] - cost(low) < 0.1 ? "lowest point" : "local minimum";
  };
  return {
    last: STEPS, pace: 55, scene,
    show: (frame) => scene.setTime(frame),
    now: (k) => `Step ${k}`,
    facts: (k) => runs.map((run) => [run.color, run.name, short(run.cost[k], 3), where(run, k)]),
    unit: "cost",
    stop: () => scene.renderer,
  };
}
