// The cost of a sine model over its two weights, with the steps of Adam and of a particle swarm.
import { element, short } from "../../core/format.js";
import { Scene } from "../../surface/scene.js";
import { costsOf, MODELS, rowsOf } from "../models.js";
import { between } from "../picture.js";

export default async function surface({ frame, data }) {
  const sine = await data("sine"), { runs, particles } = sine.surface, last = runs[0].path.length - 1;
  const canvas = element("canvas"), labels = element("div", { class: "labels" }), named = ["Adam", "Particle swarm"].map((name, k) => element("span", { style: `--run:var(--way-${k + 1})` }, name));
  frame.append(canvas, labels, element("p", { class: "names" }, ...named));
  const scene = Object.assign(new Scene(canvas, labels, { names: ["a", "b", "cost"], bold: 1.4 }), { tidy: true }), best = runs[1].path.at(-1);
  const axis = (reach) => Array.from({ length: 91 }, (_, k) => reach * (k / 45 - 1)), w0 = axis(3.2), w1 = axis(2.6);
  scene.setSurface({ w0, w1, cost: costsOf(rowsOf(sine, "clean", "t"), MODELS.sine.predict, w0, w1) }, { places: [best, best.map((v) => -v)], cost: runs[1].cost.at(-1) }, null, true);
  scene.setRuns(runs.map(({ path, cost, slope }, k) => ({
    color: `--way-${k + 1}`, cost, w0: path.map(([a]) => a), w1: path.map(([, b]) => b), slope0: slope.map(([a]) => a), slope1: slope.map(([, b]) => b),
    ...(k ? { company: { shape: "points", count: 12, places: particles } } : {}),
  })));
  let step = 0, part = 0;
  const draw = () => {
    const { space, turning } = scene.cameras, shape = canvas.clientWidth / Math.max(canvas.clientHeight, 1);
    // The picture turns a little while it plays. A narrow one is seen from further away.
    const angle = between(0.18, 0.78, part), far = 3.35 * (shape < 1.1 ? 1.38 : shape < 1.35 || canvas.clientHeight < 320 ? 1.16 : 1);
    turning.target.set(0, shape < 1.1 ? 0.22 : 0.3, 0);
    space.position.set(far * Math.sin(angle + 0.1), 0.78 * far, far * Math.cos(angle + 0.1));
    space.lookAt(turning.target);
    scene.setTime(part * last);
    scene.drawNow(0);
    step = Math.floor(part * last);
  };
  scene.drawNow(1e4);
  new ResizeObserver(draw).observe(canvas);
  return {
    seconds: 8, at(to) { part = to; draw(); }, look: () => scene.recolour(),
    course: () => ({ what: "the cost of Adam above, and of the particle swarm below it", rows: runs.map(({ cost }) => (at) => cost[Math.round(at * last)]) }),
    told: () => `Cost: Adam ${short(runs[0].cost[step], 3)}, swarm ${short(runs[1].cost[step], 3)}`,
  };
}
