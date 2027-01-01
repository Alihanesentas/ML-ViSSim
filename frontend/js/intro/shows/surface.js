// The cost of a sine model over its two weights, with the steps of Adam and of a particle swarm.
import { element, short } from "../../core/format.js";
import { rgbLight } from "../../core/spectrum.js";
import { Scene } from "../../surface/scene.js";
import { COSTS, costsOf, MODELS, rowsOf } from "../models.js";
import { axes, between, field, flat, ink, line, rgb } from "../picture.js";

const REACH = [3.2, 2.6]; // how far the two weights go to both sides

export default async function surface({ frame, data, redraw }) {
  const sine = await data("sine"), { runs } = sine.surface, last = runs[0].path.length - 1, rows = rowsOf(sine, "clean", "t");
  const draw = document.createElement("canvas").getContext("webgl2") ? solid(frame, sine, rows) : fromAbove(frame, runs, rows, redraw);
  frame.append(element("p", { class: "names" }, ...["Adam", "Particle swarm"].map((name, k) => element("span", { style: `--run:var(--way-${k + 1})` }, name))));
  let step = 0;
  return {
    seconds: 8, at(part) { step = Math.floor(part * last); draw(part); }, look: () => draw.look?.(),
    course: () => ({ what: "the cost of Adam above, and of the particle swarm below it", rows: runs.map(({ cost }) => (at) => cost[Math.round(at * last)]) }),
    told: () => `Cost: Adam ${short(runs[0].cost[step], 3)}, swarm ${short(runs[1].cost[step], 3)}`,
  };
}

function solid(frame, sine, rows) {
  const { runs, particles } = sine.surface, last = runs[0].path.length - 1, best = runs[1].path.at(-1);
  const canvas = element("canvas"), labels = element("div", { class: "labels" });
  frame.append(canvas, labels);
  const scene = Object.assign(new Scene(canvas, labels, { names: ["a", "b", "cost"], bold: 1.4 }), { tidy: true });
  const [w0, w1] = REACH.map((reach) => Array.from({ length: 91 }, (_, k) => reach * (k / 45 - 1)));
  scene.setSurface({ w0, w1, cost: costsOf(rows, MODELS.sine.predict, w0, w1) }, { places: [best, best.map((v) => -v)], cost: runs[1].cost.at(-1) }, null, true);
  scene.setRuns(runs.map(({ path, cost, slope }, k) => ({
    color: `--way-${k + 1}`, cost, w0: path.map(([a]) => a), w1: path.map(([, b]) => b), slope0: slope.map(([a]) => a), slope1: slope.map(([, b]) => b),
    ...(k ? { company: { shape: "points", count: 12, places: particles } } : {}),
  })));
  let now = 0;
  const draw = (part = now) => {
    now = part;
    const { space, turning } = scene.cameras, shape = canvas.clientWidth / Math.max(canvas.clientHeight, 1);
    // The picture turns a little while it plays. A narrow one is seen from further away.
    const angle = between(0.18, 0.78, part), far = 3.35 * (shape < 1.1 ? 1.38 : shape < 1.35 || canvas.clientHeight < 320 ? 1.16 : 1);
    turning.target.set(0, shape < 1.1 ? 0.22 : 0.3, 0);
    space.position.set(far * Math.sin(angle + 0.1), 0.78 * far, far * Math.cos(angle + 0.1));
    space.lookAt(turning.target);
    scene.setTime(part * last);
    scene.drawNow(0);
  };
  scene.drawNow(1e4);
  new ResizeObserver(() => draw()).observe(canvas);
  draw.look = () => scene.recolour();
  return draw;
}

/** The same surface as a map, for a browser without WebGL. */
function fromAbove(frame, runs, rows, redraw) {
  const sheet = flat(frame, redraw), last = runs[0].path.length - 1, ground = element("canvas"), [wideA, wideB] = REACH;
  const costOf = (a, b) => rows.reduce((sum, [x, y]) => sum + COSTS.squared(a * Math.sin(b * x) - y), 0) / rows.length;
  const low = Math.log(runs[1].cost.at(-1)), room = Math.log(costOf(wideA, wideB)) - low;
  let made = "";
  return (part) => {
    const { pen, canvas, wide, high } = sheet, { px, py, left, right, top, bottom, frame: close } = axes(sheet, { x: [-wideA, wideA], y: [-wideB, wideB], names: ["a", "b"] });
    sheet.clear();
    // The ground is calculated once for every size and look.
    const key = [wide, high, ...rgb("--stage")].join(" ");
    if (key !== made) {
      field(sheet, { middle: [(left + right) / 2, (top + bottom) / 2], scale: 1, step: 5, soft: true }, (x, y, to, at) => {
        const cost = costOf((2 * wideA * x) / (right - left), (2 * wideB * y) / (bottom - top));
        to.set([...rgbLight(1 - Math.min(Math.max((Math.log(cost) - low) / room, 0), 1)), 255], at);
      });
      Object.assign(ground, { width: canvas.width, height: canvas.height });
      ground.getContext("2d").drawImage(canvas, 0, 0);
      made = key;
    } else if (wide && high) pen.drawImage(ground, 0, 0, wide, high);
    runs.forEach(({ path }, k) => {
      const walked = path.slice(0, Math.floor(part * last) + 1).map(([a, b]) => [px(a), py(b)]);
      line(pen, walked, ink("--stage"), 5);
      line(pen, walked, ink(`--way-${k + 1}`), 2.5);
      pen.fillStyle = ink(`--way-${k + 1}`); pen.strokeStyle = ink("--stage"); pen.lineWidth = 2;
      sheet.dot(...walked.at(-1), 6); pen.stroke();
    });
    close();
  };
}
