// The cost of a sine model over its two weights, with the steps of Adam and of a particle swarm.
import { element, short } from "../../core/format.js";
import { packed } from "../../core/page.js";
import { rgbLight } from "../../core/spectrum.js";
import { Scene } from "../../surface/scene.js";
import { hands, placeOf } from "../hands.js";
import { descend, swarm } from "../live.js";
import { COSTS, costsOf, MODELS, rowsOf } from "../models.js";
import { axes, between, field, flat, ink, line, rgb } from "../picture.js";

const REACH = [3.2, 2.6]; // how far the two weights go to both sides

// Without WebGL the same surface is a map, which can only be moved and brought nearer.
const drawn3d = !!document.createElement("canvas").getContext("webgl2");
export const hold = { up: drawn3d ? "y" : null, height: "", does: "Click a place to start there", taps: "Tap a place to start there" };

export default async function surface({ frame, data, redraw, replay, view }) {
  const sine = await data("sine"), kept = sine.surface.runs, last = kept[0].path.length - 1, rows = rowsOf(sine, "clean", "t");
  let runs = kept;
  const draw = drawn3d ? solid(frame, sine, rows, view) : fromAbove(frame, kept, rows, redraw, view);
  frame.append(element("p", { class: "names" }, ...["Adam", "Particle swarm"].map((name, k) => element("span", { style: `--run:var(--way-${k + 1})` }, name))));
  let step = 0;
  const take = (next, places) => { runs = next; draw.take(next, places); replay(); };
  hands(frame, { click(x, y) {
    const from = draw.placeAt(x, y);
    if (!from) return;
    // Both methods begin where somebody has clicked, and every step is calculated now.
    const { predict } = MODELS.sine, flock = swarm(rows, "sine", predict, from, last);
    take([descend(rows, "sine", predict, from, last), flock], packed(Float32Array.from(flock.places.flat(2))));
    view.changed(() => take(kept, sine.surface.particles));
  } });
  return {
    seconds: 8, at(part) { step = Math.floor(part * last); draw(part); }, look: () => draw.look?.(),
    course: () => ({ what: "the cost of Adam above, and of the particle swarm below it", rows: runs.map(({ cost }) => (at) => cost[Math.round(at * last)]) }),
    told: () => `Cost: Adam ${short(runs[0].cost[step], 3)}, swarm ${short(runs[1].cost[step], 3)}`,
  };
}

function solid(frame, sine, rows, view) {
  const { runs, particles } = sine.surface, last = runs[0].path.length - 1, best = runs[1].path.at(-1);
  const canvas = element("canvas"), labels = element("div", { class: "labels" });
  frame.append(canvas, labels);
  let pointed = null;
  const scene = Object.assign(new Scene(canvas, labels, { names: ["a", "b", "cost"], bold: 1.4, onpick: (place) => { pointed = place; } }), { tidy: true });
  const [w0, w1] = REACH.map((reach) => Array.from({ length: 91 }, (_, k) => reach * (k / 45 - 1)));
  scene.setSurface({ w0, w1, cost: costsOf(rows, MODELS.sine.predict, w0, w1) }, { places: [best, best.map((v) => -v)], cost: runs[1].cost.at(-1) }, null, true);
  const lay = (runs, particles) => scene.setRuns(runs.map(({ path, cost, slope }, k) => ({
    color: `--way-${k + 1}`, cost, w0: path.map(([a]) => a), w1: path.map(([, b]) => b), slope0: slope.map(([a]) => a), slope1: slope.map(([, b]) => b),
    ...(k ? { company: { shape: "points", count: 12, places: particles } } : {}),
  })));
  lay(runs, particles);
  let now = 0, angle = 0;
  const draw = (part = now) => {
    now = part;
    const { space, turning } = scene.cameras, shape = canvas.clientWidth / Math.max(canvas.clientHeight, 1);
    // The picture turns a little while it plays, until somebody takes hold of it. A narrow one is seen from further away.
    if (!view.touched) angle = between(0.18, 0.78, part);
    const held = view.now, back = 3.35 * (shape < 1.1 ? 1.38 : shape < 1.35 || canvas.clientHeight < 320 ? 1.27 : 1);
    const around = angle + 0.1, steep = Math.atan(0.78) + held.tilt, far = Math.hypot(1, 0.78) * back * held.far;
    // So much of the space is one pixel, as long as it is not brought nearer.
    const unit = (2 * Math.hypot(1, 0.78) * back * Math.tan((space.fov * Math.PI) / 360)) / Math.max(canvas.clientHeight, 1), [x, y, z] = [held.x, held.y, held.z].map((v) => v * unit);
    turning.target.set(x * Math.cos(around) + z * Math.sin(around), (shape < 1.1 ? 0.22 : 0.3) + y, z * Math.cos(around) - x * Math.sin(around));
    space.position.set(Math.sin(around - held.turn) * Math.cos(steep), Math.sin(steep), Math.cos(around - held.turn) * Math.cos(steep)).multiplyScalar(far).add(turning.target);
    space.lookAt(turning.target);
    scene.setTime(part * last);
    scene.drawNow(0);
  };
  scene.drawNow(1e4);
  new ResizeObserver(() => draw()).observe(canvas);
  draw.look = () => scene.recolour();
  draw.take = lay;
  // The scene knows which place of the surface is seen where, and tells it after a double click.
  draw.placeAt = (x, y) => {
    const { left, top } = frame.getBoundingClientRect();
    pointed = null;
    canvas.dispatchEvent(new MouseEvent("dblclick", { clientX: left + x, clientY: top + y }));
    if (pointed) return pointed;
    // Beside the surface it is the place of the map below it.
    const { space } = scene.cameras, eye = space.position, seen = eye.clone().set((2 * x) / canvas.clientWidth - 1, 1 - (2 * y) / canvas.clientHeight, 0.5).unproject(space).sub(eye), far = -eye.y / seen.y;
    const place = [eye.x + far * seen.x, -eye.z - far * seen.z];
    return far > 0 && place.every((v) => Math.abs(v) <= 1) ? place.map((v, axis) => v * REACH[axis]) : null;
  };
  return draw;
}

/** The same surface as a map, for a browser without WebGL. */
function fromAbove(frame, runs, rows, redraw, view) {
  const sheet = flat(frame, redraw, view), last = runs[0].path.length - 1, ground = element("canvas"), [wideA, wideB] = REACH;
  const costOf = (a, b) => rows.reduce((sum, [x, y]) => sum + COSTS.squared(a * Math.sin(b * x) - y), 0) / rows.length;
  const low = Math.log(runs[1].cost.at(-1)), room = Math.log(costOf(wideA, wideB)) - low;
  let made = "", seen = null;
  const draw = (part) => {
    const { pen, canvas, wide, high } = sheet, { px, py, at, frame: close } = axes(sheet, { x: [-wideA, wideA], y: [-wideB, wideB], names: ["a", "b"] });
    seen = at;
    sheet.clear();
    // The ground is calculated once for every size and look.
    const key = [wide, high, px(0), py(0), px(1), ...rgb("--stage")].join(" ");
    if (key !== made) {
      field(sheet, { middle: [px(0), py(0)], scale: 1, step: 5, soft: true }, (x, y, to, at) => {
        const cost = costOf(x / (px(1) - px(0)), y / (py(0) - py(1)));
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
  draw.take = (next) => { runs = next; };
  draw.placeAt = (x, y) => { const place = seen && placeOf(seen, x, y); return place && Math.abs(place[0]) <= wideA && Math.abs(place[1]) <= wideB ? place : null; };
  return draw;
}
