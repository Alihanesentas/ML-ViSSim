// The cost of a sine model over its two weights, with the steps of a gradient method and of a particle swarm. The start is set by hand on the
// surface, and both runs are calculated again from there.
import { element, short } from "../../core/format.js";
import { calm, packed } from "../../core/page.js";
import { rgbLight } from "../../core/spectrum.js";
import { Scene } from "../../surface/scene.js";
import { costAt, descend, fly, METHODS, STEPS, tableOf } from "../live/surface.js";
import { costsOf, MODELS, rowsOf } from "../models.js";
import { axes, between, field, flat, ink, inside, line, rgb } from "../picture.js";

const REACH = [3.2, 2.6]; // how far the two weights go to both sides
const SIDE = 91; // places of the surface along each weight
const FIRST = { start: [1, 0.5], rate: 0.05, beta1: 0.9, momentum: 0.9, count: 12 }; // as the recorded run
const PAUSE = 500; // ms after which a slider that moves again begins another change
const COLORS = ["--way-1", "--way-2"], SWARM = "Particle swarm";

// Without WebGL the same surface is a map, which can only be moved and brought nearer.
const drawn3d = !!document.createElement("canvas").getContext("webgl2");
export const hold = { up: drawn3d ? "y" : null, height: "" };

export default async function surface({ frame, data, chosen, redraw, renew, view }) {
  const sine = await data("sine"), rows = rowsOf(sine, "clean", "t"), table = tableOf(rows);
  const set = { ...FIRST };
  let method = chosen() ?? "adam", ran = null, before = null, swarm = null, changing = ["", 0], step = 0, time = 0, lit = null, probe = null, holds = false;
  const memoryOf = (kind) => set[METHODS[kind].memory] ?? 0;
  const follow = (other = {}) => descend(table, { method, rate: set.rate, memory: memoryOf(method), ...other }, set.start);
  /** Both runs of this setting. They are only calculated when somebody looks at them, and the swarm only if its own settings have changed. */
  const runs = () => {
    if (swarm?.start !== set.start || swarm.count !== set.count) swarm = Object.assign(fly(table, { count: set.count }, set.start), { start: set.start });
    return (ran ??= [follow(), swarm]);
  };
  /** Something changes. The runs before it stay visible until the next change begins. */
  function change(what, now = performance.now()) {
    if (what !== changing[0] || (typeof what === "string" && now - changing[1] > PAUSE)) before = runs();
    changing = [what, now];
    ran = null;
  }
  const picture = (drawn3d ? solid : fromAbove)(frame, sine, rows, redraw, view);
  const names = element("p", { class: "names" }, ...[0, 1].map((k) => element("span", { style: `--run:var(${COLORS[k]})` }, k ? SWARM : METHODS[method].label)));
  frame.append(names);
  const fit = inset(frame, rows);
  const same = (a, b) => a === b || (a.cost.length === b.cost.length && a.cost.at(-1) === b.cost.at(-1) && String(a.path[0]) === String(b.path[0]));
  const touched = () => method !== "adam" || Object.keys(FIRST).some((name) => String(set[name]) !== String(FIRST[name]));
  const older = () => (before ?? []).map((run, k) => (same(run, runs()[k]) ? null : run));
  const placeOf = (run, k = step) => run.path[Math.min(k, run.path.length - 1)], costOf = (run, k = step) => run.cost[Math.min(k, run.cost.length - 1)];
  const show = () => {
    const [one, other] = runs();
    picture({ runs: runs(), time, step, lit, probe, before: older(), start: set.start, ahead: touched(), holds });
    fit({ weights: [placeOf(one), placeOf(other)], probe, lit });
  };
  function startAt(place, what) { change(what); set.start = place.map((v) => Number(v.toFixed(3))); }
  /** Whoever works on the surface wants it to stand still. */
  const hands = () => { if (view) view.touched = true; };

  return {
    seconds: 8, steps: STEPS,
    hint: matchMedia("(hover: none)").matches ? "Tap to set the start, or drag it." : "Click to set the start, or drag it.",
    at(part) {
      time = part * STEPS;
      if (Math.abs(time - Math.round(time)) < 1e-6) time = Math.round(time);
      step = Math.floor(time);
      show();
    },
    look: () => { picture.look?.(); fit.look(); },
    choose(name) { change(`method ${name}`); method = name; names.firstChild.textContent = METHODS[name].label; },
    get knobs() {
      const { memory } = METHODS[method];
      return [
        { name: "rate", label: "Learning rate η", low: 0.001, high: 10, fine: true, value: set.rate },
        ...(memory ? [{ name: memory, label: memory === "beta1" ? "β₁ (momentum)" : "Momentum μ", low: 0, high: 0.999, value: set[memory] }] : []),
        { name: "count", label: "Particles of the swarm", low: 2, high: 40, whole: true, value: set.count },
      ];
    },
    set(name, value) { change(name); set[name] = value; },
    effects: `the cost after ${STEPS} steps`,
    effect(name, value) {
      const run = name === "count" ? fly(table, { count: value }, set.start) : follow(name === "rate" ? { rate: value } : { memory: value });
      return run.stop === "diverged" ? Infinity : run.cost.at(-1);
    },
    course: () => ({ what: `the cost of ${METHODS[method].label} above, and of the particle swarm below it`, rows: runs().map((run) => (at) => (run.stop === "diverged" && at * STEPS >= run.cost.length ? NaN : costOf(run, Math.round(at * STEPS)))) }),
    told() {
      const [one, other] = runs(), { label } = METHODS[method], last = one.path.length - 1, rest = `swarm ${short(costOf(other), 3)}`;
      if (one.stop === "diverged" && step >= last) return `Diverged at step ${last + 1}, ${rest}`;
      const place = placeOf(one);
      if (!within(place)) { const k = Number(Math.abs(place[1]) > REACH[1]); return `Off the surface, ${"ab"[k]} = ${short(place[k], 3)}. Cost ${short(costOf(one), 3)}, ${rest}`; }
      return `Cost: ${label} ${short(costOf(one), 3)}, ${rest}`;
    },
    sum: () => sumOf(method, runs()[0], step, set.rate, memoryOf(method)),
    lit(key) { lit = key; redraw(); },
    chart() {
      const said = [METHODS[method].label, "Swarm"];
      return { title: "Cost", log: true, lines: [
        ...older().flatMap((run, k) => (run ? [{ name: `${said[k]} before`, color: COLORS[k], values: run.cost, before: true }] : [])),
        ...runs().map((run, k) => ({ name: said[k], color: COLORS[k], values: run.cost })),
      ] };
    },

    // ---- The hand on the surface
    grab(x, y, near) {
      const at = picture.spot(set.start);
      if (!at || Math.hypot(at[0] - x, at[1] - y) > near) return null;
      const off = [at[0] - x, at[1] - y], what = {};
      return {
        move(a, b) {
          const place = picture.place(a + off[0], b + off[1]);
          if (!place) return;
          hands();
          probe = null;
          holds = true;
          startAt(place, what);
          // From the start it goes on by itself, as long as the hand rests.
          renew({ from: 0 });
        },
        drop() { holds = false; renew({ from: 0 }); },
      };
    },
    click(x, y) {
      const place = picture.place(x, y, true);
      if (!place) return;
      hands();
      probe = null;
      startAt(place, {});
      renew({ from: 0 });
    },
    over(x, y) {
      const place = x === null ? null : picture.place(x, y, true);
      if (!place && !probe) return;
      probe = place;
      show();
    },
    state: () => ({ ...set }),
    restore(kept) {
      // With another chip, `choose` has just kept the runs from before.
      if (performance.now() - changing[1] > 50) change({}); else ran = null;
      Object.assign(set, structuredClone(kept));
    },
  };
}

const two = ([a, b]) => `(${short(a, 3)}, ${short(b, 3)})`;

/** What the next step of the gradient method is made of, with the numbers of this moment. */
function sumOf(method, run, step, rate, memory) {
  const k = Math.min(step, run.path.length - 1), w = run.path[k], g = run.slope[k], { m, s, way } = run.moved[k], was = run.moved[k - 1] ?? { m: [0, 0], s: [0, 0] };
  const eta = short(rate, 3), keep = short(memory, 4), rest = short(1 - memory, 3), next = (rule, numbers) => ({ key: "next", text: `(a, b) ← (a, b) ${rule}`, numbers: `${two(w)} ${numbers}`, value: two([w[0] + way[0], w[1] + way[1]]) });
  const cost = { key: "cost", text: "C(a, b) = mean((a sin(b x) − y)²) / 2", value: run.cost[k] }, slope = { key: "slope", text: "g = (∂C/∂a, ∂C/∂b)", value: two(g) };
  if (method === "descent") return [cost, slope, next("− η g", `− ${eta} · ${two(g)}`)];
  if (method === "momentum") return [cost, slope, { key: "way", text: "v ← μ v − η g", numbers: `${keep} · ${two(was.m)} − ${eta} · ${two(g)}`, value: two(m) }, next("+ v", `+ ${two(m)}`)];
  // Both means begin at 0 and are too small at first. So much of them is there.
  const there = [memory, 0.999].map((kept) => short(1 - kept ** (k + 1), 3));
  return [
    cost,
    { key: "mean", text: "m ← β₁ m + (1 − β₁) ∇C", numbers: `${keep} · ${two(was.m)} + ${rest} · ${two(g)}`, value: two(m) },
    { key: "size", text: "v ← β₂ v + (1 − β₂) (∇C)²", numbers: `0.999 · ${two(was.s)} + 0.001 · ${two(g.map((v) => v * v))}`, value: two(s) },
    next("− η m̂ / √v̂", `− ${eta} · m̂ / √v̂ with m̂ = m / ${there[0]}, v̂ = v / ${there[1]}`),
  ];
}

// ---- What is drawn over the surface: the rest of each run, the run before, the start, and what a line of the calculation stands for

/**
 * pen: of the canvas over the picture. spot([a, b], cost?) tells where a place is seen, and lies([a, b]) the same for one on the ground that is drawn.
 * Both give null outside.
 */
function marks({ pen, dot }, spot, { runs, time, step, lit, probe, before, start, ahead, holds }) {
  pen.save();
  const halo = (points, color, width, dash) => { line(pen, points, ink("--stage", 0.8), width + 2.5); line(pen, points, ink(color), width, dash); };
  pen.lineCap = "round";
  before.forEach((run, k) => { if (run) { pen.globalAlpha = 0.5; line(pen, wayOf(run, 0, spot), ink(COLORS[k]), 1.5, [2, 5]); pen.globalAlpha = 1; } });
  if (ahead) runs.forEach((run, k) => { pen.globalAlpha = 0.75; line(pen, wayOf(run, time, spot), ink(COLORS[k]), 1.6); pen.globalAlpha = 1; });
  const ring = (at, radius, color = "--ink") => {
    if (!at) return;
    pen.beginPath(); pen.arc(at[0], at[1], radius, 0, 7);
    pen.strokeStyle = ink("--stage", 0.8); pen.lineWidth = 4.5; pen.stroke();
    pen.strokeStyle = ink(color); pen.lineWidth = 2; pen.stroke();
  };
  const from = spot(start);
  ring(from, holds ? 15 : 11);
  // A run that leaves the surface is marked where it goes.
  runs.forEach((run, k) => {
    const gone = run.path.findIndex((w) => !within(w));
    if (gone < 1 || (!ahead && gone > time)) return;
    const at = spot(edgeOf(run.path[gone - 1], run.path[gone]));
    if (!at) return;
    const [x, y] = at;
    for (const way of [1, -1]) halo([[x - 6, y - 6 * way], [x + 6, y + 6 * way]], COLORS[k], 2.5);
  });
  const k = Math.min(step, runs[0].path.length - 1), w = runs[0].path[k], here = within(w) && spot(w);
  if (lit && here) {
    const { m, s, way } = runs[0].moved[k], g = runs[0].slope[k];
    const arrow = (size, name, away) => {
      const long = Math.hypot(size[0] / REACH[0], size[1] / REACH[1]);
      if (!(long > 0)) return;
      const points = Array.from({ length: 13 }, (_, n) => spot([0, 1].map((i) => w[i] + (size[i] / long) * ARROW * (n / 12)))).filter(Boolean);
      if (points.length > 2) tipped(points, name, away);
    };
    const tipped = (points, name, away = 15) => {
      const [x, y] = points.at(-1), [u, v] = points.at(-3) ?? points[0], angle = Math.atan2(y - v, x - u), wing = (turn) => [x - 11 * Math.cos(angle + turn), y - 11 * Math.sin(angle + turn)];
      halo(points, "--ink", 3);
      halo([wing(0.45), [x, y], wing(-0.45)], "--ink", 3);
      if (!name) return;
      pen.font = `italic 19px ${getComputedStyle(pen.canvas).getPropertyValue("--large")}`; pen.textAlign = "center"; pen.textBaseline = "middle";
      pen.lineWidth = 4; pen.strokeStyle = ink("--stage"); pen.fillStyle = ink("--ink");
      const at = [x + away * Math.cos(angle), y + away * Math.sin(angle)];
      pen.strokeText(name, ...at); pen.fillText(name, ...at);
    };
    const next = [w[0] + way[0], w[1] + way[1]], to = within(next) ? next : edgeOf(w, next);
    if (lit === "slope") arrow(g, "g");
    if (lit === "mean") { arrow(g, "∇C", 40); arrow(m, "m"); }
    if (lit === "size") {
      // How large the gradient has been along each weight: two bars, the longer one as long as the arrows.
      const sizes = s.map(Math.sqrt), most = Math.max(sizes[0] / REACH[0], sizes[1] / REACH[1]) || 1;
      for (const i of [0, 1]) halo([-1, -0.5, 0, 0.5, 1].map((part) => spot(w.map((v, n) => v + (n === i ? (part * ARROW * sizes[i]) / most : 0)))), "--ink", 3);
    }
    if (lit === "way" || lit === "next") {
      const points = Array.from({ length: 25 }, (_, n) => spot([0, 1].map((i) => between(w[i], to[i], n / 24)))).filter(Boolean), [a, b] = [points[0], points.at(-1)];
      if (points.length > 2 && Math.hypot(a[0] - b[0], a[1] - b[1]) > 16) tipped(points, lit === "way" ? "v" : ""); else if (points.length > 1) halo(points, "--ink", 4);
      if (within(next) && lit === "next") ring(spot(next), 9);
    }
    if (lit === "cost") ring(here, 15);
  }
  if (probe) {
    const at = spot(probe);
    if (at) { const [x, y] = at; halo([[x - 7, y], [x + 7, y]], "--ink", 1.5); halo([[x, y - 7], [x, y + 7]], "--ink", 1.5); pen.fillStyle = ink("--ink"); dot(x, y, 1.5); }
  }
  pen.restore();
}
const ARROW = 0.2; // as long as the arrow that shows the steepest way
const within = ([a, b]) => Math.abs(a) <= REACH[0] && Math.abs(b) <= REACH[1];

/** Where the way from one place to another leaves the surface. */
function edgeOf(from, to) {
  let part = 1;
  for (const i of [0, 1]) { const way = to[i] - from[i], end = Math.sign(way) * REACH[i]; if (way && Math.abs(to[i]) > REACH[i]) part = Math.min(part, (end - from[i]) / way); }
  return [0, 1].map((i) => Math.min(Math.max(from[i] + part * (to[i] - from[i]), -REACH[i]), REACH[i]));
}

/** The way of a run from a time on, in short pieces that lie on the ground. Where it is outside, there is a gap. */
function wayOf(run, time, spot) {
  const points = [], { path } = run;
  for (let k = Math.floor(time); k < path.length - 1; k++) {
    let [from, to] = [path[k], path[k + 1]];
    const [inA, inB] = [within(from), within(to)];
    if (!inA && !inB) { points.push(null); continue; }
    if (!inA) from = edgeOf(to, from); else if (!inB) to = edgeOf(from, to);
    // A ball rolls slowly at both ends of a step, see setTime in js/surface/scene.js.
    const part = k < time && !calm() ? time - k : 0, begin = part * part * (3 - 2 * part), far = Math.hypot((to[0] - from[0]) / REACH[0], (to[1] - from[1]) / REACH[1]), count = Math.min(Math.max(Math.ceil(far / 0.04), 1), 60);
    if (!points.length || !inA) points.push(null, spot([0, 1].map((i) => between(from[i], to[i], begin))));
    for (let n = 1; n <= count; n++) points.push(spot([0, 1].map((i) => between(from[i], to[i], begin + ((1 - begin) * n) / count))));
  }
  return points;
}

// ---- The picture in space

function solid(frame, sine, rows, redraw, view) {
  const [, known] = sine.surface.runs, best = known.path.at(-1);
  const canvas = element("canvas"), labels = element("div", { class: "labels" });
  frame.append(canvas, labels);
  const scene = Object.assign(new Scene(canvas, labels, { names: ["a", "b", "cost"], bold: 1.4 }), { tidy: true });
  const [w0, w1] = REACH.map((reach) => Array.from({ length: SIDE }, (_, k) => reach * ((2 * k) / (SIDE - 1) - 1)));
  scene.setSurface({ w0, w1, cost: costsOf(rows, MODELS.sine.predict, w0, w1) }, { places: [best, best.map((v) => -v)], cost: known.cost.at(-1) }, null, true);
  const over = flat(frame, redraw);
  let now = null, laid = null, angle = 0, m = null;

  /** The height of the ground that is drawn. */
  const ground = (u, v) => {
    const x = ((u + 1) / 2) * (SIDE - 1), y = ((v + 1) / 2) * (SIDE - 1), j = Math.min(Math.floor(x), SIDE - 2), i = Math.min(Math.floor(y), SIDE - 2), s = x - j, t = y - i, { heights: h } = scene;
    return (1 - t) * ((1 - s) * h[i][j] + s * h[i][j + 1]) + t * ((1 - s) * h[i + 1][j] + s * h[i + 1][j + 1]);
  };
  const seen = (x, y, z) => {
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    return [(((m[0] * x + m[4] * y + m[8] * z + m[12]) / w + 1) / 2) * over.wide, ((1 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w) / 2) * over.high];
  };
  const spot = (w) => { const u = w[0] / REACH[0], v = w[1] / REACH[1]; return m && Math.abs(u) <= 1.0001 && Math.abs(v) <= 1.0001 ? seen(u, ground(inside(u, -1), inside(v, -1)), -v) : null; };

  /** A far place outside is drawn nearer on the same way, so that the line goes exactly to the edge. */
  const drawnAs = (path) => path.map((w, k) => {
    const far = Math.max(Math.abs(w[0]) / REACH[0], Math.abs(w[1]) / REACH[1]), next = path[k + 1], last = path[k - 1], from = next && within(next) ? next : last && within(last) ? last : null;
    return far <= 6 ? w : from ? w.map((v, i) => from[i] + ((v - from[i]) * 6) / far) : REACH.map((reach) => 6 * reach);
  });
  const lay = (runs) => {
    if (runs === laid) return;
    laid = runs;
    scene.setRuns(runs.map((run, k) => {
      const path = drawnAs(run.path);
      return {
        color: COLORS[k], cost: run.cost, w0: path.map(([a]) => a), w1: path.map(([, b]) => b), slope0: run.slope.map(([a]) => a), slope1: run.slope.map(([, b]) => b),
        ...(run.places ? { company: { shape: "points", count: run.count, places: packed(run.places) } } : {}),
      };
    }));
  };
  const draw = (given = now) => {
    if (!given) return;
    now = given;
    lay(now.runs);
    const { space, turning } = scene.cameras, shape = canvas.clientWidth / Math.max(canvas.clientHeight, 1);
    // The picture turns a little while it plays, until somebody takes hold of it. A narrow one is seen from further away.
    if (!view.touched) angle = between(0.18, 0.78, now.time / STEPS);
    const held = view.now, back = 3.35 * (shape < 1.1 ? 1.38 : shape < 1.5 || canvas.clientHeight < 320 ? 1.27 : 1);
    const around = angle + 0.1, steep = Math.atan(0.78) + held.tilt, far = Math.hypot(1, 0.78) * back * held.far;
    // So much of the space is one pixel, as long as it is not brought nearer.
    const unit = (2 * Math.hypot(1, 0.78) * back * Math.tan((space.fov * Math.PI) / 360)) / Math.max(canvas.clientHeight, 1), [x, y, z] = [held.x, held.y, held.z].map((v) => v * unit);
    turning.target.set(x * Math.cos(around) + z * Math.sin(around), (shape < 1.1 ? 0.22 : 0.3) + y, z * Math.cos(around) - x * Math.sin(around));
    space.position.set(Math.sin(around - held.turn) * Math.cos(steep), Math.sin(steep), Math.cos(around - held.turn) * Math.cos(steep)).multiplyScalar(far).add(turning.target);
    space.lookAt(turning.target);
    scene.setTime(now.time);
    scene.drawNow(0);
    m = space.projectionMatrix.clone().multiply(space.matrixWorldInverse).elements;
    over.clear();
    marks(over, spot, now);
  };
  scene.drawNow(1e4);
  new ResizeObserver(() => draw()).observe(canvas);
  draw.look = () => scene.recolour();
  draw.spot = spot;
  /** Which place of the surface is seen there. Beside it that is the nearest one of its rim, or none if it has to be met. */
  draw.place = (x, y, met = false) => {
    const box = canvas.getBoundingClientRect(), hit = scene.cameras.under({ clientX: box.left + x, clientY: box.top + y });
    if (hit) return [inside(hit.x, -1) * REACH[0], inside(-hit.z, -1) * REACH[1]];
    if (met) return null;
    let found = null, least = Infinity;
    for (let n = -60; n <= 60; n++) for (const end of [-1, 1]) for (const [u, v] of [[n / 60, end], [end, n / 60]]) {
      const [a, b] = spot([u * REACH[0], v * REACH[1]]), far = Math.hypot(a - x, b - y);
      if (far < least) [found, least] = [[u * REACH[0], v * REACH[1]], far];
    }
    return found;
  };
  return draw;
}

/** The same surface as a map, for a browser without WebGL. */
function fromAbove(frame, sine, rows, redraw, view) {
  const sheet = flat(frame, redraw, view), ground = element("canvas"), [wideA, wideB] = REACH, table = tableOf(rows);
  const low = Math.log(sine.surface.runs[1].cost.at(-1)), room = Math.log(costAt(table, wideA, wideB)) - low;
  let made = "", at = null;
  const draw = (now) => {
    const { pen, canvas, wide, high } = sheet;
    at = axes(sheet, { x: [-wideA, wideA], y: [-wideB, wideB], names: ["a", "b"] });
    const { px, py, frame: close } = at;
    sheet.clear();
    // The ground is calculated once for every size and look.
    const key = [wide, high, px(0), py(0), px(1), ...rgb("--stage")].join(" ");
    if (key !== made) {
      field(sheet, { middle: [px(0), py(0)], scale: 1, step: 5, soft: true }, (x, y, to, k) => {
        const cost = costAt(table, x / (px(1) - px(0)), y / (py(0) - py(1)));
        to.set([...rgbLight(1 - inside((Math.log(cost) - low) / room)), 255], k);
      });
      Object.assign(ground, { width: canvas.width, height: canvas.height });
      ground.getContext("2d").drawImage(canvas, 0, 0);
      made = key;
    } else if (wide && high) pen.drawImage(ground, 0, 0, wide, high);
    now.runs.forEach((run, k) => {
      const walked = run.path.slice(0, now.step + 1).map(([a, b]) => [px(a), py(b)]), color = ink(COLORS[k]);
      line(pen, walked, ink("--stage"), 5);
      line(pen, walked, color, 2.5);
      pen.fillStyle = color; pen.strokeStyle = ink("--stage"); pen.lineWidth = 2;
      sheet.dot(...walked.at(-1), 6); pen.stroke();
      // The particles of the swarm
      if (run.places && now.step) for (let n = 0; n < run.count; n++) { const i = 2 * (Math.min(now.step, run.path.length - 1) * run.count + n); sheet.dot(px(run.places[i]), py(run.places[i + 1]), 2.6); }
    });
    marks(sheet, draw.spot, { ...now, time: now.step });
    close();
  };
  draw.spot = (w) => (at && within(w) ? [at.px(w[0]), at.py(w[1])] : null);
  draw.place = (x, y, met = false) => {
    const found = at?.place ? at.place(x, y) : null;
    return !found || (met && !within(found)) ? null : found.map((v, i) => inside(v, -REACH[i], REACH[i]));
  };
  return draw;
}

// ---- The same moment as a curve over the rows: a place of the surface is one sine

const FASTEST = 60; // radians for one of x

function inset(frame, rows) {
  const canvas = element("canvas", { class: "fit" }), pen = canvas.getContext("2d");
  frame.append(canvas);
  let kept = null;
  const draw = (given = kept) => {
    if (!given) return;
    kept = given;
    const { weights, probe, lit } = given, roomy = frame.clientWidth > 620, wide = roomy ? 250 : 148, high = roomy ? 172 : 104, sharp = Math.min(devicePixelRatio || 1, 2), head = roomy ? 24 : 18;
    if (canvas.width !== wide * sharp || canvas.height !== high * sharp) {
      Object.assign(canvas, { width: wide * sharp, height: high * sharp });
      // On the map it stands in the corner without a minimum.
      canvas.style.cssText = `inset:${drawn3d ? (roomy ? "var(--over) 14px auto" : "auto 10px 8px") : roomy ? "auto 34px 42px" : "auto 20px 32px"} auto;width:${wide}px;height:${high}px`;
    }
    pen.setTransform(sharp, 0, 0, sharp, 0, 0);
    pen.clearRect(0, 0, wide, high);
    const style = getComputedStyle(canvas), low = high - 1, px = (x) => 1 + ((x + 3.1) / 6.2) * (wide - 2), py = (y) => (head + low) / 2 - (y / 3.3) * ((low - head) / 2);
    pen.fillStyle = ink("--stage", 0.82); pen.fillRect(0, 0, wide, high);
    pen.strokeStyle = ink("--soft", 0.5); pen.lineWidth = 1; pen.strokeRect(0.5, head + 0.5, wide - 1, low - head);
    pen.save();
    pen.beginPath(); pen.rect(1, head + 1, wide - 2, low - head - 1); pen.clip();
    const answer = MODELS.sine.predict, curve = (w, color, width, dash) => {
      // One that swings faster than the picture can show is a band between its highest and lowest value.
      if (Math.abs(w[1]) > FASTEST) { const top = py(Math.min(Math.abs(w[0]), 9)); pen.globalAlpha = 0.45; pen.fillStyle = color; pen.fillRect(0, top, wide, 2 * (py(0) - top)); pen.globalAlpha = 1; return; }
      const count = Math.ceil(Math.max(120, 14 * Math.abs(w[1])));
      line(pen, Array.from({ length: count + 1 }, (_, n) => { const x = 6.2 * (n / count - 0.5); return [px(x), py(inside(answer(w, x), -9, 9))]; }), color, width, dash);
    };
    if (lit === "cost" && !probe) {
      pen.strokeStyle = ink(COLORS[0], 0.9); pen.lineWidth = 1.2; pen.beginPath();
      for (const [x, y] of rows) { pen.moveTo(px(x), py(y)); pen.lineTo(px(x), py(answer(weights[0], x))); }
      pen.stroke();
    }
    pen.fillStyle = ink("--soft");
    for (const [x, y] of rows) { pen.beginPath(); pen.arc(px(x), py(y), 1.5, 0, 7); pen.fill(); }
    curve(weights[1], ink(COLORS[1]), 2);
    curve(weights[0], ink(COLORS[0]), 2);
    if (probe) curve(probe, ink("--ink"), 1.8, [4, 3]);
    pen.restore();
    const said = MODELS.sine.text(probe ?? weights[0]), large = style.getPropertyValue("--large");
    pen.font = `${roomy ? 15 : 12.5}px ${large}`; pen.textBaseline = "middle"; pen.textAlign = "left"; pen.fillStyle = ink(probe ? "--ink" : COLORS[0]);
    pen.fillText(said, 4, head / 2);
  };
  draw.look = () => draw();
  return draw;
}
