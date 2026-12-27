// The page on which ten methods learn a border between two classes of points.
import { ApiError, get, post } from "../core/api.js";
import { EXAMPLES, FIRST, USUAL } from "./examples.js";
import { BorderPlane } from "./plane.js";
import { forget, showTrials } from "./trials.js";
import { filmButton } from "../core/film.js";
import { element, short } from "../core/format.js";
import { $, bytes, clock, connectKeys, connectTabs, floats, openTab, say, showAbout, showScores } from "../core/page.js";
import { showPages } from "../core/pages.js";
import { plot } from "../core/plot.js";
import { fill, slider } from "../core/slider.js";
import { offerTour } from "../core/tour.js";

const of = (...methods) => (p) => methods.includes(p.method), made = (p) => p.kind !== "own";
const pick = (name, label, only) => ({ name, label, pick: true, only });
const amount = (name, label, low, high, only, more = {}) => ({ name, label, low, high, only, ...more });
const whole = { whole: true }, fine = { fine: true };
const CONTROLS = {
  "method-controls": [
    amount("rounds", "Rounds at most", 1, 50, of("perceptron"), whole),
    pick("kernel", "Kernel", of("street")), amount("cost", "Price of a mistake (C)", 0.01, 1000, of("street"), fine),
    amount("narrow", "Narrowness (gamma)", 0.05, 50, (p) => p.method === "street" && p.kernel !== "line", fine),
    amount("degree", "Degree", 2, 6, (p) => p.method === "street" && p.kernel === "power", whole),
    amount("neighbours", "Neighbours to ask", 1, 100, of("nearest"), whole),
    amount("trees", "Trees", 1, 200, of("forest", "gradient"), whole), amount("trees", "Cuts that vote", 1, 200, of("ada"), whole),
    amount("depth", "Cuts in a row at most", 1, 12, of("tree", "forest", "gradient"), whole),
    amount("least", "Points left at least", 1, 50, of("tree", "forest", "gradient"), whole),
    amount("axes", "Directions to choose from", 1, 2, of("forest"), whole),
    amount("rate", "Learning rate", 0.01, 1, of("gradient"), fine),
    amount("seed", "Seed of the method", 0, 99, of("perceptron", "forest"), whole),
  ],
  "data-controls": [
    pick("kind", "Shape"), amount("rows", "Points", 10, 400, made, whole), amount("noise", "Noise", 0, 1, made, fine),
    amount("wrong", "With the wrong label", 0, 0.5, made), amount("apart", "Kept for the test", 0, 0.8, made), amount("data_seed", "Seed of the points", 0, 99, made, whole),
  ],
};
const ABOUT = {
  perceptron: "One neuron, from 1958. It looks at one point after the other and turns its line whenever the point is on the wrong side.",
  street: "Looks for the widest street between the classes. Points on its edges and inside hold it; a kernel lets it bend.",
  naive: "Gives each class a Gaussian that is as wide as its points in each direction, and asks which one fits better. Both directions count for themselves.",
  linear: "Each class is a Gaussian, and both have the same shape. The border between them is always a straight line.",
  square: "Each class is a Gaussian with a shape of its own. The border is an ellipse, a parabola or a hyperbola.",
  nearest: "Only remembers the points. A new place gets the class that most of its nearest points have.",
  tree: "Cuts the plane in two where both sides become purest, then cuts the sides. The most useful cut comes first.",
  forest: "Many trees, each from points that are drawn anew, and with only one direction to choose from at each cut. All of them vote.",
  ada: "Single straight cuts in a row. Points that were judged wrong grow heavier for the next cut, and good cuts have a stronger vote.",
  gradient: "Small trees in a row. Each learns what the sum of all before it still misses.",
};
const CLASSES = ["orange", "blue"];

const state = { plan: structuredClone({ ...USUAL, ...FIRST }), choices: null, run: null, frame: 0, playing: false, cross: null, over: null };
const plane = new BorderPlane($("plane"));

// ---- One training

let working = false, again = false;

/** Ask the backend for all steps with the present settings, then show them. */
async function learn(then = () => setFrame(state.run.count - 1)) {
  again = true;
  learn.then = then;
  if (working) return;
  working = true;
  document.body.setAttribute("aria-busy", "true");
  try {
    while (again) {
      again = false;
      const plan = structuredClone(state.plan), run = missing(plan) ? null : await post("learn_border", plan);
      if (!again) take(run, plan);
    }
    say("");
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    say(error.message);
  } finally {
    working = false;
    document.body.removeAttribute("aria-busy");
  }
  if (again) return learn(learn.then);
  for (const id of ["stage", "facts", "record"]) $(id).inert = false;
  if (state.run) learn.then();
  remember();
}

/** Whether one of the classes has too few points of a person to learn from. */
const NEED = { naive: 2, linear: 3, square: 3 };
const missing = ({ kind, added, method }) => kind === "own" && [0, 1].some((c) => added.filter((p) => p[2] === c).length < (NEED[method] ?? 1));

const shorts = (text) => new Int16Array(bytes(text).buffer);

function take(answer, plan) {
  const run = answer ? { ...answer, method: plan.method } : { points: plan.added.map((p) => p.slice(0, 2)), made: plan.added.map((p) => p[2]), test: plan.added.map(() => 0), reach: Math.max(2, ...plan.added.flat().map(Math.abs)), method: "none" };
  run.plan = plan;
  run.count = run.frames?.length ?? 1;
  // The points that are learned from, in the order in which the method gets them, and the place of each in it.
  run.learned = run.points.flatMap((_, i) => (run.test[i] ? [] : [i]));
  run.turn = [];
  run.learned.forEach((i, turn) => { run.turn[i] = turn; });
  if (answer) {
    for (const name of ["scores", "field"]) run[name] = shorts(answer[name]);
    run.weights = floats(answer.weights);
    run.wrongAt = (k, i) => run.scores[k * run.points.length + i] > 0 !== run.made[i] > 0;
    if (run.weights.length) run.weightAt = (k, i) => (run.test[i] ? null : run.weights[k * run.learned.length + run.turn[i]]);
    const { method, cost } = plan;
    if (method === "street") run.sizeAt = (k, i) => 1 + 0.9 * Math.sqrt((run.weightAt(k, i) ?? 0) / cost);
    // The area of a point is its weight.
    if (method === "ada") run.sizeAt = (k, i) => (run.test[i] ? 1 : Math.min(Math.max(Math.sqrt(run.weightAt(k, i)), 0.45), 4));
    if (method === "gradient") run.sizeAt = (k, i) => (run.test[i] || !k ? 1 : 0.5 + 1.3 * Math.sqrt(run.weightAt(k, i)));
  }
  state.run = run;
  $("time").max = Math.max(run.count - 1, 1);
}

function remember() {
  const tab = document.querySelector("[role=tab][aria-selected=true]").id.slice(4);
  history.replaceState(null, "", `#${encodeURIComponent(JSON.stringify({ ...state.plan, tab }))}`);
}

// ---- One step

function setFrame(frame) {
  const { run } = state;
  if (!run) return;
  state.frame = Math.min(Math.max(frame, 0), run.count - 1);
  const k = Math.floor(state.frame), now = run.frames?.[k];
  $("time").step = state.playing ? "any" : 1;
  $("time").value = state.playing ? state.frame : k;
  $("time").setAttribute("aria-valuetext", `Step ${now?.step ?? 0}`);
  fill($("time"));
  $("now").textContent = `Step ${now?.step ?? 0} of ${run.steps ?? 0}`;
  if (state.shown?.run === run && state.shown.k === k) return;
  state.shown = { run, k };
  draw(k);
  if (!$("tip").hidden && state.over) showTip(state.over);
  showFacts(run, k);
  drawCharts(k);
}

function draw(k = Math.floor(state.frame)) {
  const { run, cross, over } = state;
  if (!run) return;
  const from = over ?? cross;
  plane.draw(run, k, { cross, from, asked: from && run.method === "nearest" ? nearest(run, k, from) : null });
}

/** The points that are asked about a place: the nearest of those that are remembered so far. */
function nearest(run, k, [x, y]) {
  return run.learned.slice(0, run.frames[k].read)
    .map((i) => [i, (run.points[i][0] - x) ** 2 + (run.points[i][1] - y) ** 2])
    .sort((a, b) => a[1] - b[1]).slice(0, run.plan.neighbours).map(([i]) => i);
}

const percent = (part) => (part === null || part === undefined ? "–" : `${(100 * part).toFixed(1)} %`);
const place = (at) => at.map((v) => short(Number(v.toFixed(3)))).join(", ");
const way = (axis) => (axis ? "up and down" : "left and right");

function showFacts(run, k) {
  const now = run.frames?.[k];
  showScores([[percent(now?.test), "right in the test"], [percent(now?.train), "right on the learned points"]]);
  $("say").textContent = now ? words(run, k, now) : "Click into the plane: each class needs points before anything can be learned.";
  const weights = run.method === "street" ? run.learned.map((i) => run.weightAt(k, i)) : [];
  const rows = {
    perceptron: () => [["Corrections", String(now.step)], ["Round", String(now.round)], ["Line", `${short(now.line[0], 3)} x + ${short(now.line[1], 3)} y + ${short(now.line[2], 3)}`]],
    street: () => [["Support vectors", String(weights.filter((w) => w > 0).length)], ["At the full price", String(weights.filter((w) => w >= run.plan.cost).length)], ["Furthest disagreement", short(now.gap, 3)]],
    nearest: () => [["Points remembered", `${now.read} of ${run.learned.length}`]],
    tree: () => [["Parts of the plane", String(now.leaves)], ["Impurity taken away", now.cut ? short(now.cut.gain, 3) : "–"]],
    forest: () => [["Trees", String(now.trees)], ["Right on points a tree has not seen", percent(now.unseen)], ["Parts of the newest tree", String(now.leaves)]],
    ada: () => [["Cuts", String(now.trees)], ["Weight this cut gets wrong", percent(now.error)], ["Strength of its vote", short(now.word, 3)]],
    gradient: () => [["Trees", String(now.trees)], ["Loss", short(now.loss)]],
  }[run.method] ?? (() => (now ? [["Points read", `${now.read} of ${run.learned.length}`], ["Middle of orange", place(now.centres[0])], ["Middle of blue", place(now.centres[1])]] : []));
  showAbout([...rows(), ["Points learned from", String(run.learned.length)], ["Points for the test", String(run.points.length - run.learned.length)]]);
}

function words(run, k, now) {
  const { method } = run, end = k === run.count - 1, first = !now.step;
  const wrong = run.learned.filter((i) => run.wrongAt(k, i)).length;
  return {
    perceptron: () => {
      if (end && !wrong) return "Settled: every point it learns from is on its side of the line.";
      if (end) return `Stopped after ${now.round} rounds. The line was still turning: ${wrong} points are on the wrong side.`;
      if (first) return "No line yet.";
      const i = run.learned[now.point];
      return `Point ${i + 1} was on the wrong side, so the line has turned towards it.`;
    },
    street: () => (first ? "Nothing holds the street yet." : end ? "Done: no two points disagree any more about where the border is." : `Points ${now.pair.map((i) => run.learned[i] + 1).join(" and ")} disagreed most, so their weights have changed.`),
    naive: () => `Two Gaussians from ${now.read} points. Neither may lean, for each direction counts for itself.`,
    linear: () => `Two middles and one shape for both, from ${now.read} points.`,
    square: () => `Two middles and two shapes, from ${now.read} points.`,
    nearest: () => `${now.read} points are remembered. Point at a place to see whom it asks.`,
    tree: () => {
      if (first) return "No cut yet: every place gets the class that more points have.";
      const { axis, at, rows } = now.cut;
      return `The newest cut parts ${rows} points, ${way(axis)} of ${short(at, 3)}.${end ? " No further cut is allowed or useful." : ""}`;
    },
    forest: () => `${now.trees} ${now.trees === 1 ? "tree has" : "trees vote. The newest has"} ${now.leaves} parts.`,
    ada: () => `Cut ${now.trees}, ${way(now.cut.axis)} of ${short(now.cut.at, 3)}: blue ${now.cut.up > 0 ? (now.cut.axis ? "above" : "on the right") : (now.cut.axis ? "below" : "on the left")}. The size of a point is its weight for this cut.`,
    gradient: () => (first ? "It begins with the share of both classes, the same for every place." : `${now.trees} ${now.trees === 1 ? "tree" : "trees"} added up. The large points are still answered badly.`),
  }[method]();
}

// ---- Charts

function drawCharts(k) {
  const { run } = state;
  if (!$("panel-progress").hidden) drawProgress(run, k);
  showTrials(run, { onmethod: (method) => adopt({ method }, () => play(true)), onvalue: (name, value) => adopt({ [name]: value }), onproblem: say, labels: state.choices.method });
}

function drawProgress(run, k) {
  const frames = run.frames ?? [], line = (key, name, color) => ({ name, color, points: frames.filter((f) => f[key] !== null).map((f) => [f.step, 100 * f[key]]) });
  const lines = [line("train", "learned points", "var(--run-5)"), line("test", "test", "var(--run-3)")].filter((l) => l.points.length);
  plot($("progress"), { x: { title: "Step", range: [0, Math.max(run.steps ?? 1, 1)] }, y: { title: "Right answers in %" }, lines, dots: frames.length <= 60 ? lines.map(({ points, color }) => ({ points, color, radius: 2.5 })) : [], cursor: frames[k]?.step ?? 0, tooltip: true, legend: true });
}

function redraw() {
  state.shown = null;
  setFrame(state.frame);
}

// ---- Playback

const moving = clock((passed) => {
  // A few steps are shown slowly, many of them in about ten seconds.
  setFrame(state.frame + (passed * Number($("speed").value)) / Math.min(600, 10000 / state.run.count));
  if (state.frame >= state.run.count - 1) play(false);
  return state.playing;
});
function play(on) {
  state.playing = on;
  if (!on || !state.run) {
    moving(false);
    return setFrame(Math.floor(state.frame));
  }
  if (state.frame >= state.run.count - 1) setFrame(0);
  moving(true);
}

const flat = { canvas: $("plane"), labels: element("div", { hidden: true }), draw() { this.ondrawn?.(); } };
$("stage").append(flat.labels);

/** The steps once, from the first to the last. */
function filmOf() {
  const { run } = state;
  if (!run?.frames) return null;
  play(false);
  setFrame(0);
  const name = state.choices.method.find((m) => m.name === run.method).label;
  const words = () => {
    const now = run.frames[Math.floor(state.frame)], test = now.test === null ? "" : `, ${percent(now.test)} right in the test`;
    return [{ color: "--run-1", text: `${name}, step ${now.step}${test}` }];
  };
  return { scene: flat, words, play: () => play(true), over: () => !state.playing, gone: () => state.run !== run };
}

// ---- Settings

function changed(then) {
  $("example").value = "";
  $("example-text").textContent = "";
  play(false);
  learn(then);
}

function adopt(settings, then) {
  Object.assign(state.plan, settings);
  showControls();
  changed(then);
}

function set(name, value) {
  state.plan[name] = value;
  if (["kind", "method", "kernel"].includes(name)) showControls();
  changed(name === "method" ? () => play(true) : undefined);
}

function showControls() {
  const { plan, choices } = state;
  for (const [id, controls] of Object.entries(CONTROLS)) {
    $(id).replaceChildren(...controls.filter(({ only }) => !only || only(plan)).map((control) => {
      const { name, label } = control;
      if (!control.pick) return slider(control, plan[name], (value) => set(name, value));
      return element("label", { class: "row" }, label, element("select", { "aria-label": label, onchange: (event) => set(name, event.target.value) },
        ...choices[name].map((c) => element("option", { value: c.name, selected: c.name === plan[name] }, c.label))));
    }));
  }
  $("method").value = plan.method;
  $("method-text").textContent = ABOUT[plan.method];
  $("clear").hidden = !plan.added.length;
  $("clear").textContent = `Remove my ${plan.added.length === 1 ? "point" : `${plan.added.length} points`}`;
}

// ---- The plane as a place to click

const inside = (at) => at.every((v) => Math.abs(v) <= 5);

function nearestPoint([x, y], within) {
  let best = -1, least = within;
  state.run?.points.forEach((point, i) => {
    const at = plane.at(point), far = Math.hypot(at[0] - x, at[1] - y);
    if (far < least) [best, least] = [i, far];
  });
  return best;
}

/** Add a point, or take one of the added points away again. */
function click(x, y) {
  const { plan, run } = state, i = nearestPoint([x, y], 8), first = run.points.length - run.plan.added.length;
  if (i >= first) plan.added.splice(i - first, 1);
  else {
    const at = plane.place(x, y).map((v) => Number(v.toFixed(3)));
    if (!inside(at) || plan.added.length >= 200) return;
    plan.added.push([...at, Number(document.querySelector("[name=click]:checked").value)]);
  }
  showControls();
  changed();
}

/** Look at a place: what the border says there, and at the point that lies there. */
function look(at) {
  state.over = at;
  if (at) showTip(at);
  else $("tip").hidden = true;
  if (state.run?.method === "nearest") draw();
}

/** The score of the picture at a place, from its nearest calculated place. */
function scoreAt(run, k, [x, y]) {
  const { side, reach } = run, [column, row] = [(x + reach) / (2 * reach), (reach - y) / (2 * reach)].map((part) => Math.round(part * (side - 1)));
  return column < 0 || row < 0 || column >= side || row >= side ? null : run.field[(k * side + row) * side + column] / 32767;
}

const CHANCE = ["naive", "linear", "square", "nearest", "tree", "forest", "gradient"];
function showTip(at) {
  const { run } = state, tip = $("tip"), k = Math.floor(state.frame), [x, y] = plane.at(at), i = nearestPoint([x, y], 9), rows = [];
  if (!run.frames) return void (tip.hidden = true);
  const score = i < 0 ? scoreAt(run, k, at) : run.scores[k * run.points.length + i] / 32767;
  tip.hidden = score === null;
  if (tip.hidden) return;
  const said = CLASSES[score > 0 ? 1 : 0], sure = (1 + Math.abs(score)) / 2;
  rows.push(`Answer: ${said}${CHANCE.includes(run.method) ? `, ${percent(sure)} sure` : ""}`);
  if (run.method === "street" && Math.abs(score) < 1) rows.push(`Score ${short(2 * score, 3)}`);
  if (i >= 0) {
    rows.push(`It is ${CLASSES[run.made[i]]}${run.test[i] ? ", only for the test" : ""}`);
    const weight = run.weightAt?.(k, i);
    if (weight !== null && weight !== undefined) rows.push(`Weight ${short(weight, 3)}`);
  }
  tip.replaceChildren(i < 0 ? place(at) : `Point ${i + 1}: ${place(run.points[i])}`, ...rows.map((row) => element("span", {}, row)));
  const left = x + tip.offsetWidth + 24 > plane.width;
  tip.style.translate = `${left ? x - tip.offsetWidth - 14 : x + 14}px ${Math.max(y - tip.offsetHeight / 2, 8)}px`;
}

function connectPlane() {
  const canvas = $("plane");
  let held = null;
  const where = (event) => { const box = canvas.getBoundingClientRect(); return [event.clientX - box.left, event.clientY - box.top]; };
  canvas.addEventListener("pointerdown", (event) => { if (!event.button && state.run) held = where(event); });
  canvas.addEventListener("pointermove", (event) => { if (state.run) look(plane.place(...where(event))); });
  canvas.addEventListener("pointerup", (event) => {
    const from = held, at = where(event);
    held = null;
    if (from && Math.hypot(at[0] - from[0], at[1] - from[1]) < 6) click(...at);
  });
  canvas.addEventListener("pointercancel", () => { held = null; });
  // A finger leaves as soon as it is lifted, and what it has asked for should stay.
  canvas.addEventListener("pointerleave", ({ pointerType }) => { if (pointerType !== "touch") look(null); });
  canvas.addEventListener("blur", () => { state.cross = null; look(null); draw(); });
  canvas.addEventListener("keydown", (event) => {
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key];
    if (step) {
      const { reach } = state.run, by = reach / (event.shiftKey ? 200 : 40);
      state.cross = (state.cross ?? [0, 0]).map((v, i) => Math.min(Math.max(v + step[i] * by, -reach), reach));
      look(state.cross);
      draw();
    } else if (event.key === "Enter" && state.cross) click(...plane.at(state.cross));
    else return;
    event.preventDefault();
    event.stopPropagation();
  });
}

// ---- The page

function recall() {
  try {
    const kept = JSON.parse(decodeURIComponent(location.hash.slice(1))), { plan, choices } = state;
    for (const control of [...Object.values(CONTROLS).flat(), pick("method")]) {
      const value = kept[control.name];
      const fits = control.pick ? choices[control.name].some((c) => c.name === value) : Number.isFinite(value) && value >= control.low && value <= control.high && (!control.whole || Number.isInteger(value));
      if (fits) plan[control.name] = value;
    }
    const good = (p) => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite) && inside(p.slice(0, 2)) && [0, 1].includes(p[2]);
    if (Array.isArray(kept.added) && kept.added.length <= 200 && kept.added.every(good)) plan.added = kept.added;
    if (["all", "setting"].includes(kept.tab)) openTab($(`tab-${kept.tab}`));
  } catch {
    // An address from elsewhere, or none.
  }
}

function connect() {
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  $("method").append(...state.choices.method.map(({ name, label }) => element("option", { value: name }, label)));
  $("method").addEventListener("change", (event) => set("method", event.target.value));
  $("example").append(...EXAMPLES.map(([label], i) => element("option", { value: i }, label)));
  $("example").addEventListener("change", (event) => {
    const [, text, plan, tab = "progress"] = EXAMPLES[event.target.value];
    state.plan = structuredClone({ ...USUAL, ...plan });
    openTab($(`tab-${tab}`));
    showControls();
    $("example-text").textContent = text;
    play(false);
    learn(() => play(true));
  });
  $("clear").addEventListener("click", () => adopt({ added: [] }));
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => { play(false); setFrame(0); });
  $("time").addEventListener("input", (event) => { const frame = Math.round(event.target.valueAsNumber); play(false); setFrame(frame); });
  filmButton($("film"), filmOf, say);
  connectTabs(() => { redraw(); remember(); });
  connectKeys({ " ": () => play(!state.playing), ArrowRight: () => { play(false); setFrame(state.frame + 1); }, ArrowLeft: () => { play(false); setFrame(state.frame - 1); }, r: () => { play(false); setFrame(0); } }, () => state.run);
  connectPlane();
  const watcher = new ResizeObserver(() => { forget(); redraw(); });
  for (const id of ["stage", "record"]) watcher.observe($(id));
}

const TOUR = [
  ["#stage", "Two classes, one border", "The round points are orange or blue, and the method learns from them which places belong to which. The stronger the colour of a place, the surer the answer there."],
  ["#player", "Watch it learn", "Every step is really calculated, and nothing in between is made up.", () => { play(false); setFrame(0); play(true); }],
  ["#facts", "Learned, or only remembered?", "The squares are kept for the test: the method never sees them. When it is right on the points it has learned and wrong on the squares, it has only learned them by heart."],
  ["#record", "Ten ways to draw it", "“All ten” draws the border of every method on the same points, from a single line to many trees that vote. “One setting” shows what becomes of the test when it is changed."],
  ["#example", "Begin with an example", "Or choose a colour above the picture and add points of your own."],
];

showPages();
// A link to certain settings is there to show them, not the tour.
const shared = location.hash.length > 1;
state.choices = await get("border_choices").catch((error) => { say(error.message); throw error; });
connect();
if (shared) recall();
showControls();
learn(() => {
  play(true);
  offerTour("drawing-borders", TOUR, !shared);
});
