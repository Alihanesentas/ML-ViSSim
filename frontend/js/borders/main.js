// The page on which ten methods learn a border between two classes of points.
import { get, post } from "../core/api.js";
import { showChecked } from "../core/checked.js";
import { onContext } from "../core/context.js";
import { EXAMPLES, FIRST, USUAL } from "./examples.js";
import { BorderPlane } from "./plane.js";
import { forget, showTrials } from "./trials.js";
import { filmButton } from "../core/film.js";
import { element, short } from "../core/format.js";
import { chartTime, point, ringsOver } from "../core/linked.js";
import { myBorder, onMine, wordsOfMine } from "../core/mine.js";
import { $, bytes, connectTabs, floats, openTab, say, showAbout, showScores } from "../core/page.js";
import { showPages } from "../core/pages.js";
import { fits, row } from "../core/planform.js";
import { connectPlayer, flatScene, newest, player, showTime } from "../core/player.js";
import { showCourse } from "../core/course.js";
import { readPlaces } from "../core/paper.js";
import { connectPast, pale } from "../core/past.js";
import { plot } from "../core/plot.js";
import { tell } from "../core/told.js";
import { offerTour } from "../core/tour.js";
import { onTheme } from "../core/theme.js";

const of = (...methods) => (p) => methods.includes(p.method), made = (p) => p.kind !== "own";
const pick = (name, label, only) => ({ name, label, pick: true, only });
const amount = (name, label, low, high, only, more = {}) => ({ name, label, low, high, only, ...more });
const whole = { whole: true }, fine = { fine: true };
const CONTROLS = {
  "method-controls": [
    amount("rounds", "Maximum iterations", 1, 50, of("perceptron"), whole),
    pick("kernel", "Kernel", of("street")), amount("cost", "Penalty C", 0.01, 1000, of("street"), fine),
    amount("narrow", "Kernel width γ", 0.05, 50, (p) => p.method === "street" && p.kernel !== "line", fine),
    amount("degree", "Degree", 2, 6, (p) => p.method === "street" && p.kernel === "power", whole),
    amount("neighbours", "Neighbours k", 1, 100, of("nearest"), whole),
    amount("trees", "Trees", 1, 200, of("forest", "gradient"), whole), amount("trees", "Number of stumps", 1, 200, of("ada"), whole),
    amount("depth", "Maximum depth", 1, 12, of("tree", "forest", "gradient"), whole),
    amount("least", "Minimum points per leaf", 1, 50, of("tree", "forest", "gradient"), whole),
    amount("axes", "Features per split", 1, 2, of("forest"), whole),
    amount("rate", "Learning rate", 0.01, 1, of("gradient"), fine),
    amount("seed", "Seed of the method", 0, 99, of("perceptron", "forest"), whole),
  ],
  "data-controls": [
    pick("kind", "Shape"), amount("rows", "Points", 10, 400, made, whole), amount("noise", "Noise", 0, 1, made, fine),
    amount("wrong", "Label noise", 0, 0.5, made), amount("apart", "Share of test points", 0, 0.8, made), amount("data_seed", "Seed of the points", 0, 99, made, whole),
  ],
};
const ABOUT = {
  perceptron: "A single neuron (Rosenblatt 1958). It goes through the points and moves its line after every misclassified one.",
  street: "Maximizes the margin between the classes. Only the points on or inside the margin matter. Kernels make the boundary nonlinear.",
  naive: "Fits a Gaussian per class and feature and assumes that the features are independent.",
  linear: "One Gaussian per class with a shared covariance matrix. The boundary is always a straight line.",
  square: "One Gaussian per class with its own covariance matrix. The boundary is an ellipse, parabola or hyperbola.",
  nearest: "Stores the training points. A new point gets the majority class of its k nearest neighbours.",
  tree: "Splits the plane recursively where the classes become purest, with the most useful split first.",
  forest: "Many trees on bootstrap samples, with a random choice of features at each split. The prediction is their majority vote.",
  ada: "A sequence of single splits (stumps). Misclassified points get a higher weight for the next one, and accurate stumps get a larger vote.",
  gradient: "A sequence of small trees. Each one is fitted to the errors of the sum of all previous ones.",
};
const CLASSES = ["orange", "blue"];

const state = { plan: structuredClone({ ...USUAL, ...FIRST }), choices: null, run: null, frame: 0, playing: false, cross: null, over: null };
const plane = new BorderPlane($("plane"));

let past;

// ---- One training

/** Asks the backend for all steps with the present settings, then shows them. */
const learn = newest({
  state,
  ask: async (plan) => {
    const run = missing(plan) ? null : await post("learn_border", plan);
    return () => take(run, plan);
  },
  then: () => setFrame(lastFrame()),
  after: remember,
});
const lastFrame = () => state.run.count - 1;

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
  past.note(plan, { end: answer ? `test accuracy ${percent(run.frames.at(-1).test)}` : "", run });
  $("time").max = Math.max(run.count - 1, 1);
  const wrong = (key) => (run.frames ?? []).map((frame) => (frame[key] === null ? NaN : 1 - frame[key]));
  showCourse($("time"), [wrong("train"), wrong("test")], { what: "the share of wrong training points above, and of wrong test points below it", names: ["training error", "test error"], held: 1, steps: run.frames?.map((f) => f.step) });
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
  showTime(state, k, now?.step ?? 0, run.steps ?? 0);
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
  const mine = myBorder({ edge: 1.5, reach: run.reach }), words = wordsOfMine();
  $("mine").hidden = !mine;
  if (mine) $("mine").lastChild.textContent = words;
  plane.draw(run, k, { cross, from, mine, asked: from && run.method === "nearest" ? nearest(run, k, from) : null });
}

/** The points that are asked about a place: the nearest of those that are remembered so far. */
function nearest(run, k, [x, y]) {
  return run.learned.slice(0, run.frames[k].read)
    .map((i) => [i, (run.points[i][0] - x) ** 2 + (run.points[i][1] - y) ** 2])
    .sort((a, b) => a[1] - b[1]).slice(0, run.plan.neighbours).map(([i]) => i);
}

const percent = (part) => (part === null || part === undefined ? "–" : `${(100 * part).toFixed(1)} %`);
const place = (at) => at.map((v) => short(Number(v.toFixed(3)))).join(", ");
const way = (axis) => (axis ? "vertically" : "horizontally");

function showFacts(run, k) {
  const now = run.frames?.[k];
  tell(now?.math, now?.step);
  showScores([[percent(now?.test), "test accuracy"], [percent(now?.train), "training accuracy"]]);
  $("say").textContent = now ? words(run, k, now) : "Click in the plane to add points. Each class needs some before training can start.";
  const weights = run.method === "street" ? run.learned.map((i) => run.weightAt(k, i)) : [];
  const rows = {
    perceptron: () => [["Updates", String(now.step)], ["Iteration", String(now.round)], ["Line", `${short(now.line[0], 3)} x + ${short(now.line[1], 3)} y + ${short(now.line[2], 3)}`]],
    street: () => [["Support vectors", String(weights.filter((w) => w > 0).length)], ["At the limit C", String(weights.filter((w) => w >= run.plan.cost).length)], ["Largest KKT violation", short(now.gap, 3)]],
    nearest: () => [["Stored points", `${now.read} of ${run.learned.length}`]],
    tree: () => [["Leaves", String(now.leaves)], ["Impurity removed", now.cut ? short(now.cut.gain, 3) : "–"]],
    forest: () => [["Trees", String(now.trees)], ["Out-of-bag accuracy", percent(now.unseen)], ["Leaves of the newest tree", String(now.leaves)]],
    ada: () => [["Stumps", String(now.trees)], ["Weighted error of this stump", percent(now.error)], ["Weight of its vote", short(now.word, 3)]],
    gradient: () => [["Trees", String(now.trees)], ["Loss", short(now.loss)]],
  }[run.method] ?? (() => (now ? [["Points used", `${now.read} of ${run.learned.length}`], ["Mean of orange", place(now.centres[0])], ["Mean of blue", place(now.centres[1])]] : []));
  showAbout([...rows(), ["Training points", String(run.learned.length)], ["Test points", String(run.points.length - run.learned.length)]]);
}

function words(run, k, now) {
  const { method } = run, end = k === run.count - 1, first = !now.step;
  const wrong = run.learned.filter((i) => run.wrongAt(k, i)).length;
  return {
    perceptron: () => {
      if (end && !wrong) return "Converged: all training points are classified correctly.";
      if (end) return `Stopped after ${now.round} iterations without converging: ${wrong} points are misclassified.`;
      if (first) return "No line yet.";
      const i = run.learned[now.point];
      return `Point ${i + 1} was misclassified, so the line moves towards it.`;
    },
    street: () => (first ? "No support vectors yet." : end ? "Converged: the optimality (KKT) conditions hold for all points." : `Points ${now.pair.map((i) => run.learned[i] + 1).join(" and ")} violated the optimality conditions most, so their weights were updated.`),
    naive: () => `Two axis-aligned Gaussians from ${now.read} points, because the features are treated as independent.`,
    linear: () => `Two means and one shared covariance, from ${now.read} points.`,
    square: () => `Two means and two covariances, from ${now.read} points.`,
    nearest: () => `${now.read} points stored. Point at a position to see its nearest neighbours.`,
    tree: () => {
      if (first) return "No split yet: every position gets the majority class.";
      const { axis, at, rows } = now.cut;
      return `The newest split divides ${rows} points, ${way(axis)} at ${short(at, 3)}.${end ? " No further split is allowed or useful." : ""}`;
    },
    forest: () => `${now.trees} ${now.trees === 1 ? "tree has" : "trees. The newest has"} ${now.leaves} leaves.`,
    ada: () => `Stump ${now.trees}, split ${way(now.cut.axis)} at ${short(now.cut.at, 3)}: blue ${now.cut.up > 0 ? (now.cut.axis ? "above" : "on the right") : (now.cut.axis ? "below" : "on the left")}. The size of a point is its weight for this stump.`,
    gradient: () => (first ? "The initial prediction is the class frequency, the same everywhere." : `${now.trees} ${now.trees === 1 ? "tree" : "trees"} summed. Large points still have a large error.`),
  }[method]();
}

// ---- Charts

function drawCharts(k) {
  const { run } = state;
  if (!$("panel-progress").hidden) drawProgress(run, k);
  showTrials(run, { onmethod: (method) => adopt({ method }), onvalue: (name, value) => adopt({ [name]: value }), onproblem: say, labels: state.choices.method });
}

function drawProgress(run, k) {
  const linesOf = (frames = []) => [["train", "training points", "var(--run-5)"], ["test", "test", "var(--run-3)"]].map(([key, name, color]) => ({ name, color, points: frames.filter((f) => f[key] !== null).map((f) => [f.step, 100 * f[key]]) })).filter((l) => l.points.length);
  const frames = run.frames ?? [], lines = linesOf(frames), before = pale(linesOf(past.before()?.frames), lines, { last: Math.max(run.steps ?? 1, 1) });
  plot($("progress"), { x: { title: "Step", range: [0, Math.max(run.steps ?? 1, 1)] }, y: { title: "Accuracy in %" }, lines: [...before, ...lines], dots: frames.length <= 60 ? lines.map(({ points, color }) => ({ points, color, radius: 2.5 })) : [], cursor: frames[k]?.step ?? 0, tooltip: true, legend: true, time: time(frames.map((f) => f.step)) });
}

function redraw() {
  state.shown = null;
  setFrame(state.frame);
}

// ---- Playback

// A few steps are shown slowly, many of them in about ten seconds.
const play = player({ state, setFrame, last: lastFrame, pace: () => Math.min(600, 10000 / state.run.count) / Number($("speed").value) });

const time = chartTime({ state, play, setFrame });

const flat = flatScene($("plane"));

/** The steps once, from the first to the last. */
function filmOf() {
  const { run } = state;
  if (!run?.frames) return null;
  play(false);
  setFrame(0);
  const name = state.choices.method.find((m) => m.name === run.method).label;
  const words = () => {
    const now = run.frames[Math.floor(state.frame)], test = now.test === null ? "" : `, ${percent(now.test)} test accuracy`;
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
  changed();
}

function showControls() {
  const { plan, choices } = state;
  showChecked({ subject: `border ${plan.method}` });
  for (const [id, controls] of Object.entries(CONTROLS)) {
    $(id).replaceChildren(...controls.filter(({ only }) => !only || only(plan)).map((control) => {
      const { name } = control;
      return row(control, plan[name], choices[name], (value) => set(name, value));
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
  else { $("tip").hidden = true; point(null, "picture"); }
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
  point(i < 0 ? null : { at: [run.points[i]] }, "picture");
  if (tip.hidden) return;
  const said = CLASSES[score > 0 ? 1 : 0], sure = (1 + Math.abs(score)) / 2;
  rows.push(`Prediction: ${said}${CHANCE.includes(run.method) ? `, probability ${percent(sure)}` : ""}`);
  if (run.method === "street" && Math.abs(score) < 1) rows.push(`Score ${short(2 * score, 3)}`);
  if (i >= 0) {
    rows.push(`True class: ${CLASSES[run.made[i]]}${run.test[i] ? " (test point)" : ""}`);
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
  readPlaces(canvas);
  ringsOver(canvas, (place) => plane.at?.(place));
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
      if (fits(control, value, choices[control.name])) plan[control.name] = value;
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
    learn();
  });
  $("clear").addEventListener("click", () => adopt({ added: [] }));
  connectPlayer({ state, play, setFrame });
  past = connectPast({ back: (plan) => adopt(plan) });
  filmButton($("film"), filmOf, say);
  onTheme(() => { forget(); redraw(); });
  connectTabs(() => { redraw(); remember(); });
  connectPlane();
  const watcher = new ResizeObserver(() => { forget(); redraw(); });
  for (const id of ["stage", "record"]) watcher.observe($(id));
}

const TOUR = [
  ["#stage", "Binary classification", "Round points are the training data in two classes. The background is the prediction, and a stronger colour means higher confidence."],
  ["#player", "Training", "Play or step through the training. Every frame is a real step of the algorithm.", () => { play(false); setFrame(0); play(true); }],
  ["#facts", "Test points", "Squares are test points, which are not used for training. High training accuracy with low test accuracy means overfitting."],
  ["#record", "Comparison", "“All ten” trains every method on the same points. “One setting” shows the test accuracy for different values of a hyperparameter."],
  ["#example", "Examples", "Or choose a colour above the picture and add your own points."],
];

showPages();
// A link to certain settings is there to show them, not the tour.
const shared = location.hash.length > 1;
state.choices = await get("border_choices").catch((error) => { say(error.message); throw error; });
connect();
if (shared) recall();
showControls();
onContext(() => learn());
onMine(() => { if (state.shown) draw(); });
learn(() => {
  setFrame(lastFrame());
  offerTour("drawing-borders", TOUR, !shared);
});
