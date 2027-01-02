// The page on which every algorithm walks down the same surface, from the same start.
import { ApiError, get, post } from "../core/api.js";
import { showChecked } from "../core/checked.js";
import { filmButton } from "../core/film.js";
import { element, short } from "../core/format.js";
import { drawMaps, groundOf, layOut, placeAt } from "./maps.js";
import { chartTime } from "../core/linked.js";
import { $, clock, connectKeys, connectTabs, floats, say, showAbout, showScores } from "../core/page.js";
import { showPages } from "../core/pages.js";
import { amount, fine, fits, pick, showForm, whole } from "../core/planform.js";
import { showCourse } from "../core/course.js";
import { connectPast } from "../core/past.js";
import { plot } from "../core/plot.js";
import { fill } from "../core/slider.js";
import { connectTime } from "../core/travel.js";
import { tellStep } from "../core/worked.js";
import { ENDINGS } from "../surface/state.js";
import { offerTour } from "../core/tour.js";
import { onTheme } from "../core/theme.js";

const RACE = [
  amount("rate", "Learning rate, relative to the default", 0.05, 20, fine), pick("schedule", "Learning rate schedule"),
  amount("steps", "Maximum steps", 10, 1000, whole), amount("seed", "Random seed", 0, 99, whole),
];
const OWN = [amount("reach", "Range shown, ±", 0.5, 20, fine)];
const DATA = [amount("noise", "Noise of the data", 0, 1, fine)];
const FORM = { "race-controls": RACE, "own-controls": OWN };
const USUAL = { surface: "himmelblau", formula: "(w0² + w1²)/10 - cos(2 w0) - cos(2 w1)", reach: 5, start: [-0.5, -4], rate: 1, schedule: "constant", steps: 300, seed: 0, noise: 0.3 };
const EXAMPLES = [
  ["Four equal minima", "Four minima of equal depth. All algorithms start at the same point but do not end in the same minimum. Second-order methods converge in a few steps.", {}],
  ["Many local minima", "Only one of the four minima is global, and the gradient at the start points elsewhere. Two algorithms still find it: differential evolution and Bayesian optimization, which also sample far from the start.", { surface: "styblinski_tang", start: [0.5, 0.5] }],
  ["Rosenbrock valley", "Reaching the valley is easy, following its floor is slow. Newton's method follows the curve in 5 steps. Gradient descent has not converged after 300.", { surface: "rosenbrock", start: [-1.5, 1.5] }],
  ["Learning rate ten times too high", "Ten times the default learning rate. Some algorithms diverge. Those that control their own step length are not affected.", { rate: 10 }],
  ["Rastrigin-type function", "A convex trend with many local minima, entered as a formula. Only three algorithms reach the global minimum, and all three are population methods. Replace the formula with your own.", { surface: "own", start: [2, 2] }],
];
const FAMILY = { "Gradient descent family": "--way-1", "Adaptive learning rates": "--way-2", "Second-order and line search": "--way-3", "Gradient-free": "--way-5" };

const state = { plan: structuredClone(USUAL), catalog: null, race: null, time: 0, by: "steps", chosen: "GradientDescent", playing: false };

// ---- The race

const OWN_LOSS = "";
let past;
let working = false, again = false, then = null;
/** Only one race is calculated at a time, and always the newest one next. */
async function run(next) {
  if (next) then = next;
  again = true;
  if (working) return;
  working = true;
  document.body.setAttribute("aria-busy", "true");
  while (again) {
    again = false;
    try {
      const race = await load(structuredClone(state.plan));
      if (again) continue;
      show(race);
      say("");
    } catch (error) {
      if (!(error instanceof ApiError)) throw error;
      if (state.plan.surface === "own") $("problem").textContent = error.message;
      say(error.message, true);
    }
  }
  working = false;
  document.body.removeAttribute("aria-busy");
  const go = then;
  then = null;
  if (state.race) go?.();
}

const kindOf = (plan) => state.catalog.models.find((m) => m.name === plan.surface);

async function load(plan) {
  const own = plan.surface === "own", window = { w0: [-plan.reach, plan.reach], w1: [-plan.reach, plan.reach] };
  const model = own ? await post("define_function", { formula: plan.formula, loss: OWN_LOSS, parameters: {}, window }) : kindOf(plan);
  const data = await post("generate_data", { pattern: patternOf(model), samples: 200, noise: plan.noise, outliers: 0, seed: 1 });
  const names = { model: model.name, data_id: data.id };
  const [grid, facts] = await Promise.all([get("cost_grid", { ...names, resolution: 90 }), get("analyze", names)]);
  const inside = plan.start?.every((w, k) => w >= grid[`w${k}`][0] && w <= grid[`w${k}`].at(-1));
  const start = inside ? plan.start : grid.start.map((w) => Number(w.toPrecision(3)));
  const algorithms = state.catalog.algorithms.filter((a) => a.name !== "OwnRule" && model.algorithms.includes(a.name));
  const runs = await Promise.all(algorithms.map(async (algorithm) => {
    const settings = settingsOf(algorithm, plan, facts);
    const asked = { ...names, algorithm: algorithm.name, hyperparameters: settings, start }, run = await post("run_simulation", { ...asked, max_steps: plan.steps });
    return { ...run, asked, algorithm, settings, color: FAMILY[algorithm.family], others: run.company && { ...run.company, places: floats(run.company.places) } };
  }));
  return { plan, model, grid, facts, start, runs, ground: groundOf(grid), last: { steps: Math.max(...runs.map((r) => r.steps)), looks: Math.max(...runs.map((r) => r.looks.at(-1))) } };
}

const patternOf = (model) => (model.task === "classification" ? "classes" : "curve");

/** The usual settings of an algorithm on this surface, with what is chosen for all of them. */
function settingsOf(algorithm, plan, facts) {
  const settings = Object.fromEntries(algorithm.hyperparameters.map((h) => [h.name, h.default])), has = (name) => name in settings;
  if (has("learning_rate")) {
    const { low, high } = algorithm.hyperparameters.find((h) => h.name === "learning_rate");
    const usual = algorithm.follows_slope ? facts.learning_rate.suggested : settings.learning_rate;
    settings.learning_rate = Math.min(Math.max(Number((usual * plan.rate).toPrecision(6)), low), high);
  }
  if (has("seed")) settings.seed = plan.seed;
  if (has("schedule")) Object.assign(settings, { schedule: plan.schedule, span: plan.steps });
  return settings;
}

function show(race) {
  state.race = race;
  state.plan.start = [...race.start];
  past.note(state.plan, { end: `${race.runs.filter((run) => arrivalOf(run, closeOf(race)) >= 0).length} of ${race.runs.length} converged`, run: race });
  if (!race.runs.some((r) => r.algorithm.name === state.chosen)) state.chosen = race.runs[0].algorithm.name;
  $("problem").textContent = "";
  $("start0").value = race.start[0];
  $("start1").value = race.start[1];
  $("names").replaceChildren(...race.runs.map(({ algorithm: { name, label } }) => element("button", { type: "button", title: label, onclick: () => choose(name) }, element("span", {}, label), element("span"))));
  for (const id of ["stage", "facts", "record"]) $(id).inert = false;
  history.replaceState(null, "", `#${encodeURIComponent(JSON.stringify(state.plan))}`);
  setTime(end());
  showRun();
}

// ---- Time: either the same steps for all, or the same work

const end = () => (state.by === "steps" ? state.race.last.steps : 1000);
/** Work is spread very unevenly, so the time runs through its powers of ten. */
const looksAt = (time) => (state.race.last.looks + 1) ** (time / 1000) - 1;
const stepOf = (run, time) => (state.by === "steps" ? Math.min(Math.floor(time), run.steps) : Math.max(run.looks.findLastIndex((n) => n <= looksAt(time) + 1e-9), 0));

function setTime(time) {
  if (!state.race) return;
  state.time = Math.min(Math.max(time, 0), end());
  $("time").max = end();
  $("time").step = state.playing ? "any" : 1;
  $("time").value = state.time;
  fill($("time"));
  $("now").textContent = state.by === "steps" ? `Step ${Math.floor(state.time)} of ${end()}` : `${short(looksAt(state.time), 3)} evaluations`;
  draw();
}

const moving = clock((passed) => {
  setTime(state.time + (passed / 1000 / Number($("speed").value)) * end());
  if (state.time >= end()) play(false);
  return state.playing;
});
function play(on) {
  if (on && !state.race) return;
  state.playing = on;
  if (!on) {
    moving(false);
    return setTime(Math.round(state.time));
  }
  if (state.time >= end()) setTime(0);
  moving(true);
}

const lead = chartTime({ state, play, setFrame: setTime, now: () => [state.time], run: () => state.race });

// ---- What is drawn

/** Close enough to count as arrived: a thousandth of the height of the start above the lowest place. */
const closeOf = ({ runs }) => 1e-3 * runs[0].excess_cost[0];
const arrivalOf = (run, close) => run.excess_cost.findIndex((cost) => cost !== null && cost <= close);

function draw() {
  const { race, chosen } = state;
  if (!race) return;
  const box = layOut($("field").clientWidth, $("field").clientHeight, race.runs.length), close = closeOf(race);
  const steps = race.runs.map((run) => stepOf(run, state.time));
  $("race").style.height = `${box.height}px`;
  drawMaps($("race"), box, race, steps, race.runs.findIndex((r) => r.algorithm.name === chosen));
  [...$("names").children].forEach((button, i) => {
    const run = race.runs[i], k = steps[i], [x, y] = box.at(i), there = run.excess_cost[k] !== null && run.excess_cost[k] <= close, lost = k === run.steps && run.stopped === "diverged";
    Object.assign(button.style, { left: `${x}px`, top: `${y + box.size + 1}px`, width: `${box.size}px` });
    button.className = lost ? "bad" : there ? "there" : "";
    button.setAttribute("aria-pressed", run.algorithm.name === chosen);
    button.lastChild.textContent = lost ? "diverged" : there ? `converged, step ${arrivalOf(run, close)}` : `${short(run.excess_cost[k], 3)} above`;
  });
  const now = steps.map((k, i) => race.runs[i].excess_cost[k]).filter((cost) => cost !== null && cost <= close).length;
  showScores([[`${now} of ${race.runs.length}`, "converged to the minimum"], [String(race.runs.filter((run, i) => steps[i] === run.steps && run.stopped === "diverged").length), "diverged"]]);
  drawChosen(steps);
  drawRecord(steps);
  const i = race.runs.findIndex((r) => r.algorithm.name === chosen), one = race.runs[i], sign = `${chosen} ${steps[i]}`;
  if (state.told?.race === race && state.told.sign === sign) return;
  state.told = { race, sign };
  tellStep(one, one.asked, steps[i], one.algorithm.label);
}

function drawChosen(steps) {
  const { race } = state, i = race.runs.findIndex((r) => r.algorithm.name === state.chosen), run = race.runs[i], k = steps[i];
  $("chosen-name").textContent = run.algorithm.label;
  showChecked({ name: run.algorithm.label, subject: `algorithm ${run.algorithm.name}` });
  $("say").textContent = k === run.steps ? ENDINGS[run.stopped] : "Still running.";
  const rate = run.settings.learning_rate;
  showAbout([
    ["Family", run.algorithm.family], ["Step", `${k} of ${run.steps}`], ["Function evaluations", short(run.looks[k], 4)],
    ["Cost", short(run.cost[k], 6)], ["Gap to minimum", short(run.excess_cost[k])], ["w₀", short(run.w0[k], 6)], ["w₁", short(run.w1[k], 6)],
    ...(rate === undefined ? [] : [["Learning rate", short(run.rate?.[k] ?? rate)]]), ...(run.others ? [["Points per step", String(run.others.count)]] : []),
  ]);
  $("open3d").href = `index.html#${encodeURIComponent(JSON.stringify(linkOf(race, run)))}`;
}

/** The same walk with the same settings on the first page. */
function linkOf({ plan, model, start }, run) {
  const own = plan.surface === "own" ? { formula: plan.formula, loss: OWN_LOSS, parameters: {}, window: { w0: [-plan.reach, plan.reach], w1: [-plan.reach, plan.reach] } } : undefined;
  return {
    fields: { pattern: patternOf(model), "data-formula": "", samples: "200", noise: String(plan.noise), outliers: "0", seed: "1", "max-steps": String(plan.steps) },
    model: own ? "own" : model.name, own, start, walkers: [{ color: "--way-1", algorithm: run.algorithm.name, settings: run.settings, touched: true }],
  };
}

function drawRecord(steps) {
  const { race, by, chosen } = state, close = closeOf(race);
  if (!$("panel-cost").hidden) {
    const at = (run, k) => (by === "steps" ? k : run.looks[k] + 1);
    plot($("cost"), {
      x: { title: by === "steps" ? "Step" : "Function evaluations + 1", log: by === "looks", ...(by === "steps" && { range: [0, end()] }) }, y: { title: "Gap to minimum", log: true },
      lines: [...race.runs].sort((a, b) => (a.algorithm.name === chosen) - (b.algorithm.name === chosen)).map((run) => ({ name: run.algorithm.label, color: `var(${run.color})`, faded: run.algorithm.name === chosen ? undefined : 0.28, points: run.excess_cost.map((cost, k) => [at(run, k), cost]) })),
      references: [{ axis: "y", at: close, name: "convergence threshold:" }], cursor: by === "steps" ? Math.floor(state.time) : looksAt(state.time) + 1, time: by === "steps" ? lead(Array.from({ length: end() + 1 }, (_, k) => k)) : undefined, tooltip: by === "steps",
    });
  }
  if ($("panel-ranking").hidden) return;
  const rows = race.runs.map((run) => ({ run, arrival: arrivalOf(run, close) }));
  const work = ({ run, arrival }) => (arrival < 0 ? Infinity : by === "steps" ? arrival : run.looks[arrival]);
  rows.sort((a, b) => work(a) - work(b) || a.run.excess_cost.at(-1) - b.run.excess_cost.at(-1));
  $("ranking").replaceChildren(
    element("thead", {}, element("tr", {}, ...["Algorithm", "Steps to converge", "Evaluations to converge", "Final gap to minimum"].map((name) => element("th", {}, name)))),
    element("tbody", {}, ...rows.map(({ run, arrival }) => element("tr", { "aria-selected": String(run.algorithm.name === chosen) },
      element("td", {}, element("button", { type: "button", onclick: () => choose(run.algorithm.name) }, element("i", { class: "dot", style: `--run:var(${run.color});display:inline-block;margin-right:8px` }), run.algorithm.label)),
      element("td", {}, arrival < 0 ? "–" : String(arrival)), element("td", {}, arrival < 0 ? "–" : short(run.looks[arrival], 4)), element("td", {}, short(run.excess_cost.at(-1)))))),
  );
}

function choose(name) {
  state.chosen = name;
  showRun();
  draw();
}

/** The bar has the colours of the run that is chosen. */
function showRun() {
  const run = state.race.runs.find((one) => one.algorithm.name === state.chosen), count = end(), steps = state.by === "steps";
  showCourse($("time"), [Array.from({ length: count + 1 }, (_, i) => run.excess_cost[stepOf(run, (i / count) * end())])], { what: `the gap to the minimum of ${run.algorithm.label}`, ruler: steps,
    names: [`gap to the minimum of ${run.algorithm.label}`], steps: steps ? undefined : Array.from({ length: count + 1 }, (_, time) => Math.round(looksAt(time))), unit: steps ? "step" : "evaluation" });
}

// ---- Settings

function changed() {
  $("example").value = "";
  $("example-text").textContent = "";
  play(false);
  run();
}

function showSettings() {
  const { plan } = state, own = plan.surface === "own";
  $("surface-of").value = plan.surface;
  $("own").hidden = !own;
  $("formula").value = plan.formula;
  showForm({ ...FORM, "race-controls": [...(own || kindOf(plan).task === null ? [] : DATA), ...RACE] }, plan, state.choices, changed);
}

function openExample([, text, plan]) {
  state.plan = structuredClone({ ...USUAL, ...plan });
  showSettings();
  $("example-text").textContent = text;
  play(false);
  run();
}

function recall() {
  let kept;
  try {
    kept = JSON.parse(decodeURIComponent(location.hash.slice(1)));
  } catch {
    return;
  }
  const { plan } = state;
  for (const control of [...RACE, ...OWN, ...DATA]) {
    const value = kept?.[control.name];
    if (fits(control, value, state.choices[control.name])) plan[control.name] = value;
  }
  if (kept?.surface === "own" || state.catalog.models.some((m) => m.name === kept?.surface)) plan.surface = kept.surface;
  if (typeof kept?.formula === "string") plan.formula = kept.formula.slice(0, 400);
  if (kept?.start?.length === 2 && kept.start.every(Number.isFinite)) plan.start = kept.start;
}

/** For a video: the whole race once. */
function raceFilm() {
  const { race } = state;
  if (!race) return null;
  play(false);
  setTime(0);
  const scene = { canvas: $("race"), labels: $("film-labels"), draw() { this.ondrawn?.(); } };
  return { scene, words: () => [], play: () => play(true), over: () => !state.playing, gone: () => state.race !== race };
}

function connect() {
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  $("example").append(...EXAMPLES.map(([label], i) => element("option", { value: i }, label)));
  $("example").addEventListener("change", (event) => openExample(EXAMPLES[event.target.value]));
  $("surface-of").append(...state.catalog.models.map((m) => element("option", { value: m.name }, m.label)), element("option", { value: "own" }, "Custom function"));
  $("surface-of").addEventListener("change", (event) => { Object.assign(state.plan, { surface: event.target.value, start: null }); showSettings(); changed(); });
  $("formula").addEventListener("change", (event) => { state.plan.formula = event.target.value; changed(); });
  $("formula").addEventListener("keydown", (event) => { if (event.key === "Enter") event.target.blur(); });
  for (const k of [0, 1]) {
    $(`start${k}`).addEventListener("change", (event) => {
      if (!event.target.reportValidity() || !state.race) return;
      state.plan.start = [$("start0").valueAsNumber, $("start1").valueAsNumber];
      changed();
    });
  }
  $("race").addEventListener("click", (event) => {
    const { race } = state, frame = $("race").getBoundingClientRect();
    const place = race && placeAt(layOut($("field").clientWidth, $("field").clientHeight, race.runs.length), race, event.clientX - frame.left, event.clientY - frame.top);
    if (!place) return;
    state.plan.start = place.map((w) => Number(w.toPrecision(4)));
    changed();
  });
  for (const radio of document.getElementsByName("by")) {
    radio.addEventListener("change", () => {
      play(false);
      state.by = radio.value;
      if (state.race) { setTime(end()); showRun(); }
    });
  }
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => { play(false); setTime(0); });
  connectTime((by) => jump(by), { rate: () => (state.race ? end() / Number($("speed").value) : 0) });
  past = connectPast({ back: (plan) => { state.plan = plan; showSettings(); changed(); } });
  $("time").addEventListener("input", (event) => { const time = Math.round(event.target.valueAsNumber); play(false); setTime(time); });
  filmButton($("film"), raceFilm, say);
  connectTabs(draw);
  const jump = (by) => { play(false); setTime(state.time + by); };
  connectKeys({ " ": () => play(!state.playing), ArrowRight: () => jump(1), ArrowLeft: () => jump(-1), r: () => { play(false); setTime(0); } }, () => state.race);
  onTheme(() => { if (state.race) state.race.ground = groundOf(state.race.grid); draw(); });
  const watcher = new ResizeObserver(draw);
  for (const id of ["field", "record"]) watcher.observe($(id));
}

const TOUR = [
  ["#field", "One surface, all optimizers", "Each map shows the same cost surface from above. Crosses mark the minima. All algorithms start at the same point.", () => { play(false); setTime(0); play(true); }],
  ["#view", "Steps or evaluations", "One step of a population method needs dozens of function evaluations, one step of gradient descent a single gradient. “Same evaluations” gives every algorithm the same budget."],
  ["#names button", "Details", "Click a map to see its numbers, highlight its line in the chart, and open the same run in 3D."],
  ["#race-controls", "Settings for all", "Multiply all learning rates by ten, or apply a schedule. Some algorithms diverge, others are not affected."],
  ["#example", "Examples", "Four equal minima, a curved valley, or your own function. Click any map to set the starting point."],
];

showPages();
state.catalog = await get("catalog").catch((error) => { say(error.message, true); throw error; });
state.choices = { schedule: state.catalog.algorithms.find((a) => a.name === "GradientDescent").hyperparameters.find((h) => h.name === "schedule").options };
const shared = location.hash.length > 1;
if (shared) recall();
connect();
showSettings();
run();
offerTour("all-algorithms", TOUR, !shared);
