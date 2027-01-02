// The page that shows up to four cost surfaces next to each other, with one camera and one playback.
import { showCompany } from "../core/company.js";
import { ApiError, get, post } from "../core/api.js";
import { showChecked } from "../core/checked.js";
import { EXAMPLES } from "./examples.js";
import { filmButton } from "../core/film.js";
import { element, short } from "../core/format.js";
import { chartTime } from "../core/linked.js";
import { say, connectKeys, clock } from "../core/page.js";
import { showPages } from "../core/pages.js";
import { paintCourse, showMoments } from "../core/course.js";
import { connectPast } from "../core/past.js";
import { connectTime } from "../core/travel.js";
import { plot } from "../core/plot.js";
import { Scene } from "../surface/scene.js";
import { choice, controlsOf, fits as fitting, menuOf, readSettings, wanted as shownOnes } from "../surface/settings.js";
import { Sheet } from "./sheet.js";
import { fill, slider } from "../core/slider.js";
import { $, ENDINGS } from "../surface/state.js";
import { offerTour } from "../core/tour.js";
import { onTheme } from "../core/theme.js";
import { tellStep } from "../core/worked.js";

const LETTERS = ["A", "B", "C", "D"];
const COLORS = ["--way-1", "--way-2", "--way-3", "--way-4"];
const DATA = [
  { name: "samples", label: "Points", low: 10, high: 1000, whole: true }, { name: "noise", label: "Noise", low: 0, high: 3, fine: true },
  { name: "outliers", label: "Share of outliers", low: 0, high: 0.5 }, { name: "seed", label: "Seed of the data", low: 0, high: 99, whole: true },
];
/** Sliders need an end where the backend takes almost any number. */
const REACH = { learning_rate: { high: 10, fine: true }, batch_size: { high: 1000, fine: true }, seed: { high: 99 }, bound: { high: 20 }, reach: { high: 10 } };

const fresh = (plan) => structuredClone({ range: "shared", heights: "linear", ...plan });
const state = {
  catalog: null,
  plan: fresh(EXAMPLES[0].plan), // what the settings say: { data, model, start, steps, range, heights, panes }
  chosen: 0, // the surface whose settings are shown
  shown: null, // what the backend answered last: { plan, panes: [{ model, grid, facts, run, name }], last }
  time: 0, playing: false,
};
const panes = []; // the pictures: { root, scene, labels, dot, name, cost, note, heights, button }

const modelOf = (plan) => state.catalog.models.find((m) => m.name === plan.model);
const algorithmOf = (pane) => state.catalog.algorithms.find((a) => a.name === pane.algorithm);
const numbersOf = (pane) => algorithmOf(pane).hyperparameters.map((h) => ({ ...h, ...REACH[h.name] }));
/** Models that learn from data have epochs, the test surfaces only steps. */
const unit = () => (state.shown.panes.every(({ run }) => run.epoch[0] !== null) ? "epoch" : "step");

// ---- Asking the backend. Only what has changed is asked for again.

let answers = new Map();
function ask(key, work) {
  const name = JSON.stringify(key);
  if (!answers.has(name)) {
    const answer = work();
    answers.set(name, answer);
    answer.catch(() => answers.delete(name));
    if (answers.size > 60) answers.delete(answers.keys().next().value);
  }
  return answers.get(name);
}

async function load(plan) {
  const { data: { outliers, ...rest }, panes: wanted } = plan, kind = modelOf(plan);
  const data = await ask(["data", plan.data], () => post("generate_data", { ...rest, outliers }));
  const resolution = wanted.length > 2 ? 80 : 110;
  const surfaces = await Promise.all(wanted.map(async ({ settings }) => {
    const changed = Object.entries(settings).filter(([name, value]) => kind.settings[name] !== value);
    const model = changed.length ? await ask([plan.model, changed], () => post("configure_model", { model: plan.model, settings: Object.fromEntries(changed) })) : kind;
    const names = { model: model.name, data_id: data.id };
    const [grid, facts] = await Promise.all([ask(["grid", names, resolution], () => get("cost_grid", { ...names, resolution })), ask(["facts", names], () => get("analyze", names))]);
    return { names, model, grid, facts };
  }));
  plan.start ??= surfaces[0].grid.start.map((value) => Number(value.toPrecision(3)));
  // Rates nobody has chosen: the most careful one, for all, so that only the surfaces differ.
  const rate = Math.min(...surfaces.map(({ facts }) => facts.learning_rate.suggested));
  wanted.forEach((pane) => {
    const usual = Object.fromEntries(algorithmOf(pane).hyperparameters.map((h) => [h.name, h.default]));
    if (algorithmOf(pane).follows_slope) usual.learning_rate = rate;
    pane.walk = { ...usual, ...pane.walk };
  });
  const names = namesOf(plan);
  const shown = await Promise.all(surfaces.map(async (surface, i) => {
    const { algorithm, walk } = wanted[i], asked = { ...surface.names, algorithm, hyperparameters: walk, start: plan.start }, body = { ...asked, max_steps: plan.steps };
    return { ...surface, asked, name: names[i], run: await ask(["run", body], () => post("run_simulation", body)) };
  }));
  return { plan, panes: shown, last: Math.max(...shown.map(({ run }) => run.steps)) };
}

let working = false, again = false, next = null, past;
/** Show what the settings say. While a slider moves, always the newest state, but one request at a time. */
async function update(then) {
  again = true;
  if (then) next = then;
  if (working) return;
  working = true;
  document.body.setAttribute("aria-busy", "true");
  let lost = false;
  while (again) {
    again = false;
    try {
      const plan = structuredClone(state.plan), result = await load(plan);
      // The start and the rates may have been filled in.
      if (!again) {
        state.plan.start ??= plan.start;
        state.plan.panes.forEach((pane, i) => { pane.walk = { ...plan.panes[i].walk, ...pane.walk }; });
      }
      show(result);
      say("");
      lost = false;
    } catch (error) {
      if (!(error instanceof ApiError)) throw error;
      // The backend keeps data only in memory. After a restart it has to get everything again.
      answers = new Map();
      if (error.status === 404 && !lost) lost = again = true;
      else if (!again) say(error.message);
    }
  }
  working = false;
  document.body.removeAttribute("aria-busy");
  showWalk();
  const go = next;
  next = null;
  if (state.shown) go?.();
}

// ---- What tells the surfaces apart

/** For every surface only the settings in which it differs from another one. */
function namesOf(plan) {
  const model = modelOf(plan), rows = plan.panes.map((pane) => {
    const now = (name) => pane.settings[name] ?? model.settings[name], found = new Map([["algorithm", algorithmOf(pane).label]]);
    for (const h of model.hyperparameters) if (!h.only || now(h.only[0]) === h.only[1]) found.set(h.label, h.options ? h.options.find((o) => o.name === now(h.name)).label : `${h.label} ${short(now(h.name))}`);
    for (const h of shownOnes(algorithmOf(pane).hyperparameters, (name) => pane.walk[name])) found.set(`${pane.algorithm === "RandomSearch" ? "search " : ""}${h.label}`, h.options ? h.options.find((o) => o.name === pane.walk[h.name]).label.toLowerCase() : `${h.label.toLowerCase()} ${short(pane.walk[h.name])}`);
    return found;
  });
  return rows.map((row) => {
    const own = [...row].filter(([key, text]) => rows.some((other) => other.has(key) && other.get(key) !== text)).map(([, text]) => text);
    return own.length ? own.join(", ") : row.get("algorithm");
  });
}

// ---- The pictures

let leader = 0;
/** The surface under the hand moves its camera, and the others look from where it looks. */
function lead(i) {
  leader = i;
  panes.forEach(({ scene }, k) => scene.cameras.imitate(k === i ? null : panes[i].scene.cameras));
}

const inOrder = () => [panes[leader], ...panes.filter((_, i) => i !== leader)].filter(({ root }) => !root.hidden);

function makePane(i) {
  const canvas = element("canvas", { "aria-label": `Surface ${LETTERS[i]} with its path` }), labels = element("div", { class: "labels", "aria-hidden": "true" });
  const dot = element("i", { class: "dot" }), name = element("b"), cost = element("span"), note = element("small"), heights = element("p", { class: "heights" });
  const button = element("button", { type: "button", title: "Show its settings", onclick: () => choose(i) }, dot, name);
  const out = element("button", { type: "button", class: "leave", hidden: true, "aria-label": `Remove surface ${LETTERS[i]}`, title: "Remove", onclick: () => leave(i) }, "×");
  const root = element("section", { class: "pane", "aria-label": `Surface ${LETTERS[i]}`, style: `--run:var(${COLORS[i]})` }, canvas, labels, element("div", { class: "head" }, element("div", { class: "of" }, button, out), element("p", { class: "cost" }, cost, " ", note), heights));
  // Before the camera itself hears of it.
  for (const event of ["pointerdown", "wheel"]) root.addEventListener(event, () => { if (leader !== i) lead(i); }, { capture: true, passive: true });
  $("panes").append(root);
  const scene = new Scene(canvas, labels, { onpick: (w) => { state.plan.start = w.map((value) => Number(value.toPrecision(4))); changed(); }, notes: true });
  // All others are drawn in the same frame as the one that leads.
  scene.ondrawn = (ms) => {
    if (i !== leader) return;
    for (const other of inOrder().slice(1)) {
      if (other.scene.view !== scene.view) other.scene.setView(scene.view);
      other.scene.drawNow(ms);
    }
    sheet.painted();
  };
  scene.setLook(document.querySelector("[name=look]:checked").value);
  return { root, scene, labels, dot, name, cost, note, heights, texts: [cost, note, heights], button, out };
}

const sheet = new Sheet($("sheet"), { panes: () => panes.filter(({ root }) => !root.hidden), draw: () => panes[leader].scene.draw() });

/** All walks from the start for a video. With a pause or other surfaces, the film is over as well. */
function walksFilm() {
  if (!state.shown) return null;
  play(false);
  setTime(0);
  sheet.fit();
  const { panes: all, last } = state.shown;
  const heights = () => {
    const { range, heights: kind } = state.shown.plan;
    return `${range === "own" ? "Separate height scale for every surface" : `Shared height scale: ${between(panes[0].scene)}`}${kind === "log" ? ", logarithmic" : ""}`;
  };
  const words = () => [{ color: "--ink", text: `Step ${state.moment} of ${last}` }, { color: "--soft", text: heights() }];
  return { scene: sheet, words, play: () => play(true), over: () => !state.playing, gone: () => state.shown.panes !== all };
}

function show(result) {
  const before = state.shown, { plan } = result;
  state.shown = result;
  while (panes.length < result.panes.length) panes.push(makePane(panes.length));
  panes.forEach(({ root }, i) => { root.hidden = i >= result.panes.length; });
  const many = result.panes.length;
  $("panes").style.cssText = `--across:${many === 4 ? 2 : many}; --narrow:${many > 2 ? 2 : 1}`;
  $("panes").classList.toggle("crowded", many > 2);
  if (leader >= result.panes.length) leader = 0;
  lead(leader);
  const log = plan.heights === "log", range = rangeOf(result);
  result.panes.forEach(({ grid, facts, run, name }, i) => {
    const { scene } = panes[i], same = before?.panes[i];
    // The smaller the picture, the bolder the path in it.
    const bold = Math.min(Math.max(1000 / panes[i].root.clientHeight, 1), 3.2), resized = bold !== scene.bold;
    scene.bold = bold;
    // The same surface keeps its picture. Only its walk is new.
    if (same?.grid !== grid) scene.setSurface(grid, facts.minimum, null, log, range);
    else if (JSON.stringify(range) !== JSON.stringify(scene.range)) scene.setRange(range);
    if (scene.log !== log) scene.setHeight(log);
    if (same?.run !== run || resized) scene.setRuns([{ ...run, color: COLORS[i] }]);
    panes[i].name.textContent = `${LETTERS[i]} ${name}`;
  });
  for (const id of ["stage", "record"]) $(id).inert = false;
  showScale();
  showResults();
  $("time").max = Math.max(result.last, 1);
  paintCourse($("time"), result.panes.map(({ run }, i) => { const { scene } = panes[i]; return (part) => scene.toneOf(run.cost[Math.min(Math.round(part * result.last), run.steps)]); }),
    { what: "Colour of the bar: the cost at every step, one strip for each surface." });
  remember();
  showMoments($("time"), result.panes.map(({ run }) => run.cost), { names: result.panes.map(({ name }) => `cost of ${name}`), places: Math.max(result.last, 1) + 1, unit: unit() });
  past.note(state.shown.plan, { end: `cost ${result.panes.map(({ run }) => short(run.cost.at(-1), 3)).join(", ")}` });
  state.moment = null;
  setTime(result.last);
}

const heightsOf = ({ grid, facts }) => {
  const costs = grid.cost.flat();
  return { floor: costs.reduce((a, b) => Math.min(a, b), facts.minimum.cost), top: costs.reduce((a, b) => Math.max(a, b)) };
};

/** One scale for all goes from the lowest to the highest cost of all surfaces. */
function rangeOf({ plan, panes: all }) {
  if (plan.range === "own") return null;
  const each = all.map(heightsOf);
  return { floor: Math.min(...each.map((r) => r.floor)), top: Math.max(...each.map((r) => r.top)) };
}

const between = (scene) => `cost ${short(scene.costAt(0), 3)} to ${short(scene.costAt(1), 3)}`;
function showScale() {
  const { plan, panes: all } = state.shown, shared = plan.range === "shared", one = panes[0].scene;
  const axes = new Set(all.map(({ grid }) => JSON.stringify([grid.w0[0], grid.w0.at(-1), grid.w1[0], grid.w1.at(-1)])));
  $("scale").textContent = [
    shared ? `Shared scale: ${between(one)}` : "Separate scales: heights cannot be compared between surfaces",
    ...(plan.heights === "log" ? [shared ? `midpoint ${short(one.costAt(0.5), 3)}` : "compressed"] : []),
    ...(axes.size > 1 ? ["the ranges of w₀ and w₁ differ"] : []),
  ].join(", ");
  all.forEach((_, i) => { panes[i].heights.textContent = shared ? "" : `Heights: ${between(panes[i].scene)}`; });
}

// ---- The numbers of all walks

/** How far the walk ended from the nearest lowest point, in w0 and w1. */
const distance = ({ facts, run }) => Math.min(...facts.minimum.places.map((w) => Math.hypot(run.w0.at(-1) - w[0], run.w1.at(-1) - w[1])));

function showResults() {
  const { panes: all, plan } = state.shown, epochs = unit() === "epoch", dot = (i) => element("i", { class: "dot", style: `--run:var(${COLORS[i]})` });
  const heads = ["Surface", "Final cost", "Steps", "Distance to minimum", "End", "Gap to minimum", ...(epochs ? ["Epochs"] : [])];
  $("results").replaceChildren(
    element("thead", {}, element("tr", {}, ...heads.map((text) => element("th", { scope: "col", title: text === "Distance to minimum" ? "Distance in w₀ and w₁ between the final point and the nearest minimum" : null }, text)))),
    element("tbody", {}, ...all.map((pane, i) => {
      const { run } = pane, away = run.stopped === "step_limit" && run.cost.at(-1) > run.cost[0], bad = away || run.stopped === "diverged";
      const end = away ? "diverging" : { minimum: "converged", local_minimum: "other minimum", saddle: "at a saddle point", diverged: "diverged", step_limit: "still moving", finished: "finished" }[run.stopped] ?? run.stopped;
      const cell = (text, more) => element("td", more, text);
      return element("tr", {}, element("td", { title: pane.name }, dot(i), LETTERS[i], element("span", {}, ` ${pane.name}`)), cell(short(run.cost.at(-1), 6)), cell(run.steps), cell(short(distance(pane), 3)),
        cell(end, { class: bad ? "bad" : null, title: ENDINGS[run.stopped] }), cell(short(run.excess_cost.at(-1), 3)), ...(epochs ? [cell(short(run.epoch.at(-1), 4))] : []));
    })),
  );
  // Another loss or penalty measures something else, so its costs are no better or worse ones.
  $("cost-note").hidden = !["loss", "penalty", "penalty_l1", "weight", "delta"].some((name) => new Set(plan.panes.map(({ settings }) => settings[name] ?? modelOf(plan).settings[name])).size > 1);
  $("cost-note").textContent = "These surfaces use different loss functions. A lower cost does not mean a better fit.";
  $("keys").replaceChildren(...all.map((_, i) => element("span", { style: `--run:var(${COLORS[i]})` }, element("i"), LETTERS[i])));
  $("cost-title").textContent = `Cost per ${unit()}`;
}

function showCost(step) {
  const { panes: all } = state.shown, epochs = unit() === "epoch", at = (run, k) => (epochs ? run.epoch[k] : k);
  const log = all.every(({ run }) => run.cost.every((cost) => cost > 0));
  // The chart leads only where a step has one place in it. In epochs, batches of another size lie elsewhere.
  const longest = all.reduce((a, b) => (b.run.steps > a.run.steps ? b : a)).run, together = all.every(({ run }) => at(run, run.steps) === at(longest, run.steps));
  plot($("cost"), {
    x: { title: epochs ? "Epoch" : "Step", range: [0, Math.max(...all.map(({ run }) => at(run, run.steps)), 1e-9)] }, y: { title: "Cost", log },
    lines: all.map(({ run }, i) => ({ name: LETTERS[i], color: `var(${COLORS[i]})`, points: run.cost.map((cost, k) => [at(run, k), cost]) })),
    dots: all.map(({ run }, i) => { const k = Math.min(step, run.steps); return { points: [[at(run, k), run.cost[k]]], color: `var(${COLORS[i]})`, radius: 4.5 }; }),
    cursor: together ? at(longest, step) : undefined, tooltip: true, time: together ? chartSteps(Array.from({ length: state.shown.last + 1 }, (_, k) => at(longest, k))) : undefined,
  });
}

// ---- Time

function setTime(time) {
  const { shown } = state;
  if (!shown) return;
  state.time = Math.min(Math.max(time, 0), shown.last);
  const step = Math.floor(state.time);
  $("time").step = state.playing ? "any" : 1;
  $("time").value = state.playing ? state.time : step;
  fill($("time"));
  for (const { scene } of inOrder()) scene.setTime(state.time, !state.playing);
  if (step === state.moment) return;
  state.moment = step;
  $("now").textContent = `${step} of ${shown.last}`;
  shown.panes.forEach(({ run }, i) => {
    panes[i].cost.textContent = short(run.cost[Math.min(step, run.steps)]);
    panes[i].note.textContent = step > run.steps ? `after ${run.steps} steps` : "cost";
  });
  showCost(step);
  tellChosen();
}

/** The step of the chosen surface, for the screen Math of the lab. */
function tellChosen() {
  const i = Math.min(state.chosen, (state.shown?.panes.length ?? 0) - 1), pane = state.shown?.panes[i];
  if (pane) tellStep(pane.run, pane.asked, state.moment, `${LETTERS[i]} ${pane.name}`);
}

const moving = clock((passed) => {
  setTime(state.time + (passed / 1000) * Number($("speed").value));
  if (state.time >= state.shown.last) play(false);
  return state.playing;
});
function play(on) {
  state.playing = on;
  if (!on || !state.shown) {
    moving(false);
    return setTime(Math.floor(state.time));
  }
  if (state.time >= state.shown.last) setTime(0);
  moving(true);
}

const jump = (step) => { play(false); setTime(step); };
const chartSteps = chartTime({ state, play, setFrame: setTime, now: () => [state.time], run: () => state.shown });

// ---- Settings

function changed() {
  $("example").value = "";
  $("example-text").textContent = "";
  play(false);
  update();
}

function choose(i) {
  state.chosen = i;
  showPaneSettings();
  tellChosen();
}

/** One more surface: a copy of the chosen one, with another algorithm if one is named. */
function join(algorithm) {
  const { panes: all } = state.plan;
  all.push({ ...structuredClone(all[state.chosen]), ...(algorithm && { algorithm, walk: null }) });
  state.chosen = all.length - 1;
  showPaneSettings();
  changed();
}

function leave(i) {
  state.plan.panes.splice(i, 1);
  showPaneSettings();
  changed();
}

/** What the settings of the chosen surface are now, and the numbers that belong to all of them. */
function showPaneSettings() {
  const { plan } = state, { panes: all } = plan, model = modelOf(plan);
  state.chosen = Math.min(state.chosen, all.length - 1);
  const pane = all[state.chosen];
  $("tabs").replaceChildren(...all.map((_, i) => element("label", {},
    element("input", { type: "radio", name: "pane", value: i, checked: i === state.chosen, "aria-label": `Surface ${LETTERS[i]}`, onchange: () => { choose(i); $("tabs").querySelector(":checked").focus(); } }),
    element("span", {}, element("i", { class: "dot", style: `--run:var(${COLORS[i]})` }), LETTERS[i]))));
  $("add").disabled = all.length >= LETTERS.length;
  const usable = state.catalog.algorithms.filter((a) => a.name !== "OwnRule" && model.algorithms.includes(a.name));
  showCompany({ members: [], what: "Add a copy of the selected surface with another algorithm", menu: all.length < LETTERS.length ? menuOf(usable) : null, join });
  $("remove").disabled = all.length < 3;
  panes.forEach(({ button, out }, i) => { button.setAttribute("aria-pressed", i === state.chosen); out.hidden = all.length < 3; });
  const now = (name) => pane.settings[name] ?? model.settings[name];
  const set = (name, value, live, choice) => { pane.settings[name] = value; changed(); if (choice) showPaneSettings(); };
  $("pane-settings").replaceChildren(
    ...controlsOf(model, now, set),
    element("label", { class: "row", "data-name": "algorithm" }, "Algorithm", element("select", {
      onchange: (event) => { Object.assign(pane, { algorithm: event.target.value, walk: null }); changed(); },
    }, ...menuOf(usable, pane.algorithm))),
    element("div", { id: "walk-settings" }),
  );
  showWalk();
}

/** The numbers of the algorithm. A new one gets its first numbers from the backend. */
function showWalk() {
  const pane = state.plan.panes[state.chosen], box = $("walk-settings"), key = JSON.stringify([state.chosen, pane.algorithm, pane.walk]);
  $("start0").value = state.plan.start?.[0] ?? "";
  $("start1").value = state.plan.start?.[1] ?? "";
  $("max-steps").value = state.plan.steps;
  showChecked(...state.plan.panes.map((one) => ({ name: algorithmOf(one).label, subject: `algorithm ${one.algorithm}` })));
  if (!box || !pane.walk || box.contains(document.activeElement) || box.dataset.key === key) return;
  box.dataset.key = key;
  box.dataset.ofKind = pane.algorithm;
  const set = (name, value) => { state.plan.panes[state.chosen].walk[name] = value; changed(); };
  box.replaceChildren(...shownOnes(numbersOf(pane), (name) => pane.walk[name]).map((h) => (h.options ? choice(h, pane.walk[h.name], (value) => set(h.name, value)) : slider(h, pane.walk[h.name], (value) => set(h.name, value)))));
}

function showSettings() {
  const { plan } = state;
  $("model").value = plan.model;
  $("pattern").value = plan.data.pattern;
  $("data-controls").replaceChildren(...DATA.map((d) => slider(d, plan.data[d.name], (value) => { state.plan.data[d.name] = value; changed(); })));
  for (const [name, value] of [["range", plan.range], ["height", plan.heights]]) document.querySelector(`[name=${name}][value=${value}]`).checked = true;
  $("of-data").hidden = modelOf(plan).task === null;
  fitModels();
  showPaneSettings();
}

const taskOf = (pattern) => (pattern === "classes" ? "classification" : "regression");
const fits = (model) => model.task === null || model.task === taskOf(state.plan.data.pattern);
function fitModels() {
  for (const option of $("model").options) option.disabled = !fits(state.catalog.models.find((m) => m.name === option.value));
}

/** Another model has other settings, another range and other rates that suit it. */
function setModel(name) {
  const { plan } = state;
  Object.assign(plan, { model: name, start: null });
  const usable = modelOf(plan).algorithms;
  plan.panes = plan.panes.map(({ algorithm }) => ({ algorithm: usable.includes(algorithm) ? algorithm : "GradientDescent", settings: {}, walk: null }));
  showSettings();
}

// ---- The address holds the settings

const remember = () => history.replaceState(null, "", `#${encodeURIComponent(JSON.stringify(state.shown.plan))}`);

/** Takes over whatever of an address makes sense. */
function recall() {
  let kept;
  try {
    kept = JSON.parse(decodeURIComponent(location.hash.slice(1)));
  } catch {
    return;
  }
  const { plan, catalog } = state, among = (list, name) => list.some((item) => item.name === name);
  const whole = (value, low, high) => Number.isInteger(value) && value >= low && value <= high;
  if (catalog.patterns.some((p) => p.name === kept.data?.pattern && p.name !== "own")) plan.data.pattern = kept.data.pattern;
  for (const d of DATA) if (Number.isFinite(kept.data?.[d.name]) && kept.data[d.name] >= d.low && kept.data[d.name] <= d.high && (!d.whole || Number.isInteger(kept.data[d.name]))) plan.data[d.name] = kept.data[d.name];
  if (among(catalog.models, kept.model)) plan.model = kept.model;
  const model = fits(modelOf(plan)) ? modelOf(plan) : catalog.models.find(fits);
  plan.model = model.name;
  plan.start = Array.isArray(kept.start) && kept.start.length === 2 && kept.start.every(Number.isFinite) ? kept.start : null;
  if (whole(kept.steps, 1, 5000)) plan.steps = kept.steps;
  if (kept.range === "own") plan.range = "own";
  plan.heights = kept.heights === "log" ? "log" : "linear";
  const good = (Array.isArray(kept.panes) ? kept.panes : []).filter((p) => model.algorithms.includes(p?.algorithm) && p.algorithm !== "OwnRule").slice(0, LETTERS.length);
  if (good.length < 2) return;
  plan.panes = good.map(({ algorithm, settings, walk }) => {
    const numbers = numbersOf({ algorithm }), known = walk && numbers.every((h) => walk[h.name] === undefined || fitting(h, walk[h.name]));
    return { algorithm, settings: readSettings(model, settings), walk: known ? Object.fromEntries(numbers.filter((h) => walk[h.name] !== undefined).map((h) => [h.name, walk[h.name]])) : null };
  });
}

// ---- Controls

function openExample(i, then) {
  const { text, plan } = EXAMPLES[i];
  state.plan = fresh(plan);
  state.chosen = 0;
  $("example").value = i;
  $("example-text").textContent = text;
  play(false);
  showSettings();
  update(() => { setTime(state.shown.last); then?.(); });
}

const eachScene = (work) => { for (const { scene } of panes) work(scene); };

function connect() {
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  $("example").addEventListener("change", (event) => openExample(Number(event.target.value)));
  $("model").addEventListener("change", (event) => { setModel(event.target.value); changed(); });
  $("pattern").addEventListener("change", (event) => {
    state.plan.data.pattern = event.target.value;
    fitModels();
    if (!fits(modelOf(state.plan))) setModel(state.catalog.models.find(fits).name);
    changed();
  });
  $("add").addEventListener("click", () => {
    join();
  });
  $("remove").addEventListener("click", () => leave(state.chosen));
  for (const id of ["start0", "start1"]) {
    $(id).addEventListener("change", () => {
      const start = [$("start0"), $("start1")];
      if (!start.every((field) => field.reportValidity())) return;
      state.plan.start = start.map((field) => field.valueAsNumber);
      changed();
    });
  }
  $("max-steps").addEventListener("change", () => { if ($("max-steps").reportValidity()) { state.plan.steps = $("max-steps").valueAsNumber; changed(); } });

  const radios = (name, work) => { for (const radio of document.getElementsByName(name)) radio.addEventListener("change", () => work(radio.value)); };
  const redrawn = (key) => (value) => {
    state.plan[key] = value;
    // The heights are only drawn in another way: the moment stays.
    const { shown, moment } = state;
    if (!shown) return;
    show({ ...shown, plan: { ...shown.plan, [key]: value } });
    setTime(moment);
  };
  radios("range", redrawn("range"));
  radios("height", redrawn("heights"));
  // The others follow as soon as the camera that leads has arrived.
  radios("view", (view) => { panes[leader].scene.setView(view); $("look").hidden = view === "2d"; });
  radios("look", (look) => eachScene((scene) => scene.setLook(look)));
  const whole = () => panes[leader].scene.cameras.visit("whole");
  $("whole").addEventListener("click", whole);

  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => jump(0));
  connectTime((by) => jump(Math.floor(state.time) + by), { rate: () => Number($("speed").value) });
  past = connectPast({ back: (plan) => { state.plan = plan; state.chosen = Math.min(state.chosen, plan.panes.length - 1); showSettings(); changed(); } });
  $("time").addEventListener("input", (event) => jump(Math.round(event.target.valueAsNumber)));
  filmButton($("film"), walksFilm, say);
  connectKeys({ " ": () => play(!state.playing), ArrowRight: () => jump(Math.floor(state.time) + 1), ArrowLeft: () => jump(Math.floor(state.time) - 1), r: () => jump(0), 0: whole }, () => state.shown, (key, down) => {
    if (down) return state.shown && panes[leader].scene.cameras.press(key, true);
    eachScene((scene) => scene.cameras.press(key, false));
  });
  onTheme(() => eachScene((scene) => scene.recolour()));
  new ResizeObserver(() => { if (state.shown) showCost(state.moment); }).observe($("cost"));
}

const TOUR = [
  ["#panes", "Comparing cost surfaces", "Each surface shows the same data with one setting changed. The cameras are linked: rotate one and the others follow."],
  ["#player", "Synchronized playback", "All optimizers take their steps at the same time.", () => { jump(0); play(true); }],
  ["#view", "Height scale", "With a shared scale, equal height means equal cost. With separate scales each surface fills its box, and heights cannot be compared."],
  ["#record", "Results", "The cost of every run in one chart, and a table with the final values."],
  ["#example", "Examples", "Two learning rates, four activation functions, or four optimizers on the Rosenbrock function. Then change a setting of one surface."],
];

showPages();
state.catalog = await get("catalog").catch((error) => { say(error.message); throw error; });
$("example").append(...EXAMPLES.map(({ label }, i) => element("option", { value: i }, label)));
$("model").append(...state.catalog.models.map((m) => element("option", { value: m.name }, m.label)));
$("pattern").append(...state.catalog.patterns.filter((p) => p.name !== "own").map((p) => element("option", { value: p.name }, p.label)));
connect();
// A link to certain settings is there to show them, not the tour.
const shared = location.hash.length > 1, tour = () => offerTour("side-by-side", TOUR, !shared);
if (shared) {
  recall();
  showSettings();
  update(tour);
} else openExample(0, tour);
