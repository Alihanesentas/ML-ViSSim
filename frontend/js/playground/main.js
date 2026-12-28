// The playground: a model somebody types in, with any number of weights, learned by up to four algorithms.
import { ApiError, get, post } from "../core/api.js";
import { filmButton } from "../core/film.js";
import { element, short } from "../core/format.js";
import { built } from "../core/formula.js";
import { $, calm, clock, connectKeys, connectTabs, floats, say } from "../core/page.js";
import { showPages } from "../core/pages.js";
import { plot } from "../core/plot.js";
import { fill, slider } from "../core/slider.js";
import { offerTour } from "../core/tour.js";
import { watchReading, wordButtons } from "../surface/reading.js";
import { ruleOf } from "../surface/rule.js";
import { Scene } from "../surface/scene.js";
import { choice, menuOf, wanted } from "../surface/settings.js";
import { state as shared } from "../surface/state.js";
import { EXAMPLES } from "./examples.js";

const COLORS = ["--run-1", "--run-2", "--run-3", "--run-4"];
const MORE = [...COLORS, "--run-5", "--run-6"].map((name) => `var(${name})`);
const ENDS = { steps: "Still moving when the steps ran out", flat: "The ground is flat here: it has arrived", diverged: "Ran away: try a smaller learning rate" };
const amount = (name, label, low, high, more = {}) => ({ name, label, low, high, ...more });
const MADE = [
  amount("features", "Columns x1, x2, …", 1, 12, { whole: true }), amount("rows", "Rows", 10, 2000, { whole: true, fine: true }), amount("noise", "Noise", 0, 3, { fine: true }),
  amount("outliers", "Share of outliers", 0, 0.5), amount("reach", "x goes from −r to r, r =", 0.5, 10), amount("seed", "Seed of the data", 0, 99, { whole: true }),
];
const HELD = [amount("share", "Share held back as new rows", 0.05, 0.5), amount("seed", "Seed of the split", 0, 99, { whole: true })];
const DATA = { kind: "made", formula: "sin(x)", features: 1, rows: 200, noise: 0.2, outliers: 0, reach: 3, seed: 0, target: "", scaled: true, share: 0.2 };
// Weights nobody has chosen begin with different numbers, or equal neurons would stay equal for ever.
const FIRST = [0.5, -0.3, 0.8, -0.6, 0.2, -0.9, 0.4];

const planOf = (plan) => structuredClone({ fixed: [], axes: null, steps: 300, show: "space", weights: {}, ...plan, data: { ...DATA, ...plan.data } });
const state = { catalog: null, plan: planOf(EXAMPLES[0][2]), names: [], table: null, result: null, time: 0, playing: false, through: null, shuffled: 0 };
const scene = new Scene($("surface"), $("labels"), { names: ["", "", "cost"] });
const algorithm = (walker) => state.catalog.algorithms.find((a) => a.name === walker.algorithm);
const columns = () => (state.plan.data.kind === "table" ? (state.table?.columns ?? []).map(({ name }) => name).filter((name) => name !== state.plan.data.target)
  : state.plan.data.features === 1 ? ["x"] : Array.from({ length: state.plan.data.features }, (_, k) => `x${k + 1}`));

// ---- Asking the backend

let working = false, again = false;
async function update(then) {
  again = true;
  if (then) update.then = then;
  if (working) return;
  working = true;
  document.body.setAttribute("aria-busy", "true");
  while (again) {
    again = false;
    try {
      await understand();
      const { plan } = state, { kind, ...data } = plan.data, body = { ...plan, through: state.through, data: kind === "table" ? { kind, content: state.table?.content ?? "", target: data.target, scaled: data.scaled, share: data.share, seed: data.seed } : { kind, ...data } };
      const result = await post("run_playground", body);
      if (again) continue;
      show(result, plan);
      say("");
    } catch (error) {
      if (!(error instanceof ApiError)) throw error;
      if (!again) say(error.message);
    }
  }
  working = false;
  document.body.removeAttribute("aria-busy");
  remember();
  const { then: next } = update;
  update.then = null;
  if (state.result) next?.();
}

/** Which names are weights. New ones get a first value, and those that are gone are forgotten. */
async function understand() {
  const { plan } = state, answer = await post("read_model", { formula: plan.formula, loss: plan.loss, columns: columns() }).catch((error) => {
    if (error instanceof ApiError) {
      $("problem").textContent = error.message;
      $("formula").setAttribute("aria-invalid", "true");
    }
    throw error;
  });
  $("problem").textContent = "";
  $("formula").removeAttribute("aria-invalid");
  if (plan !== state.plan) return;
  const known = plan.weights;
  plan.weights = Object.fromEntries(answer.weights.map((name, k) => [name, known[name] ?? FIRST[k % FIRST.length]]));
  plan.fixed = plan.fixed.filter((name) => name in plan.weights);
  if (plan.fixed.length === answer.weights.length) plan.fixed = [];
  plan.needsData = answer.needs_data;
  if (!plan.needsData) plan.walkers = plan.walkers.filter((walker) => !algorithm(walker).needs_data);
  if (!plan.walkers.length) plan.walkers = [fresh("Adam")];
  $("data-part").hidden = $("loss-part").hidden = !plan.needsData;
  if (state.names.join() !== answer.weights.join()) {
    state.names = answer.weights;
    showWeights();
    showWalkers();
  }
}

/** A change of the model or the data makes another surface, which is cut at its own end. */
function changed(then) {
  state.through = null;
  update(then);
}

function remember() {
  const { needsData, ...plan } = state.plan;
  // A table stays on this computer, so an address cannot bring it back.
  history.replaceState(null, "", plan.data.kind === "table" ? location.pathname : `#${encodeURIComponent(JSON.stringify(plan))}`);
}

function show(result, plan) {
  const { learned, runs, reading } = result, count = learned.length;
  const ready = runs.map((run, k) => {
    const flat = floats(run.path), steps = run.cost.length;
    return { ...run, color: COLORS[k], name: nameOf(plan.walkers[k], plan.walkers), path: Array.from({ length: steps }, (_, step) => flat.subarray(step * count, (step + 1) * count)) };
  });
  const before = state.result;
  state.result = { ...result, runs: ready, last: Math.max(...ready.map((run) => run.cost.length)) - 1, predict: built(reading.tree), used: reading.columns };
  $("time").max = Math.max(state.result.last, 1);
  for (const id of ["stage", "facts", "record"]) $(id).inert = false;
  const { surface, axes } = result;
  if (surface) {
    scene.names = [...axes, "cost"];
    const lowest = Math.min(...surface.cost.flat());
    const same = before?.surface && JSON.stringify(before.surface) === JSON.stringify(surface);
    if (!same) scene.setSurface(surface, { places: [], cost: lowest }, null, true);
    const [a, b] = axes.map((name) => learned.indexOf(name));
    scene.setRuns(ready.map((run) => {
      const none = run.cost.map(() => 0);
      return { color: run.color, w0: run.path.map((w) => w[a]), w1: run.path.map((w) => w[b]), cost: run.cost, slope0: none, slope1: none };
    }));
    for (const [k, id] of ["axis0", "axis1"].entries()) $(id).replaceChildren(...learned.map((name) => element("option", { value: name, selected: name === axes[k], disabled: name === axes[1 - k] }, name)));
    const others = learned.filter((name) => !axes.includes(name));
    $("about-cut").textContent = [
      others.length ? `A cut: ${others.length === 1 ? others[0] : `the other ${others.length} weights`} stay${others.length === 1 ? "s" : ""} ${state.through ? `where ${ready[0].name} stood` : result.calm === null ? "at the start" : `where ${ready[result.calm].name} ended`}. A ball stands at its real cost, which can lie off this cut.` : "",
      surface.without_value ? `${surface.without_value} places have no value and are drawn at the top.` : "",
    ].join(" ").trim();
  }
  $("shows").hidden = !surface || !result.seen;
  showView(!surface ? "fit" : !result.seen ? "space" : state.plan.show);
  setTime(state.playing ? state.time : state.result.last);
}

/** Two walkers can use the same algorithm. Then their numbers tell them apart. */
function nameOf(walker, among) {
  const { label } = algorithm(walker), twins = among.filter((other) => other.algorithm === walker.algorithm);
  if (twins.length < 2) return label;
  const rate = walker.settings.learning_rate ?? walker.settings.rate;
  return rate !== undefined && new Set(twins.map((t) => t.settings.learning_rate ?? t.settings.rate)).size === twins.length ? `${label}, rate ${short(rate)}` : `${label} ${twins.indexOf(walker) + 1}`;
}

// ---- One step

const at = (run, k = Math.floor(state.time)) => Math.min(k, run.cost.length - 1);
const valuesOf = (run) => ({ ...state.result.fixed, ...Object.fromEntries(state.result.learned.map((name, i) => [name, run.path[at(run)][i]])) });

function setTime(time) {
  const { result } = state;
  if (!result) return;
  state.time = Math.min(Math.max(time, 0), result.last);
  const k = Math.floor(state.time);
  $("time").step = state.playing ? "any" : 1;
  $("time").value = state.playing ? state.time : k;
  $("time").setAttribute("aria-valuetext", `Step ${k}`);
  fill($("time"));
  $("now").textContent = `Step ${k} of ${result.last}`;
  if (state.shown?.result === result && state.shown.k === k) return;
  state.shown = { result, k };
  if (!$("space").hidden) scene.setTime(k);
  else drawFit();
  showNumbers();
  drawCharts(k);
}

function redraw() {
  state.shown = null;
  setTime(state.time);
}

const GOOD = { right: (value) => `${(100 * value).toFixed(1)} % of new rows right`, explained: (value) => `R² on new rows ${value < -10 ? "far below 0" : short(value)}` };

function showNumbers() {
  const { result } = state;
  $("numbers").replaceChildren(...result.runs.map((run) => {
    const k = at(run), end = k === run.cost.length - 1, bad = run.stop === "diverged";
    return element("div", { class: "run", style: `--run:var(${run.color})` },
      element("div", { class: "top" }, element("i", { class: "dot" }), run.name),
      element("div", { class: "value" }, short(run.cost[k], 6), " ", element("small", {}, "cost")),
      ...(end ? [element("p", { class: `status${bad ? " bad" : ""}` }, run.stop === "steps" ? ENDS.steps : `${ENDS[run.stop]}, step ${k}`)] : []),
      ...(run.new[k] !== null ? [element("dl", {}, element("dt", {}, "Cost on new rows"), element("dd", {}, short(run.new[k], 6)), element("dt", {}, "Length of the slope"), element("dd", {}, short(run.slope[k], 3)))] : []),
      ...(end && run.good ? [element("p", { class: "status" }, GOOD[run.good.kind](run.good.value))] : []));
  }));
  const values = valuesOf(result.runs[0]);
  $("written").textContent = result.reading.lines[0].replace(/[^\W\d]\w*/g, (word) => (word in values ? bracketed(short(values[word], 3)) : word));
  if (!$("panel-values").hidden) showValues();
}

const bracketed = (text) => (text.startsWith("−") || text.includes("×") ? `(${text})` : text);

function showValues() {
  const { runs, learned, fixed } = state.result, all = runs.map(valuesOf);
  $("values").replaceChildren(
    element("thead", {}, element("tr", {}, element("th", {}, "Weight"), element("th", {}, "Start"), ...runs.map((run) => element("th", { style: `--run:var(${run.color})` }, element("i", { class: "dot" }), run.name)))),
    element("tbody", {},
      ...learned.map((name, i) => element("tr", {}, element("td", {}, name), element("td", {}, short(runs[0].path[0][i], 6)), ...all.map((values) => element("td", {}, short(values[name], 6))))),
      ...Object.entries(fixed).map(([name, value]) => element("tr", { class: "still" }, element("td", {}, `${name}, kept`), element("td", {}, short(value, 6)), ...runs.map(() => element("td", {}, short(value, 6)))))));
}

const keysOf = (pairs) => pairs.map(([color, text]) => element("span", { style: `--run:${color}` }, element("i"), text));

function drawCharts(k) {
  const { runs, learned, last, seen } = state.result, x = { title: "Step", range: [0, Math.max(last, 1)] }, more = { cursor: k, tooltip: true };
  const keys = runs.map((run) => [`var(${run.color})`, run.name]);
  const points = (list) => list.map((value, step) => [step, value]);
  if (!$("panel-cost").hidden) {
    const lines = runs.map((run) => ({ name: run.name, color: `var(${run.color})`, points: points(run.cost) }));
    const fresh = seen ? runs.map((run) => ({ name: `${run.name}, new rows`, color: `var(${run.color})`, points: points(run.new), faded: 0.4 })) : [];
    const log = [...lines, ...fresh].every((line) => line.points.every(([, value]) => value > 0));
    $("cost-keys").replaceChildren(...keysOf(keys), ...(seen ? [element("span", {}, "pale: new rows")] : []));
    plot($("cost"), { x, y: { title: "Cost", log }, lines: [...fresh, ...lines], ...more });
  }
  if (!$("panel-paths").hidden) {
    const [run] = runs;
    $("path-keys").replaceChildren(element("span", {}, `${run.name}:`), ...keysOf(learned.map((name, i) => [MORE[i % MORE.length], name])));
    plot($("paths"), { x, y: { title: "Weight" }, lines: learned.map((name, i) => ({ name, color: MORE[i % MORE.length], points: run.path.map((w, step) => [step, w[i]]) })), ...more, tooltip: learned.length < 9 });
  }
  if (!$("panel-slope").hidden) {
    document.querySelector("[data-keys]").replaceChildren(...keysOf(keys));
    plot($("slope"), { x, y: { title: "Length of the slope", log: true }, lines: runs.map((run) => ({ name: run.name, color: `var(${run.color})`, points: points(run.slope) })), ...more });
  }
  if (!$("panel-values").hidden) showValues();
}

/** With one column the curves of the models. With several, what they predict against what is true. */
function drawFit() {
  const { seen, new: fresh, used, runs, predict } = state.result;
  if (!seen) return;
  if (used.length === 1) {
    const [name] = used, xs = seen.columns[name], low = Math.min(...xs), high = Math.max(...xs);
    const line = Array.from({ length: 161 }, (_, i) => low + ((high - low) * i) / 160), ys = seen.y, room = 0.15 * (Math.max(...ys) - Math.min(...ys) || 1);
    plot($("guess-plot"), {
      x: { title: name }, y: { title: "y, and what the models predict", range: [Math.min(...ys) - room, Math.max(...ys) + room] },
      dots: [{ points: xs.map((x, i) => [x, ys[i]]), color: "var(--soft)", radius: 2.5, opacity: 0.55 }],
      lines: runs.map((run) => { const values = valuesOf(run); return { name: run.name, color: `var(${run.color})`, points: line.map((x) => [x, predict({ ...values, [name]: x })]) }; }), legend: true,
    });
    return;
  }
  const most = Math.floor(400 / runs.length), ys = fresh.y.slice(0, most), low = Math.min(...ys), high = Math.max(...ys), room = 0.1 * (high - low || 1);
  plot($("guess-plot"), {
    x: { title: "True y of a new row", range: [low - room, high + room] }, y: { title: "What the models predict. On the line it is right.", range: [low - 2 * room, high + 2 * room] },
    lines: [{ name: "right", color: "var(--soft)", points: [[low - room, low - room], [high + room, high + room]] }],
    dots: runs.map((run) => { const values = valuesOf(run); return { above: true, color: `var(${run.color})`, radius: 3, opacity: 0.7, points: ys.map((y, i) => [y, predict({ ...values, ...Object.fromEntries(used.map((name) => [name, fresh.columns[name][i]])) })]) }; }),
  });
}

function showView(view) {
  $("space").hidden = view !== "space";
  $("guess").hidden = view !== "fit";
  for (const part of document.querySelectorAll(".in-space")) part.hidden = view !== "space";
  for (const radio of document.getElementsByName("show")) radio.checked = radio.value === view;
  state.shown = null;
}

// ---- Playback

const moving = clock((passed) => {
  setTime(state.time + (passed * Math.max(state.result.last, 20)) / 9000);
  if (state.time >= state.result.last) play(false);
  return state.playing;
});
function play(on) {
  state.playing = on && !!state.result;
  if (state.playing && state.time >= state.result.last) setTime(0);
  moving(state.playing);
  if (!state.playing) setTime(Math.floor(state.time));
}

function story() {
  if (!state.result) return null;
  const { result } = state, bare = { canvas: $("surface"), labels: $("labels"), draw: () => scene.draw() };
  play(false);
  setTime(0);
  scene.ondrawn = () => bare.ondrawn?.();
  return { scene, words: () => result.runs.map((run) => ({ color: run.color, text: `${run.name}, step ${at(run)}: cost ${short(run.cost[at(run)])}` })), play: () => play(true), over: () => !state.playing, gone: () => state.result !== result || $("space").hidden };
}

// ---- The form

function showAll() {
  const { plan } = state;
  $("formula").value = plan.formula;
  $("formula").rows = Math.min(8, 1 + Math.ceil(plan.formula.length / 30));
  $("loss").value = plan.loss;
  $("losses").value = state.catalog.losses.some((l) => l.formula === plan.loss) ? plan.loss : "";
  for (const radio of document.getElementsByName("source")) radio.checked = radio.value === plan.data.kind;
  $("made").hidden = plan.data.kind !== "made";
  $("table").hidden = plan.data.kind !== "table";
  $("rule").value = plan.data.formula;
  const controls = (list) => list.map((control) => slider(control, plan.data[control.name], (value) => {
    plan.data[control.name] = value;
    if (control.name === "features") showColumns();
    changed();
  }));
  $("data-controls").replaceChildren(...controls(MADE));
  $("table-controls").replaceChildren(...controls(HELD));
  $("table-more").hidden = !state.table;
  $("scaled").checked = plan.data.scaled;
  $("target").replaceChildren(...(state.table?.columns ?? []).map(({ name, label }) => element("option", { value: name, selected: name === plan.data.target }, label)));
  $("steps-control").replaceChildren(slider(amount("steps", "Steps", 10, 2000, { whole: true, fine: true }), plan.steps, (value) => { plan.steps = value; update(); }));
  showColumns();
  showWeights();
  showWalkers();
  explain();
}

function showColumns() {
  const words = columns().map((name) => ({ word: name, means: state.plan.data.kind === "table" ? state.table.columns.find((c) => c.name === name).label : "a column of the data" }));
  $("columns").replaceChildren("The data has ", ...wordButtons(words, $("formula")));
}

function showWeights() {
  const { plan } = state;
  $("weights").replaceChildren(...Object.entries(plan.weights).map(([name, value]) => element("div", { class: "weight" }, element("span", { title: name }, name),
    element("input", { type: "number", step: "any", required: true, value, "aria-label": `${name} at the start`, onchange: (event) => { if (event.target.reportValidity()) { plan.weights[name] = event.target.valueAsNumber; changed(); } } }),
    element("label", { title: "Without the tick it keeps this value" }, element("input", { type: "checkbox", checked: !plan.fixed.includes(name), "aria-label": `Learn ${name}`, onchange: (event) => {
      const fixed = event.target.checked ? plan.fixed.filter((other) => other !== name) : [...plan.fixed, name];
      if (fixed.length === Object.keys(plan.weights).length) { event.target.checked = true; return say("At least one weight has to be learned."); }
      plan.fixed = fixed;
      changed();
    } }), "learn"))));
}

function fresh(name) {
  const kind = state.catalog.algorithms.find((a) => a.name === name);
  if (name === "OwnRule") { const { rule, parameters } = state.catalog.rules[0]; return { algorithm: name, settings: { rule, ...parameters } }; }
  return { algorithm: name, settings: Object.fromEntries(kind.hyperparameters.map((h) => [h.name, h.default])) };
}

function showWalkers() {
  const { plan } = state, usable = state.catalog.algorithms.filter((a) => a.any_count && (plan.needsData !== false || !a.needs_data));
  $("walkers").replaceChildren(...plan.walkers.map((walker, i) => {
    const kind = algorithm(walker), own = kind.family === "Your own", set = (name, value) => { walker.settings[name] = value; update(); };
    const list = own ? Object.keys(walker.settings).filter((name) => name !== "rule").map((name) => ({ name, label: name, low: -1e6, high: 1e6 })) : wanted(kind.hyperparameters, (name) => walker.settings[name] ?? kind.hyperparameters.find((h) => h.name === name).default);
    const now = (h) => walker.settings[h.name] ?? h.default;
    return element("div", { class: "walker", style: `--run:var(${COLORS[i]})` },
      element("div", { class: "top" }, element("i", { class: "dot" }),
        element("select", { "aria-label": "Algorithm", onchange: (event) => { plan.walkers[i] = fresh(event.target.value); showWalkers(); update(); } }, ...menuOf(usable, walker.algorithm)),
        ...(plan.walkers.length > 1 ? [element("button", { type: "button", class: "remove", "aria-label": `Remove ${kind.label}`, onclick: () => { plan.walkers.splice(i, 1); showWalkers(); update(); } }, "×")] : [])),
      element("p", { class: "hint" }, kind.description), ...(own ? [ruleOf(walker, changeRule)] : []),
      ...list.map((h) => (h.options ? choice(h, now(h), (value) => { set(h.name, value); showWalkers(); })
        : element("label", { class: "row" }, h.label, element("input", { type: "number", min: h.low, max: h.high, step: h.whole ? 1 : "any", required: true, value: now(h), onchange: (event) => { if (event.target.reportValidity()) set(h.name, event.target.valueAsNumber); } })))));
  }));
  $("add").hidden = plan.walkers.length >= COLORS.length;
}

/** Another rule. Its parameters are whatever names stand in it. */
async function changeRule(walker, rule, values) {
  try {
    const { parameters } = await post("read_rule", { rule }), known = { ...walker.settings, ...values };
    walker.settings = { rule, ...Object.fromEntries(parameters.map((name) => [name, known[name] ?? 0.1])) };
    showWalkers();
    update();
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    say(error.message);
  }
}

let explain;
function connect() {
  const { catalog } = state;
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  $("example").append(...EXAMPLES.map(([label], i) => element("option", { value: i }, label)));
  $("example").addEventListener("change", (event) => {
    const [, text, plan] = EXAMPLES[event.target.value];
    open(planOf(plan));
    $("example-text").textContent = text;
    play(false);
    changed(() => { setTime(0); play(!calm()); });
  });
  $("losses").append(...catalog.losses.map(({ label, formula }) => element("option", { value: formula }, label)));
  $("words").append(...wordButtons(catalog.words.function.filter(({ word }) => !["w0", "w1", "x"].includes(word)), $("formula")));
  explain = watchReading([$("formula"), $("loss")], $("read"), async () => {
    const answer = await post("read_model", { formula: $("formula").value, loss: $("loss").value, columns: columns() });
    return { ...answer, words: [{ word: answer.weights.length === 1 ? "1 weight" : `${answer.weights.length} weights`, means: answer.weights.join(", ") }], translated: [], does: [] };
  }, $("problem"));
  $("formula").addEventListener("change", (event) => { state.plan.formula = event.target.value; changed(); });
  $("formula").addEventListener("keydown", (event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); event.target.dispatchEvent(new Event("change")); } });
  const setLoss = (value) => { state.plan.loss = $("loss").value = value; $("losses").value = catalog.losses.some((l) => l.formula === value) ? value : ""; explain(); changed(); };
  $("loss").addEventListener("change", (event) => setLoss(event.target.value));
  $("losses").addEventListener("change", (event) => setLoss(event.target.value));
  $("rule").addEventListener("change", (event) => { state.plan.data.formula = event.target.value; changed(); });
  $("shuffle").addEventListener("click", () => {
    const { weights, fixed } = state.plan;
    for (const name of Object.keys(weights)) if (!fixed.includes(name)) weights[name] = Number((4 * Math.random() - 2).toFixed(2));
    showWeights();
    changed();
  });
  for (const radio of document.getElementsByName("source")) {
    radio.addEventListener("change", () => {
      state.plan.data.kind = radio.value;
      if (radio.value === "table" && !state.table) { $("made").hidden = true; $("table").hidden = false; return; }
      beginWith(columns());
    });
  }
  $("file").addEventListener("change", readFile);
  $("target").addEventListener("change", (event) => { state.plan.data.target = event.target.value; beginWith(columns()); });
  $("scaled").addEventListener("change", (event) => { state.plan.data.scaled = event.target.checked; changed(); });
  $("add").addEventListener("click", () => {
    const { walkers } = state.plan, next = ["LBFGS", "Adam", "Momentum", "CMAES"].find((name) => !walkers.some((w) => w.algorithm === name));
    walkers.push(fresh(next ?? "Adam"));
    showWalkers();
    update();
  });
  for (const radio of document.getElementsByName("show")) radio.addEventListener("change", () => { state.plan.show = radio.value; showView(radio.value); redraw(); remember(); });
  for (const id of ["axis0", "axis1"]) $(id).addEventListener("change", () => { state.plan.axes = [$("axis0").value, $("axis1").value]; update(); });
  $("cut").addEventListener("click", () => {
    const { result } = state, time = Math.floor(state.time), [run] = result.runs;
    play(false);
    state.through = Object.fromEntries(result.learned.map((name, i) => [name, run.path[at(run, time)][i]]));
    update(() => setTime(time));
  });
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => { play(false); setTime(0); });
  $("time").addEventListener("input", (event) => { const time = Math.round(event.target.valueAsNumber); play(false); setTime(time); });
  $("save").addEventListener("click", save);
  filmButton($("film"), story, say);
  connectTabs(redraw);
  connectKeys({ " ": () => play(!state.playing), ArrowRight: () => { play(false); setTime(state.time + 1); }, ArrowLeft: () => { play(false); setTime(state.time - 1); }, r: () => { play(false); setTime(0); } }, () => state.result, (key, down) => (!down || !$("space").hidden) && scene.cameras.press(key, down));
  const watcher = new ResizeObserver(redraw);
  for (const id of ["stage", "record"]) watcher.observe($(id));
}

function open(plan) {
  if (plan.data.kind === "table" && !state.table) plan.data.kind = "made";
  state.plan = plan;
  state.names = Object.keys(plan.weights);
  showAll();
}

/** Other columns need another formula: a weight for each of the first ones, and one alone. */
function beginWith(names) {
  const { plan } = state, some = names.slice(0, 10);
  plan.formula = `w0 + ${some.map((name, k) => `w${k + 1}*${name}`).join(" + ")}`;
  Object.assign(plan, { weights: Object.fromEntries([["w0", 0], ...some.map((_, k) => [`w${k + 1}`, 0])]), fixed: [], axes: null });
  if (state.table && plan.data.kind === "table" && !plan.loss) plan.loss = state.catalog.losses[0].formula;
  $("example-text").textContent = "";
  $("example").value = "";
  open(plan);
  changed();
}

async function readFile(event) {
  const [file] = event.target.files;
  if (!file) return;
  if (file.size > 5e6) return say("The table is larger than 5 MB.");
  const content = await file.text();
  try {
    const { columns: found, rows } = await post("read_table", { content });
    state.table = { content, columns: found };
    Object.assign(state.plan.data, { kind: "table", target: found.at(-1).name });
    $("file-note").textContent = `${file.name}: ${rows} complete rows, ${found.length} columns with numbers`;
    beginWith(columns());
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    say(error.message);
  }
  event.target.value = "";
}

function save() {
  const { runs, learned, last } = state.result, quote = (text) => `"${text.replaceAll('"', '""')}"`;
  const lines = [["step", ...runs.flatMap((run) => ["cost", ...learned].map((name) => quote(`${run.name} ${name}`)))].join(",")];
  for (let k = 0; k <= last; k++) lines.push([k, ...runs.flatMap((run) => (k < run.cost.length ? [run.cost[k], ...run.path[k]] : ["", ...learned.map(() => "")]))].join(","));
  const url = URL.createObjectURL(new Blob([`${lines.join("\n")}\n`], { type: "text/csv" }));
  element("a", { href: url, download: "ml-vissim-playground.csv" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function recall() {
  try {
    const kept = JSON.parse(decodeURIComponent(location.hash.slice(1)));
    if (typeof kept.formula !== "string" || typeof kept.loss !== "string") return;
    const numbers = (given) => Object.fromEntries(Object.entries(given ?? {}).filter(([, value]) => Number.isFinite(value)));
    const walkers = (Array.isArray(kept.walkers) ? kept.walkers : []).filter((w) => state.catalog.algorithms.some((a) => a.name === w?.algorithm && a.any_count) && typeof w.settings === "object").slice(0, COLORS.length);
    const data = Object.fromEntries(MADE.filter(({ name, low, high, whole }) => { const value = kept.data?.[name]; return Number.isFinite(value) && value >= low && value <= high && (!whole || Number.isInteger(value)); }).map(({ name }) => [name, kept.data[name]]));
    if (typeof kept.data?.formula === "string") data.formula = kept.data.formula;
    return planOf({
      formula: kept.formula, loss: kept.loss, weights: numbers(kept.weights), walkers: walkers.length ? walkers : [fresh("Adam")], data,
      fixed: Array.isArray(kept.fixed) ? kept.fixed.filter((name) => typeof name === "string") : [], axes: Array.isArray(kept.axes) ? kept.axes : null,
      steps: Number.isInteger(kept.steps) && kept.steps >= 10 && kept.steps <= 2000 ? kept.steps : 300, show: kept.show === "fit" ? "fit" : "space",
    });
  } catch {
    // An address from elsewhere, or none.
  }
}

const TOUR = [
  ["#model-part", "Write your own model", "Use the columns of the data, and make up a name for every number that is to be learned. a * exp(-b * x) + c is a model with three weights. The page says how it has read it."],
  ["#data-part", "On your own data", "Make rows from a rule, or open a table of your own with any number of columns. It stays on this computer."],
  ["#stage", "See the ground they walk on", "A model can have thirty weights, and a picture has room for two. Choose which. The others stay where they are."],
  ["#record", "Check every number", "The cost, the slope and every weight after every step, and all of it as a table to take away."],
  ["#example", "Or begin with an example", "A neural network written out by hand, a wave that dies away, or your own algorithm on your own model."],
];

showPages();
const linked = location.hash.length > 1;
state.catalog = shared.catalog = await get("catalog").catch((error) => { say(error.message); throw error; });
connect();
open((linked && recall()) || state.plan);
if (!linked) $("example-text").textContent = EXAMPLES[0][1];
update(() => {
  if (!calm()) play(true);
  offerTour("playground", TOUR, !linked);
});
