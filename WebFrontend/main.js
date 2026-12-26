// Connects the settings, the backend and the pictures.
import { ApiError, get, post } from "./api.js";
import { EXAMPLES } from "./examples.js";
import { drawing, element, short } from "./format.js";
import { plot } from "./plot.js";
import { Scene } from "./scene.js";

const $ = (id) => document.getElementById(id);
const COLORS = ["--run-1", "--run-2", "--run-3"];
const ENDINGS = {
  minimum: "Arrived at the lowest point",
  local_minimum: "Stuck in a valley that is not the lowest",
  saddle: "Stopped on a saddle: flat, but not a valley",
  diverged: "Diverged: the learning rate is too large",
  step_limit: "Still moving when the steps ran out",
  finished: "Tried every point",
};

const state = {
  catalog: null, data: null, model: null, grid: null, facts: null, points: null,
  walkers: [], // { id, color, algorithm, settings }
  // The answers of the backend. Each keeps the walker, model and data it was made with, because the
  // settings may already be others while the next answer is on its way.
  runs: [],
  maps: new Map(), // what came out of many starts, for every walker
  moved: false, // whether the next surface is another one, which needs a start of its own
  start: null, time: 0, playing: false, table: null,
};
let nextId = 1;

const scene = new Scene($("surface"), $("labels"), { onpick: (w) => { setStart(w); refresh(runAll); } });

// ---- Talking to the backend. A newer request makes an older one worthless.

let latest = 0;
async function refresh(work) {
  const mine = ++latest;
  const current = () => mine === latest;
  document.body.setAttribute("aria-busy", "true");
  try {
    await work(current);
    if (!current()) return;
    if (state.runs.length) for (const id of ["stage", "facts", "record"]) $(id).inert = false;
    if ($("message").classList.contains("bad")) say("");
    remember();
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    if (current()) say(error.message, true);
  } finally {
    if (current()) document.body.removeAttribute("aria-busy");
  }
}

let quiet;
function say(text, bad = false) {
  $("message").textContent = text;
  $("message").classList.toggle("bad", bad);
  clearTimeout(quiet);
  quiet = setTimeout(() => { $("message").textContent = ""; }, bad ? 9000 : 4000);
}

// ---- Data

async function makeData(current) {
  let data;
  if (source() === "generate") {
    const fields = ["samples", "noise", "outliers", "seed"].map($);
    if (!fields.every((field) => field.reportValidity())) return;
    const [samples, noise, outliers, seed] = fields.map((field) => field.valueAsNumber);
    data = await post("generate_data", { pattern: $("pattern").value, samples, noise, outliers: outliers / 100, seed });
  } else {
    if (!state.table) return;
    data = await post("import_data", {
      content: state.table.content, name: state.table.name,
      x_column: $("x-column").value, y_column: $("y-column").value, standardize: $("standardize").checked,
    });
  }
  if (!current()) return;
  state.data = data;
  fitModel();
  await loadSurface(current);
}

/** Keep the model if it can learn from the data, and otherwise take the first one that can. */
function fitModel() {
  const fits = (model) => model.task === null || model.task === state.data.task;
  for (const option of $("model").options) {
    const model = state.catalog.models.find((m) => m.name === option.value);
    option.disabled = !fits(model);
    option.textContent = model.label + (fits(model) ? "" : model.task === "classification" ? " (needs two classes)" : " (needs numbers to predict)");
  }
  if (!state.model || !fits(state.model)) {
    const changed = state.model;
    state.model = state.catalog.models.find(fits);
    $("model").value = state.model.name;
    if (changed) say(`${changed.label} cannot learn from this data. Changed to ${state.model.label.toLowerCase()}.`);
  }
}

const chosen = () => ({ model: state.model.name, data_id: state.data.id });

async function loadSurface(current) {
  const [grid, facts, points] = await Promise.all([
    get("cost_grid", { ...chosen(), resolution: 110 }), get("analyze", chosen()), get("data", { data_id: state.data.id }),
  ]);
  if (!current()) return;
  Object.assign(state, { grid, facts, points });
  $("formula").textContent = state.model.formula;
  // In a deep landscape almost everything is low. Compressed heights keep its valleys visible.
  const costs = grid.cost.flat().sort((a, b) => a - b), middle = costs[costs.length >> 1];
  const log = state.heightChosen ?? (middle - costs[0] < 0.12 * (costs.at(-1) - costs[0]) ? "log" : "linear");
  document.querySelector(`[name=height][value=${log}]`).checked = true;
  scene.setSurface(grid, facts.minimum, facts.uncertainty?.ring ?? null, log === "log");
  if (!state.start || state.moved) setStart(grid.start);
  state.moved = false;
  if (!state.walkers.length) addWalker("GradientDescent");
  const usable = state.model.algorithms;
  for (const walker of state.walkers) {
    if (!usable.includes(walker.algorithm)) setAlgorithm(walker, "GradientDescent");
    else if (!walker.touched) setAlgorithm(walker, walker.algorithm);
  }
  showWalkers();
  showFacts();
  await runAll(current);
}

async function runAll(current) {
  const steps = $("max-steps");
  if (!steps.reportValidity() || !state.grid) return;
  const made = chosen();
  const runs = await Promise.all(state.walkers.map(async (walker) => ({
    walker: { ...walker, settings: { ...walker.settings } }, made,
    ...await post("run_simulation", {
      ...made, algorithm: walker.algorithm, hyperparameters: walker.settings, start: state.start, max_steps: steps.valueAsNumber,
    }),
  })));
  if (!current()) return;
  state.runs = runs;
  state.predictions = new Map();
  const last = Math.max(...runs.map((run) => run.steps));
  $("time").max = last;
  scene.setRuns(runs.map((run) => ({ ...run, color: run.walker.color })));
  $("rates-for").replaceChildren(...state.walkers.filter(hasRate).map((w) => element("option", { value: w.id }, algorithm(w).label)));
  $("try").disabled = !$("rates-for").options.length;
  setTime(last);
  if (!$("panel-starts").hidden) showMaps();
  if (!$("panel-others").hidden) showSearch();
}

// ---- Algorithms

const algorithm = (walker) => state.catalog.algorithms.find((a) => a.name === walker.algorithm);
const hasRate = (walker) => algorithm(walker).hyperparameters.some((h) => h.name === "learning_rate");

function setAlgorithm(walker, name) {
  walker.algorithm = name;
  walker.touched = false;
  walker.settings = Object.fromEntries(algorithm(walker).hyperparameters.map((h) => [h.name, h.default]));
  if (algorithm(walker).follows_slope && state.facts) walker.settings.learning_rate = state.facts.learning_rate.suggested;
}

function addWalker(name) {
  const color = COLORS.find((c) => !state.walkers.some((w) => w.color === c));
  if (!color) return;
  const walker = { id: nextId++, color };
  setAlgorithm(walker, name);
  state.walkers.push(walker);
  state.walkers.sort((a, b) => COLORS.indexOf(a.color) - COLORS.indexOf(b.color));
}

function showWalkers() {
  $("walkers").replaceChildren(...state.walkers.map((walker) => {
    const kind = algorithm(walker), names = state.model.algorithms;
    const choice = element("select", {
      "aria-label": "Algorithm",
      onchange: (event) => { setAlgorithm(walker, event.target.value); showWalkers(); refresh(runAll); },
    }, ...names.map((name) => element("option", { value: name, selected: name === walker.algorithm }, state.catalog.algorithms.find((a) => a.name === name).label)));
    const settings = kind.hyperparameters.map((h) => element("label", { class: "row" }, h.label, element("input", {
      type: "number", min: h.low, max: h.high, step: h.whole ? 1 : "any", value: walker.settings[h.name], required: true,
      onchange: (event) => {
        if (!event.target.reportValidity()) return;
        walker.settings[h.name] = event.target.valueAsNumber;
        walker.touched = true;
        refresh(runAll);
      },
    })));
    const remove = element("button", {
      type: "button", class: "remove", "aria-label": `Remove ${kind.label}`, title: "Remove",
      onclick: () => { state.walkers = state.walkers.filter((w) => w !== walker); showWalkers(); refresh(runAll); },
    }, drawing("svg", { viewBox: "0 0 24 24" }, drawing("path", { d: "M5 5l14 14M19 5 5 19" })));
    return element("div", { class: "walker", style: `--run:var(${walker.color})` },
      element("div", { class: "top" }, element("i", { class: "dot" }), choice, ...(state.walkers.length > 1 ? [remove] : [])),
      element("p", { class: "hint" }, kind.description), element("p", { class: "hint formula" }, kind.formula), ...settings);
  }));
  $("add").hidden = state.walkers.length >= COLORS.length;
}

/** Two walkers can use the same algorithm. Their learning rates tell them apart. */
function nameOf(walker, among = state.runs.map((run) => run.walker)) {
  const { label } = algorithm(walker);
  const twins = among.filter((w) => w.algorithm === walker.algorithm);
  if (twins.length < 2) return label;
  return walker.settings.learning_rate === undefined ? `${label} ${twins.indexOf(walker) + 1}` : `${label}, rate ${short(walker.settings.learning_rate)}`;
}

// ---- Start

function setStart(w) {
  // The digits shown are the digits used.
  state.start = w.map((value) => Number(value.toPrecision(4)));
  [$("start0").value, $("start1").value] = state.start;
}

function randomStart() {
  if (!state.grid) return;
  const between = (axis) => axis[0] + (0.08 + 0.84 * Math.random()) * (axis.at(-1) - axis[0]);
  setStart([between(state.grid.w0), between(state.grid.w1)]);
  refresh(runAll);
}

// ---- Time

const lastStep = () => Number($("time").max);

function setTime(time) {
  if (!state.runs.length) return;
  state.time = Math.min(Math.max(time, 0), lastStep());
  const step = Math.floor(state.time);
  $("time").value = step;
  $("now").textContent = `${step} of ${lastStep()}`;
  scene.setTime(state.time);
  if (step !== state.shown?.step || state.runs !== state.shown.runs) {
    state.shown = { step, runs: state.runs };
    showStep(step);
  }
}

let frame;
function play(on) {
  state.playing = on;
  cancelAnimationFrame(frame);
  $("play").setAttribute("aria-label", on ? "Pause" : "Play");
  $("play-icon").setAttribute("d", on ? "M7 5h3v14H7zM14 5h3v14h-3z" : "M7 4v16l13-8z");
  if (!on) return;
  if (state.time >= lastStep()) setTime(0);
  let before = performance.now();
  const tick = (now) => {
    setTime(state.time + ((now - before) / 1000) * Number($("speed").value));
    before = now;
    if (state.time >= lastStep()) play(false);
    else frame = requestAnimationFrame(tick);
  };
  frame = requestAnimationFrame(tick);
}

function jump(change) {
  play(false);
  setTime(Math.floor(state.time) + change);
}

// ---- Pictures and numbers for one step

function showStep(step) {
  showNumbers(step);
  if (!$("panel-cost").hidden) showCost(step);
  if (!$("panel-log").hidden) showLog(step);
  showFit(step);
}

function showNumbers(step) {
  $("numbers").replaceChildren(...state.runs.map((run) => {
    const at = Math.min(step, run.steps), ended = step >= run.steps, { walker } = run;
    const searched = algorithm(walker).name === "BruteForce" && ended;
    const rows = [
      ["Above the lowest cost", short(run.excess_cost[at])], ["Slope", short(run.gradient_norm[at])],
      ["Next step turns off by", run.turn[at] === null ? "–" : `${run.turn[at].toFixed(run.turn[at] < 9.95 ? 1 : 0)}°`],
      ["w0", short(run.w0[at], 6)], ["w1", short(run.w1[at], 6)],
    ];
    if (searched) rows.push([`Best cost, at step ${run.best_step}`, short(run.cost[run.best_step], 6)]);
    return element("section", { class: "run", style: `--run:var(${walker.color})` },
      element("div", { class: "top" }, element("i", { class: "dot" }), nameOf(walker)),
      element("div", { class: "value" }, `${short(run.cost[at], 6)} `, element("small", {}, "cost")),
      element("dl", {}, ...rows.flatMap(([name, value]) => [element("dt", {}, name), element("dd", {}, value)])),
      element("p", { class: `status${ended && run.stopped === "diverged" ? " bad" : ""}` }, ended ? `${ENDINGS[run.stopped]}, step ${run.steps}` : `Step ${at} of ${run.steps}`));
  }));
}

function showCost(step) {
  plot($("cost"), {
    x: { title: "Step", range: [0, Math.max(lastStep(), 1)] },
    y: { title: "Height above the lowest cost", log: true },
    lines: state.runs.map((run) => ({ name: nameOf(run.walker), color: `var(${run.walker.color})`, points: run.excess_cost.map((cost, k) => [k, cost]) })),
    references: state.facts.uncertainty ? [{ axis: "y", at: state.facts.uncertainty.cost, name: "below this it fits only noise:" }] : [],
    cursor: step, tooltip: true,
  });
}

function showLog(step) {
  const from = Math.max(0, step - 99), rows = [];
  for (let k = step; k >= from; k--) {
    rows.push(element("tr", {}, element("td", {}, String(k)), ...state.runs.flatMap((run) => [run.w0, run.w1, run.cost, run.gradient_norm].map((list) => element("td", {}, k in list ? short(list[k], 6) : "")))));
  }
  const heads = state.runs.flatMap(({ walker }) => ["w0", "w1", "cost", "slope"].map((name) => element("th", { style: `--run:var(${walker.color})`, title: nameOf(walker) }, element("i", { class: "dot" }), name)));
  $("log").replaceChildren(element("thead", {}, element("tr", {}, element("th", {}, "Step"), ...heads)), element("tbody", {}, ...rows));
}

let asking = false;
async function showFit(step) {
  const { runs, points: data } = state, needed = data !== null && state.catalog.models.find((m) => m.name === runs[0].made.model).task !== null;
  $("fit-figure").hidden = !needed;
  if (!needed || asking) return;
  // While playing, only the newest step is worth asking for.
  asking = true;
  try {
    const lines = await Promise.all(runs.map((run) => {
      const at = Math.min(step, run.steps);
      return post("predict", { ...run.made, w: [run.w0[at], run.w1[at]] });
    }));
    if (runs === state.runs) {
      const points = data.x.map((x, i) => [x, data.y[i]]);
      const ys = points.map((p) => p[1]), low = Math.min(...ys), high = Math.max(...ys), room = (high - low) * 0.06 || 1;
      plot($("fit"), {
        x: { title: "Feature x" }, y: { title: state.data.task === "classification" ? "Class, chance" : "Target y", range: [low - room, high + room] },
        dots: [{ points, color: "var(--soft)", radius: 1.8, opacity: 0.55 }],
        lines: lines.map((line, i) => ({ name: nameOf(runs[i].walker), color: `var(${runs[i].walker.color})`, points: line.x.map((x, k) => [x, line.y[k]]) })),
      });
    }
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
  } finally {
    asking = false;
  }
  if (state.shown.step !== step || state.runs !== runs) showFit(state.shown.step);
}

function showFacts() {
  const { facts, grid } = state;
  const rows = [
    ["Lowest cost", short(facts.minimum.cost, 6)],
    ...facts.minimum.places.map((w) => ["at w0, w1", w.map((value) => short(value)).join(", ")]),
    ...(facts.uncertainty ? [["The data fixes w0 to", `± ${short(1.96 * facts.uncertainty.standard_error[0], 2)}`], ["and w1 to", `± ${short(1.96 * facts.uncertainty.standard_error[1], 2)}`]] : []),
    ["Valley, long to wide", facts.condition_number ? `${short(Math.sqrt(facts.condition_number), 3)} : 1` : "flat floor"],
    ["Largest stable rate", short(facts.learning_rate.largest_stable)],
    ["Error of the picture", `≤ ${short(grid.accuracy.max_error, 2)}`],
    ["Error of the slope", `≤ ${short(facts.gradient_error, 2)}`],
  ];
  $("about-note").hidden = !facts.uncertainty;
  $("about").replaceChildren(...rows.flatMap(([name, value]) => [element("dt", {}, name), element("dd", {}, value)]));
  showScale();
}

function showScale() {
  $("scale").textContent = `Height: cost ${short(scene.costAt(0), 3)} to ${short(scene.costAt(1), 3)}${scene.log ? `, half way up ${short(scene.costAt(0.5), 3)}` : ""}`;
}

// ---- Learning rates

async function tryRates(current) {
  const walker = state.walkers.find((w) => w.id === Number($("rates-for").value));
  $("try").disabled = true;
  try {
    const result = await post("search_learning_rate", { ...chosen(), algorithm: walker.algorithm, hyperparameters: walker.settings, start: state.start, max_steps: 300 });
    if (!current()) return;
    state.rates = { walker, result, first: state.runs.find((run) => run.walker.id === walker.id)?.excess_cost[0] ?? 1 };
    showRates();
  } finally {
    $("try").disabled = false;
  }
}

function showRates() {
  if (!state.rates || !state.walkers.includes(state.rates.walker)) return $("rates").replaceChildren();
  const { walker, result } = state.rates;
  const arrived = (run) => run.stopped === "minimum" || run.stopped === "local_minimum";
  $("rates-note").textContent = "Filled points arrived earlier than that. Click a point to use its rate.";
  // A diverged run ends anywhere. It is drawn at the top edge, as high as the walk began.
  const first = Math.max(state.rates.first, 1e-12), end = (run) => Math.min(Math.max(run.excess_cost ?? Infinity, 1e-14), first * 3);
  plot($("rates"), {
    x: { title: "Learning rate", log: true }, y: { title: `Height above the lowest cost after ${result.max_steps} steps`, log: true },
    references: algorithm(walker).follows_slope ? [{ axis: "x", at: result.largest_stable, name: "gradient descent is stable up to" }] : [],
    dots: [{
      color: `var(${walker.color})`, radius: 5,
      points: result.runs.map((run) => [run.learning_rate, run.stopped === "diverged" ? first * 3 : end(run), `Learning rate ${short(run.learning_rate, 3)}: ${ENDINGS[run.stopped].toLowerCase()}, step ${run.steps}`, !arrived(run)]),
      onpick: (rate) => {
        walker.settings.learning_rate = Number(rate.toPrecision(3));
        walker.touched = true;
        showWalkers();
        refresh(runAll);
      },
    }],
  });
}

// ---- Many starts

const MISSED = { local_minimum: "stuck too high", saddle: "stopped on a saddle", diverged: "diverged", step_limit: "ran out of steps", finished: "tried every point" };
const walkFrom = (walker) => ({
  ...chosen(), algorithm: walker.algorithm, hyperparameters: walker.settings, max_steps: Math.min($("max-steps").valueAsNumber, 1000),
});

async function walkAll(current) {
  $("walk-all").disabled = true;
  try {
    // One after another, so that the first maps are there while the slow ones still walk.
    for (const walker of [...state.walkers]) {
      const body = walkFrom(walker), result = await post("try_starts", body);
      if (!current()) return;
      state.maps.set(walker, { key: JSON.stringify(body), result });
      showMaps();
    }
  } finally {
    $("walk-all").disabled = false;
  }
}

function showMaps() {
  // A map of other settings than the present ones would mislead.
  const maps = state.walkers.flatMap((walker) => {
    const map = state.maps.get(walker);
    return map?.key === JSON.stringify(walkFrom(walker)) ? [{ walker, ...map.result }] : [];
  });
  const sample = maps[0]?.rows < state.data.size && state.model.task ? ` Walked on ${maps[0].rows} random rows.` : "";
  $("starts-note").textContent = maps.length
    ? `Strong colour: few steps. Empty: did not arrive. Medians of those that do; one look reads all data once.${sample}`
    : "One start proves little. This shows from where each algorithm arrives, and how fast.";
  // One scale for all maps, so that the same strength means the same number of steps.
  const needed = maps.flatMap((map) => map.steps.filter((_, i) => map.place[i] !== null)).map((steps) => Math.log1p(steps));
  const least = Math.min(...needed), span = Math.max(...needed) - least || 1;
  const strength = (steps) => 100 - (80 * (Math.log1p(steps) - least)) / span;
  $("maps").replaceChildren(...maps.map((map) => drawMap(map, strength)));
}

function drawMap({ walker, w0, w1, steps, stopped, place, arrived, median_steps, median_looks }, strength) {
  const n = w0.length, name = nameOf(walker, state.walkers), at = (i, j) => (i < n && j < n ? place[i * n + j] : null);
  const tiles = [], borders = [];
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const k = i * n + j, here = place[k], y = n - 1 - i;
      const text = here === null ? MISSED[stopped[k]] : `arrives after ${steps[k]} steps`;
      tiles.push(drawing("rect", {
        x: j, y, width: 1.02, height: 1.02, ...(here === null ? { class: "missed" } : { style: `fill:color-mix(in oklab, var(${walker.color}) ${strength(steps[k])}%, var(--panel))` }),
        onclick: () => { setStart([w0[j], w1[i]]); refresh(runAll); },
      }, drawing("title", {}, `From ${short(w0[j], 3)}, ${short(w1[i], 3)}: ${text}`)));
      const differs = (other) => here !== null && other !== null && other !== here;
      if (differs(at(i, j + 1))) borders.push(`M${j + 1} ${y}v1`);
      if (differs(at(i + 1, j))) borders.push(`M${j} ${y}h1`);
    }
  }
  const part = (axis, w) => ((w - axis[0]) / (axis.at(-1) - axis[0])) * (n - 1) + 0.5;
  const missed = Object.entries(MISSED).map(([end, text]) => [stopped.filter((s) => s === end).length, text]).filter(([count]) => count);
  return element("section", { class: "map", style: `--run:var(${walker.color})` },
    drawing("svg", { viewBox: `0 0 ${n} ${n}`, role: "img", "aria-label": `${name}: starts that arrive, over w0 and w1` }, ...tiles,
      drawing("path", { d: borders.join("") }),
      drawing("circle", { class: "here", cx: part(w0, state.start[0]), cy: n - part(w1, state.start[1]), r: 0.42, "pointer-events": "none" })),
    element("div", {},
      element("div", { class: "top" }, element("i", { class: "dot" }), name),
      element("div", { class: "value" }, `${Math.round(100 * arrived)} % `, element("small", {}, "arrive")),
      ...(median_steps === null ? [] : [
        element("p", {}, `${short(median_steps, 3)} steps`),
        element("p", {}, `${short(median_looks, 3)} looks`),
      ]),
      ...missed.map(([count, text]) => element("p", {}, `${count} ${text}`))));
}

// ---- Models without a surface

const other = () => state.catalog.tunables.find((t) => t.name === $("other").value);

async function searchSettings(current) {
  $("search").disabled = true;
  try {
    const body = { model: $("other").value, data_id: state.data.id }, result = await post("search_hyperparameter", body);
    if (!current()) return;
    state.search = { ...body, result, chosen: result.simplest };
    showSearch();
  } finally {
    $("search").disabled = false;
  }
}

function showSearch() {
  const { search, data } = state, { description, setting } = other();
  const valid = search?.data_id === data.id && search.model === $("other").value;
  $("others-note").textContent = description;
  for (const id of ["errors", "other-fit"]) if (!valid) $(id).replaceChildren();
  if (!valid) return;
  const { values, error_seen, error_unseen, standard_error, best, simplest, x, curves } = search.result, at = search.chosen;
  const classes = data.task === "classification", name = classes ? "Share of wrong answers" : "Mean squared error";
  $("others-note").textContent = `${setting}: ${values[best]} is best on unseen rows, ${best === simplest ? "and no simpler setting is as good" : `but ${values[simplest]} is simpler and as good, as far as this data can tell`}.`;
  const draw = (list) => values.map((value, i) => [value, list[i]]);
  plot($("errors"), {
    x: { title: setting, log: values.at(-1) > 20 }, y: { title: `${name}: filled unseen rows, hollow seen ones` },
    bars: values.map((value, i) => [value, error_unseen[i] - standard_error[i], error_unseen[i] + standard_error[i]]),
    lines: [{ color: "var(--soft)", faded: true, points: draw(error_seen) }, { color: "var(--run-1)", points: draw(error_unseen) }],
    dots: [
      { color: "var(--soft)", radius: 3, points: draw(error_seen).map(([a, b]) => [a, b, `${setting} ${a}: ${short(b, 3)} on seen rows`, true]) },
      {
        color: "var(--run-1)", radius: 4.5,
        points: draw(error_unseen).map(([a, b], i) => [a, b, `${setting} ${a}: ${short(b, 3)} ± ${short(standard_error[i], 2)} on unseen rows`]),
        onpick: (value) => { search.chosen = values.indexOf(value); showSearch(); },
      },
    ],
    cursor: values[at],
  });
  const points = state.points.x.map((value, i) => [value, state.points.y[i]]);
  const heights = [...points.map((p) => p[1]), ...curves[at]], low = Math.min(...heights), high = Math.max(...heights), room = (high - low) * 0.06 || 1;
  plot($("other-fit"), {
    x: { title: "Feature x" }, y: { title: `${classes ? "Class, chance" : "Target y"} with ${setting.toLowerCase()} ${values[at]}`, range: [low - room, high + room] },
    dots: [{ points, color: "var(--soft)", radius: 1.8, opacity: 0.55 }],
    lines: [{ color: "var(--run-1)", points: x.map((value, i) => [value, curves[at][i]]) }],
  });
}

// ---- Files

function readTable(name, content) {
  const first = content.replace(/^\ufeff/, "").trimStart().split(/\r?\n/, 1)[0];
  const separator = [";", "\t", ","].reduce((a, b) => (first.split(b).length > first.split(a).length ? b : a));
  const cells = first.split(separator).map((cell) => cell.trim().replace(/^"|"$/g, ""));
  const named = cells.some((cell) => cell && Number.isNaN(Number(cell.replace(",", "."))));
  state.table = { name, content };
  // Begin with the first two columns that hold numbers.
  const second = (content.split(/\r?\n/).slice(1).find((line) => line.trim()) ?? "").split(separator);
  const numbers = second.flatMap((cell, i) => (cell.trim() && !Number.isNaN(Number(cell.replace(",", "."))) ? [i] : []));
  const [x = 0, y = 1] = numbers;
  $("columns").hidden = !named;
  for (const [id, position] of [["x-column", x], ["y-column", y]]) {
    $(id).replaceChildren(...(named ? cells.map((cell, i) => element("option", { value: cell, selected: i === position }, cell)) : []));
  }
  $("file-note").textContent = name;
}

function saveSteps() {
  const names = state.runs.map((run) => nameOf(run.walker)), columns = ["w0", "w1", "cost", "excess_cost", "gradient_norm", "slope0", "slope1", "turn"];
  const quote = (text) => `"${text.replaceAll('"', '""')}"`;
  const lines = [["step", ...names.flatMap((name) => columns.map((c) => quote(`${name} ${c}`)))].join(",")];
  for (let k = 0; k <= lastStep(); k++) lines.push([k, ...state.runs.flatMap((run) => columns.map((c) => run[c][k] ?? ""))].join(","));
  const url = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }));
  element("a", { href: url, download: "ml-vissim-steps.csv" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---- The address holds the settings, so a reload or a shared link shows the same picture.

const FIELDS = ["pattern", "samples", "noise", "outliers", "seed", "max-steps"];

function remember() {
  // Any change of the settings makes them something else than the example.
  if (state.example && (source() !== "generate" || state.example !== settingsKey())) showExample(null);
  if (source() !== "generate") return history.replaceState(null, "", location.pathname);
  history.replaceState(null, "", `#${encodeURIComponent(settingsKey())}`);
}

function settingsKey() {
  return JSON.stringify({
    fields: Object.fromEntries(FIELDS.map((id) => [id, $(id).value])), model: state.model.name, start: state.start,
    walkers: state.walkers.map(({ color, algorithm: name, settings, touched }) => ({ color, algorithm: name, settings, touched })),
  });
}

function recall() {
  try {
    apply(JSON.parse(decodeURIComponent(location.hash.slice(1))));
  } catch {
    // An address from elsewhere, or none. The defaults are fine.
  }
}

function apply(kept) {
  const known = (list, name) => list.find((item) => item.name === name);
  state.model = known(state.catalog.models, kept.model) ?? null;
  for (const id of FIELDS) {
    const before = $(id).value;
    if (typeof kept.fields[id] === "string") $(id).value = kept.fields[id];
    if (!$(id).checkValidity()) $(id).value = before;
  }
  if (kept.start?.length === 2 && kept.start.every(Number.isFinite)) setStart(kept.start);
  state.walkers = kept.walkers.slice(0, 3).filter((w) => known(state.catalog.algorithms, w.algorithm) && COLORS.includes(w.color)).map((w) => {
    const walker = { id: nextId++, color: w.color };
    setAlgorithm(walker, w.algorithm);
    for (const key of Object.keys(walker.settings)) if (Number.isFinite(w.settings?.[key])) walker.settings[key] = w.settings[key];
    return Object.assign(walker, { touched: w.touched === true });
  });
}

// ---- Examples

async function openExample(current) {
  const example = EXAMPLES[$("example").value];
  play(false);
  document.querySelector("[name=source][value=generate]").checked = true;
  showSource();
  apply(example.kept);
  $("model").value = state.model.name;
  state.moved = false;
  await makeData(current);
  if (!current()) return;
  state.example = settingsKey();
  showExample(example);
  play(true);
}

function showExample(example) {
  if (!example) {
    state.example = null;
    $("example").value = "";
  }
  $("example-text").textContent = example?.text ?? "";
}

// ---- Controls

const source = () => document.querySelector("[name=source]:checked").value;

function showSource() {
  $("generate").hidden = source() !== "generate";
  $("import").hidden = source() !== "import";
}

function connect() {
  $("example").append(...EXAMPLES.map(({ label }, i) => element("option", { value: i }, label)));
  $("example").addEventListener("change", () => refresh(openExample));
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  for (const id of ["pattern", "samples", "noise", "outliers", "seed"]) $(id).addEventListener("change", () => refresh(makeData));
  for (const id of ["x-column", "y-column", "standardize"]) $(id).addEventListener("change", () => { state.moved = true; refresh(makeData); });
  for (const radio of document.getElementsByName("source")) {
    radio.addEventListener("change", () => {
      showSource();
      state.moved = true;
      refresh(makeData);
    });
  }
  $("file").addEventListener("change", async (event) => {
    const [file] = event.target.files;
    event.target.value = "";
    if (!file) return;
    if (file.size > 9e6) return say("This file is larger than 9 MB.", true);
    readTable(file.name, await file.text());
    state.moved = true;
    refresh(makeData);
  });
  $("model").addEventListener("change", (event) => {
    state.model = state.catalog.models.find((m) => m.name === event.target.value);
    state.moved = true;
    refresh(state.data ? loadSurface : makeData);
  });
  $("add").addEventListener("click", () => {
    const unused = ["Momentum", "Adam", "Newton", "GradientDescent"].find((name) => !state.walkers.some((w) => w.algorithm === name));
    addWalker(unused);
    showWalkers();
    refresh(runAll);
  });
  for (const id of ["start0", "start1"]) {
    $(id).addEventListener("change", () => {
      const w = [$("start0").valueAsNumber, $("start1").valueAsNumber];
      if (!w.every(Number.isFinite)) return say("The start needs two numbers.", true);
      state.start = w;
      refresh(runAll);
    });
  }
  $("random").addEventListener("click", randomStart);
  $("max-steps").addEventListener("change", () => refresh(runAll));

  for (const radio of document.getElementsByName("view")) radio.addEventListener("change", () => scene.setView(radio.value));
  for (const radio of document.getElementsByName("height")) {
    radio.addEventListener("change", () => { state.heightChosen = radio.value; scene.setHeight(radio.value === "log"); showScale(); });
  }
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => { play(false); setTime(0); });
  $("back").addEventListener("click", () => jump(-1));
  $("step").addEventListener("click", () => jump(1));
  $("time").addEventListener("input", (event) => { play(false); setTime(event.target.valueAsNumber); });

  const tabs = [...document.querySelectorAll("[role=tab]")];
  const open = (tab) => {
    for (const other of tabs) {
      other.setAttribute("aria-selected", other === tab);
      other.tabIndex = other === tab ? 0 : -1;
      $(other.getAttribute("aria-controls")).hidden = other !== tab;
    }
    redraw();
  };
  tabs.forEach((tab, i) => {
    tab.tabIndex = i ? -1 : 0;
    tab.addEventListener("click", () => open(tab));
    tab.addEventListener("keydown", (event) => {
      const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (!move) return;
      event.stopPropagation();
      const next = tabs[(i + move + tabs.length) % tabs.length];
      open(next);
      next.focus();
    });
  });
  $("try").addEventListener("click", () => refresh(tryRates));
  $("search").addEventListener("click", () => refresh(searchSettings));
  $("other").addEventListener("change", showSearch);
  $("walk-all").addEventListener("click", () => refresh(walkAll));
  $("save").addEventListener("click", saveSteps);

  document.addEventListener("keydown", (event) => {
    if (event.target.closest("input, select, button") || event.metaKey || event.ctrlKey || event.altKey) return;
    const action = { " ": () => play(!state.playing), ArrowRight: () => jump(1), ArrowLeft: () => jump(-1), r: () => { play(false); setTime(0); } }[event.key];
    if (!action || !state.runs.length) return;
    event.preventDefault();
    action();
  });
  const watcher = new ResizeObserver(redraw);
  for (const id of ["record", "fit"]) watcher.observe($(id));
}

function redraw() {
  if (!state.runs.length) return;
  showStep(state.shown.step);
  if (!$("panel-rates").hidden) showRates();
  if (!$("panel-starts").hidden) showMaps();
  if (!$("panel-others").hidden) showSearch();
}

async function begin(current) {
  state.catalog = await get("catalog");
  $("pattern").replaceChildren(...state.catalog.patterns.map((p) => element("option", { value: p.name }, p.label)));
  $("model").replaceChildren(...state.catalog.models.map((m) => element("option", { value: m.name }, m.label)));
  $("other").replaceChildren(...state.catalog.tunables.map((t) => element("option", { value: t.name }, t.label)));
  $("pattern").value = "curve";
  state.model = state.catalog.models.find((m) => m.name === "curve_regression");
  addWalker("GradientDescent");
  addWalker("Momentum");
  if (location.hash.length > 1) recall();
  $("model").value = state.model?.name;
  connect();
  await makeData(current);
}

refresh(begin);
