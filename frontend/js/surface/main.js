// Connects the settings, the backend and the pictures.
import { ApiError, get, post } from "../core/api.js";
import { showChecked } from "../core/checked.js";
import { addGrounds, readsBatches } from "./batch.js";
import { searchSettings, showMaps, showRates, showSearch, tryRates, walkAll, walkFrom } from "./compare.js";
import { EXAMPLES } from "./examples.js";
import { readTable, saveSteps } from "./files.js";
import { filmButton } from "../core/film.js";
import { drawing, element, printed, short } from "../core/format.js";
import { unpack } from "../core/neurons.js";
import { connectOwn, defineOwn, isOwn, readOwn, showOwn } from "./own.js";
import { showCompany } from "../core/company.js";
import { connectTabs, connectKeys, clock, say as tell } from "../core/page.js";
import { showPages } from "../core/pages.js";
import { connectLog } from "./log.js";
import { leadBy, showFacts, showStep } from "./readings.js";
import { ruleOf } from "./rule.js";
import { Scene } from "./scene.js";
import { choice, configured, fits as fitting, keptSettings, kind, menuOf, readSettings, showSettings, wanted } from "./settings.js";
import { fill } from "../core/slider.js";
import { $, COLORS, algorithm, chosen, hasRate, lastStep, nameOf, state } from "./state.js";
import { showSlices } from "./slices.js";
import { paintCourse, showMoments } from "../core/course.js";
import { connectPast } from "../core/past.js";
import { connectTime } from "../core/travel.js";
import { cssLight, wavelengthAt } from "../core/spectrum.js";
import { offerTour } from "../core/tour.js";
import { onTheme } from "../core/theme.js";
import { saveNotebook, showWorked, tellWorked } from "./worked.js";

let nextId = 1, past;

const scene = new Scene($("surface"), $("labels"), { onpick: (w) => startAt(w), notes: true });

// ---- Talking to the backend. A newer request makes an older one worthless.

let latest = 0;
async function refresh(work, again = true) {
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
    // The backend keeps data only in memory. After a restart it has to get it again.
    if (current() && error.status === 404 && again) return refresh(makeData, false);
    if (current()) say(error.message, true);
  } finally {
    if (current()) document.body.removeAttribute("aria-busy");
  }
}

const say = (text, bad = false) => tell(text, bad, bad ? 9000 : 4000);

// ---- Data

async function makeData(current) {
  let data;
  if (source() === "generate") {
    const fields = [...(ownData() ? ["data-formula"] : []), "samples", "noise", "outliers", "seed"].map($);
    if (!fields.every((field) => field.reportValidity())) return;
    const [samples, noise, outliers, seed] = fields.slice(-4).map((field) => field.valueAsNumber);
    data = await post("generate_data", { pattern: $("pattern").value, formula: $("data-formula").value, samples, noise, outliers: outliers / 100, seed });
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
    if (option.value === "own") continue;
    const model = state.catalog.models.find((m) => m.name === option.value);
    option.disabled = !fits(model);
    option.textContent = model.label + (fits(model) ? "" : model.task === "classification" ? " (needs two classes)" : " (needs numbers to predict)");
  }
  if (isOwn()) return;
  if (!state.model || !fits(state.model)) {
    const changed = state.model;
    state.model = state.catalog.models.find(fits);
    $("model").value = state.model.kind;
    showSettings(settingChanged);
    if (changed) say(`${changed.label} cannot be trained on this data. Changed to ${state.model.label.toLowerCase()}.`);
  }
}

/** `steady`: the surface is changing under a slider, so its kind of height stays as it is. */
async function loadSurface(current, steady = false) {
  const { model, own } = isOwn() ? await defineOwn() : { model: await configured(), own: state.own };
  if (!current()) return;
  const names = { model: model.name, data_id: state.data.id };
  const [grid, facts, points] = await Promise.all([
    get("cost_grid", { ...names, resolution: 110 }), get("analyze", names), get("data", { data_id: names.data_id }),
  ]);
  if (!current()) return;
  Object.assign(state, { model, own, draft: null, grid, facts, points });
  showOwn();
  // An own function is explained in its form.
  $("formula").textContent = isOwn() ? "" : printed([model.formula, model.cost_formula].filter(Boolean).join("\n"));
  // In a deep landscape almost everything is low. Compressed heights keep its valleys visible.
  const costs = grid.cost.flat().sort((a, b) => a - b), middle = costs[costs.length >> 1];
  const log = state.heightChosen ?? (steady ? heightNow() : middle - costs[0] < 0.12 * (costs.at(-1) - costs[0]) ? "log" : "linear");
  document.querySelector(`[name=height][value=${log}]`).checked = true;
  scene.setSurface(grid, facts.minimum, facts.uncertainty?.ring ?? null, log === "log");
  showStart();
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
  showScale();
  await runAll(current);
}

async function runAll(current) {
  const steps = $("max-steps");
  if (!steps.reportValidity() || !state.grid) return;
  const made = chosen(), { model } = state;
  const runs = await Promise.all(state.walkers.map(async (walker) => ({
    walker: { ...walker, settings: { ...walker.settings } }, made, model,
    ...await post("run_simulation", {
      ...made, algorithm: walker.algorithm, hyperparameters: walker.settings, start: state.start, max_steps: steps.valueAsNumber,
    }),
  })));
  if (!current()) return;
  leaveSwarm();
  state.runs = runs;
  for (const run of runs) if (readsBatches(run.walker)) addGrounds(run, () => { scene.setTime(state.time); redraw(); }, (error) => say(error.message, true));
  state.predictions = new Map();
  const last = Math.max(...runs.map((run) => run.steps));
  $("time").max = last;
  scene.setRuns(runs.map((run) => ({ ...run, color: run.walker.color })));
  showCourse();
  showMembers();
  showBowlButton();
  showBatchButton();
  $("rates-for").replaceChildren(...state.walkers.filter(hasRate).map((w) => element("option", { value: w.id }, algorithm(w).label)));
  $("try").disabled = !$("rates-for").options.length;
  setTime(last);
  if (!$("panel-starts").hidden) showMaps(startAt);
  if (!$("panel-others").hidden) showSearch();
}

/** Redraw while a slider moves: always the newest value, but never two requests at a time. */
const wholeSurface = (current) => loadSurface(current, true);
let following = false, newer = null;
async function follow(work = wholeSurface) {
  // A new surface also brings new walks, but new walks bring no surface.
  if (newer !== wholeSurface) newer = work === runAll ? runAll : wholeSurface;
  if (following) return;
  following = true;
  try {
    while (newer) {
      const next = newer;
      newer = null;
      await refresh(next);
    }
  } finally {
    following = false;
  }
}

const settingChanged = (live) => (live ? follow() : refresh(wholeSurface));

const heightNow = () => document.querySelector("[name=height]:checked").value;

// ---- Algorithms

function setAlgorithm(walker, name) {
  walker.algorithm = name;
  walker.touched = false;
  if (name === "OwnRule") {
    const [{ rule, parameters }] = state.catalog.rules;
    walker.settings = { rule, ...parameters, ...(state.facts && { rate: state.facts.learning_rate.suggested }) };
    return;
  }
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
    const menu = element("select", {
      "aria-label": "Algorithm",
      onchange: (event) => { setAlgorithm(walker, event.target.value); showWalkers(); refresh(runAll); },
    }, ...menuOf(state.catalog.algorithms.filter((a) => names.includes(a.name)), walker.algorithm));
    const own = kind.name === "OwnRule";
    const list = own ? Object.keys(walker.settings).filter((name) => name !== "rule").map((name) => ({ name, label: name, low: -1e6, high: 1e6 })) : wanted(kind.hyperparameters, (name) => walker.settings[name]);
    const settings = list.map((h) => (h.options ? choice(h, walker.settings[h.name], (value) => {
      Object.assign(walker, { touched: true, settings: { ...walker.settings, [h.name]: value } });
      showWalkers();
      refresh(runAll);
    }) : element("label", { class: "row", "data-name": h.name }, h.label, element("input", {
      type: "number", min: h.low, max: h.high, step: h.whole ? 1 : "any", value: walker.settings[h.name], required: true,
      onchange: (event) => {
        if (!event.target.reportValidity()) return;
        walker.settings[h.name] = event.target.valueAsNumber;
        walker.touched = true;
        refresh(runAll);
      },
    }))));
    const remove = element("button", {
      type: "button", class: "remove", "aria-label": `Remove ${kind.label}`, title: "Remove", onclick: () => leave(walker),
    }, drawing("svg", { viewBox: "0 0 24 24" }, drawing("path", { d: "M5 5l14 14M19 5 5 19" })));
    return element("div", { class: "walker", "data-of-kind": kind.name, style: `--run:var(${walker.color})` },
      element("div", { class: "top" }, element("i", { class: "dot" }), menu, ...(state.walkers.length > 1 ? [remove] : [])),
      element("p", { class: "hint" }, kind.description), own ? ruleOf(walker, changeRule) : element("p", { class: "hint formula" }, printed(kind.formula)), ...settings);
  }));
  $("add").hidden = state.walkers.length >= COLORS.length;
  showChecked(...state.walkers.map((walker) => ({ name: algorithm(walker).label, subject: `algorithm ${walker.algorithm}` })));
  showMembers();
}

function join(name) {
  addWalker(name);
  showWalkers();
  refresh(runAll);
}

function leave(walker) {
  state.walkers = state.walkers.filter((w) => w !== walker);
  showWalkers();
  refresh(runAll);
}

/** The same algorithms once more, in the picture itself. */
function showMembers() {
  const { walkers, model, catalog } = state, full = walkers.length >= COLORS.length;
  showCompany({
    members: state.swarm ? [] : walkers.map((walker) => ({ name: nameOf(walker, walkers), color: walker.color, leave: walkers.length > 1 ? () => leave(walker) : null })),
    what: "Add an algorithm", menu: full || state.swarm ? null : menuOf(catalog.algorithms.filter((a) => model.algorithms.includes(a.name))), join,
  });
}

/** Use another rule for a walker. Its parameters are whatever names stand in it. */
const changeRule = (walker, rule, values) => refresh(async (current) => {
  const { parameters } = await post("read_rule", { rule });
  if (!current()) return;
  const known = { ...walker.settings, ...values };
  walker.settings = { rule, ...Object.fromEntries(parameters.map((name) => [name, known[name] ?? 0.1])) };
  walker.touched = true;
  showWalkers();
  await runAll(current);
});

// ---- Start

function setStart(w) {
  // The digits shown are the digits used.
  state.start = w.map((value) => Number(value.toPrecision(4)));
  [$("start0").value, $("start1").value] = state.start;
  showStart();
}

/** Put the two handles where the start is, on the range that is shown. */
function showStart() {
  if (!state.grid || !state.start) return;
  [state.grid.w0, state.grid.w1].forEach((axis, i) => {
    const handle = $(`slide${i}`);
    if (handle !== document.activeElement || !following) handle.value = (state.start[i] - axis[0]) / (axis.at(-1) - axis[0]);
    fill(handle);
  });
}

function slideStart() {
  const w = [state.grid.w0, state.grid.w1].map((axis, i) => axis[0] + $(`slide${i}`).valueAsNumber * (axis.at(-1) - axis[0]));
  state.start = w.map((value) => Number(value.toPrecision(4)));
  [$("start0").value, $("start1").value] = state.start;
  for (const i of [0, 1]) fill($(`slide${i}`));
  follow(runAll);
}

function randomStart() {
  if (!state.grid) return;
  const between = (axis) => axis[0] + (0.08 + 0.84 * Math.random()) * (axis.at(-1) - axis[0]);
  setStart([between(state.grid.w0), between(state.grid.w1)]);
  refresh(runAll);
}

// ---- Time

function setTime(time) {
  if (!state.runs.length) return;
  state.time = Math.min(Math.max(time, 0), lastStep());
  const step = Math.floor(state.time);
  // While it plays, the handle and the balls glide. All numbers still go from step to step.
  $("time").step = state.playing ? "any" : 1;
  $("time").value = state.playing ? state.time : step;
  fill($("time"));
  $("now").textContent = `${step} of ${lastStep()}`;
  // Standing still, the balls glide to their step. They follow the clock while it runs.
  scene.setTime(state.time, !state.playing);
  if (step !== state.shown?.step || state.runs !== state.shown.runs) {
    state.shown = { step, runs: state.runs };
    showStep(step);
    drawSlices();
    drawWorked();
    showCrowd(step);
  }
}

const moving = clock((passed) => {
  setTime(state.time + (passed / 1000) * Number($("speed").value));
  if (state.time >= lastStep()) play(false);
  return state.playing;
});
function play(on) {
  state.playing = on;
  if (!on) {
    moving(false);
    return setTime(Math.floor(state.time));
  }
  if (state.time >= lastStep()) setTime(0);
  moving(true);
}

function jump(change) {
  play(false);
  // Numbers that stand at the present step go with the ball.
  const at = Math.floor(state.time), open = scene.note.shown, along = open && open.k === Math.min(at, state.runs[open.i].steps);
  setTime(at + change);
  if (along) scene.openStep(open.i, Math.min(Math.floor(state.time), state.runs[open.i].steps));
}

leadBy({ state, play, setFrame: setTime, now: () => [state.time], run: () => state.runs });

/** From the table: the picture shows this step, with its numbers at the ball. */
function goToStep(step, i) {
  play(false);
  setTime(step);
  scene.openStep(i, step);
}

// ---- The swarm: one algorithm from many starts at once

const SIDE = 16;
const VALLEYS = ["--way-1", "--way-2", "--way-3", "--way-4", "--way-5", "--way-6"];

async function startSwarm(current, which = 0) {
  play(false);
  const result = await post("try_starts", { ...walkFrom(state.walkers[which]), side: SIDE, paths: true });
  if (!current()) return;
  state.swarm = { ...result, which, name: nameOf(state.walkers[which], state.walkers) };
  const colors = result.valley.map((valley) => (valley === null ? "--soft" : VALLEYS[valley % VALLEYS.length]));
  scene.setSwarm({ places: new Float32Array(unpack(result.paths).buffer), steps: result.steps }, colors);
  $("swarm").setAttribute("aria-pressed", "true");
  showMembers();
  showBowlButton();
  showBatchButton();
  $("swarm-for").hidden = state.walkers.length < 2;
  $("swarm-for").replaceChildren(...state.walkers.map((walker, k) => element("label", {},
    element("input", { type: "radio", name: "swarm-for", checked: k === which, onchange: () => refresh((now) => startSwarm(now, k)) }), element("span", {}, nameOf(walker, state.walkers)))));
  $("time").max = Math.max(...result.steps);
  showCourse();
  state.shown = null;
  setTime(0);
}

/** The bowl whose bottom the next step goes to. At the end of a walk there is none, so it begins again. */
function setBowls(on) {
  scene.setBowls(on);
  $("bowl").setAttribute("aria-pressed", on);
  if (on && state.time >= lastStep()) setTime(0);
}

const BOWL = $("bowl").title;
function showBowlButton() {
  const some = !state.swarm && state.runs.some(({ bowl }) => bowl.some(Boolean));
  Object.assign($("bowl"), { disabled: !some, title: some ? BOWL : state.swarm ? "Not available with 256 starts." : "These algorithms do not minimize a quadratic model. Gradient descent, RMSProp and Newton's method do." });
}

/** The ground that the rows of the next step show. */
function setBatches(on) {
  state.batches = on;
  $("batch").setAttribute("aria-pressed", on);
  if (on && state.time >= lastStep()) setTime(0);
  scene.setGrounds(on);
  redraw();
}

function showBatchButton() {
  $("batch").hidden = !!state.swarm || document.querySelector("[name=view]:checked").value === "2d" || !state.runs.some((run) => run.ground);
}

function leaveSwarm() {
  if (!state.swarm) return;
  state.swarm = state.shown = null;
  scene.setSwarm(null);
  $("swarm").setAttribute("aria-pressed", "false");
  showCourse();
  showMembers();
  showBowlButton();
  showBatchButton();
  $("crowd").hidden = $("swarm-for").hidden = true;
}

/** The player shows the run as its spectrum: a strip for every optimizer, each step in the colour of its cost on the surface. */
function showCourse() {
  const last = Math.max(lastStep(), 1), on = $("depth").checked && !state.swarm;
  paintCourse($("time"), on ? state.runs.map((run) => (part) => scene.toneOf(run.cost[Math.min(Math.round(part * last), run.steps)])) : [],
    { what: "Colour of the bar: the cost at every step, as on the surface." });
  const walkers = state.runs.map((run) => run.walker);
  showMoments($("time"), state.swarm ? [] : state.runs.map((run) => run.cost), { names: walkers.map((walker) => (walkers.length > 1 ? `cost of ${nameOf(walker, walkers)}` : "cost")), places: last + 1 });
}

/** How many have come to rest in every valley, and how many have not: [{ color, text }]. */
function crowdAt(step) {
  const { valley, valleys, steps } = state.swarm, resting = valley.map((k, i) => k !== null && steps[i] <= step);
  const lines = valleys.map(({ w, lowest }, k) => ({
    color: VALLEYS[k % VALLEYS.length], text: `${resting.filter((rests, i) => rests && valley[i] === k).length} at ${w.map((x) => short(x, 2)).join(", ")}${lowest ? ", global minimum" : ""}`,
  }));
  const others = resting.filter((rests) => !rests).length;
  return others ? [...lines, { color: "--soft", text: `${others} ${step < lastStep() ? "still moving" : "did not converge"}` }] : lines;
}

function showCrowd(step) {
  $("crowd").hidden = !state.swarm;
  if (!state.swarm) return;
  $("crowd").replaceChildren(element("strong", {}, `${state.swarm.steps.length} × ${state.swarm.name}`),
    ...crowdAt(step).map(({ color, text }) => {
      const [many, ...where] = text.split(" ");
      return element("span", { style: `--run:var(${color})` }, element("i", { class: "dot" }), element("b", {}, many, element("em", {}, ` ${where.join(" ")}`)));
    }));
}

/** Play the walk once for a video. With a pause, the film is over as well. */
function walkFilm() {
  if (!state.runs.length) return null;
  play(false);
  setTime(0);
  const words = () => state.swarm ? [{ color: "--ink", text: `${state.swarm.steps.length} × ${state.swarm.name}, step ${Math.floor(state.time)}` }, ...crowdAt(Math.floor(state.time))] : state.runs.map((run) => {
    const step = Math.min(Math.floor(state.time), run.cost.length - 1);
    return { color: run.walker.color, text: `${nameOf(run.walker)}, step ${step}: cost ${short(run.cost[step], 4)}` };
  });
  return { scene, words, play: () => play(true), over: () => !state.playing };
}

// ---- What a click in the comparisons does

const startAt = (w) => { setStart(w); refresh(runAll); };
const rateChanged = () => { showWalkers(); refresh(runAll); };

function showScale() {
  [0, 0.5, 1].forEach((part, i) => { $("depth-scale").children[i + 1].textContent = `${short(scene.costAt(1 - part), 3)} · ${Math.round(wavelengthAt(scene.toneAt(1 - part)))} nm`; });
  $("depth-scale").querySelector("b").style.background = `linear-gradient(to top, ${Array.from({ length: 65 }, (_, k) => cssLight(scene.toneAt(k / 64))).join(", ")})`;
  $("scale").textContent = `Cost axis: ${short(scene.costAt(0), 3)} to ${short(scene.costAt(1), 3)}${scene.log ? `, logarithmic, midpoint ${short(scene.costAt(0.5), 3)}` : ""}`;
  showCourse();
}

// ---- The address holds the settings, so a reload or a shared link shows the same picture.

const FIELDS = ["pattern", "data-formula", "samples", "noise", "outliers", "seed", "max-steps"];

function remember() {
  // Any change of the settings makes them something else than the example.
  if (state.example && (source() !== "generate" || state.example !== settingsKey())) showExample(null);
  const own = source() !== "generate";
  if (state.runs.length) past.note({ ...JSON.parse(settingsKey()), ...(own && { columns: [$("x-column").value, $("y-column").value, $("standardize").checked] }) },
    { end: `cost ${state.runs.map((run) => short(run.cost.at(-1), 3)).join(", ")}`, beside: own ? state.table : null });
  if (source() !== "generate") return history.replaceState(null, "", location.pathname);
  history.replaceState(null, "", `#${encodeURIComponent(settingsKey())}`);
}

function settingsKey() {
  return JSON.stringify({
    fields: Object.fromEntries(FIELDS.map((id) => [id, $(id).value])), model: isOwn() ? "own" : state.model.kind, own: isOwn() ? state.own : undefined, settings: isOwn() ? undefined : keptSettings(), start: state.start,
    walkers: state.walkers.map(({ color, algorithm: name, settings, touched }) => ({ color, algorithm: name, settings, touched })),
  });
}

/** An earlier run: its settings, and its table if it had one. */
function putBack({ columns, ...kept }, table) {
  play(false);
  if (table) {
    readTable(table.name, table.content);
    state.table = table;
    [$("x-column").value, $("y-column").value, $("standardize").checked] = columns;
  }
  document.querySelector(`[name=source][value=${table ? "import" : "generate"}]`).checked = true;
  showExample(null);
  apply(kept);
  state.moved = false;
  refresh(makeData);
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
  const own = kept.model === "own" ? readOwn(kept.own) : null;
  if (own) Object.assign(state, { own, draft: null });
  else state.model = known(state.catalog.models, kept.model) ?? null;
  $("model").value = own ? "own" : state.model?.name;
  state.settings = state.model && !own ? { [state.model.name]: readSettings(state.model, kept.settings) } : {};
  showSettings(settingChanged);
  for (const id of FIELDS) {
    const before = $(id).value;
    if (typeof kept.fields[id] === "string") $(id).value = kept.fields[id];
    if (!$(id).checkValidity()) $(id).value = before;
  }
  showSource();
  if (kept.start?.length === 2 && kept.start.every(Number.isFinite)) setStart(kept.start);
  // Links from before call the colours by another name.
  const colorOf = (w) => String(w.color).replace("--run-", "--way-");
  state.walkers = kept.walkers.slice(0, COLORS.length).filter((w) => known(state.catalog.algorithms, w.algorithm) && COLORS.includes(colorOf(w))).map((w) => {
    const walker = { id: nextId++, color: colorOf(w) };
    setAlgorithm(walker, w.algorithm);
    if (w.algorithm !== "OwnRule") for (const h of algorithm(walker).hyperparameters) if (fitting(h, w.settings?.[h.name])) walker.settings[h.name] = w.settings[h.name];
    if (w.algorithm === "OwnRule" && typeof w.settings?.rule === "string") {
      walker.settings = { rule: w.settings.rule, ...Object.fromEntries(Object.entries(w.settings).filter(([, value]) => Number.isFinite(value))) };
    }
    return Object.assign(walker, { touched: w.touched === true });
  });
}

/** What was changed about the algorithms, which stand in a list: one more, one less, or a setting of one of them. */
function wordsOf(changes) {
  const [[name, from, to] = []] = changes, label = (one) => state.catalog.algorithms.find((a) => a.name === one.algorithm).label;
  if (changes.length !== 1 || name !== "walkers") return null;
  const more = to.filter((one) => !from.some((other) => other.color === one.color)), less = from.filter((one) => !to.some((other) => other.color === one.color));
  if (more.length || less.length) return [...more.map((one) => `${label(one)} added`), ...less.map((one) => `${label(one)} removed`)].join(", ");
  return to.flatMap((one) => {
    const before = from.find((other) => other.color === one.color);
    if (before.algorithm !== one.algorithm) return [`${label(before)} → ${label(one)}`];
    return Object.keys(one.settings).filter((key) => before.settings[key] !== one.settings[key]).map((key) => {
      const said = (v) => (typeof v === "number" ? short(v) : v ?? "none"), setting = algorithm(one).hyperparameters.find((h) => h.name === key);
      return `${label(one)}, ${(setting?.label ?? key).toLowerCase()} ${said(before.settings[key])} → ${said(one.settings[key])}`;
    });
  }).slice(0, 2).join(", ") || null;
}

// ---- Examples

async function openExample(current) {
  const example = EXAMPLES[$("example").value];
  play(false);
  document.querySelector("[name=source][value=generate]").checked = true;
  showSource();
  apply(example.kept);
  state.moved = false;
  await makeData(current);
  if (!current()) return;
  state.example = settingsKey();
  showExample(example);
  setBowls(!!example.bowl);
  setBatches(!!example.batch);
  if (example.swarm) await startSwarm(current);
  // A bowl or a batch belongs to one step, so there it is for the reader to go on.
  else setTime(example.bowl || example.batch ? 0 : lastStep());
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

const ownData = () => $("pattern").value === "own";

function showSource() {
  $("generate").hidden = source() !== "generate";
  $("import").hidden = source() !== "import";
  $("data-formula-part").hidden = !ownData();
}

function connect() {
  $("example").append(...EXAMPLES.map(({ label }, i) => element("option", { value: i }, label)));
  $("example").addEventListener("change", () => refresh(openExample));
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  $("pattern").addEventListener("change", showSource);
  for (const id of ["pattern", "data-formula", "samples", "noise", "outliers", "seed"]) $(id).addEventListener("change", () => refresh(makeData));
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
  $("model").addEventListener("change", () => {
    if (!isOwn()) state.model = kind();
    showSettings(settingChanged);
    state.moved = true;
    refresh(state.data ? loadSurface : makeData);
  });
  connectOwn(async ({ live = false, moved = false, first }) => {
    state.moved ||= moved;
    if (live) return follow();
    await refresh(async (current) => {
      await first?.();
      if (current()) await loadSurface(current);
    });
  });
  $("add").addEventListener("click", () => {
    const unused = ["Momentum", "Adam", "Newton", "GradientDescent"].find((name) => !state.walkers.some((w) => w.algorithm === name));
    join(unused);
  });
  for (const id of ["start0", "start1"]) {
    $(id).addEventListener("change", () => {
      const w = [$("start0").valueAsNumber, $("start1").valueAsNumber];
      if (!w.every(Number.isFinite)) return say("The start needs two numbers.", true);
      state.start = w;
      refresh(runAll);
    });
  }
  for (const id of ["slide0", "slide1"]) $(id).addEventListener("input", slideStart);
  $("random").addEventListener("click", randomStart);
  $("max-steps").addEventListener("change", () => refresh(runAll));

  for (const radio of document.getElementsByName("view")) radio.addEventListener("change", () => { scene.setView(radio.value); for (const part of [$("look"), $("follow"), ...document.querySelectorAll("[data-place=w0], [data-place=w1]")]) part.hidden = radio.value === "2d"; showBatchButton(); });
  for (const radio of document.getElementsByName("look")) radio.addEventListener("change", () => scene.setLook(radio.value));
  for (const radio of document.getElementsByName("height")) {
    radio.addEventListener("change", () => { state.heightChosen = radio.value; scene.setHeight(radio.value === "log"); showScale(); });
  }
  const showDepth = () => { scene.setDepth($("depth").checked); $("depth-scale").hidden = !$("depth").checked; showCourse(); };
  $("depth").addEventListener("change", showDepth);
  for (const button of document.querySelectorAll("[data-place]")) button.addEventListener("click", () => { followBall(false); scene.cameras.visit(button.dataset.place); });
  $("follow").addEventListener("click", () => followBall($("follow").getAttribute("aria-pressed") !== "true"));
  filmButton($("film"), walkFilm, say);
  $("bowl").addEventListener("click", () => { play(false); setBowls($("bowl").getAttribute("aria-pressed") !== "true"); });
  $("batch").addEventListener("click", () => { play(false); setBatches(!state.batches); });
  $("swarm").addEventListener("click", () => {
    if (!state.runs.length) return;
    if (!state.swarm) return refresh((current) => startSwarm(current));
    play(false);
    leaveSwarm();
    $("time").max = Math.max(...state.runs.map((run) => run.steps));
    showCourse();
    setTime(lastStep());
  });
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => { play(false); setTime(0); });
  connectTime(jump, { rate: () => Number($("speed").value) });
  past = connectPast({ back: putBack, words: (changes) => wordsOf(changes) });
  connectLog(goToStep);
  $("time").addEventListener("input", (event) => { const step = Math.round(event.target.valueAsNumber); play(false); setTime(step); });

  onTheme(() => { scene.recolour(); showScale(); redraw(); });
  connectTabs(redraw);
  $("try").addEventListener("click", () => refresh(async (current) => { await tryRates(current); if (current()) showRates(rateChanged); }));
  $("search").addEventListener("click", () => refresh(searchSettings));
  $("other").addEventListener("change", showSearch);
  $("walk-all").addEventListener("click", () => refresh((current) => walkAll(current, () => showMaps(startAt))));
  for (const radio of document.querySelectorAll("[name=log], [name=cost-by]")) radio.addEventListener("change", redraw);
  $("save").addEventListener("click", saveSteps);
  $("notebook").addEventListener("click", () => refresh(async (current) => {
    await saveNotebook();
    if (current()) say("Saved. Open it in Jupyter, or in Google Colab with File, Upload notebook.");
  }));

  connectKeys({ " ": () => play(!state.playing), ArrowRight: () => jump(1), ArrowLeft: () => jump(-1), r: () => { play(false); setTime(0); }, 0: () => { followBall(false); scene.cameras.visit("whole"); }, f: () => $("follow").click() }, () => state.runs.length, (key, down) => scene.cameras.press(key, down));
  const watcher = new ResizeObserver(redraw);
  for (const id of ["record", "fit"]) watcher.observe($(id));
}

function drawSlices() {
  if (!$("panel-slices").hidden) showSlices(state.shown.step, drawSlices, (error) => say(error.message, true));
}

function drawWorked() {
  if ($("panel-worked").hidden) tellWorked(state.shown.step); else showWorked(state.shown.step);
}

function followBall(on) {
  $("follow").setAttribute("aria-pressed", on);
  scene.follow(on);
}

function redraw() {
  if (!state.runs.length) return;
  showStep(state.shown.step);
  drawSlices();
  drawWorked();
  if (!$("panel-rates").hidden) showRates(rateChanged);
  if (!$("panel-starts").hidden) showMaps(startAt);
  if (!$("panel-others").hidden) showSearch();
}

async function begin(current) {
  state.catalog = await get("catalog");
  $("pattern").replaceChildren(...state.catalog.patterns.map((p) => element("option", { value: p.name }, p.label)));
  $("model").replaceChildren(...state.catalog.models.map((m) => element("option", { value: m.name }, m.label)), element("option", { value: "own" }, "Custom function"));
  $("other").replaceChildren(...state.catalog.tunables.map((t) => element("option", { value: t.name }, t.label)));
  $("pattern").value = "curve";
  state.model = state.catalog.models.find((m) => m.name === "curve_regression");
  addWalker("GradientDescent");
  addWalker("Momentum");
  state.own = state.catalog.functions.find((f) => f.label === "Bowl with ripples");
  $("model").value = state.model.name;
  showSettings(settingChanged);
  if (location.hash.length > 1) recall();
  connect();
  await makeData(current);
}

const TOUR = [
  ["#stage", "The cost surface", "Every point is one setting of the parameters w₀ and w₁. Its height is the cost J, so a lower point is a better fit to the data. Drag to rotate."],
  ["#player", "The optimizers", "Each marker is the current iterate of one optimizer, and the line is its trajectory. The strips in the player show the cost of every step in the colours of the surface.", () => { play(false); setTime(0); play(true); }],
  ["#numbers .run", "Cost at this step", "The large number is the cost at the current step. The tab Formula shows how the step was computed."],
  ["#places", "Local model and 256 starts", "Local model draws the quadratic approximation that the next step minimizes. 256 starts runs the optimizer from initial points all over the surface."],
  ["#example", "Examples", "Each example has a short explanation of what to look for, such as a learning rate that is too high or a local minimum."],
  [".pages", "More simulations", "This menu lists all pages: neural networks, clustering, reinforcement learning, generative models and more."],
];

showPages();
// Who follows a link to certain settings wants to see those, and not a tour.
const shared = location.hash.length > 1;
refresh(begin).then(() => { if (state.runs.length) offerTour("two-numbers", TOUR, !shared); });
