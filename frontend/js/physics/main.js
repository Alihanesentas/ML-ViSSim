// The page on what equations add to a network: the same training with and without them, step by step.
import { ApiError, post } from "../core/api.js";
import { showChecked } from "../core/checked.js";
import { element, short } from "../core/format.js";
import { chartTime } from "../core/linked.js";
import { $, clock, connectKeys, connectTabs, floats, grouped, pause, say } from "../core/page.js";
import { showPages } from "../core/pages.js";
import { amount, fine, whole } from "../core/planform.js";
import { showCourse } from "../core/course.js";
import { connectPast } from "../core/past.js";
import { connectTime } from "../core/travel.js";
import { plot } from "../core/plot.js";
import { slider } from "../core/slider.js";
import { tell } from "../core/told.js";
import { offerTour } from "../core/tour.js";
import { onTheme } from "../core/theme.js";
import { drawMaps } from "../playground/map.js";
import { between } from "../playground/table.js";
import { EXAMPLES, USUAL } from "./examples.js";
import { AXES, REGIONS, drawGain, measure, stop } from "./gain.js";
import { SMALL, buildTerms, drawTerms, fillTerms } from "./loss.js";

const COLORS = { plain: "var(--run-2)", regular: "var(--run-5)", conditions: "var(--run-4)", physics: "var(--run-1)", only: "var(--run-3)", simple: "var(--soft)", solver: "var(--high)" };
const LABELS = { plain: "Measurements only", regular: "Measurements only, regularized", conditions: "With initial and boundary conditions", physics: "With the equations", only: "Equations only", simple: "No network: linear interpolation", solver: "No network: numerical solver" };
const SHORT = { plain: "Measurements only", regular: "regularized", conditions: "+ conditions", physics: "+ equations", only: "Equations only" };
const FIRST = ["plain", "physics"];
const LASTS = 6000; // milliseconds for a whole training on the screen

const state = { plan: null, reading: null, result: null, table: null, frame: 0, playing: false, shown: new Set(FIRST), levels: [], setUp: null };

// ---- Asking the backend. Every change begins a new turn, and answers to an older one are thrown away.

const clean = (object) => Object.fromEntries(Object.entries(object).filter(([, value]) => value !== null && value !== undefined && value !== ""));
function body() {
  const { text, world, columns, data, network, small, sought, terms, shown } = state.plan;
  const some = data.kind === "table" ? { kind: "table", content: state.table?.content, roles: data.roles, share: data.share } : { kind: "made", count: data.count, noise: data.noise, sensors: data.sensors };
  return {
    text, columns, network, small, sought, ...(shown ? { shown } : {}), ...(world.trim() && data.kind === "made" ? { world } : {}),
    data: clean({ ...some, seed: data.seed, until: data.until, gap: data.gap }),
    ...(terms ? { terms: terms.map(({ name, equation, weight, points }) => ({ name, equation, weight, points })) } : {}),
  };
}

let turn = 0, past;
/** `anew` makes the loss again from the text. Otherwise the terms stay as they are on the page. */
async function update({ anew = false, wait = 0, then } = {}) {
  const mine = ++turn;
  if (then) update.then = then;
  if (anew) update.anew = true;
  stop();
  document.body.setAttribute("aria-busy", "true");
  if (wait) await pause(wait);
  if (mine !== turn) return;
  try {
    if (update.anew || !state.plan.terms) {
      await setUp(mine);
      if (mine !== turn) return;
      update.anew = false;
    }
    const result = await post("compare_physics", body());
    if (mine !== turn) return;
    show(result);
    $("problem").textContent = "";
    say("");
  } catch (error) {
    if (mine !== turn) return;
    if (!(error instanceof ApiError)) throw error;
    $("problem").textContent = error.message;
    for (const id of ["stage", "facts"]) $(id).classList.add("old");
  }
  document.body.removeAttribute("aria-busy");
  remember();
  const { then: next } = update;
  update.then = null;
  if (state.result) next?.();
}

async function setUp(mine) {
  const { plan } = state, reading = await post("read_equations", { text: plan.text, columns: plan.columns });
  if (mine !== turn) return;
  state.reading = reading;
  plan.sought = Object.fromEntries(Object.entries(plan.sought).filter(([name]) => name in reading.numbers));
  if (plan.data.kind === "table") guessRoles();
  if (!reading.unknowns.includes(plan.shown)) plan.shown = "";
  showRoles();
  const own = (plan.terms ?? []).filter((term) => term.own);
  plan.terms = null;
  const made = await post("set_up_physics", body());
  if (mine !== turn) return;
  Object.assign(plan, { columns: made.columns, terms: [...made.terms, ...own.map((term) => ({ ...term }))] });
  state.setUp = made;
  showForm();
}

const changed = (more) => { play(false); return update({ wait: 350, ...more }); };

// ---- What came back

function show(result) {
  const size = result.axes.reduce((count, { values }) => count * values.length, 1);
  for (const method of result.methods) {
    const flat = floats(method.guess);
    method.guesses = result.frames.map((_, i) => flat.subarray(i * size, (i + 1) * size));
  }
  const names = [...state.plan.terms.map((term) => term.name), SMALL];
  state.plan.terms.forEach((term, k) => { term.kind = result.kinds[k]; });
  Object.assign(state, { result, names, levels: [] });
  const there = result.methods.map((one) => one.name);
  for (const name of [...state.shown]) if (!(name in LABELS)) state.shown.delete(name);
  if (!there.some((name) => state.shown.has(name))) for (const name of there) state.shown.add(name);
  $("whose").replaceChildren(...there.map((name) => element("option", { value: name, selected: name === ($("whose").value || "physics") }, LABELS[name])));
  if (!there.includes($("whose").value)) $("whose").value = there.at(-1);
  const { unknowns } = state.reading;
  $("shown").hidden = unknowns.length < 2;
  $("shown").replaceChildren(...unknowns.map((name) => element("option", { value: name, selected: name === result.shown }, `Show ${name}`)));
  for (const id of ["stage", "facts", "record"]) { $(id).inert = false; $(id).classList.remove("old"); }
  past.note(inShort(), { end: `mean error ${short(meanOf((result.methods.find(({ name }) => name === "physics") ?? result.methods.at(-1)).off.at(-1)), 3)}`, beside: state.plan.data.kind === "table" ? state.table : null });
  $("time").max = result.frames.length - 1;
  const wide = result.axes.length > 1;
  $("lines").toggleAttribute("hidden", wide);
  $("maps").hidden = !wide;
  build();
  showChosen();
  showAsk();
  $("gain-table").replaceChildren();
  $("gain-keys").replaceChildren();
  plot($("gain"), { x: { title: "" }, y: { title: "" } });
  setFrame(result.frames.length - 1);
  showRun();
}

const meanOf = (off) => { const there = off[kindOf(off)].filter((v) => v !== null); return there.reduce((sum, v) => sum + v, 0) / there.length; };

/** The bar has a strip for every method that is shown. */
function showRun() {
  const shown = state.result.methods.filter(({ name }) => state.shown.has(name));
  showCourse($("time"), shown.map(({ off }) => off.map(meanOf)), { what: `the mean error of ${shown.map(({ name }) => LABELS[name]).join(", below it ")}`,
    names: shown.map(({ name }) => `mean error of “${LABELS[name]}”`), steps: state.result.frames });
}

/** An earlier experiment: its equations are read first, and then its own terms and ranges take the place of the suggested ones. */
async function putBack(plan, table) {
  const mine = ++turn;
  play(false);
  stop();
  $("example").value = "";
  $("example-text").textContent = "";
  Object.assign(state, { plan: structuredClone(plan), table });
  document.body.setAttribute("aria-busy", "true");
  try {
    await setUp(mine);
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    return say(error.message);
  }
  if (mine !== turn) return;
  update.anew = false;
  state.plan = plan;
  showForm();
  showRoles();
  return update();
}

function build() {
  const { plan, result } = state;
  buildTerms({
    terms: plan.terms, small: plan.small, counts: Math.max(0, ...Object.values(result.seen).map((rows) => rows.value.length)),
    onweight: (k, value, live) => {
      if (k === null) plan.small = value; else plan.terms[k].weight = value;
      showTermNumbers(true);
      if (!live) update();
      else changed({ wait: 700 });
    },
    onedit: (k, change) => { Object.assign(plan.terms[k], change); if ("name" in change) { build(); state.names[k] = change.name; redraw(); remember(); } else update(); },
    onremove: (k) => { plan.terms.splice(k, 1); if (plan.terms.length) update(); else update({ anew: true }); },
  });
}

function showChosen() {
  $("chosen").replaceChildren(...state.result.methods.map(({ name }) => element("label", { style: `--run:${COLORS[name]}` },
    element("input", { type: "checkbox", checked: state.shown.has(name), value: name, "aria-label": LABELS[name], onchange: ({ target }) => { if (target.checked) state.shown.add(name); else state.shown.delete(name); redraw(); redrawGain(); showRun(); } }), element("span", { title: LABELS[name] }, element("i"), SHORT[name]))));
}

function setFrame(frame) {
  const { frames } = state.result;
  state.frame = Math.min(Math.max(frame, 0), frames.length - 1);
  $("time").value = Math.floor(state.frame);
  $("time").style.setProperty("--fill", `${(100 * Math.floor(state.frame)) / Math.max(frames.length - 1, 1)}%`);
  $("now").textContent = `Step ${grouped(frames[Math.floor(state.frame)])} of ${grouped(frames.at(-1))}`;
  redraw();
}

function redraw() {
  if (!state.result) return;
  const at = Math.floor(state.frame);
  drawPicture(at);
  showErrors(at);
  tell(whose().math[at], state.result.frames[at]);
  showTermNumbers(false);
  if (!$("panel-curves").hidden) drawCurves(at);
}

const chosen = () => state.result.methods.filter(({ name }) => state.shown.has(name));

function drawPicture(at) {
  const { result, plan } = state, { axes, truth, seen, held, split, shown } = result, rows = seen[shown];
  // Beyond the truth by more than its own height a wild guess would squeeze everything else.
  const known = [...(truth ?? []), ...(rows?.value ?? []), ...(held[shown]?.value ?? [])].filter((v) => v !== null), low = Math.min(...known), high = Math.max(...known), room = 0.35 * (high - low || 1);
  if (axes.length === 1) {
    const [{ name, values }] = axes, line = (list) => values.map((x, i) => [x, list[i]]).filter(([, v]) => v !== null);
    const borders = [...(split.gap ?? []).map((x, i) => ({ axis: "x", at: x, name: i ? "to" : "gap", top: true })), ...(split.until < values.at(-1) ? [{ axis: "x", at: split.until, name: `last measured ${name} =` }] : [])];
    plot($("lines"), {
      x: { title: name, range: [values[0], values.at(-1)] }, y: { title: shown, range: [low - room, high + room] }, references: borders,
      lines: [...(truth ? [{ name: "True solution", color: "var(--ink)", faded: 0.55, points: line(truth) }] : []), ...chosen().map((method) => ({ name: LABELS[method.name], color: COLORS[method.name], points: line(method.guesses[at]) }))],
      dots: [...(truth || !held[shown] ? [] : [{ color: "var(--soft)", radius: 2.5, points: held[shown][name].map((x, i) => [x, held[shown].value[i], "held out", true]) }]), ...(rows ? [{ above: true, color: "var(--ink)", radius: 3.5, points: rows[name].map((x, i) => [x, rows.value[i], `${name} = ${short(x)}, measured ${short(rows.value[i])}`]) }] : [])],
    });
    return;
  }
  const used = axes.map((one) => one.name), sides = [used.at(-1), used[0]], spans = Object.fromEntries(axes.map(({ name, values }) => [name, [values[0], values.at(-1)]]));
  const map = (title, values) => ({ title, predict: between({ axes, values }), ends: () => [low, high] });
  const middle = Object.fromEntries(used.map((name) => [name, [(spans[name][0] + spans[name][1]) / 2]]));
  drawMaps($("maps"), {
    maps: [...(truth ? [map(`True solution: ${shown}`, truth)] : []), ...chosen().slice(0, truth ? 3 : 4).map((method) => map(LABELS[method.name], method.guesses[at]))],
    rows: rows ? { columns: rows, y: rows.value } : { columns: middle, y: [] }, names: sides, used, ranges: spans, dots: !!rows,
    borders: [...(split.gap ?? []), split.until].filter((x) => x < spans[split.by][1]).map((x) => ({ name: split.by, at: x })),
  });
  $("maps").setAttribute("aria-label", `Predictions for ${shown}, as maps over ${sides.join(" and ")}${plan.world ? ", next to the true solution" : ""}`);
}

const kindOf = (off) => (off.truth ? "truth" : "held");

function showErrors(at) {
  const { result, plan } = state, { methods, others, no_solver: why } = result, kind = kindOf(methods[0].off[at]);
  const rows = [...methods.map(({ name, off }) => [name, off[at][kind]]), ...Object.entries(others).map(([name, off]) => [name, off[kind]])];
  const there = REGIONS.map((_, k) => rows.some(([, off]) => off[k] !== null)), best = REGIONS.map((_, k) => Math.min(...rows.filter(([name]) => name !== "solver").map(([, off]) => off[k] ?? Infinity)));
  const cells = (list) => list.filter((_, k) => there[k]);
  $("judged").textContent = kind === "truth" ? "Mean error against the true solution, which no network has seen." : "Mean error on the held-out measurements.";
  $("off").tHead.replaceChildren(element("tr", {}, element("th", {}), ...cells(["Measured", "Gap", "Extrapolation"].map((text, k) => element("th", { title: REGIONS[k] }, text)))));
  $("off").tBodies[0].replaceChildren(...rows.map(([name, off]) => element("tr", { "data-method": name, class: name === "simple" || name === "solver" ? "without" : false },
    element("td", {}, element("i", { class: "dot", style: `--run:${COLORS[name]}` }), LABELS[name]), ...cells(off.map((v, k) => element("td", { class: v === best[k] && name !== "solver" ? "best" : false }, short(v, 2)))))));
  sayWhatItMeans(Object.fromEntries(rows), there);
  const { sought } = result, physics = methods.find(({ name }) => name === "physics");
  $("found").replaceChildren(...(Object.keys(sought).length && physics ? [element("h2", {}, "Estimated parameters"), element("dl", {}, ...Object.entries(sought).flatMap(([name, { true: real }], i) => [element("dt", {}, `${name}${real === null ? "" : ` (true value ${short(real, 4)})`}`), element("dd", {}, short(physics.numbers[at][i], 4))]))] : []));
  const { small, stop: last } = methods.find(({ name }) => name === "regular") ?? {};
  $("fair").textContent = `${small === undefined ? "" : `“${LABELS.regular}” uses a validation split to choose its settings: early stopping at step ${grouped(last)}${small ? ` and a weight decay of ${short(small, 2)}` : " and no weight decay"}. `}${why ? `The numerical solver cannot be used here: ${why}.` : plan.world || Object.keys(sought).length ? "" : "If the equations are known exactly, no network is needed: the numerical solver is exact here, because the measurements were generated from the same equations."}`;
}

/** One sentence on who is right where, from the numbers in the table above it. */
function sayWhatItMeans(off, there) {
  const parts = [], { physics } = off, others = ["plain", "regular", "simple"].filter((name) => off[name]);
  if (physics && others.length) REGIONS.forEach((_, k) => {
    if (!there[k] || physics[k] === null) return;
    const best = Math.min(...others.map((name) => off[name][k] ?? Infinity)), times = best / physics[k];
    if (Number.isFinite(times)) parts.push(`${times > 1.15 ? `${short(times, 2)}× smaller` : times < 0.87 ? `${short(1 / times, 2)}× larger` : "about the same"} ${["between the measurements", "in the gap", "in the extrapolation"][k]}`);
  });
  $("say").textContent = parts.length ? `Compared with the best network without equations, the error with them is ${parts.length > 1 ? `${parts.slice(0, -1).join(", ")} and ${parts.at(-1)}` : parts[0]}. This is a single run. “Repeated runs” gives statistics.` : "";
}

/** The method whose loss is shown term by term. */
const whose = () => state.result.methods.find(({ name }) => name === $("whose").value) ?? state.result.methods[0];

function showTermNumbers(dragged) {
  const { result, plan, names } = state, at = Math.floor(state.frame), method = whose();
  if (names.length !== method.weights.length + 1 || plan.terms.length !== method.weights.length) return;
  const used = usedBy(method), own = method.name === "regular" ? method.small : plan.small;
  fillTerms({ names, used, dragged, step: result.frames[at], parts: method.parts[at], pulls: method.pulls[at], weights: [...plan.terms.map(({ weight }) => weight), own] });
}

/** Which terms a network learns from. A weight of 0 on the page is something else than a term that is not its own. */
const LEARNS = { plain: ["measured"], regular: ["measured"], conditions: ["measured", "condition"], physics: ["measured", "condition", "law"], only: ["condition", "law"] };
const usedBy = ({ name }) => [...state.result.kinds.map((kind) => LEARNS[name].includes(kind)), true];

function drawCurves(at) {
  const { result, names } = state, method = whose();
  drawTerms({ names, time: time(result.frames), frames: result.frames, step: result.frames[at], used: usedBy(method), weighted: document.querySelector("[name=counted]:checked").value === "yes", method: { ...method, weights: [...method.weights, method.small] } });
}

// ---- Playing

const run = clock((passed) => {
  const last = state.result.frames.length - 1;
  setFrame(state.frame + (passed * last * Number($("speed").value)) / LASTS);
  if (state.frame >= last) state.playing = false;
  return state.playing;
});
function play(on) {
  if (!state.result) return;
  if (on && state.frame >= state.result.frames.length - 1) state.frame = 0;
  if (state.playing === on) return;
  state.playing = on;
  run(on);
}
const step = (by) => { play(false); setFrame(Math.floor(state.frame) + by); };
const time = chartTime({ state, play, setFrame, run: () => state.result });

// ---- The settings

function showForm() {
  const { plan, reading, setUp: made } = state, { data, network } = plan, table = data.kind === "table";
  $("text").value = plan.text;
  $("world").value = plan.world;
  $("other").checked = !!plan.world.trim();
  $("world-part").hidden = !$("other").checked;
  for (const radio of document.getElementsByName("source")) radio.checked = radio.value === data.kind;
  $("made").hidden = table;
  $("table").hidden = !table;
  const list = (names) => (names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0]);
  $("reading").textContent = [
    `Unknown: ${list(reading.unknowns)}, over ${list(reading.variables)}.`,
    made.added ? `${made.added} missing condition${made.added > 1 ? "s were" : " was"} added to the loss below.` : "",
    ...reading.open.filter((name) => !(name in made.driven)).map((name) => `${name} has no value, so it is set to 1. Write ${name} = … on its own line.`), ...made.notes,
  ].filter(Boolean).join(" ");
  $("ranges").replaceChildren(...plan.columns.map((column) => element("div", { class: "span" }, element("b", {}, column.name), ...["low", "high"].flatMap((end, i) => [...(i ? ["to"] : []),
    element("input", { type: "number", step: "any", required: true, value: column[end], "aria-label": `${column.name} ${i ? "to" : "from"}`, onchange: ({ target }) => { if (!target.reportValidity()) return; column[end] = target.valueAsNumber; Object.assign(data, { until: null, gap: null }); update({ anew: true }); } })]))));
  $("numbers").replaceChildren(...Object.entries(made.numbers).map(([name, value]) => {
    const looked = name in plan.sought;
    return element("div", { class: "number", "data-number": name }, element("b", {}, looked ? `${name} = ?` : `${name} = ${short(value, 5)}`),
      element("label", { title: "Trained together with the network" }, element("input", { type: "checkbox", checked: looked, "aria-label": `Estimate ${name}`, onchange: ({ target }) => { if (target.checked) plan.sought[name] = value === 1 ? 0.5 : 1; else delete plan.sought[name]; update({ anew: true }); } }), "estimate"),
      looked ? element("input", { type: "number", step: "any", required: true, value: plan.sought[name], title: "Initial value", "aria-label": `Initial value for ${name}`, onchange: ({ target }) => { if (target.reportValidity()) { plan.sought[name] = target.valueAsNumber; update(); } } }) : element("span"));
  }));
  showDataControls(made.until);
  const set = (name) => (value) => { network[name] = value; changed(); };
  $("network-controls").replaceChildren(
    slider(amount("neurons", "Neurons per layer", 2, 40, whole), network.neurons, set("neurons")), slider(amount("layers", "Hidden layers", 1, 3, whole), network.layers, set("layers")),
    element("label", { class: "row", "data-name": "algorithm" }, "Method", element("select", { "aria-label": "Optimizer", onchange: ({ target }) => { network.algorithm = target.value; if (target.value === "Gauss-Newton") network.steps = Math.min(network.steps, 150); showForm(); update(); } }, ...["L-BFGS", "Gauss-Newton", "Adam"].map((name) => element("option", { selected: name === network.algorithm }, name)))),
    slider(amount("steps", "Steps", 10, 3000, { ...whole, fine: true }), network.steps, set("steps")),
    ...(network.algorithm === "Adam" ? [slider(amount("rate", "Learning rate", 0.0001, 0.3, fine), network.rate, set("rate"))] : []),
    slider(amount("seed", "Seed of the initial weights", 0, 99, whole), network.seed, set("seed")));
}

function showDataControls(until) {
  const { plan } = state, { data } = plan, by = plan.columns.some(({ name }) => name === "t") ? "t" : plan.columns[0].name, { low, high } = plan.columns.find(({ name }) => name === by);
  const set = (name, more) => (value) => { data[name] = value; changed(more); }, end = data.until ?? until;
  const table = data.kind === "table";
  $("data-controls").replaceChildren(
    ...(table ? [slider(amount("share", "Held out at random", 0, 0.8), data.share, set("share"))] : [
      slider(amount("count", "Measurements", 3, 400, { ...whole, fine: true }), data.count, set("count")), slider(amount("noise", "Noise", 0, 1, fine), data.noise, set("noise")),
      ...(plan.columns.length > 1 ? [slider(amount("sensors", "Fixed positions (0: random)", 0, 20, whole), data.sensors, set("sensors"))] : [])]),
    slider(amount("until", `Measured until ${by}`, low + 0.05 * (high - low), high), end, (value) => { data.until = value; if (data.gap && data.gap[1] > value) { data.gap = null; $("with-gap").checked = false; $("gap-controls").replaceChildren(); } changed(); }),
    slider(amount("data_seed", "Seed of the measurements", 0, 99, whole), data.seed, set("seed")));
  $("with-gap").checked = !!data.gap;
  $("gap-controls").replaceChildren(...(data.gap ? [element("div", { class: "span" }, element("b", {}, by), ...data.gap.flatMap((value, i) => [...(i ? ["to"] : []), element("input", { type: "number", step: "any", required: true, value, "aria-label": `Gap ${i ? "to" : "from"}`, onchange: ({ target }) => { if (target.reportValidity()) { data.gap[i] = target.valueAsNumber; update(); } } })]))] : []));
  $("with-gap").onchange = ({ target }) => {
    const last = data.until ?? until, tidy = (v) => Number((low + v * (last - low)).toPrecision(3));
    data.gap = target.checked ? [tidy(0.35), tidy(0.65)] : null;
    showDataControls(until);
    update();
  };
}

// ---- A table of one's own

function guessRoles() {
  const { plan, reading, table } = state;
  if (!table) return;
  const known = new Set(table.columns.map(({ name }) => name)), wanted = [...reading.variables, ...reading.unknowns, ...Object.keys(reading.numbers)];
  plan.data.roles = Object.fromEntries(wanted.map((name) => [name, known.has(plan.data.roles?.[name]) ? plan.data.roles[name] : table.columns.find((one) => one.name.toLowerCase() === name.toLowerCase())?.name ?? ""]));
}

function showRoles() {
  const { plan, reading, table } = state;
  if (!table || plan.data.kind !== "table") return $("roles").replaceChildren();
  const role = (name, none) => element("label", { class: "row" }, element("span", {}, element("strong", {}, name)), element("select", { "aria-label": `Column for ${name}`, onchange: ({ target }) => { plan.data.roles[name] = target.value; Object.assign(plan, { columns: [] }); Object.assign(plan.data, { until: null, gap: null }); update({ anew: true }); } },
    element("option", { value: "" }, none), ...table.columns.map((one) => element("option", { value: one.name, selected: plan.data.roles[name] === one.name }, one.name))));
  $("roles").replaceChildren(...reading.variables.map((name) => role(name, "choose a column")), ...reading.unknowns.map((name) => role(name, "not measured")), ...Object.keys(reading.numbers).map((name) => role(name, "a number")));
}

async function readFile() {
  const [file] = $("file").files;
  if (!file) return;
  try {
    const content = await file.text(), { columns } = await post("read_physics_table", { content });
    state.table = { content, columns, name: file.name };
    $("file-name").textContent = `${file.name}: ${columns.map(({ name, count }) => `${name} (${count})`).join(", ")}`;
    Object.assign(state.plan, { columns: [], world: "" });
    Object.assign(state.plan.data, { kind: "table", roles: {}, until: null, gap: null });
    await update({ anew: true });
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    say(error.message);
  }
  $("file").value = "";
}

// ---- The experiment

function showAsk() {
  const { result, plan } = state, numbers = Object.keys(state.setUp.numbers).filter((name) => !(name in plan.sought)), axis = $("axis").value || "count", region = $("region").value;
  const axes = AXES.filter(({ name }) => (name !== "noise" || plan.data.kind === "made") && (name !== "number" || numbers.length));
  $("axis").replaceChildren(...axes.map(({ name, label }) => element("option", { value: name, selected: name === axis }, label)));
  $("number").replaceChildren(...numbers.map((name) => element("option", { selected: name === $("number").value }, name)));
  $("which-number").hidden = $("axis").value !== "number";
  const there = REGIONS.map((_, k) => result.methods[0].off[0][kindOf(result.methods[0].off[0])][k] !== null);
  $("region").replaceChildren(...REGIONS.flatMap((label, k) => (there[k] ? [element("option", { value: k, selected: region === "" ? k === there.lastIndexOf(true) : String(k) === region }, label)] : [])));
  $("measure").disabled = !result.methods.some(({ name }) => name === "physics");
}

function redrawGain() {
  if (state.levels.length && !$("panel-gain").hidden) drawGain(state.levels, { axis: state.asked.axis, region: Number($("region").value), colors: COLORS, labels: LABELS, wanted: new Set(["plain", "regular", "physics", "simple", ...state.shown]) });
}

function askForGain() {
  if ($("measure").textContent === "Stop") return stop();
  state.asked = { axis: $("axis").value, number: $("number").value, repeats: Number($("repeats").value) };
  state.levels = [];
  return measure(body(), state.asked, (levels) => { state.levels = levels; redrawGain(); });
}

// ---- The address keeps everything but a table

/** The plan without what the backend adds to it. */
const inShort = () => ({ ...state.plan, terms: state.plan.terms?.map(({ name, equation, weight, points, own }) => ({ name, equation, weight, points, own })) });

function remember() {
  history.replaceState(null, "", state.plan.data.kind === "table" ? location.pathname : `#${encodeURIComponent(JSON.stringify(inShort()))}`);
}

/** What was changed about the terms of the loss, which stand in a list. */
function wordsOf(changes) {
  const [[name, from, to] = []] = changes;
  if (changes.length !== 1 || name !== "terms" || !from || !to) return null;
  if (from.length !== to.length) return `${Math.abs(to.length - from.length)} ${Math.abs(to.length - from.length) === 1 ? "term" : "terms"} ${to.length > from.length ? "added" : "removed"}`;
  return to.flatMap((one, k) => (one.weight === from[k].weight ? [] : [`Weight of “${one.name}” ${short(from[k].weight)} → ${short(one.weight)}`])).slice(0, 2).join(", ") || null;
}

const planned = (change) => ({ ...structuredClone(USUAL), ...structuredClone(change), data: { ...USUAL.data, ...structuredClone(change.data ?? {}) }, network: { ...USUAL.network, ...change.network } });

function recall() {
  try {
    const kept = JSON.parse(decodeURIComponent(location.hash.slice(1)));
    if (typeof kept.text !== "string" || !kept.text || typeof (kept.world ?? "") !== "string" || (kept.data?.kind ?? "made") !== "made") return null;
    const number = (value, usual) => (Number.isFinite(value) ? value : usual), plan = planned({ text: kept.text, world: kept.world ?? "", shown: typeof kept.shown === "string" ? kept.shown : "", small: number(kept.small, 0) });
    if (Array.isArray(kept.columns)) plan.columns = kept.columns.filter((one) => typeof one?.name === "string" && Number.isFinite(one.low) && Number.isFinite(one.high)).map(({ name, low, high }) => ({ name, low, high }));
    for (const name of ["count", "noise", "sensors", "seed", "until"]) plan.data[name] = number(kept.data?.[name], plan.data[name]);
    if (Array.isArray(kept.data?.gap) && kept.data.gap.length === 2 && kept.data.gap.every(Number.isFinite)) plan.data.gap = kept.data.gap;
    for (const name of ["neurons", "layers", "seed", "steps", "rate"]) plan.network[name] = number(kept.network?.[name], plan.network[name]);
    if (["L-BFGS", "Gauss-Newton", "Adam"].includes(kept.network?.algorithm)) plan.network.algorithm = kept.network.algorithm;
    plan.sought = Object.fromEntries(Object.entries(kept.sought ?? {}).filter(([, value]) => Number.isFinite(value)));
    const terms = (Array.isArray(kept.terms) ? kept.terms : []).filter((one) => typeof one?.name === "string" && typeof one.equation === "string" && Number.isFinite(one.weight) && Number.isFinite(one.points));
    return { plan, terms };
  } catch {
    return null;
  }
}

function begin(change) {
  play(false);
  state.plan = planned(change);
  state.table = null;
  $("text").value = state.plan.text;
  return update({ anew: true });
}

function connect() {
  $("example").append(...EXAMPLES.map(([name], k) => element("option", { value: k }, name)));
  $("example").addEventListener("change", ({ target }) => { const [, text, change] = EXAMPLES[target.value]; $("example-text").textContent = text; begin(change); });
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  // Another text is another problem: its ranges and conditions are made again.
  $("text").addEventListener("input", ({ target }) => { state.plan.text = target.value; Object.assign(state.plan, { terms: (state.plan.terms ?? []).filter((term) => term.own) }); changed({ anew: true, wait: 900 }); });
  $("world").addEventListener("input", ({ target }) => { state.plan.world = target.value; changed({ anew: true, wait: 900 }); });
  $("other").addEventListener("change", ({ target }) => {
    const conditions = (state.plan.terms ?? []).filter((term) => term.kind === "condition" && !state.plan.text.includes(term.equation)).map((term) => term.equation);
    state.plan.world = target.checked ? [state.plan.text.trim(), ...conditions].join("\n") : "";
    update({ anew: true });
  });
  for (const radio of document.getElementsByName("source")) radio.addEventListener("change", () => {
    const table = radio.value === "table";
    $("made").hidden = table;
    $("table").hidden = !table;
    if (table && !state.table) return;
    state.plan.data.kind = radio.value;
    Object.assign(state.plan, { columns: [] });
    Object.assign(state.plan.data, { until: null, gap: null });
    update({ anew: true });
  });
  $("file").addEventListener("change", readFile);
  $("shown").addEventListener("change", ({ target }) => { state.plan.shown = target.value; update(); });
  $("whose").addEventListener("change", redraw);
  for (const radio of document.getElementsByName("counted")) radio.addEventListener("change", redraw);
  $("add-term").addEventListener("click", () => {
    const { plan, reading } = state;
    plan.terms.push({ name: `Own term ${plan.terms.filter((term) => term.own).length + 1}`, equation: `max(-${reading.unknowns[0]}, 0) = 0`, weight: 1, points: 100, own: true });
    update({ then: () => { const field = [...document.querySelectorAll("#terms input.equation")].at(-1); field.focus(); field.select(); } });
  });
  $("balance").addEventListener("click", async () => {
    try {
      const made = await post("set_up_physics", body());
      made.terms.forEach(({ weight }, k) => { state.plan.terms[k].weight = weight; });
      update();
    } catch (error) {
      if (!(error instanceof ApiError)) throw error;
      say(error.message);
    }
  });
  $("axis").addEventListener("change", showAsk);
  $("region").addEventListener("change", redrawGain);
  $("measure").addEventListener("click", askForGain);
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => { play(false); setFrame(0); });
  connectTime(step, { rate: () => (state.result ? (1000 * (state.result.frames.length - 1) * Number($("speed").value)) / LASTS : 0) });
  past = connectPast({ back: putBack, words: wordsOf });
  $("time").addEventListener("input", ({ target }) => { play(false); setFrame(target.valueAsNumber); });
  onTheme(() => { redraw(); redrawGain(); });
  connectTabs(() => { redraw(); redrawGain(); });
  connectKeys({ " ": () => play(!state.playing), r: () => { play(false); setFrame(0); }, ArrowRight: () => step(1), ArrowLeft: () => step(-1) }, () => !!state.result);
  new ResizeObserver(() => { redraw(); redrawGain(); }).observe($("stage"));
}

showPages();
showChecked({ subject: "page physics" });
connect();
const kept = recall();
if (kept) {
  state.plan = kept.plan;
  await update({ anew: true, then: () => {
    // The weights and terms of the address take the place of the suggested ones.
    if (kept.terms.length) { state.plan.terms = kept.terms; update(); }
  } });
} else {
  $("example").value = "0";
  $("example-text").textContent = EXAMPLES[0][1];
  begin(EXAMPLES[0][2]);
}
offerTour("physics", [
  ["#equations-part", "Equations", "Type a differential equation, its initial or boundary conditions, and functions of your own. The loss is built from them."],
  ["#stage", "The same network with and without", "All networks start with the same weights and use the same few measurements. Only one of them has the equations in its loss."],
  ["#facts", "Error by region", "The error is measured between the measurements, in the gap, and beyond the last measurement. The equations mostly help where nothing was measured."],
  ["#record", "Loss terms", "Every term with its weight, its share of the loss and its gradient norm. Change a weight, or add and remove terms."],
  ["#data-part", "Limits", "With a hundred measurements, or if the data follows other equations, the physics terms stop helping or make the result worse."],
], !kept);
