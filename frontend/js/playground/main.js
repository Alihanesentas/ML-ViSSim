import { failureLab } from "./failures.js";
// The playground: a model somebody builds from symbols, with many weights, learned by up to four algorithms.
import { ApiError, get, post } from "../core/api.js";
import { showChecked } from "../core/checked.js";
import { showCompany } from "../core/company.js";
import { filmButton } from "../core/film.js";
import { element, short } from "../core/format.js";
import { running, worked } from "../core/formula.js";
import { $, clock, connectKeys, connectSteps, connectTabs, floats, openTab, say } from "../core/page.js";
import { showPages } from "../core/pages.js";
import { plot } from "../core/plot.js";
import { fill, slider } from "../core/slider.js";
import { offerTour } from "../core/tour.js";
import { onTheme } from "../core/theme.js";
import { ruleOf } from "../surface/rule.js";
import { Scene } from "../surface/scene.js";
import { choice, menuOf, wanted } from "../surface/settings.js";
import { state as shared } from "../surface/state.js";
import { showScreen } from "./lab.js";
import { splitOf } from "./split.js";
import { boxOf, isWord, own, read, readModel, signs } from "./boxes.js";
import { draw } from "./draw.js";
import { Editor } from "./editor.js";
import { EXAMPLES } from "./examples.js";
import { colorOfEquation, drawFound, drawInside, drawShares, prepareInside } from "./inside.js";
import { between } from "./table.js";
import { drawMaps } from "./map.js";
import { Palette } from "./palette.js";
import { LEAST, changes, plain, sheetFrom, sheetOf } from "./sheet.js";
import { textOfExcel } from "./xlsx.js";
import { branches } from "./branches.js";
import { Journal, markOf, planOfExperiment } from "./journal.js";
import { alone, begin, fitting, forTable, grounded, keepScreens, laidOut, layOut, noteLaid, showLab, showSheet, showWay, stepLab, takeScreens, unfolded, visit } from "./lab.js";
import { phone } from "../screens/phone.js";
import { connectTest, leaveTest, showTest, testOf } from "./test.js";

const COLORS = ["--way-1", "--way-2", "--way-3", "--way-4"];
const MORE = [...COLORS, "--way-5", "--way-6"].map((name) => `var(${name})`);
const ENDS = { steps: "Not converged: step limit reached", flat: "Gradient close to 0: converged", diverged: "Diverged: try a lower learning rate", early: "Early stopping: the validation cost went no lower" };
const amount = (name, label, low, high, more = {}) => ({ name, label, low, high, ...more });
const MADE = [
  amount("features", "Columns x1, x2, …", 1, 12, { whole: true }), amount("rows", "Rows", 10, 2000, { whole: true, fine: true }), amount("noise", "Noise", 0, 3, { fine: true }),
  amount("reach", "x goes from −r to r, r =", 0.5, 10), amount("seed", "Random seed of the data", 0, 99, { whole: true }),
];
const MORE_MADE = [
  { name: "noise_kind", label: "Type of noise", options: [{ name: "normal", label: "Gaussian" }, { name: "uniform", label: "Uniform" }, { name: "heavy", label: "Heavy-tailed" }] },
  amount("growth", "Growing with the first column", 0, 1), amount("outliers", "Share of outliers", 0, 0.5),
  { name: "spacing", label: "Distribution of x", options: [{ name: "uniform", label: "Uniform in the range" }, { name: "normal", label: "Concentrated in the middle" }, { name: "even", label: "Evenly spaced" }] },
  amount("gap", "With an empty part in the middle", 0, 0.9), amount("related", "Correlation between the columns", 0, 0.99),
];
const TRAINING = [
  amount("batch", "Batch size, 0 for all rows", 0, 500, { whole: true, fine: true }),
  amount("l2", "L2 penalty", 0, 1, { fine: true }), amount("l1", "L1 penalty", 0, 1, { fine: true }),
  amount("clip", "Gradient clipping: largest norm, 0 for none", 0, 100, { fine: true }),
  amount("patience", "Early stopping: steps without a lower validation cost, 0 for off", 0, 500, { whole: true, fine: true }),
];
// How Random start draws the weights. The last two go by how many connections a weight shares its sum with. See fans in own_model.py.
const DRAWS = {
  uniform: { label: "Uniform", draw: (_in, _out, spread) => spread * (2 * Math.random() - 1) },
  normal: { label: "Gaussian", draw: (_in, _out, spread) => spread * gaussian() },
  xavier: { label: "Xavier (Glorot)", draw: (from, to) => Math.sqrt(6 / (from + to)) * (2 * Math.random() - 1) },
  he: { label: "He (Kaiming)", draw: (from) => Math.sqrt(2 / from) * gaussian() },
};
const gaussian = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
const HELD = [amount("seed", "Random seed of the split", 0, 99, { whole: true })];
const DATA = { kind: "made", formula: "sin(x)", features: 1, rows: 200, noise: 0.2, noise_kind: "normal", growth: 0, outliers: 0, spacing: "uniform", gap: 0, related: 0, reach: 3, columns: null, seed: 0, target: "", scaled: true, share: 0.2, validation: 0 };
// A table of this many rows begins with 60 % to learn from, 20 % for validation and 20 % for testing. A smaller one has no validation rows.
const ENOUGH = 50, CHECKED = 0.2;
// Weights nobody has chosen begin with different numbers, or equal neurons would stay equal for ever.
const FIRST = [0.5, -0.3, 0.8, -0.6, 0.2, -0.9, 0.4];
const firstOf = (k) => FIRST[k] ?? Number((((k * 0.618) % 1) * 2 - 1).toFixed(2));
const KEPT = "lab-table", FORMATS = /\.(csv|tsv|txt|xlsx)$/i;
const WAIT = 600; // milliseconds after the last change of a formula

const planOf = (plan) => structuredClone({ turn: null, screens: null, law: null, constants: {}, equations: [], fixed: [], axes: null, steps: 300, pieces: 1, batch: 0, l1: 0, l2: 0, clip: 0, patience: 0, spread: 2, draws: "uniform", with_data: null, show: "space", sides: null, weights: {}, mode: "build", ...plan, test: testOf(plan.test), data: { ...DATA, ...plan.data } });
const state = { catalog: null, plan: planOf(EXAMPLES[0][2]), names: [], table: null, result: null, time: 0, playing: false, through: null, reading: null, field: null, look: {} };
const scene = new Scene($("surface"), $("labels"), { names: ["", "", "cost"], notes: true });
const algorithm = (walker) => state.catalog.algorithms.find((a) => a.name === walker.algorithm);
const columns = () => [...ownColumns(), ...(state.plan.data.added ?? []).flatMap(({ count }) => Array.from({ length: count - 1 }, (_, k) => `g${k + 2}`))];
const ownColumns = () => (state.plan.data.kind === "table" ? (state.table?.columns ?? []).map(({ name }) => name).filter((name) => name !== state.plan.data.target)
  : state.plan.data.columns ? state.plan.data.columns.map(({ name }) => name) : state.plan.data.features === 1 ? ["x"] : Array.from({ length: state.plan.data.features }, (_, k) => `x${k + 1}`));

// ---- Asking the backend

/** Whether the data has a term of its own in the cost. Beside an equation only if somebody wants it, as in the addresses from before. */
const withData = (plan) => !!plan.loss && (plan.with_data ?? !(plan.law || plan.equations.length));
const lossOf = (plan) => (withData(plan) ? plan.loss : "");

/** An equation is written in the units of the table, so its columns stay as they are as long as one is in the cost. */
const inUnits = (plan) => !!plan.law || plan.equations.length > 0 || /\bdiff\(|\bp'|\bp\(|\bat\(/.test(lossOf(plan));
const isScaled = (plan) => plan.data.scaled && !inUnits(plan);

/** What the backend gets of a plan. */
function asked(plan) {
  const { kind, validation, ...data } = plan.data, { mode, test, screens, turn: _, with_data, clip, patience, draws, ...rest } = plan;
  const { turn } = plan;
  if (turn) {
    // What stands in the settings now holds from this step on, and what stood there before up to it.
    const others = Object.entries(plan.weights).filter(([name, value]) => value !== turn.shown[name]);
    Object.assign(rest, turn.first, { turn: { step: turn.step, weights: Object.fromEntries(others), walkers: plan.walkers } });
  }
  // What is not asked for is not sent, so that what every page shows first is still found among the answers from beforehand.
  const checked = validation && withData(plan) ? { validation } : {}, more = { ...(clip ? { clip } : {}), ...(patience && validation && withData(plan) ? { patience } : {}) };
  return { ...rest, loss: lossOf(plan), ...more, data: kind === "table" ? { kind, ...checked, content: state.table?.content ?? "", target: data.target, scaled: isScaled(plan), share: data.share, seed: data.seed, added: data.added } : { kind, ...data, ...checked } };
}

let working = false, again = false;
// The last answers, so that going back and forth calculates nothing twice.
const answers = new Map(), KEEPS = 8;

/** The answer for a plan, or null if another one is wanted before it is there. */
async function trained(body) {
  const key = JSON.stringify(body), way = new AbortController();
  let answer = answers.get(key);
  if (!answer) answer = await Promise.race([post("run_playground", body, way.signal, true), new Promise((done) => { update.over = () => { way.abort(); done(null); }; })]);
  update.over = null;
  if (!answer) return null;
  answers.delete(key);
  answers.set(key, answer);
  if (answers.size > KEEPS) answers.delete(answers.keys().next().value);
  // The page opens it up where it lies.
  return structuredClone(answer);
}

async function update(then) {
  again = true;
  update.over?.();
  if (then) update.then = then;
  if (working) return;
  working = true;
  document.body.setAttribute("aria-busy", "true");
  while (again) {
    again = false;
    try {
      if (!(await understand())) break;
      const { plan } = state, body = { ...asked(plan), through: state.through, ground: state.ground = alone ? "weights" : grounded() ? "way" : "none" };
      const result = await trained(body);
      if (again || !result) continue;
      // The screens ask about the model they show, also while another one is on its way.
      const { through: _, ground, ...sent } = body;
      state.asked = structuredClone(sent);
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
  if (state.plan.mode === "test") showTest();
}

/** Which names are weights. New ones get a first value, and those that are gone are forgotten. */
async function understand() {
  const { plan } = state;
  if (plan.law && signed(plan.law) !== plan.law.made && !(await setUp(plan))) return again;
  const answer = await post("read_model", { formula: plan.formula, loss: lossOf(plan), columns: columns(), l1: plan.l1, l2: plan.l2, equations: plan.equations }).catch((error) => {
    if (error instanceof ApiError) {
      $("problem").textContent = error.message;
      $("formula").setAttribute("aria-invalid", "true");
    }
    throw error;
  });
  $("problem").textContent = "";
  $("formula").removeAttribute("aria-invalid");
  if (plan !== state.plan) return again;
  state.reading = { ...answer, predict: running(answer.program), cost: running(answer.cost) };
  $("read").textContent = [`${answer.weights.length === 1 ? "1 weight is" : `${answer.weights.length} weights are`} trained${answer.weights.length > 12 ? "" : `: ${answer.weights.join(", ")}`}.`, ...(answer.learns && !answer.uses_y && !plan.equations.length ? ["The cost does not use y, so only the range of the data matters."] : []), ...answer.doubts].join(" ");
  // u'' is written as the screens show it, and about p if the model has no u.
  if (answer.texts.some((text, k) => text !== plan.equations[k].text)) {
    answer.texts.forEach((text, k) => { plan.equations[k].text = text; });
    if (!document.activeElement?.closest("#equation-list")) showEquations();
  }
  const known = plan.weights;
  plan.weights = Object.fromEntries(answer.weights.map((name, k) => [name, known[name] ?? firstOf(k)]));
  plan.fixed = plan.fixed.filter((name) => name in plan.weights);
  if (plan.fixed.length === answer.weights.length) plan.fixed = [];
  plan.learns = answer.learns;
  if (!plan.learns) plan.walkers = plan.walkers.filter((walker) => !algorithm(walker).needs_data);
  if (!plan.walkers.length) plan.walkers = [fresh("Adam")];
  showGoal();
  if (state.names.join() !== answer.weights.join()) {
    state.names = answer.weights;
    showWeights();
    showWalkers();
    palette.show();
  }
  return true;
}

/** A change of the model or the data makes another surface, which is cut at its own end. */
function changed(then) {
  state.through = null;
  update(then);
}

function remember() {
  const { learns, ...plan } = state.plan;
  // A table stays on this computer, so an address cannot bring it back.
  const own = plan.data.kind === "table";
  history.replaceState(null, "", own ? location.pathname : `#${encodeURIComponent(JSON.stringify(plan))}`);
  // It is there again after a reload, as long as this tab is open.
  try { if (own && state.table?.sheet) sessionStorage.setItem(KEPT, JSON.stringify({ plan, sheet: state.table.sheet })); else sessionStorage.removeItem(KEPT); } catch { /* It is too large, or this browser keeps nothing. */ }
}

/** Somebody stops at a step and changes something there. The settings then speak of that step. */
function stepIn() {
  const { plan, result } = state;
  if (plan.turn) return stepOut(changed);
  const step = Math.floor(state.time), shown = Object.fromEntries(Object.entries(valuesOf(result.runs[0])).map(([name, value]) => [name, Number(value.toPrecision(6))]));
  play(false);
  plan.turn = { step, shown, first: structuredClone({ weights: plan.weights, walkers: plan.walkers }) };
  plan.weights = { ...shown };
  showTurn();
}
function stepOut(then) {
  const { plan } = state;
  if (plan.turn) { Object.assign(plan, plan.turn.first, { turn: null }); showTurn(); }
  then?.();
}
/** The words of a legend, whatever stands around them. */
function nameOfPart(part, words) {
  const legend = part.querySelector("legend"), text = [...(legend.querySelector("button") ?? legend).childNodes].find(({ nodeType }) => nodeType === Node.TEXT_NODE);
  text.textContent = words;
}
function showTurn() {
  const { turn } = state.plan;
  nameOfPart($("weights").closest("fieldset"), turn ? `Weights at step ${turn.step}` : "Weights at the start");
  for (const id of ["shuffle", "take", "spread"]) $(id).hidden = !!turn;
  showWeights();
  showWalkers();
  stepLab();
  if (state.result) showWay(state);
}

// ---- One model against the one before: a column that another screen has found, or a term that is switched off

/** What stands now stays to compare with, until it is taken back or the next change comes. */
function another(label, change) {
  stepOut();
  const plan = structuredClone(state.plan);
  state.earlier = { label, plan, result: state.result };
  change(state.plan);
  open(state.plan);
  changed();
}

function takeBack() {
  const { earlier } = state, { plan, table } = earlier, screens = laidOut(earlier) ? plan.screens : state.plan.screens;
  state.earlier = null;
  if (table !== undefined) { state.table = table; if (table) { noteTable(); showSheet(); } }
  $("example").value = "";
  $("example-text").textContent = "";
  open({ ...plan, screens });
  changed();
}

/** An example in place of what is there. What stood there before is one click away. */
function replaced(name, plan, text) {
  const { table, plan: was, result } = state, others = keepScreens(plan, was.data.kind === "table" && table);
  state.earlier = result ? { label: name, plan: structuredClone(was), result, table, replaced: true } : null;
  state.title = name;
  open(plan);
  noteLaid(state.earlier);
  $("example-text").replaceChildren(text, ...(others ? [element("button", { type: "button", id: "its-screens", onclick: ({ currentTarget }) => { currentTarget.remove(); takeScreens(others); } }, "Show its screens")] : []));
  play(false);
  changed(() => setTime(state.result.last));
}

/** An example with its own rows, also in place of a table of one's own, for a screen that needs such rows. The screens stay where they are. */
function useExample(wanted) {
  const at = EXAMPLES.findIndex(([name]) => name === wanted), [name, text, given] = EXAMPLES[at];
  $("example").value = at;
  replaced(name, { ...planOf(given), screens: structuredClone(state.plan.screens) }, text);
}

/** Back to an entry of the history. The screens stay where they are. */
function restore({ full, table }) {
  play(false);
  state.earlier = null;
  state.table = table;
  open({ ...structuredClone(full), screens: state.plan.screens });
  changed();
}

/** What a search has found becomes the settings. The experiments say of it how many trials it took. */
function useSearch({ label, searched, ...change }) {
  another(label, (plan) => Object.assign(plan, { ...change, walkers: [...change.walkers, ...plan.walkers.slice(1)] }));
  state.searched = { searched, sign: markOf(JSON.stringify(planOfExperiment(state.plan))) };
}

/** An experiment from before, with its data. `sheet` is the table it used, if that has been kept. */
async function reopen({ plan, data: { mark, name } }, sheet) {
  const mine = reopen.latest = (reopen.latest ?? 0) + 1;
  if (plan.data.kind === "table" && !(state.table && markOf(state.table.content) === mark)) {
    if (!sheet) return say(`This experiment used ${name}, which is not kept in this browser. Load the same table first.`);
    try {
      const made = plain(sheet), { columns: found } = await post("read_table", { content: made.content });
      if (mine !== reopen.latest) return;
      state.table = { ...made, sheet, columns: found, mark: ++marks };
    } catch (error) {
      return mine === reopen.latest && say(error.message);
    }
    noteTable();
  }
  $("example").value = "";
  $("example-text").textContent = "";
  restore({ full: planOf(plan), table: state.table });
}

/** Every group but the first gets a column and a weight of its own. They begin at 0, so the model begins as it was. */
function addGroups({ count }) {
  another(`with ${count} clusters`, (plan) => {
    const terms = (n) => Array.from({ length: n - 1 }, (_, k) => ` + u${k + 2}*g${k + 2}`).join("");
    for (const old of plan.data.added ?? []) plan.formula = plan.formula.replace(terms(old.count), "");
    plan.data.added = [{ kind: "groups", count }];
    plan.formula += terms(count);
    for (let k = 2; k <= count; k++) plan.weights[`u${k}`] = 0;
  });
}

/** A formula that a screen has found becomes the model, with the weights it was found with. */
function useFormula(formula, found, label) { const weights = Object.fromEntries(Object.entries(found).map(([name, w]) => [name, Number(w.toPrecision(4))])); another(label, (plan) => Object.assign(plan, { formula, weights, fixed: [], off: {}, axes: null, data: { ...plan.data, added: [] } })); }

/** A term is off while the weight in front of it is 0 and does not learn. */
function switchTerm(name) {
  const off = state.plan.off ?? {}, on = name in off;
  if (!on && state.plan.fixed.length + 1 >= Object.keys(state.plan.weights).length) return say("At least one weight has to be learned.");
  another(`${on ? "with" : "without"} ${name}`, (plan) => {
    plan.off = { ...off };
    if (on) { plan.weights[name] = off[name]; plan.fixed = plan.fixed.filter((one) => one !== name); delete plan.off[name]; }
    else { plan.off[name] = plan.weights[name]; plan.weights[name] = 0; plan.fixed = [...plan.fixed, name]; }
  });
}

/** An equation that costs nothing is not asked any more. */
function switchEquation(n) {
  const kept = state.plan.offEquations ?? {}, on = n in kept, { text } = state.plan.equations[n];
  another(`${on ? "with" : "without"} ${text}`, (plan) => {
    plan.offEquations = { ...kept };
    if (on) { plan.equations[n].weight = kept[n]; delete plan.offEquations[n]; }
    else { plan.offEquations[n] = plan.equations[n].weight; plan.equations[n].weight = 0; }
  });
}

/** How much an equation counts. */
function weighEquation(n, weight) { another(`${weight} × ${state.plan.equations[n].text}`, (plan) => { plan.equations[n].weight = weight; }); }

/** The cost without one of its terms. */
function dropLoss(change) { another("another cost", (plan) => Object.assign(plan, change)); }

function show(result, plan) {
  const { learned, runs, reading } = result, count = learned.length;
  const ready = runs.map((run, k) => {
    const flat = floats(run.path), steps = run.cost.length;
    return { ...run, color: COLORS[k], name: nameOf(plan.walkers[k], plan.walkers), path: Array.from({ length: steps }, (_, step) => flat.subarray(step * count, (step + 1) * count)) };
  });
  const before = state.result, old = result.before.map((run, k) => { const flat = floats(run.path), steps = run.cost.length; return { ...run, color: COLORS[k], path: Array.from({ length: steps }, (_, step) => flat.subarray(step * count, (step + 1) * count)) }; });
  state.checked = null;
  state.shownFormula = plan.formula;
  state.result = { ...result, before: old, runs: ready, last: Math.max(...ready.map((run) => run.cost.length)) - 1, predict: running(reading.program), program: reading.program, steps: worked(reading.program), cost: reading.cost, costs: worked(reading.cost), truth: result.truth && (result.truth.axes ? between(result.truth) : running(result.truth)), solution: result.truth?.axes ? "Numerical solution" : "Known solution", solves: reading.equations.length > 0 && !reading.fits, both: reading.equations.length > 0 && reading.fits, each: reading.equations.map(running), inside: prepareInside(result.inside), equations: plan.equations, begins: result.begins, grown: result.grown, made: plan.law && plan.constants, spans: plan.data.kind === "made" ? structuredClone(plan.data.columns) : null, used: reading.columns };
  showScaled();
  showSmall();
  showKind();
  $("time").max = Math.max(state.result.last, 1);
  showWay(state);
  for (const id of ["stage", "facts", "record"]) $(id).inert = false;
  const { surface, axes } = result;
  if (surface && axes) {
    scene.names = [...axes, "cost"];
    const lowest = Math.min(...surface.cost.flat());
    const same = before?.surface && JSON.stringify(before.surface) === JSON.stringify(surface);
    if (!same) scene.setSurface(surface, { places: [], cost: lowest }, null, true);
    const [a, b] = axes.map((name) => learned.indexOf(name));
    scene.setRuns(ready.map((run) => {
      const none = run.cost.map(() => 0);
      return { color: run.color, w0: run.path.map((w) => w[a]), w1: run.path.map((w) => w[b]), cost: run.cost, slope0: none, slope1: none, bare: true };
    }));
    for (const [k, id] of ["axis0", "axis1"].entries()) $(id).replaceChildren(...learned.map((name) => element("option", { value: name, selected: name === axes[k], disabled: name === axes[1 - k] }, name)));
    const others = learned.filter((name) => !axes.includes(name));
    $("about-cut").textContent = [
      others.length ? `2D slice: ${others.length === 1 ? others[0] : `the other ${others.length} weights`} ${others.length === 1 ? "is" : "are"} fixed ${state.through ? `at the current values of ${ready[0].name}` : result.calm === null ? "at the start values" : `at the result of ${ready[result.calm].name}`}. The markers are drawn at their actual cost, which can lie off this slice.` : "",
      surface.without_value ? `${surface.without_value} points have no value and are drawn at the top.` : "",
    ].join(" ").trim();
  }
  const { used } = state.result, wide = used.length > 1;
  $("shows").hidden = !result.seen;
  $("map-part").hidden = !wide;
  $("inside-part").hidden = !state.result.inside;
  for (const [id, there] of [["tab-shares", !!state.result.inside], ["tab-found", !!state.result.inside && soughtIn(state.result).length > 0]]) {
    const tab = $(id), open = tab.getAttribute("aria-selected") === "true", appears = there && tab.hidden;
    tab.hidden = !there;
    // Somebody who begins with an equation sees first what each of its parts does.
    if (id === "tab-shares" && appears && !$("panel-cost").hidden) openTab(tab);
    if (open && !there) openTab($("tab-cost"));
  }
  document.querySelector("[name=show][value=space]").parentElement.hidden = !surface;
  const whose = $("whose").value;
  $("whose").replaceChildren(...ready.map((run, k) => element("option", { value: k }, run.name)), element("option", { value: "hand" }, "Initial weights"));
  $("whose").value = whose && whose in { ...ready, hand: 1 } ? whose : "0";
  if (wide) {
    const sides = state.plan.sides?.every((name) => used.includes(name)) ? state.plan.sides : used.slice(0, 2);
    for (const k of [0, 1]) $(`side${k}`).replaceChildren(...used.map((name) => element("option", { value: name, selected: name === sides[k], disabled: name === sides[1 - k] }, name)));
  }
  const { show: asked } = state.plan;
  showView(!result.seen ? "space" : (asked === "map" && !wide) || (asked === "inside" && !state.result.inside) || (asked === "space" && !surface) ? "fit" : asked);
  setTime(state.playing ? state.time : state.result.last);
  showPieces();
  showHand();
  showLab();
}

// ---- Can the answer be trusted?

const per = (part) => `${short(100 * part, 2)} %`;
const placed = (place) => Object.entries(place).map(([name, value]) => `${name} = ${short(value, 2)}`).join(", ");

/** What speaks against the end of the first algorithm. Without a solution to compare with, this is all there is. */
function showTrust() {
  const { result, checked } = state, [run] = result?.runs ?? [];
  // It speaks of the end of the training, so it is only there at the end.
  $("trust").hidden = !run?.trust || at(run) < run.cost.length - 1;
  if (!run?.trust) return;
  const { signs, broken, missed, place, cost, fresh } = run.trust, off = run.good?.kind === "off" ? run.good.part : null, wrong = off > 0.05;
  const against = checked?.others.filter((one) => one.against) ?? [], best = against.reduce((low, one) => (low && low.cost <= one.cost ? low : one), null);
  const why = [];
  if (signs.includes("law")) why.push(`At ${placed(place)} the residual is ${per(Math.min(broken, 1))} of the terms of the equation. The low mean cost hides this.`);
  if (signs.includes("condition")) why.push(`An initial or boundary value is missed by ${per(missed)} of the largest value.`);
  if (signs.includes("between")) why.push(`The equation holds at the collocation points but not between them: the cost at new points is ${short(fresh / cost, 2)} times as high.`);
  if (best) why.push(`${against.length} of ${checked.others.length} other networks satisfy the equation about equally well but give a different solution, up to ${per(Math.max(...against.map(({ far }) => far)))} away. The best of them has a cost of ${short(best.cost, 2)}, this one ${short(checked.cost, 2)}.`);
  // A solution to compare with has the last word.
  const bad = off === null ? why.length > 0 : wrong;
  if (checked && !against.length) {
    const alike = checked.others.filter(({ far }) => far <= 0.05).length, rest = checked.others.length - alike;
    why.push(`${alike} of ${checked.others.length} other networks agree.${rest ? ` The other${rest === 1 ? "" : "s"} ended with a higher cost.` : ""}`);
  }
  if (off === null && !bad) why.push(checked ? "This is not a proof: all networks can make the same mistake." : "The residual alone reveals only large errors. Comparing with other networks finds most of them.");
  $("trust").classList.toggle("bad", bad);
  $("trust-says").textContent = wrong ? `Not reliable: the error against the ${result.solution.toLowerCase()} is ${per(off)}.` : bad ? "Not reliable." : off !== null ? `The error against the ${result.solution.toLowerCase()} is ${off < 1e-6 ? "less than 0.0001 %" : per(off)}.` : checked ? "No sign of an error." : "The residual shows no error.";
  $("trust-why").replaceChildren(...why.map((text) => element("li", {}, text)));
  $("check").hidden = !!checked;
  $("check").disabled = !!state.checking;
  $("check").textContent = state.checking ? "Training four more networks …" : "Compare with four more networks";
  // The way that has found the better answer, if this one went another.
  const way = best && best.cost < checked.cost && best.pieces !== state.plan.pieces ? best.pieces : null;
  $("better").hidden = way === null;
  $("better").textContent = way === 1 ? "Train on the whole range at once" : `Train on the range in ${way} pieces`;
  $("better").onclick = () => { state.plan.pieces = way; changed(); };
}

/** Other first weights, half of them with the other way through the range. */
async function check() {
  const { result, asked } = state, [run] = result.runs, last = run.path.at(-1);
  state.checking = result;
  showTrust();
  try {
    const answer = await post("check_equation", { ...asked, found: Object.fromEntries(result.learned.map((name, i) => [name, last[i]])) });
    if (state.result === result) state.checked = answer;
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    say(error.message);
  } finally {
    state.checking = null;
    redraw();
  }
}

/** Up to where the equations are asked at a step, while the range still grows. */
function askedUpTo(k) {
  const { grown } = state.result ?? {}, now = grown?.filter(([step]) => step <= k).at(-1)?.[1];
  return now < grown?.at(-1)[1] ? now : null;
}

/** Whether the range can grow piece by piece, and what that is good for. */
function showPieces() {
  const { result, plan } = state, can = !result || !!result.begins;
  $("pieces").value = String(plan.pieces);
  $("pieces").disabled = !can;
  $("about-pieces").textContent = !can ? "This range cannot be split: there is no initial condition at exactly one end."
    : plan.pieces === 1 ? "" : `Training starts near the initial condition, and the range grows during the first half of the steps. This helps a network that is stuck at a wrong solution. For oscillating solutions the whole range at once is often better.`;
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
  readFailure?.(result, k);
  $("time").step = state.playing ? "any" : 1;
  $("time").value = state.playing ? state.time : k;
  $("time").setAttribute("aria-valuetext", `Step ${k}`);
  fill($("time"));
  const end = askedUpTo(k);
  $("now").textContent = `Step ${k} of ${result.last}${end === null ? "" : `, ${result.begins} up to ${short(end, 3)}`}`;
  // Standing still, the balls glide to their step. They follow the clock while it runs.
  if (!alone) return stepLab();
  if (!$("space").hidden) scene.setTime(state.time, !state.playing);
  if (state.shown?.result === result && state.shown.k === k) return;
  state.shown = { result, k };
  if (!$("map").hidden) showMap();
  else if (!$("inside").hidden) showInside();
  else if ($("space").hidden) drawFit();
  showNumbers();
  drawCharts(k);
}

function redraw() {
  state.shown = null;
  setTime(state.time);
}

const GOOD = { off: (value) => `Error against the ${state.result.solution.toLowerCase()} up to ${short(value, 2)}`, right: (value) => `${(100 * value).toFixed(1)} % test accuracy`, explained: (value) => `Test R² ${value < -10 ? "far below 0" : short(value)}` };

function showNumbers() {
  const { result } = state;
  $("numbers").replaceChildren(...result.runs.map((run) => {
    const k = at(run), end = k === run.cost.length - 1, bad = run.stop === "diverged";
    return element("div", { class: "run", style: `--run:var(${run.color})` },
      element("div", { class: "top" }, element("i", { class: "dot" }), run.name),
      element("div", { class: "value" }, short(run.cost[k], 6), " ", element("small", {}, "cost")),
      ...(end ? [element("p", { class: `status${bad ? " bad" : ""}` }, run.stop === "steps" ? ENDS.steps : `${ENDS[run.stop]}, step ${k}`)] : []),
      ...(run.new[k] !== null ? [element("dl", {}, ...(run.valid ? [element("dt", {}, "Validation cost"), element("dd", {}, short(run.valid[k], 6))] : []), element("dt", {}, "Test cost"), element("dd", {}, short(run.new[k], 6)), element("dt", {}, "Gradient norm"), element("dd", {}, short(run.slope[k], 3)))] : []),
      ...(end && run.good ? [element("p", { class: "status" }, GOOD[run.good.kind](run.good.value))] : []));
  }));
  showTrust();
  const values = valuesOf(result.runs[0]);
  $("written").replaceChildren(...readModel(state.shownFormula).map((line) => draw(numbered(line, values))));
  $("each").hidden = !result.each.length;
  if (result.each.length) showEach(values);
  if (!$("panel-values").hidden) showValues();
}

/** Numbers of the law itself, such as a friction, are what somebody looks for. */
function soughtIn({ made, reading, learned }) {
  const inModel = new Set(reading.program.filter(([kind]) => kind === "name").map(([, name]) => name));
  return learned.filter((name) => (made ? name in made : !inModel.has(name)));
}

/** Every equation with the numbers of the first algorithm, and how far it is from being true. */
function showEach(values) {
  const { seen, each, equations } = state.result, count = seen.y.length, given = { ...values, ...seen.columns, y: Float64Array.from(seen.y) };
  const sought = soughtIn(state.result);
  const why = state.result.no_truth;
  $("each").replaceChildren(...(why ? [element("p", { class: "hint" }, `No reference solution: ${why}.`)] : []), ...(sought.length ? [element("h2", {}, "Estimated parameters"), element("p", { class: "sought" }, sought.map((name) => `${name} = ${short(values[name], 4)}`).join(", "))] : []), element("h2", {}, "Residual of each equation"), ...equations.map(({ text }, k) => {
    const mean = each[k](given, count).reduce((sum, v) => sum + v, 0) / count;
    let line;
    try { line = draw(numbered(read(text)[0], values)); } catch { line = text; }
    return element("div", { class: "equation-now", style: `--run:${colorOfEquation(k)}` }, element("i"), line, element("span", { title: "Root mean squared residual" }, `± ${short(Math.sqrt(mean), 2)}`));
  }));
}

/** A line in which every weight without an index is its number. */
function numbered(row, values) {
  const items = [];
  for (let i = 0; i < row.items.length;) {
    const item = row.items[i];
    if (!isWord(item)) { item.rows?.forEach((one) => numbered(one, values)); items.push(item); i++; continue; }
    let to = i;
    while (isWord(row.items[to])) to++;
    const word = row.items.slice(i, to).map(({ sign }) => sign).join(""), number = word.match(/^[\d.]*/)[0], name = word.slice(number.length);
    if (name in values && row.items[to]?.box !== "low") {
      const text = short(values[name], 3), shown = signs(text);
      if (number) items.push(...signs(`${number}·`));
      items.push(...(/[−×⁻]/.test(text) ? [boxOf("brackets", shown)] : shown));
    } else items.push(...row.items.slice(i, to));
    i = to;
  }
  row.items = items;
  return own(row);
}

function showValues() {
  const { runs, learned, fixed } = state.result, all = runs.map(valuesOf);
  $("values").replaceChildren(
    element("thead", {}, element("tr", {}, element("th", {}, "Weight"), element("th", {}, "Start"), ...runs.map((run) => element("th", { style: `--run:var(${run.color})` }, element("i", { class: "dot" }), run.name)))),
    element("tbody", {},
      ...learned.map((name, i) => element("tr", {}, element("td", {}, name), element("td", {}, short(runs[0].path[0][i], 6)), ...all.map((values) => element("td", {}, short(values[name], 6))))),
      ...Object.entries(fixed).map(([name, value]) => element("tr", { class: "still" }, element("td", {}, `${name}, fixed`), element("td", {}, short(value, 6)), ...runs.map(() => element("td", {}, short(value, 6)))))));
}

const keysOf = (pairs) => pairs.map(([color, text]) => element("span", { style: `--run:${color}` }, element("i"), text));

function drawCharts(k) {
  const { runs, learned, last, seen } = state.result, x = { title: "Step", range: [0, Math.max(last, 1)] }, more = { cursor: k, tooltip: true };
  const keys = runs.map((run) => [`var(${run.color})`, run.name]);
  const points = (list) => list.map((value, step) => [step, value]);
  if (!$("panel-cost").hidden) {
    const lines = runs.map((run) => ({ name: run.name, color: `var(${run.color})`, points: points(run.cost) }));
    const fresh = seen ? runs.map((run) => ({ name: `${run.name}, test`, color: `var(${run.color})`, points: points(run.new), faded: 0.4 })) : [];
    const checked = runs.filter(({ valid }) => valid).map((run) => ({ name: `${run.name}, validation`, color: `var(${run.color})`, points: points(run.valid), dashed: true }));
    const log = [...lines, ...fresh, ...checked].every((line) => line.points.every(([, value]) => value === null || value > 0));
    $("cost-keys").replaceChildren(...keysOf(keys), ...(seen ? [element("span", {}, "pale: test rows")] : []), ...(checked.length ? [element("span", {}, "dashed: validation rows")] : []));
    plot($("cost"), { x, y: { title: "Cost", log }, lines: [...fresh, ...checked, ...lines], ...more });
  }
  const { inside, equations, made } = state.result, first = runs[0], some = { run: first, k: at(first, k), last };
  if (inside && !$("panel-shares").hidden) drawShares({ inside, equations, ...some });
  // Only numbers that somebody has typed in are known. Those from a table are not.
  if (inside && !$("panel-found").hidden) drawFound({ sought: soughtIn(state.result), learned, real: state.result.spans && made, ...some });
  if (!$("panel-paths").hidden) {
    const [run] = runs;
    $("path-keys").replaceChildren(element("span", {}, `${run.name}:`), ...keysOf(learned.map((name, i) => [MORE[i % MORE.length], name])));
    plot($("paths"), { x, y: { title: "Weight" }, lines: learned.map((name, i) => ({ name, color: MORE[i % MORE.length], points: run.path.map((w, step) => [step, w[i]]) })), ...more, tooltip: learned.length < 9 });
  }
  if (!$("panel-slope").hidden) {
    document.querySelector("[data-keys]").replaceChildren(...keysOf(keys));
    plot($("slope"), { x, y: { title: "Gradient norm", log: true }, lines: runs.map((run) => ({ name: run.name, color: `var(${run.color})`, points: points(run.slope) })), ...more });
  }
  if (!$("panel-values").hidden) showValues();
}

/** The curve of the weights at the start, which somebody can move by hand. */
const byHand = () => ({ name: "Start", color: "var(--ink)", values: state.plan.weights, faded: 0.55 });

function showMap() {
  const { result } = state, { seen, runs, used, predict, truth, solves } = result, whose = $("whose").value, values = whose === "hand" ? state.plan.weights : valuesOf(runs[whose] ?? runs[0]);
  $("stage").classList.toggle("three", solves && !!truth);
  if (!sameWeights()) return;
  const found = (grid, count) => predict({ ...values, ...grid }, count), maps = [{ predict: found }];
  if (solves && truth) {
    const off = (grid, count) => { const right = truth(grid, count); return found(grid, count).map((v, i) => v - right[i]); }, most = (list) => list.reduce((top, v) => Math.max(top, Math.abs(v)), 0);
    maps[0].title = whose === "hand" ? "Initial weights" : (runs[whose] ?? runs[0]).name;
    maps.push({ title: result.solution, predict: truth }, { title: (list) => `Between them: up to ${short(most(list), 2)}`, predict: off, ends: (list) => [-most(list), most(list)] });
  }
  // Outside of its range an equation says nothing.
  const ranges = solves && Object.fromEntries((result.spans ?? []).map(({ name, low, high }) => [name, [low, high]]));
  drawMaps($("map"), { ranges, maps, rows: seen, names: [$("side0").value, $("side1").value], used, dots: result.reading.uses_y || !solves });
}

/** The training from inside: what the neurons add, where the law is broken, and one step in numbers. */
function showInside() {
  const { result } = state, { seen, runs, used, inside } = result, whose = $("whose").value, run = whose === "hand" ? null : runs[whose] ?? runs[0];
  if (!sameWeights() || !inside) return;
  const spans = Object.fromEntries(used.map((name) => { const own = result.spans?.find((one) => one.name === name), xs = seen.columns[name]; return [name, own ? [own.low, own.high] : [Math.min(...xs), Math.max(...xs)]]; }));
  const start = { ...result.fixed, ...Object.fromEntries(result.learned.map((name, i) => [name, runs[0].path[0][i]])) };
  drawInside({ ...result, spans, start, run, k: run ? at(run) : 0, values: run ? valuesOf(run) : state.plan.weights, sides: [$("side0").value, $("side1").value], look: state.look, onlook: redraw, end: run ? askedUpTo(at(run)) : null, others: run === runs[0] ? state.checked?.others ?? [] : [] });
}

/** While a changed formula waits for its answer, its weights do not fit the picture. */
const sameWeights = () => [...state.result.learned, ...Object.keys(state.result.fixed)].every((name) => name in state.plan.weights);

/** What the weights at the start cost, while one drags them. */
function showHand() {
  const { result, reading, plan } = state;
  if (!result || !reading || !reading.weights.every((name) => name in plan.weights)) return;
  const { seen } = result, count = seen?.y.length ?? 1;
  // Until the answer comes, the rows can still have the columns of the model before.
  if (reading.columns.length && !reading.columns.every((name) => name in (seen?.columns ?? {}))) return;
  const costs = reading.cost({ ...plan.weights, ...seen?.columns, y: seen ? Float64Array.from(seen.y) : 0 }, count);
  $("by-hand").textContent = `Cost here: ${short(costs.reduce((sum, cost) => sum + cost, 0) / count, 5)}${seen && result.rows > count ? `, on the first ${count} rows` : ""}`;
}

/** With one column the curves of the models. With several, what they predict against what is true. */
function drawFit() {
  const { seen, new: fresh, used, runs, predict, truth, solves, solution, reading } = state.result;
  if (!seen) return;
  const hand = sameWeights() ? [byHand()] : [], bare = solves && !reading.uses_y;
  if (used.length === 1) {
    const [name] = used, xs = seen.columns[name], low = Math.min(...xs), high = Math.max(...xs);
    const line = Float64Array.from({ length: 241 }, (_, i) => low + ((high - low) * i) / 240), ys = seen.y, room = 0.15 * (Math.max(...ys) - Math.min(...ys) || 1);
    plot($("guess-plot"), {
      x: { title: name }, y: { title: solves ? "p" : "y and the predictions", range: [Math.min(...ys) - room, Math.max(...ys) + room] },
      // Dots, or a model that is right would hide it.
      dots: [...(solves && truth ? [{ above: true, color: "var(--run-5)", radius: 2.5, points: Array.from(truth({ [name]: line }, line.length), (v, i) => [line[i], v]).filter((_, i) => i % 6 === 0) }] : []), ...(bare ? [] : [{ points: xs.map((x, i) => [x, ys[i]]), color: "var(--soft)", radius: 2.5, opacity: 0.55 }])],
      lines: [...(solves && truth ? [{ name: solution, color: "var(--run-5)", points: [] }] : []), ...hand, ...runs.map((run) => ({ name: run.name, color: `var(${run.color})`, values: valuesOf(run) }))].map(({ values, ...one }) => { if (!values) return one; const found = predict({ ...values, [name]: line }, line.length); return { ...one, points: Array.from(line, (x, i) => [x, found[i]]) }; }), legend: true,
    });
    return;
  }
  const most = Math.floor(400 / runs.length), ys = fresh.y.slice(0, most), low = Math.min(...ys), high = Math.max(...ys), room = 0.1 * (high - low || 1);
  plot($("guess-plot"), {
    x: { title: "True y of a test row", range: [low - room, high + room] }, y: { title: "Prediction. On the line it is exact.", range: [low - 2 * room, high + 2 * room] },
    lines: [{ name: "right", color: "var(--soft)", points: [[low - room, low - room], [high + room, high + room]] }],
    dots: runs.map((run) => { const found = predict({ ...valuesOf(run), ...Object.fromEntries(used.map((name) => [name, Float64Array.from(fresh.columns[name].slice(0, most))])) }, ys.length); return { above: true, color: `var(${run.color})`, radius: 3, opacity: 0.7, points: ys.map((y, i) => [y, found[i]]) }; }),
  });
}

function showView(view) {
  $("space").hidden = view !== "space";
  $("guess").hidden = view !== "fit";
  $("map").hidden = view !== "map";
  for (const part of document.querySelectorAll(".in-space")) part.hidden = view !== "space";
  $("inside").hidden = view !== "inside";
  $("stage").classList.toggle("open", view === "inside");
  $("sides").hidden = !(view === "map" || (view === "inside" && state.result?.used.length > 1));
  $("whose").hidden = !["map", "inside"].includes(view);
  $("which-law").hidden = true;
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
  showEquations();
  for (const field of FIELDS) bring(field);
  showGoal();
  showSmall();
  for (const radio of document.getElementsByName("source")) radio.checked = radio.value === plan.data.kind;
  $("made").hidden = plan.data.kind !== "made";
  $("table").hidden = plan.data.kind !== "table";
  const controls = (list, from = plan.data) => list.map((control) => {
    const set = (value) => {
      from[control.name] = value;
      if (control.name === "features") { palette.show(); showRelated(); }
      if (control.name === "rows") showSplit();
      changed();
    };
    return control.options ? choice(control, from[control.name], set) : slider(control, from[control.name], set);
  });
  const showRelated = () => { $("more-controls").querySelector("[data-name=related]").hidden = columns().length < 2; };
  $("data-controls").replaceChildren(...controls(MADE));
  $("more-controls").replaceChildren(...controls(MORE_MADE));
  showRelated();
  showSpans();
  $("training-controls").replaceChildren(...controls(TRAINING, plan));
  const spreads = () => { $("spread").lastElementChild.hidden = ["xavier", "he"].includes(plan.draws); };
  $("spread").replaceChildren(choice({ name: "draws", label: "Random start", options: Object.entries(DRAWS).map(([name, { label }]) => ({ name, label })) }, plan.draws, (value) => { plan.draws = value; spreads(); remember(); }), slider(amount("spread", "Spread of the initial weights around 0", 0.1, 10, { fine: true }), plan.spread, (value) => { plan.spread = value; remember(); }));
  spreads();
  $("table-controls").replaceChildren(...controls(HELD));
  showSplit();
  $("table-more").hidden = !state.table;
  $("target").replaceChildren(...(state.table?.columns ?? []).map(({ name, label }) => element("option", { value: name, selected: name === plan.data.target }, label)));
  $("steps-control").replaceChildren(slider(amount("steps", "Steps", 10, 2000, { whole: true, fine: true }), plan.steps, (value) => { plan.steps = value; update(); }));
  showWeights();
  showWalkers();
  palette.show();
}

/** Which rows are for training, validation and testing. Made data is tested on new rows, and an equation has nothing to validate. */
function showSplit() {
  const { data } = state.plan, table = data.kind === "table", learns = withData(state.plan), parts = [...(learns ? ["validation"] : []), ...(table ? ["test"] : [])];
  $("made-split").replaceChildren();
  $("table-split").replaceChildren();
  if (!parts.length || (table && !state.table)) return;
  $(table ? "table-split" : "made-split").append(splitOf({
    rows: table ? state.table.kept.length : data.rows, parts, shares: { validation: Math.round(100 * data.validation), test: Math.round(100 * data.share) }, note: table ? "" : "Test: 500 new rows from the same formula.", curves: alone ? null : () => showScreen("loss", { look: "split" }),
    onset: ({ validation, test }) => { data.validation = validation / 100; if (table) data.share = test / 100; changed(); },
  }));
}

/** A slider and a number for every weight. The picture follows while one drags. */
function showWeights() {
  const { plan } = state;
  $("weights").replaceChildren(...Object.entries(plan.weights).map(([name, value]) => {
    const far = Math.max(3, 2 * Math.abs(value)), drag = element("input", { type: "range", min: -far, max: far, step: far / 300, value, "aria-label": `${name}, slider` });
    const exact = element("input", { type: "number", step: "any", required: true, value, "aria-label": `Initial value of ${name}` });
    drag.addEventListener("input", () => {
      fill(drag);
      exact.value = plan.weights[name] = Number(drag.valueAsNumber.toFixed(3));
      follow();
    });
    drag.addEventListener("change", () => changed());
    exact.addEventListener("change", () => {
      if (!exact.reportValidity()) return;
      drag.value = plan.weights[name] = exact.valueAsNumber;
      fill(drag);
      changed();
    });
    fill(drag);
    return element("div", { class: "weight" }, element("span", { title: name }, draw(read(name)[0])), exact,
      element("label", { title: "If unchecked, it stays fixed" }, element("input", { type: "checkbox", checked: !plan.fixed.includes(name), "aria-label": `Train ${name}`, onchange: (event) => {
        const fixed = event.target.checked ? plan.fixed.filter((other) => other !== name) : [...plan.fixed, name];
        if (fixed.length === Object.keys(plan.weights).length) { event.target.checked = true; return say("At least one weight has to be trained."); }
        plan.fixed = fixed;
        changed();
      } }), "learn"), drag);
  }));
  showHand();
}

/** Somebody drags a weight: its curve or its map moves with it. */
function follow() {
  showHand();
  if (!state.result?.seen) return;
  if (state.playing) play(false);
  if (!$("map").hidden || !$("inside").hidden) $("whose").value = "hand";
  else if (!$("space").hidden && state.result.used.length === 1) showView("fit");
  redraw();
}

// ---- The formulas, as symbols and as text

const FIELDS = [
  { name: "formula", get: () => state.plan.formula, set: (text) => { state.plan.formula = text; } },
  { name: "loss", get: () => state.plan.loss, set: (text) => { state.plan.loss = text; } },
  { name: "rule", get: () => state.plan.data.formula, set: (text) => { state.plan.data.formula = text; } },
];

/** Brings what the plan says into both ways of writing. Text whose brackets do not close stays text. */
function bring({ name, get }) {
  $(name).value = get();
  try { editors[name].set(get()); } catch { writing("text"); }
}

function writing(how) {
  document.body.dataset.writing = how;
  for (const radio of document.getElementsByName("writing")) radio.checked = radio.value === how;
}

let waiting = null;
/** A formula was changed by hand. As long as a box is empty nothing can be calculated. */
function edited(field, text) {
  clearTimeout(waiting);
  waiting = null;
  if (state.plan.turn) stepOut();
  field.set(text);
  $(field.name).value = text;
  if (field.name === "loss") showGoal();
  // An equation can do without a known solution, so that field may stay empty.
  const may = (name) => name === "rule" && state.plan.equations.length && !withData(state.plan) && !state.plan.data.formula;
  const open = Object.entries(editors).some(([name, editor]) => editor.open && editor.host.offsetParent && !may(name));
  $("problem").textContent = "";
  if (open) { $("read").textContent = "Fill the empty boxes. Tab moves to the next one."; return; }
  $("example").value = "";
  $("example-text").textContent = "";
  waiting = setTimeout(() => { waiting = null; changed(); }, WAIT);
}

function showGoal() {
  const { plan } = state, goal = plan.law ? "solve" : plan.loss || plan.equations.length ? "learn" : "lowest", learn = goal !== "lowest";
  for (const radio of document.getElementsByName("goal")) radio.checked = radio.value === goal;
  $("data-part").hidden = !learn;
  $("losses").hidden = !learn;
  $("loss-part").hidden = !withData(plan);
  $("equations").hidden = !learn;
  $("equations-name").textContent = plan.law ? "Terms of the cost" : plan.equations.length ? "Added to the cost: weight × squared residual" : "Differential equation in the cost";
  $("no-data").hidden = !plan.equations.length && !plan.law;
  const names = columns(), [one, other] = names, short = names.every((name) => name.length === 1);
  $("new-equation").placeholder = !short ? `diff(p, ${one}) = 2 * ${one}` : other ? `u_${names.at(-1)} = 0.2 u_${one}${one}` : "u'' + 0.6u' + 4u = 0 or u(0) = 1";
  // What somebody writes comes first, and what is made from it below.
  const law = !!plan.law, sheet = $("goals").closest(".sheet"), active = document.activeElement;
  if (law === $("own-law").hidden) {
    if (law) sheet.querySelector(".top").after($("goals").parentElement, $("own-law"));
    else $("formula").after($("goals").parentElement, $("own-law"));
    if (sheet.contains(active)) active.focus();
  }
  $("own-law").hidden = !law;
  $("bench").classList.toggle("closed", law && !!state.closed);
  $("made-of").setAttribute("aria-expanded", !state.closed);
  $("made-of").lastElementChild.textContent = `Generated: a network with ${Object.keys(plan.weights).length - plan.fixed.length} weights and ${plan.equations.length} ${plan.equations.length === 1 ? "equation" : "equations"}`;
  const places = learn && !withData(plan);
  nameOfPart($("data-part"), places ? "Collocation points" : "Data");
  $("rule-name").textContent = places ? "A known solution. If empty, it is computed numerically" : "The true y, without noise";
  $("losses").value = !withData(plan) && plan.equations.length ? "none" : state.catalog.losses.some((loss) => same(loss.formula, plan.loss)) ? state.catalog.losses.find((loss) => same(loss.formula, plan.loss)).formula : "";
  $("formula-field").querySelector(".line:last-child .front")?.replaceChildren(learn ? "p =" : "cost =");
  $("rule-field").querySelector(".front").replaceChildren(places ? "p =" : "y =");
  showSplit();
  $("modes").hidden = goal !== "learn";
  if (goal !== "learn" && plan.mode === "test") showMode("build");
}

/** Building a model, or testing it against ready ones. */
function showMode(mode) {
  const test = mode === "test", { plan } = state;
  plan.mode = mode;
  if (test) play(false);
  document.body.dataset.mode = mode;
  for (const radio of document.getElementsByName("mode")) radio.checked = radio.value === mode;
  const small = test || folds();
  $("bench").classList.toggle("folded", small);
  $("small-formula").hidden = !small;
  showSmall();
  $("small-formula").title = test ? "Back to building it" : "Open it to change the formula";
  if (test) showTest(); else { leaveTest(); if (state.result) redraw(); }
  remember();
}
// ---- Equations that the prediction has to fulfil

/** The columns get a name and a range each. */
function nameColumns() {
  const { data } = state.plan;
  data.columns ??= columns().map((name) => ({ name, low: -data.reach, high: data.reach }));
}

// What the network was made from. If it is another now, everything is made again.
const signed = ({ text, neurons, layers }) => [text.trim(), neurons, layers].join("|");

/** Makes the network, the conditions, the columns and the first weights from a typed-in equation. */
async function setUp(plan) {
  const { law, data } = plan, wanted = signed(law), table = data.kind === "table";
  let answer;
  try {
    answer = await post("set_up_equation", { text: law.text, neurons: law.neurons, layers: law.layers, table, columns: table ? [] : data.columns ?? [] });
  } catch (error) {
    if (error instanceof ApiError) { $("problem").textContent = error.message; $("law").setAttribute("aria-invalid", "true"); }
    throw error;
  }
  $("law").removeAttribute("aria-invalid");
  if (plan !== state.plan || signed(law) !== wanted) return false;
  const absent = table && answer.columns.find(({ name }) => !columns().includes(name));
  if (absent) {
    const text = `The equation depends on ${absent.name}, but the table has no such column. Its columns: ${columns().join(", ")}`;
    $("problem").textContent = text;
    throw new ApiError(text);
  }
  Object.assign(law, { made: wanted, unknowns: answer.unknowns, notes: answer.notes, touched: false });
  Object.assign(plan, { formula: answer.formula, equations: answer.equations, weights: answer.weights, fixed: answer.fixed, constants: answer.constants, axes: null, sides: null, show: "inside" });
  // A solution somebody typed in belonged to the equation before.
  if (!table) Object.assign(data, { columns: answer.columns, formula: "" });
  open(plan);
  showView(plan.show);
  return true;
}

function showLaw() {
  const { plan: { law, formula } } = state, unknowns = law?.unknowns ?? [];
  if (document.activeElement !== $("law")) $("law").value = law?.text ?? "";
  $("neurons").value = law?.neurons ?? 8;
  $("layers").value = law?.layers ?? 1;
  $("law-notes").textContent = (law?.notes ?? []).join(" ");
  showPieces();
  $("shown-part").hidden = unknowns.length < 2;
  $("shown").replaceChildren(...unknowns.map((name) => element("option", { value: name, selected: formula.split("\n").at(-1).trim() === name }, name)));
}

/** Another range moves the conditions at its ends, unless somebody has written them by hand. */
function moved() {
  const { law } = state.plan;
  if (law && !law.touched) law.made = "";
  changed();
}

function connectLaw() {
  $("made-of").addEventListener("click", () => { state.closed = !state.closed; showGoal(); });
  let typing;
  const again = () => {
    clearTimeout(typing);
    const text = $("law").value, { plan } = state;
    if (!text.trim() || !$("neurons").reportValidity()) return;
    const law = { ...plan.law, text, neurons: $("neurons").valueAsNumber, layers: Number($("layers").value) };
    if (plan.law && signed(law) === signed(plan.law)) return;
    plan.law = law;
    $("example").value = "";
    $("example-text").textContent = "";
    changed();
  };
  $("law").addEventListener("input", () => { clearTimeout(typing); typing = setTimeout(again, 1.5 * WAIT); });
  for (const id of ["law", "neurons", "layers"]) $(id).addEventListener("change", again);
  $("pieces").addEventListener("change", (event) => { state.plan.pieces = Number(event.target.value); showPieces(); changed(); });
  $("shown").addEventListener("change", (event) => {
    const { plan } = state;
    plan.formula = [...plan.formula.split("\n").slice(0, -1), event.target.value].join("\n");
    bring(FIELDS[0]);
    changed();
  });
}

function beginToSolve(before) {
  const { plan } = state;
  if (plan.data.kind === "table") plan.data.scaled = false;
  // The rule and the noise were those of the data.
  else Object.assign(plan.data, { columns: null, formula: "", noise: 0, outliers: 0, rows: 150 });
  plan.law = { text: "u'' + 0.6u' + 4u = 0", neurons: 8, layers: 1, ...before, made: "" };
  Object.assign(plan, { walkers: [{ algorithm: "LBFGS", settings: { ...fresh("LBFGS").settings, memory: 20 } }], steps: 800, batch: 0 });
  showAll();
}

function showScaled() {
  const { plan } = state, units = inUnits(plan);
  Object.assign($("scaled"), { checked: isScaled(plan), disabled: units });
  $("about-scaled").hidden = !units;
}

function showEquations() {
  showScaled();
  const { plan } = state;
  for (const name of Object.keys(editors)) if (/^eq/.test(name)) delete editors[name];
  if (/^eq/.test(state.field) && !(Number(state.field.slice(2)) < plan.equations.length)) state.field = "formula";
  $("equation-list").replaceChildren(...plan.equations.map((equation, k) => {
    const label = `Equation ${k + 1}`, host = element("div", { class: "as-symbols", "aria-label": label });
    const field = { name: `eq${k}`, get: () => equation.text, set: (text) => { equation.text = text; if (plan.law) plan.law.touched = true; } };
    const typed = element("input", { type: "text", id: field.name, class: "as-text", value: equation.text, "aria-label": `${label} as text`, maxlength: 1000, spellcheck: "false", autocapitalize: "off" });
    const line = element("div", { class: "equation" }, host, typed,
      element("label", { title: "Weight of this equation in the cost" }, "×", element("input", { type: "number", min: 0, max: 1e6, step: "any", required: true, value: equation.weight, "aria-label": `Weight of equation ${k + 1}`, onchange: (event) => { if (event.target.reportValidity()) { equation.weight = event.target.valueAsNumber; changed(); } } })),
      element("button", { type: "button", class: "remove", "aria-label": `Remove equation ${k + 1}`, disabled: plan.equations.length < 2 && (!!plan.law || !plan.loss), onclick: () => { plan.equations.splice(k, 1); plan.offEquations = {}; if (!plan.equations.length) plan.with_data = null; showEquations(); showGoal(); changed(); } }, "×"));
    addEditor(field, host, typed);
    try { editors[field.name].set(equation.text); } catch { writing("text"); }
    return line;
  }));
  $("new-part").hidden = plan.equations.length > 15;
  showLaw();
}

/** Name, beginning and end of every column that a rule makes. */
function showSpans() {
  const { data } = state.plan, named = !!data.columns;
  $("name-columns").hidden = named;
  for (const name of ["features", "reach"]) $("data-controls").querySelector(`[data-name=${name}]`).hidden = named;
  if (!named) return $("spans").replaceChildren();
  const box = (column, key, what) => element("input", { type: key === "name" ? "text" : "number", step: "any", required: true, readonly: key === "name" && !!state.plan.law, value: column[key], maxlength: 20, title: what, "aria-label": `${what} of ${column.name}`, onchange: (event) => {
    if (!event.target.reportValidity()) return;
    column[key] = key === "name" ? event.target.value.trim() : event.target.valueAsNumber;
    palette.show();
    if (key === "name") changed(); else moved();
  } });
  const kinds = { even: "real", whole: "integer", two: "binary" }, kindOf = (column) => element("select", { "aria-label": `Values of ${column.name}`, title: "Real numbers, integers, or only the two ends", onchange: ({ target }) => { column.kind = target.value; changed(); } }, ...Object.entries(kinds).map(([value, label]) => element("option", { value, selected: value === (column.kind ?? "even") }, label)));
  $("spans").replaceChildren(...data.columns.map((column, k) => element("div", { class: "span" }, box(column, "name", "Name"), "from", box(column, "low", "Start"), "to", box(column, "high", "End"), ...(state.plan.law ? [] : [kindOf(column)]),
    element("button", { type: "button", class: "remove", "aria-label": `Remove ${column.name}`, disabled: data.columns.length < 2 || !!state.plan.law, onclick: () => { data.columns.splice(k, 1); showAll(); changed(); } }, "×"))),
  element("button", { type: "button", hidden: data.columns.length > 5 || !!state.plan.law, onclick: () => {
    const free = ["x", "t", "z", "r", "q", "u", "s"].find((name) => !columns().includes(name) && !(name in state.plan.weights)) ?? `x${data.columns.length + 1}`;
    data.columns.push({ name: free, low: 0, high: 1 });
    showAll();
    changed();
  } }, "Add a column"));
}

/** Puts the model and the cost of an example onto a table of one's own. Says what is missing if its columns are others. */
function fitted(plan, data) {
  const { law } = plan, wanted = plan.data.columns?.map(({ name }) => name) ?? (plan.data.features === 1 ? ["x"] : Array.from({ length: plan.data.features }, (_, k) => `x${k + 1}`)), there = columns();
  const many = there.length > 6 ? `${there.slice(0, 6).join(", ")} and ${there.length - 6} more` : there.join(", ");
  if (!law && /softplus/.test(plan.loss) && !state.table.two) return `needs a target of 0 and 1, and ${data.target} has other values`;
  if (wanted.some((name) => !there.includes(name))) {
    // As many others take their places, one after the other, unless a sum runs over them.
    if (law || wanted.length !== there.length || /\bx\[/.test(plan.formula)) return `needs the columns ${wanted.length > 4 ? `${wanted[0]} to ${wanted.at(-1)}` : wanted.join(", ")}. Your table has ${many}`;
    const renamed = (text) => text.replace(/[A-Za-z_]\w*/g, (word) => (wanted.includes(word) ? there[wanted.indexOf(word)] : word));
    Object.assign(plan, { formula: renamed(plan.formula), loss: renamed(plan.loss), equations: plan.equations.map((one) => ({ ...one, text: renamed(one.text) })) });
  }
  plan.data = { ...structuredClone(data), scaled: law ? false : data.scaled, added: [] };
  return "";
}

const same = (one, other) => one.replace(/\s/g, "") === other.replace(/\s/g, "");

/** Whether somebody has made the part above the pictures small. */
/** The lab begins with one line, and the page by itself with the open formula. Each remembers its own. */
const FOLDED = alone ? "playground-alone-folded" : "playground-folded";
function folds() {
  try { const kept = localStorage.getItem(FOLDED); return alone ? !!kept : kept !== "" || phone.matches; } catch { return !alone; /* Then the lab begins with one line. */ }
}

/** Makes the formula and its signs a single line, or opens them again. */
function folded(small) {
  $("bench").classList.toggle("folded", small);
  $("fold").setAttribute("aria-expanded", !small);
  $("small-formula").hidden = !small;
  if (small) showSmall();
  try { localStorage.setItem(FOLDED, small ? "1" : ""); } catch { /* Not every browser keeps things. */ }
}
function showSmall() {
  if ($("small-formula").hidden) return;
  const { plan } = state, learns = plan.loss || plan.equations.length, sign = (text) => element("span", { class: "sign" }, text);
  const drawn = (text, lines = () => read(text)) => { try { return lines().map((line) => draw(line)); } catch { return [text]; } };
  const model = drawn(plan.formula, () => readModel(plan.formula)), last = model.pop(), cost = learns ? costTerms(plan) : [];
  $("small-formula").replaceChildren(
    element("div", { class: "of-model", title: "The model" }, ...model, element("span", { class: "line" }, sign(learns ? "p =" : "cost ="), last), ...(state.result?.kind && state.shownFormula === plan.formula ? [element("small", {}, state.result.kind.name)] : [])),
    ...(learns ? [element("div", { class: "of-cost", title: "The cost: mean over the training rows" }, element("span", { class: "line" }, sign("cost ="), ...cost.flatMap((text, k) => [...(k ? [sign("+")] : []), ...drawn(text)])))] : []));
}

/** What the model is, as far as its mathematics proves it, and where the cost is lowest if that can be calculated. */
function showKind() {
  const { kind, exact } = state.result;
  $("kind").textContent = [kind ? `${kind.name}.` : "", exact ? `Quadratic cost: exact minimum ${short(exact.cost, 5)}${exact.unique ? ` at ${Object.entries(exact.weights).slice(0, 6).map(([name, w]) => `${name} = ${short(w, 4)}`).join(", ")}${Object.keys(exact.weights).length > 6 ? ", …" : ""}` : ", for more than one set of weights"}.` : ""].join(" ").trim();
}

/** What is added up in the cost, as text: the term of the data, every equation with its weight, and the penalties. */
function costTerms(plan) {
  const loss = lossOf(plan), sum = /[^(,^*/\s]\s*[+-](?![^(]*\))/;
  const squared = ({ text, weight }) => {
    const [left, right = "0"] = text.split("=").map((one) => one.trim()), none = Number(right) === 0;
    return `${weight === 1 ? "" : `${weight}*`}(${left}${none ? "" : /^-/.test(right) && !sum.test(right.slice(1)) ? ` + ${right.slice(1).trim()}` : ` - ${sum.test(right) || /^[+-]/.test(right) ? `(${right})` : right}`})^2`;
  };
  return [...(loss ? [loss] : []), ...plan.equations.filter(({ weight }) => weight).map(squared), ...(plan.l1 ? [`${plan.l1}*abs(w)`] : []), ...(plan.l2 ? [`${plan.l2}*abs(w)^2`] : [])];
}

const editors = {}, palette = {};
/** A field for a formula, as boxes in `host` and as text in `typed`. */
function addEditor(field, host, typed, front) {
  const editor = editors[field.name] = new Editor(host, { lines: field.name === "formula", front, onchange: () => edited(field, editor.text) });
  host.addEventListener("focus", () => { if (state.field !== field.name) { state.field = field.name; palette.show(); } });
  typed.addEventListener("change", (event) => {
    field.set(event.target.value.trim());
    try { editor.set(field.get()); } catch { /* The backend says what is wrong with it. */ }
    if (field.name === "loss") showGoal();
    $("example").value = "";
    changed();
  });
}

function connectFormulas() {
  const learns = () => state.plan.loss || state.plan.equations.length, fronts = { formula: () => (learns() ? "p =" : "cost ="), loss: () => "cost =", rule: () => (state.plan.equations.length ? "p =" : "y =") };
  for (const field of FIELDS) addEditor(field, $(`${field.name}-field`), $(field.name), fronts[field.name]);
  $("formula").addEventListener("keydown", (event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); event.target.dispatchEvent(new Event("change")); } });
  const made = new Palette($("palette-tabs"), $("palette"), () => ({ editor: editors[state.field ?? "formula"], columns: columns(), weights: state.field === "rule" ? [] : Object.keys(state.plan.weights), cost: state.field === "loss" || /^eq/.test(state.field) }));
  palette.show = () => made.show();
  for (const way of ["undo", "redo"]) $(way).addEventListener("click", () => {
    const editor = editors[state.field ?? "formula"];
    editor[way]();
    // One goes on writing where one was.
    editor.host.focus();
  });
  $("fold").addEventListener("click", () => folded(!$("bench").classList.contains("folded")));
  $("small-formula").addEventListener("click", () => { if (state.plan.mode === "test") return showMode("build"); folded(false); editors.formula.host.focus(); });
  if (folds()) folded(true);
  for (const radio of document.getElementsByName("mode")) radio.addEventListener("change", () => showMode(radio.value));
  connectTest({ plan: () => state.plan, body: () => asked(state.plan), learner: () => nameOf(state.plan.walkers[0], [state.plan.walkers[0]]), busy: () => working || waiting !== null, changed: remember,
    learnWith: (name) => { state.plan.walkers[0] = fresh(name); showWalkers(); changed(); } });
  for (const radio of document.getElementsByName("writing")) radio.addEventListener("change", () => {
    writing(radio.value);
    for (const field of FIELDS) bring(field);
  });
  const setLoss = (value) => { state.plan.loss = value; bring(FIELDS[1]); showGoal(); changed(); };
  $("losses").addEventListener("change", ({ target: { value } }) => {
    if (value !== "none") state.plan.with_data = state.plan.equations.length ? true : null;
    else state.plan.with_data = false;
    setLoss(value === "none" ? state.plan.loss : value);
  });
  let last = "", solved = null;
  const addEquation = async () => {
    const { plan } = state, typed = $("new-equation").value.trim(), text = typed || (plan.law ? `at(p, ${columns().at(-1)}, 0) = 0` : "");
    if (!text) return $("new-equation").focus();
    if (!text.includes("=")) { $("problem").textContent = `An equation has two sides: ${text} = 0`; return; }
    // What cannot be read stays in its field, and the model goes on without it.
    try { await post("read_model", { formula: plan.formula, loss: lossOf(plan), columns: columns(), equations: [...plan.equations, { text, weight: 1 }] }); } catch (error) {
      if (!(error instanceof ApiError)) throw error;
      $("problem").textContent = error.message;
      return $("new-equation").setAttribute("aria-invalid", "true");
    }
    if (plan !== state.plan) return;
    $("new-equation").removeAttribute("aria-invalid");
    $("problem").textContent = "";
    // The model and its data stay, and the equation is added to what they cost. Values at one place count more, or a network ignores them.
    if (!plan.equations.length) plan.with_data = withData(plan);
    plan.equations.push({ text, weight: /^(at\s*\(|[a-z]\w*'*\s*\(\s*-?[\d.]+\s*\)\s*=)/i.test(text) ? 10 : 1 });
    if (plan.law) plan.law.touched = true;
    $("new-equation").value = "";
    showEquations();
    showGoal();
    changed();
    if (!typed) editors[`eq${plan.equations.length - 1}`].host.focus();
  };
  $("add-equation").addEventListener("click", addEquation);
  $("new-equation").addEventListener("keydown", (event) => { if (event.key === "Enter") { event.preventDefault(); addEquation(); } });
  $("name-columns").addEventListener("click", () => { nameColumns(); showAll(); changed(); });
  for (const radio of document.getElementsByName("goal")) radio.addEventListener("change", () => {
    const { plan } = state;
    last = plan.loss || last;
    solved = plan.law ?? solved;
    if (radio.value !== "solve" && plan.data.kind !== "table" && !plan.data.formula) plan.data.formula = `sin(${columns()[0]})`;
    Object.assign(plan, { equations: [], law: null, constants: {}, with_data: null });
    if (radio.value === "solve") beginToSolve(solved);
    else { showEquations(); bring(FIELDS[2]); showSpans(); }
    setLoss(radio.value === "lowest" ? "" : last || state.catalog.losses[0].formula);
  });
}

function fresh(name) {
  const kind = state.catalog.algorithms.find((a) => a.name === name);
  if (name === "OwnRule") { const { rule, parameters } = state.catalog.rules[0]; return { algorithm: name, settings: { rule, ...parameters } }; }
  return { algorithm: name, settings: Object.fromEntries(kind.hyperparameters.map((h) => [h.name, h.default])) };
}

function showWalkers() {
  const { plan } = state, usable = state.catalog.algorithms.filter((a) => a.any_count && (plan.learns !== false || !a.needs_data));
  $("walkers").replaceChildren(...plan.walkers.map((walker, i) => {
    const kind = algorithm(walker), own = kind.family === "Custom", set = (name, value) => { walker.settings[name] = value; update(); };
    const list = own ? Object.keys(walker.settings).filter((name) => name !== "rule").map((name) => ({ name, label: name, low: -1e6, high: 1e6 })) : wanted(kind.hyperparameters, (name) => walker.settings[name] ?? kind.hyperparameters.find((h) => h.name === name).default);
    const now = (h) => walker.settings[h.name] ?? h.default;
    return element("div", { class: "walker", "data-of-kind": kind.name, style: `--run:var(${COLORS[i]})` },
      element("div", { class: "top" }, element("i", { class: "dot" }),
        element("select", { "aria-label": "Algorithm", onchange: (event) => { plan.walkers[i] = fresh(event.target.value); showWalkers(); update(); } }, ...menuOf(usable, walker.algorithm)),
        ...(plan.walkers.length > 1 ? [element("button", { type: "button", class: "remove", "aria-label": `Remove ${kind.label}`, onclick: () => leave(i) }, "×")] : [])),
      element("p", { class: "hint" }, kind.description), ...(own ? [ruleOf(walker, changeRule)] : []),
      ...list.map((h) => (h.options ? choice(h, now(h), (value) => { set(h.name, value); showWalkers(); })
        : element("label", { class: "row", "data-name": h.name }, h.label, element("input", { type: "number", min: h.low, max: h.high, step: h.whole ? 1 : "any", required: true, value: now(h), onchange: (event) => { if (event.target.reportValidity()) set(h.name, event.target.valueAsNumber); } })))));
  }));
  $("add").hidden = plan.walkers.length >= COLORS.length;
  showChecked(...plan.walkers.map((walker) => ({ name: algorithm(walker).label, subject: `algorithm ${walker.algorithm}` })));
  showCompany({
    members: plan.walkers.map((walker, i) => ({ name: nameOf(walker, plan.walkers), color: COLORS[i], leave: plan.walkers.length > 1 ? () => leave(i) : null })),
    what: "Add an algorithm", menu: plan.walkers.length < COLORS.length ? menuOf(usable) : null, join,
  });
}

/** One step back or on. Numbers that stand at the present step go with the ball. */
function jump(change) {
  play(false);
  const at = Math.floor(state.time), open = scene.note.shown, along = open && open.k === Math.min(at, scene.runs[open.i].cost.length - 1);
  setTime(at + change);
  if (along) scene.openStep(open.i, Math.min(Math.floor(state.time), scene.runs[open.i].cost.length - 1));
}

function join(name) {
  stepOut();
  state.plan.walkers.push(fresh(name));
  showWalkers();
  update();
}

/** From the library: one more algorithm on the same model, the same cost and the same data. */
function addAlgorithm(name) {
  const { plan } = state, { label } = state.catalog.algorithms.find((one) => one.name === name);
  if (plan.walkers.length >= COLORS.length) return say(`There are ${COLORS.length} algorithms already. Remove one in the settings first.`);
  join(name);
  say(`${label} trains your model on your cost.`);
}

function leave(i) {
  stepOut();
  state.plan.walkers.splice(i, 1);
  showWalkers();
  update();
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

function connect() {
  const { catalog } = state;
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  const groups = [["Models", ([, , plan]) => !plan.law], ["Equations, solved by a network", ([, , plan]) => plan.law]];
  $("example").append(...groups.map(([label, fits]) => element("optgroup", { label }, ...EXAMPLES.flatMap((one, i) => (fits(one) ? [element("option", { value: i }, one[0])] : [])))));
  $("example").addEventListener("change", (event) => {
    const [name, text, given] = EXAMPLES[event.target.value], plan = planOf(given), { table, plan: was } = state, lack = was.data.kind === "table" && table ? fitted(plan, was.data) : "";
    if (lack) { event.target.value = ""; return say(`${name} ${lack}. Your data and your model are as they were.`); }
    replaced(name, plan, was.data.kind === "table" && table ? "Model, cost and algorithms of the example, on your own table." : text);
  });
  $("losses").append(...catalog.losses.map(({ label, formula }) => element("option", { value: formula }, label)));
  connectFormulas();
  connectLaw();
  $("shuffle").addEventListener("click", () => {
    const { weights, fixed, draws, spread } = state.plan, { draw } = DRAWS[draws];
    for (const name of Object.keys(weights)) {
      const [from, to] = state.reading?.fans[name] ?? [1, 1], bias = !from && ["xavier", "he"].includes(draws);
      if (!fixed.includes(name)) weights[name] = bias ? 0 : Number(draw(from, to, spread).toFixed(draws === "uniform" ? 2 : 4));
    }
    showWeights();
    changed();
  });
  $("take").addEventListener("click", () => {
    if (!state.result || !sameWeights()) return;
    for (const [name, value] of Object.entries(valuesOf(state.result.runs[0]))) state.plan.weights[name] = Number(value.toPrecision(6));
    showWeights();
    changed();
  });
  for (const k of [0, 1]) $(`side${k}`).addEventListener("change", () => { state.plan.sides = [$("side0").value, $("side1").value]; for (const j of [0, 1]) for (const option of $(`side${j}`).options) option.disabled = option.value === state.plan.sides[1 - j]; redraw(); remember(); });
  $("whose").addEventListener("change", redraw);
  $("which-law").addEventListener("change", redraw);
  for (const radio of document.getElementsByName("source")) {
    radio.addEventListener("change", () => {
      state.plan.data.kind = radio.value;
      if (radio.value === "table" && !state.table) { $("made").hidden = true; $("table").hidden = false; return; }
      beginWith(columns());
    });
  }
  $("file").addEventListener("change", readFile);
  $("target").addEventListener("change", (event) => {
    const { labels, columns: found, sheet } = state.table, { from } = labels[found.findIndex(({ name }) => name === event.target.value)];
    changeSheet((one) => { one.target = from; one.columns[from].use = true; }, `target ${sheet.columns[from].name}`);
  });
  $("scaled").addEventListener("change", (event) => { state.plan.data.scaled = event.target.checked; changed(); });
  $("add").addEventListener("click", () => {
    const { walkers } = state.plan, next = ["LBFGS", "Adam", "Momentum", "CMAES"].find((name) => !walkers.some((w) => w.algorithm === name));
    join(next ?? "Adam");
  });
  for (const radio of document.getElementsByName("show")) radio.addEventListener("change", () => { state.plan.show = radio.value; showView(radio.value); redraw(); remember(); });
  for (const id of ["axis0", "axis1"]) $(id).addEventListener("change", () => { state.plan.axes = [$("axis0").value, $("axis1").value]; update(); });
  $("cut").addEventListener("click", () => {
    const { result } = state, time = Math.floor(state.time), [run] = result.runs;
    play(false);
    state.through = Object.fromEntries(result.learned.map((name, i) => [name, run.path[at(run, time)][i]]));
    update(() => setTime(time));
  });
  $("check").addEventListener("click", check);
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => { play(false); setTime(0); });
  connectSteps(jump);
  $("time").addEventListener("input", (event) => { const time = Math.round(event.target.valueAsNumber); play(false); setTime(time); });
  $("save").addEventListener("click", save);
  filmButton($("film"), story, say);
  onTheme(() => { scene.recolour(); redraw(); });
  connectTabs(() => (state.plan.mode === "test" ? showTest() : redraw()));
  connectKeys({ " ": () => play(!state.playing), ArrowRight: () => jump(1), ArrowLeft: () => jump(-1), r: () => { play(false); setTime(0); } }, () => state.result && state.plan.mode !== "test", (key, down) => (!down || (!$("space").hidden && state.plan.mode !== "test")) && scene.cameras.press(key, down));
  const watcher = new ResizeObserver(redraw);
  for (const id of ["stage", "record", "space"]) watcher.observe($(id));
}

function open(plan) {
  if (plan.data.kind === "table" && !state.table) plan.data.kind = "made";
  state.plan = plan;
  state.names = Object.keys(plan.weights);
  showAll();
  showMode(alone && plan.loss && !plan.equations.length && !plan.law ? plan.mode : "build");
  layOut(plan);
}

/** Other columns need another formula: a weight for each of the first ones, and one alone. */
function beginWith(names) {
  const { plan } = state, some = names.slice(0, 10);
  if (plan.law) {
    // An equation stays the same with other data, and only its columns can be others.
    Object.assign(plan.data, { scaled: false, columns: null });
    plan.law.made = "";
    open(plan);
    return changed();
  }
  plan.formula = `w0 + ${some.map((name, k) => `w${k + 1}*${name}`).join(" + ")}`;
  Object.assign(plan, { weights: Object.fromEntries([["w0", 0], ...some.map((_, k) => [`w${k + 1}`, 0])]), fixed: [], axes: null });
  if (!plan.loss) plan.loss = state.catalog.losses[0].formula;
  $("example-text").textContent = "";
  $("example").value = "";
  open(plan);
  changed();
}

// ---- A table of one's own: from a file, from a spreadsheet, or drawn

let marks = 0;
/**
 * What somebody has brought becomes the data. The model stays as long as its columns are still there. Otherwise one is made that
 * fits them, so that there is something to see at once.
 */
async function useSheet(sheet, label = sheet.title, fresh = false) {
  let made, found;
  try {
    made = plain(sheet);
    ({ columns: found } = await post("read_table", { content: made.content }));
  } catch (error) {
    say(error.message);
    return false;
  }
  const { plan, table: old } = state, { name: target } = found.at(-1), names = found.map(({ name }) => name), had = plan.data.kind === "table" && old;
  const stays = !fresh && had && plan.data.target === target && !plan.law && (state.reading?.columns ?? []).every((name) => names.includes(name)) && old.sheet?.drawn === sheet.drawn && old.two === made.two;
  state.table = { ...made, sheet, columns: found, mark: ++marks };
  state.earlier = null;
  state.title = label;
  if (!plan.data.target || !stays) Object.assign(plan.data, { kind: "table", target, scaled: !sheet.drawn, validation: !sheet.drawn && made.kept.length >= ENOUGH ? CHECKED : 0, added: [] });
  noteTable();
  showSheet();
  if (stays) { showAll(); changed(); } else firstModel(names.slice(0, -1), sheet.drawn);
  say("");
  return true;
}

/** What was read from the table, in a line. */
function noteTable() {
  const { sheet, kept, columns: found, notes } = state.table;
  $("file-note").textContent = `${sheet.title ? `${sheet.title}: ` : ""}${kept.length.toLocaleString("en")} rows, ${found.length} columns. ${notes.join(" ")}`;
}

/** Something to look at from the first moment: a small network for one or two drawn columns, or else a line through every column. */
function firstModel(names, drawn) {
  const { plan, catalog, table } = state, units = Array.from({ length: drawn === "curve" ? 4 : 6 }, (_, k) => k + 1);
  if (plan.law) return beginWith(names);
  const formula = drawn === "curve" ? "sum(i, 1, 4, v[i]*tanh(a[i]*x + b[i])) + c" : drawn ? "sum(i, 1, 6, v[i]*tanh(a[i]*x1 + d[i]*x2 + b[i])) + c" : null, last = names.slice(0, 10);
  const weights = drawn ? Object.fromEntries([...units.flatMap((k) => [`v${k}`, `a${k}`, ...(drawn === "classes" ? [`d${k}`] : []), `b${k}`]), "c"].map((name, k) => [name, firstOf(k)])) : Object.fromEntries([["w0", table.two ? 0 : Number(table.mean.toPrecision(4))], ...last.map((_, k) => [`w${k + 1}`, 0])]);
  const loss = catalog.losses.find(({ formula: one }) => one.includes("softplus") === !!table.two);
  Object.assign(plan, { formula: formula ?? `w0 + ${last.map((name, k) => `w${k + 1}*${name}`).join(" + ")}`, weights, fixed: [], off: {}, axes: null, sides: null, equations: [], loss: loss.formula, l1: 0, l2: drawn === "classes" ? 0.0002 : 0, batch: 0, turn: null, steps: drawn ? 200 : 60, walkers: [{ algorithm: "LBFGS", settings: { ...fresh("LBFGS").settings, memory: 20 } }] });
  $("example-text").textContent = "";
  $("example").value = "";
  plan.screens = forTable() ?? plan.screens;
  open(plan);
  changed();
}

/** Changes a copy, because the history keeps the tables of before. */
function changeSheet(change, label) {
  if (!state.table?.sheet) return;
  const sheet = structuredClone(state.table.sheet);
  change(sheet);
  return useSheet(sheet, label);
}

/** The rows of a formula become a table that can be edited. */
function ownSheet() {
  const { seen } = state.result, names = Object.keys(seen.columns).filter((name) => ownColumns().includes(name));
  useSheet(sheetOf({ ...Object.fromEntries(names.map((name) => [name, seen.columns[name]])), y: seen.y }, "rows"), "a table of its own", true);
}

async function takeFile(file) {
  if (!file) return;
  if (!FORMATS.test(file.name)) return say(`${file.name} is no table. CSV, TSV and Excel files (.xlsx) can be opened.`);
  if (file.size > 5e6) return say("The table is larger than 5 MB.");
  try {
    const buffer = await file.arrayBuffer();
    let text = /xlsx$/i.test(file.name) ? await textOfExcel(buffer) : new TextDecoder().decode(buffer);
    // Older programs on Windows write ş, ğ and ü in their own way.
    if (text.includes("\ufffd")) text = new TextDecoder("windows-1254").decode(buffer);
    await useSheet(sheetFrom(text, file.name), file.name, true);
  } catch (error) { say(error.message); }
}

async function takeText(text) {
  try { await useSheet(sheetFrom(text, "Pasted cells"), "cells pasted", true); } catch (error) { say(error.message); }
}

async function readFile(event) {
  const [file] = event.target.files;
  await takeFile(file);
  event.target.value = "";
}

/** The table of this tab from before a reload. */
function keptTable() {
  try {
    const { plan, sheet } = JSON.parse(sessionStorage.getItem(KEPT)), made = plain(sheet);
    return { plan, table: { ...made, sheet, mark: ++marks } };
  } catch { return null; }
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
    const data = Object.fromEntries([...MADE, ...MORE_MADE.filter(({ options }) => !options)].filter(({ name, low, high, whole }) => { const value = kept.data?.[name]; return Number.isFinite(value) && value >= low && value <= high && (!whole || Number.isInteger(value)); }).map(({ name }) => [name, kept.data[name]]));
    for (const { name, options } of MORE_MADE) if (options?.some((one) => one.name === kept.data?.[name])) data[name] = kept.data[name];
    const training = Object.fromEntries([...TRAINING, amount("spread", "", 0.1, 10)].filter(({ name, low, high, whole }) => { const value = kept[name]; return Number.isFinite(value) && value >= low && value <= high && (!whole || Number.isInteger(value)); }).map(({ name }) => [name, kept[name]]));
    if (kept.data?.validation > 0 && kept.data.validation <= 0.5) data.validation = kept.data.validation;
    if (typeof kept.data?.formula === "string") data.formula = kept.data.formula;
    const words = (list, most, good) => (Array.isArray(list) && list.length && list.length <= most && list.every(good) ? list : null);
    data.columns = words(kept.data?.columns, 12, (one) => typeof one?.name === "string" && Number.isFinite(one.low) && Number.isFinite(one.high));
    const equations = words(kept.equations, 16, (one) => typeof one?.text === "string" && Number.isFinite(one.weight)) ?? [];
    return planOf({
      equations, with_data: typeof kept.with_data === "boolean" ? kept.with_data : null, draws: kept.draws in DRAWS ? kept.draws : "uniform",
      constants: numbers(kept.constants),
      law: typeof kept.law?.text === "string" ? { ...kept.law, text: kept.law.text.slice(0, 2000), neurons: Number(kept.law.neurons) || 8, layers: kept.law.layers === 2 ? 2 : 1, notes: [], unknowns: words(kept.law.unknowns, 4, (one) => typeof one === "string") ?? [] } : null,
      ...training, formula: kept.formula, loss: kept.loss, weights: numbers(kept.weights), walkers: walkers.length ? walkers : [fresh("Adam")], data,
      fixed: Array.isArray(kept.fixed) ? kept.fixed.filter((name) => typeof name === "string") : [], axes: Array.isArray(kept.axes) ? kept.axes : null,
      steps: Number.isInteger(kept.steps) && kept.steps >= 10 && kept.steps <= 2000 ? kept.steps : 300, pieces: [3, 5, 10].includes(kept.pieces) ? kept.pieces : 1, show: ["fit", "map", "inside"].includes(kept.show) ? kept.show : "space", sides: Array.isArray(kept.sides) && kept.sides.length === 2 ? kept.sides : null,
      mode: kept.mode === "test" ? "test" : "build", test: kept.test, screens: kept.screens, turn: Number.isInteger(kept.turn?.step) && kept.turn.first ? kept.turn : null,
    });
  } catch {
    // An address from elsewhere, or none.
  }
}

const TOUR = alone ? [
  ["#bench", "Model", "Edit the formula. Every new name becomes a trainable weight."],
  ["#weights", "Initial weights", "Drag a slider and the grey curve changes, together with its cost."],
  ["#data-part", "Data", "Generate rows from a formula, or open a CSV file with any number of columns. Files stay on this computer."],
  ["#stage", "Results", "The cost surface with the trajectories, the fitted curve, and with two columns a map of the predictions."],
  ["#example", "Examples", "Neural network, Fourier series, differential equations and more."],
] : phone.matches ? [
  ["#screens", "Screens", "Prediction, equations and cost surface of the same model, one at a time. Tap a name to change to it, or draw a finger along the line below the names."],
  ["#timeline", "Time", "Play the training, go step by step, or draw a finger along the bar. Its colours are the cost: red is the highest, violet the lowest.", () => unfolded("none")],
  ["#shelf", "More screens", "Screens for your model and for other jobs, from regression to time series, with new data, layouts and examples. A tap adds one.", () => unfolded("right")],
  ["#setup", "Settings", "Examples, the data and the training. Files stay on this device.", () => unfolded("left")],
  ["#below", "Log, checks, history", "Values of every step, checks of the model, problems, and all changes. A tap on a change restores it.", () => unfolded("bottom")],
  ["#bench", "Model", "Tap the formula to edit it. Every new name becomes a trainable weight.", () => unfolded("none")],
] : [
  ["#screens", "Screens", "Prediction, cost surface and equations of the same model. Pointing at something in one screen marks it in the others. Drag a screen by its title: to an edge to split, to the middle for a tab."],
  ["#shelf, #rail-right", "Library", "Screens for your model and for other jobs, from regression to time series, with data, layouts and examples. Drag one in, or double-click."],
  ["#below", "Log, checks, history", "Values of every step, checks of the model, problems, and all changes. Click a change to restore it. Keys 1, 2 and 3 fold the panels, 0 hides all."],
  ["#bench", "Model", "Open this line and edit the formula. Every new name becomes a trainable weight. The cost can be edited as well, including differential equations."],
  ["#data-part, #rail-left", "Data", "Drop a CSV or Excel file anywhere, paste cells, draw points, or generate rows from a formula. Files stay on this computer."],
  ["#timeline", "Time", "Play the training or select a step. The colours of the bar are the cost: red is the highest, violet the lowest. The chain icon unlinks a screen from this bar. Change from here edits a run in the middle."],
  ["#example, #rail-left", "Examples", "Neural network, physics-informed loss, differential equations and more."],
];

showPages();
// The address of a simulation leads here, and what stands behind the # is hers. See theme-first.js.
const called = new URLSearchParams(location.search).get("show"), whole = called && `${called}${location.hash}`;
if (called) history.replaceState(null, "", location.pathname);
const linked = location.hash.length > 1;
state.catalog = shared.catalog = await get("catalog").catch((error) => { say(error.message); throw error; });
begin({ state, valuesOf, restore, go: (step) => { play(false); setTime(step); }, addAlgorithm, example: (i) => { $("example").value = i; $("example").dispatchEvent(new Event("change")); }, refresh: () => { if (state.result && state.ground === "none" && grounded()) update(); }, asked: (earlier) => (earlier ? asked(state.earlier.plan) : state.asked ?? asked(state.plan)), remember, stepIn, takeBack, acts: { journal: new Journal(), reopen, fitting: useExample, examples: EXAMPLES.filter(([, , { law, loss }]) => loss && !law).map(([name]) => name), example: () => EXAMPLES[$("example").value]?.[0] ?? "", plan: () => state.plan, algorithm: (name) => state.catalog.algorithms.find((one) => one.name === name), search: useSearch, addGroups, switchTerm, switchEquation, weighEquation, dropLoss, useFormula, useSheet, changeSheet, ownSheet, goTo: (step) => { play(false); setTime(step); } }, takeFile, takeText, nameColumns: () => { state.plan.data.kind = "made"; nameColumns(); if (!state.plan.data.formula) state.plan.data.formula = ownColumns()[0]; showAll(); changed(); } });
connect();
if (!alone) branches($("example-text"), state, asked, restore);
// The page list leads here twice: to the models, and to the equations.
const picked = new URLSearchParams(location.search).get("example"), fits = called && fitting(whole), first = fits ? EXAMPLES.findIndex(([name]) => name === fits) : picked && EXAMPLES[picked] ? Number(picked) : new URLSearchParams(location.search).get("goal") === "solve" ? EXAMPLES.findIndex(([, , plan]) => plan.law) : 0;
const readFailure = alone ? null : failureLab($("example-text"), (name, plan, goal) => replaced(name, planOf(plan), goal));
const kept = linked ? null : keptTable();
if (kept) {
  const { columns: found } = await post("read_table", { content: kept.table.content }).catch(() => ({}));
  if (found) { state.table = { ...kept.table, columns: found }; noteTable(); }
}
open((linked && recall()) || (state.table && planOf(kept.plan)) || planOf(EXAMPLES[first][2]));
if (called) visit(whole);
if (!linked && !state.table) { $("example").value = first; $("example-text").textContent = EXAMPLES[first][1]; }
update(() => {
  offerTour("playground", TOUR, !linked && !called);
});
