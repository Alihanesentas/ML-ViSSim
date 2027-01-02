// The lab: brings what the page of the playground knows onto a desk of screens, and holds the one bar of steps.
import { showCourse } from "../core/course.js";
import { element, short } from "../core/format.js";
import { listed, worked } from "../core/formula.js";
import { $ } from "../core/page.js";
import { onTheme } from "../core/theme.js";
import { Desk } from "../screens/desk.js";
import { LAYOUTS, LOWEST, SCREENS, SOLVING } from "../screens/index.js";
import { goodness } from "../screens/shared.js";
import { markOf, planOfExperiment } from "./journal.js";
import { screenAt } from "../screens/page.js";
import { exampleFor } from "../screens/uses.js";
import { phone } from "../screens/phone.js";
import { summands, written } from "../core/algebra.js";
import { backCloses } from "./back.js";
import { bringing } from "./bring.js";
import { EXAMPLES } from "./examples.js";
import { Logs } from "./logs.js";
import { Panels, icon, stripOf } from "./panels.js";
import { middleRow } from "./profile.js";
import { Shelf } from "./shelf.js";

/** With ?alone the page shows itself without the lab: one picture at a time, the test and the tables of every step. */
export const alone = /[?&]alone\b/.test(location.search);

let page, desk, before, stepIn, undo, panels, shelf, logs, ways, pictured, bearing, opened = () => {};

export function begin(given) {
  if (alone) return;
  page = given;
  const { body } = document, main = document.querySelector("main"), { state } = page;
  body.dataset.lab = "";
  // The panels: the settings at the left, the shelf at the right, and below what has happened.
  const goods = element("aside", { id: "shelf", "aria-label": "Library" }), below = element("section", { id: "below", "aria-label": "Log, checks, problems and history" });
  main.append(goods, below);
  panels = new Panels(main);
  panels.onlay = () => { opened(); if (matchMedia("(max-width: 1100px)").matches) goods.inert = !panels.open("right"); else goods.inert = false; };
  const unfold = order(), parts = { weights: "weights", walkers: "training", "data-part": "data" };
  const settings = (id) => () => { panels.set("left", true); unfold(parts[id]); $(id).scrollIntoView({ block: "start" }); $(id).focus({ preventScroll: true }); };
  const offer = (name) => () => { panels.set("right", true); shelf.show(name); };
  $("tour").before(element("a", { href: "guide.html" }, "Guide"), element("a", { href: "intro.html" }, "Intro"));
  document.querySelector("#setup header").append(panels.fold("left"));
  main.append(
    stripOf("rail-left", "Settings, folded", panels.fold("left"), [["Examples", "M5 4h14v16l-7-4-7 4z", settings("example")], ["Data", "M4 5h16v14H4zM4 10h16M10 5v14", settings("data-part")], ["Training", "M4 6c6 0 5 12 16 12M20 18l-3-3M20 18l-3 3", settings("walkers")], ["Initial weights", "M4 7h8M16 7h4M4 17h3M11 17h9M14 4.5v5M9 14.5v5", settings("weights")]]),
    stripOf("rail-right", "Shelf, folded", panels.fold("right"), [["Screens", "M4 5h16v14H4zM12 5v14M12 12h8", offer("screens")], ["Layouts", "M4 5h7v14H4zM14 5h6v6h-6zM14 14h6v5h-6z", offer("layouts")], ["Examples", "M5 4h14v16l-7-4-7 4z", offer("examples")]]),
    element("button", { type: "button", id: "bring-back", title: "Bring the panels back (0)", "aria-label": "Bring the panels back", onclick: () => panels.hide(false) }, icon("M4 5h16v14H4zM9 5v14M9 14h11")));
  // The settings are those of the model, also while a simulation is seen on a phone.
  $("example").before(element("button", { type: "button", id: "set-note", hidden: true, onclick: () => { panels.set("left", false); bearing?.(); } }));
  const plus = element("button", { type: "button", id: "plus", "aria-label": "Add a screen", title: "Add a screen", onclick: () => { if (panels.open("right") && $("shelf").contains(document.activeElement)) return panels.set("right", false); panels.set("right", true); if (matchMedia("(hover: hover)").matches) shelf.show(); } }, icon("M12 5v14M5 12h14"));
  $("bench").querySelector(".top").append(plus);
  // On a phone this line stands where the formula does as long as the screen shows something else, and beside the formula it says which screens are hers.
  $("small-formula").after(element("button", { type: "button", id: "bearer", hidden: true, onclick: () => bearing?.() }));
  const screens = element("section", { id: "screens", "aria-label": "Screens" });
  $("bench").after(screens, element("section", { id: "timeline", "aria-label": "Playback" }));
  $("timeline").append($("player"));
  stepIn = element("button", { type: "button", id: "step-in", onclick: () => { page.stepIn(); if (state.plan.turn) unfold("weights"); } });
  undo = element("button", { type: "button", id: "take-back", hidden: true, title: "Restore the previous model", onclick: () => page.takeBack() });
  // On a phone what changes a run stands with the settings, and the foot has the time and the ways to the panels.
  const acts = element("div", { id: "run-acts" }), seat = () => { if (phone.matches) { $("example-text").after(acts); acts.append(undo, stepIn); } else { acts.remove(); $("now").after(undo, stepIn); } };
  seat();
  phone.addEventListener("change", seat);
  desk = new Desk(screens, { along: ({ row, held }, { table }) => (row == null || held ? {} : { held: rowOf(table, row), moved: false }), changed: () => { page.refresh(); state.plan.screens = desk.layout; ways?.empty(!desk.dock.tree); page.remember(); }, troubled: () => troubled(), looked: () => { showBearer(settings("data-part")); opened(); } });
  desk.request = page.asked;
  desk.acts = page.acts;
  ways = bringing(desk, page, { open: (id) => settings(id)(), taken: (name) => offer(name)() });
  shelf = new Shelf(goods, desk, { data: ways.goods, example: page.example, algorithms: algorithms(), fold: panels.fold("right"), taken: () => { if (matchMedia("(max-width: 1100px)").matches) panels.set("right", false); } });
  logs = new Logs(below, { go: page.go, point: (id) => { const one = desk.open.find((other) => other.id === id); if (one?.aside) { logs.open(one.kind.title); return; } desk.point(id); }, restore: page.restore, fold: panels.fold("bottom") });
  $("player").append(panels.foot({ left: [$("setup"), document.querySelector("#setup header")], right: [goods, goods.querySelector(".find")], bottom: [below, below.querySelector(".pane-head")] }));
  logs.onopen = () => { if (!panels.open("bottom")) panels.set("bottom", true); };
  desk.mount("checks", logs.panels.Checks);
  desk.mount("experiments", logs.panels.Experiments);
  const bench = $("bench"), writing = () => !bench.classList.contains("folded");
  opened = backCloses([{ open: writing, close: () => $("fold").click() }, { open: () => ["left", "right", "bottom"].some((name) => panels.open(name)), close: () => panels.show("none") }, { open: () => !!desk.dock.full, close: () => desk.dock.enlarge(desk.dock.full) }], () => page.remember());
  $("small-formula").addEventListener("click", () => setTimeout(opened));
  $("fold").addEventListener("click", () => setTimeout(opened));
  // What the page itself says went wrong belongs to the problems as well.
  const watch = new MutationObserver(() => troubled());
  for (const id of ["message", "problem", "read"]) watch.observe($(id), { childList: true, characterData: true, subtree: true, attributes: true });
  onTheme(() => { desk.put({ ...desk.board }); });
  Object.assign(window, { desk, page });
}

/** The algorithms of the library: one that is dropped trains the model on the desk, beside those that do so already. */
function algorithms() {
  const begin = (name) => () => { page.addAlgorithm(name); desk.point((desk.open.find(({ kind }) => kind.name === "training") ?? desk.add("training")).id); };
  return page.state.catalog.algorithms.filter((one) => one.any_count && one.name !== "OwnRule").map(({ name, label, family, description }) => ({ title: label, words: `algorithm optimizer ${family}`, about: description.split(/(?<=\.) /)[0], drop: begin(name) }));
}

/** Everything that somebody should look at, with where it comes from. */
function troubled() {
  if (!logs) return;
  const said = [["The model", $("problem").textContent], ["The page", $("message").classList.contains("bad") ? $("message").textContent : ""], ...(page.state.reading?.doubts ?? []).map((text) => ["The model", text])];
  logs.troubles(desk.troubles, said.filter(([, text]) => text).map(([from, text]) => ({ from, text })));
}

/** Whether a screen shows the model of this page. One that only counts its own rounds shows others. */
const ofModel = ({ kind }) => !kind.whole && !kind.counts && ["model", "training"].some((name) => kind.takes.includes(name) || kind.follows?.includes(name));
/** Or a simulation that draws it beside its own method. */
const withModel = ({ kind }) => !!kind.whole && !!kind.follows?.includes("model");

/**
 * The formula at the top belongs to some screens only. On a phone, where one is seen at a time, the line says what that one shows: the
 * formula, the data, or the name of a simulation. On a desk the formula stays, and beside a simulation it says where it is seen.
 */
function showBearer(toData) {
  if (!desk) return;
  const { seen, board, dock } = desk, line = $("bearer"), narrow = dock.narrow.matches, other = seen.map(({ source }) => source).find(({ kind }) => kind.whole), [only] = narrow ? seen : [];
  const kind = only && !ofModel(only.source) && !only.source.kind.reads ? (only.source.kind.whole ? "simulation" : board.table ? "data" : "") : "", rows = board.sheet?.sheet.rows.length ?? board.table?.y.length;
  let words = [], title = "";
  if (kind === "simulation") [words, title] = [[only.source.host.querySelector("h2").textContent, withModel(only.source) ? "your data and model" : only.source.kind.uses === "data" ? "your data" : "own example"], "Tap for all of its settings"];
  else if (kind === "data") [words, title] = [["Data", `${rows} rows, ${Object.keys(board.table.columns).length} features`], "Open the data in the settings"];
  else if (!narrow && other) { const names = [...new Set(seen.filter(({ source }) => ofModel(source) || withModel(source)).map((one) => one.kind.title))]; words = ["", names.length ? `Shown in ${names.join(", ")}` : "Shown on no open screen"]; }
  const said = JSON.stringify([kind, words]);
  // With a clock of its own a screen is not moved by the bar at the foot.
  document.body.toggleAttribute("data-own-time", !!only?.source.clock);
  bearing = kind === "simulation" ? () => { const { id } = only.source; desk.point(id); dock.enlarge(id); } : kind ? toData : null;
  if (line.dataset.said === said) return;
  line.dataset.said = said;
  if (kind) document.body.dataset.bearer = kind; else delete document.body.dataset.bearer;
  Object.assign(line, { hidden: !words.length, title, disabled: !kind });
  $("set-note").hidden = kind !== "simulation";
  if (kind === "simulation") $("set-note").replaceChildren(`Settings of your own model. ${words[0]} has its own: `, element("u", {}, "open it"));
  line.replaceChildren(...words.filter(Boolean).map((text, k) => element(k || !words[0] ? "span" : "b", {}, text)));
}

/** The screens that a plan brings: its own, or those of its kind. */
const screensOf = (plan) => (plan.screens && (typeof plan.screens === "object" || SCREENS.some(({ name }) => name === plan.screens)) ? plan.screens : plan.law || plan.equations.length ? SOLVING : !plan.loss ? LOWEST : LAYOUTS.Start);
/** What lies where, whatever the sizes and whichever tab is in front. */
const shape = (layout) => JSON.stringify(layout ?? null, (name, part) => (name === "sizes" || name === "front" ? undefined : part));
/** The desks that the lab lays out by itself. Every other one is somebody's own. */
const MADE = new Set([LAYOUTS.Start, LAYOUTS["Own data"], SOLVING, LOWEST, ...EXAMPLES.flatMap(([, , { screens }]) => screens ?? [])].map(shape));
const arranged = () => !!desk.layout && (!!desk.dock.full || !MADE.has(shape(desk.layout)));

/**
 * An example lays out a desk that nobody has touched. Screens that somebody has arranged stay where they are, as does one that fills the
 * window, and the example only brings them other data, another model and another cost. Gives the screens it would have brought, if they are others.
 */
export function keepScreens(plan, own) {
  if (alone || !(own || arranged())) return null;
  const brought = screensOf(plan);
  plan.screens = structuredClone(desk.layout);
  return [LAYOUTS.Start, desk.layout].some((one) => shape(one) === shape(brought)) ? null : brought;
}
/** The screens of an example after all. Undo brings back those of before. */
export function takeScreens(layout) {
  const { earlier } = page.state;
  if (earlier) Object.assign(earlier, { plan: { ...earlier.plan, screens: desk.layout }, laid: shape(layout) });
  desk.layout = structuredClone(layout);
}
/** Whether an example has laid out the desk, and nobody has changed it since. */
export const laidOut = ({ laid }) => !alone && !!laid && laid === shape(desk.layout);
export const noteLaid = (earlier) => { if (!alone && earlier && shape(earlier.plan.screens) !== shape(desk.layout)) earlier.laid = shape(desk.layout); };

export function layOut(plan) {
  if (alone) return;
  const wanted = screensOf(plan);
  // Without sizes, the parts of a row are as wide as each other. The same desk stays as it is, with the view that somebody has chosen.
  const told = (node) => JSON.stringify(node, (_, part) => { const parts = part?.row ?? part?.column; return parts ? { ...part, sizes: parts.map((_, k) => part.sizes?.[k] ?? 1) } : part; });
  if (told(wanted) !== told(desk.layout)) desk.layout = structuredClone(wanted);
}

/** Whether a screen shows the ground of the cost. It takes longer than the training itself, so nobody calculates it for nothing. */
export const grounded = () => !desk || desk.open.some(({ kind }) => kind.takes.includes("training"));

/** The example that a simulation of the site can begin with. Null if the address is none that the lab can show. */
export function fitting(address) {
  const wanted = screenAt(address);
  return wanted?.uses === "data" ? exampleFor(wanted.name) : null;
}

/** A simulation of the site, as large as the window, on the data of the desk. One that has no use for them stays its own page. */
export function visit(address) {
  const wanted = !alone && screenAt(address);
  if (!wanted) return false;
  if (wanted.uses !== "data" || /[#&]/.test(address)) { location.replace(address); return false; }
  desk.dock.enlarge(desk.add(wanted.name, { settings: wanted.settings }).id);
  return true;
}

/** Brings a screen to the front, and puts it on the desk if it is not there. */
export function showScreen(name, settings) {
  const one = desk.open.find(({ kind, aside }) => kind.name === name && !aside) ?? desk.add(name);
  Object.assign(one.settings, settings);
  desk.put({ model: desk.board.model });
  if (matchMedia("(max-width: 640px), (max-width: 950px) and (max-height: 480px)").matches) panels.set("left", false);
  desk.point(one.id);
}

/** Whoever brings a table wants to see it. Only a desk that nobody has arranged yet makes room for it by itself. */
export function forTable() {
  if (alone) return null;
  return desk.layout && !arranged() ? structuredClone(LAYOUTS["Own data"]) : null;
}

/** On a phone: opens this panel and closes the others, or with "none" all of them. */
export const unfolded = (name) => panels.show(name);

/** The settings in the order of the work. The weights come last and begin folded, because few set them by hand. On a phone all begin folded, so that one sees what there is. */
function order() {
  const weights = $("weights").closest("fieldset"), training = $("walkers").closest("fieldset"), folding = { weights, ...(phone.matches ? { data: $("data-part"), training } : {}) }, turns = {};
  training.querySelector("legend").textContent = "Training";
  training.after(weights);
  for (const [name, part] of Object.entries(folding)) {
    const legend = part.querySelector("legend"), button = element("button", { type: "button", "aria-expanded": "false", onclick: () => turns[name](part.classList.contains("shut")) }, icon("m9 6 6 6-6 6"), legend.textContent);
    turns[name] = (open) => { part.classList.toggle("shut", !open); button.setAttribute("aria-expanded", String(open)); };
    part.classList.add("shut");
    legend.replaceChildren(button);
  }
  return (name) => turns[name]?.(true);
}

/** The table somebody has brought is on the desk at once, before the model has learned from it. */
export function showSheet() { if (!alone) desk.put({ sheet: page.state.plan.data.kind === "table" && page.state.table?.sheet ? page.state.table : null }); }

/** The model as it stands goes into the history. What only belongs to the view does not count as a change. */
function note() {
  record();
  const { state } = page, { screens, show, sides, axes, mode, test, learns, spread, ...plan } = state.plan, [run] = state.result.runs;
  if (plan.data.kind === "table") plan.table = state.table?.mark ?? 0;
  const words = state.title ?? (state.earlier && pictured !== state.earlier ? state.earlier.label : undefined);
  state.title = null;
  pictured = state.earlier;
  logs.note({ sign: JSON.stringify(plan), plan: structuredClone(plan), full: structuredClone(state.plan), table: state.table, words, score: `cost ${short(run.cost.at(-1), 3)}` });
}

let settling, taken;
/** How the settings were found, for the first experiment with them. Whoever changes something else first has not found it by the search. */
function takeSearched(state, plan) {
  const { searched, sign } = state.searched ?? {};
  state.searched = null;
  return sign === markOf(JSON.stringify(planOfExperiment(plan))) ? searched : null;
}
/** Puts a training down among the experiments, once nobody changes anything any more. */
function record() {
  clearTimeout(settling);
  const { state } = page, { result } = state;
  // What is changed afterwards, and may fail, is no part of this training, also if its picture is drawn again.
  if (taken?.result !== result) taken = { result, plan: structuredClone(state.plan), sheet: state.table, board: { ...desk.board } };
  const { plan, sheet, board } = taken;
  settling = setTimeout(function settled() {
    if (state.result !== result) return;
    if (document.body.hasAttribute("aria-busy")) { settling = setTimeout(settled, 300); return; }
    const { data } = plan, own = data.kind === "table", { validation, share, added, ...made } = data, { table, model } = board, valid = table?.valid;
    page.acts.journal.add({
      plan, runs: result.runs, kind: result.kind?.name, exact: result.exact?.cost, table: own ? sheet : null,
      data: { mark: markOf(own ? sheet.content : JSON.stringify(made)), name: own ? sheet.sheet?.title || "Own table" : result.task === false || !table ? "no data" : data.formula ? `y = ${data.formula}, noise ${data.noise}` : "points for the equation", train: table?.y.length ?? 0, valid: valid?.y.length ?? 0, test: board.target && own ? table.fresh?.y.length ?? 0 : 0 },
      searched: takeSearched(state, plan),
      // Only the validation rows speak for a model here. The test rows are left alone.
      scores: result.runs.map((run) => { if (!valid || !board.target) return {}; const { share: score } = goodness(valid.y, Array.from(said({ result }, run, run.path.length - 1).predict(valid.columns, valid.y.length), model.chance), model.classes); return { score: Number.isFinite(score) ? score : null, classes: model.classes }; }),
    });
  }, 1200);
}

/** What somebody has typed as a sum, term by term with its sign. */
function topTerms(text) {
  const found = [""];
  let depth = 0;
  for (const [i, sign] of [...text].entries()) {
    if ("([".includes(sign)) depth++;
    if (")]".includes(sign)) depth--;
    if (!depth && i && "+-".includes(sign) && !/[*/^(,eE+-]\s*$/.test(text.slice(0, i)) && text.slice(0, i).trim()) found.push("");
    found[found.length - 1] += sign;
  }
  return found.map((one) => one.trim());
}

/** Whether p is a score without a border: then a 5 is better than a 1 where y is 1. */
function isScore(cost) {
  const none = Object.fromEntries(cost.filter(([kind]) => kind === "name").map(([, name]) => [name, 0])), of = (p) => worked(cost)({ ...none, p, y: 1 }, 1).at(-1);
  return of(5) < of(1) - 1e-9 && Number.isFinite(of(-1));
}

/** The number in front of a typed term, and the rest of it. */
function factorOf(term) {
  const [, sign, much = "1", rest] = term.match(/^([+-]?)\s*(?:(\d*\.?\d+(?:e-?\d+)?)\s*\*\s*)?(.+)$/s);
  return { sign, much: Number(much), rest, whole: `${sign === "-" ? "-" : ""}${rest}` };
}

const rowOf = ({ columns }, row) => Object.fromEntries(Object.entries(columns).map(([name, xs]) => [name, xs[row]]));

/** The cost with p as one name, because the model has a place of its own. */
function costOf({ program, cost }) {
  const known = new Map(), named = (steps) => { const ids = []; for (const [kind, ...parts] of steps) { const key = JSON.stringify(["name", "number"].includes(kind) ? [kind, ...parts] : [kind, ...parts.map((part) => (typeof part === "number" ? ids[part] : part))]); if (!known.has(key)) known.set(key, known.size); ids.push(known.get(key)); } return ids; };
  const root = named(cost).indexOf(named(program).at(-1));
  return root < 0 ? cost : cost.map((step, k) => (k === root ? ["name", "p"] : step));
}

/** The ground under the training. With two weights it is the whole one, and with more the plane in which most of the way lies. */
function wayOf({ surface, axes, learned, runs, before }) {
  if (!surface) return null;
  if (surface.ways) return { runs, before, ground: surface };
  const at = axes.map((name) => learned.indexOf(name));
  return { runs, before: [], names: axes, ground: { ...surface, held: null, directions: at.map((one) => learned.map((_, k) => (k === one ? 1 : 0))), whose: runs.map((_, k) => [false, k]), ways: runs.map(({ path }) => ({ w0: path.map((w) => w[at[0]]), w1: path.map((w) => w[at[1]]) })) } };
}

/** What a run says after a step. */
function said({ result }, run, step) {
  const w = run.path[Math.min(step, run.path.length - 1)], weights = { ...result.fixed, ...Object.fromEntries(result.learned.map((name, i) => [name, w[i]])) };
  const { program } = result, kept = (given, count) => result.steps({ ...weights, ...given }, count);
  return { color: run.color, weights, program, kept, predict: (given, count) => result.predict({ ...weights, ...given }, count),
    // The same model with one of its terms left out.
    without: ({ at, sign }) => (given, count) => { const all = kept(given, count), part = listed(all[at], count); return listed(all.at(-1), count).map((v, i) => v - sign * part[i]); } };
}

/** A new answer of the backend. All of it is put down at once, or a new table would meet an old model. */
export function showLab() {
  if (alone) return;
  if (!page.state.result.seen) return showFunction();
  const { state } = page, { result, plan } = state, { seen, runs, surface, before: old } = result, things = {}, { added = [], ...data } = plan.data;
  const sign = JSON.stringify([data, state.asked.data.scaled, seen.y.length, seen.y[0]]), columns = Object.keys(seen.columns);
  // Other rows have nothing to compare with. A column more is not another table: whoever has chosen a row keeps it.
  if (sign !== before && !(state.earlier?.replaced && !state.earlier.shown)) state.earlier = null;
  if (state.earlier?.replaced) state.earlier.shown = true;
  if (sign !== before || columns.length !== Object.keys(desk.board.table.columns).length) {
    const same = sign === before;
    before = sign;
    const table = { ...seen, fresh: result.new, rows: result.rows, valid: result.valid && { ...result.valid, count: result.valid_rows }, own: columns.slice(0, columns.length - added.reduce((sum, { count }) => sum + count - 1, 0)), spans: Object.fromEntries(Object.entries(seen.columns).map(([name, xs]) => [name, [Math.min(...xs), Math.max(...xs)]])) }, row = same ? desk.board.row : middleRow(seen.columns, seen.y.length);
    Object.assign(things, { table, ...(same ? {} : { given: {} }), row, held: rowOf(table, row), moved: false });
  }
  const first = said({ result }, runs[0], 0).predict(seen.columns, seen.y.length);
  // A colour that says how far off a row is keeps its meaning over all steps.
  const earlier = state.earlier?.replaced ? null : state.earlier;
  const model = { used: Object.keys(seen.columns).filter((name) => result.used.includes(name)), truth: result.truth, much: seen.y.reduce((most, v, i) => Math.max(most, Math.abs(v - first[i])), 0) / 2 || 1, color: runs[0].color,
    weights: [...result.learned, ...Object.keys(result.fixed)], off: plan.off ?? {}, earlier: earlier && { label: earlier.label, at: (step) => earlier.result.runs.map((run) => said(earlier, run, step)) },
    at: (step) => runs.map((run) => said({ result }, run, step)), before: (step) => earlier ? earlier.result.runs.map((run) => said(earlier, run, step)) : (plan.turn && step >= plan.turn.step ? old.map((run) => said({ result }, run, step)) : []) };
  // With y of only 0 and 1 the model says a chance, or a number that a cost with its own bend makes one of.
  model.classes = !result.solves && seen.y.every((v) => v === 0 || v === 1) && new Set(seen.y).size === 2;
  const run = runs[0], cost = costOf(result), { inside } = result, equation = inside && { ...inside, texts: result.equations.map(({ text }) => text), solution: result.solution };
  const lossParts = summands(cost, cost.length - 1), typed = topTerms(plan.loss);
  const { data: _, ...asked } = state.asked;
  Object.assign(model, {
    sign: JSON.stringify(asked),
    // Where the first run ended, by name, for whoever wants to look closer at it.
    run, ended: Object.fromEntries(result.learned.map((name, i) => [name, run.path.at(-1)[i]])), last: run.path.length - 1, curves: runs.map(({ name, color, cost, valid }) => ({ name, color, cost, valid })), weightsAt: (step) => Object.fromEntries(result.learned.map((name, i) => [name, run.path[Math.min(step, run.path.length - 1)][i]])),
    exact: result.exact, kind: result.kind, same: result.same, costs: run.cost, cost: (step) => ({ program: cost, kept: () => result.costs({ ...said({ result }, run, step).weights, ...seen.columns, y: seen.y }, seen.y.length) }),
    // The penalties come last. If the others are as many as somebody has typed, each can go by itself.
    lossNames: () => lossParts.map(({ at, sign }, n) => { const penalty = n - (lossParts.length - (plan.l1 ? 1 : 0) - (plan.l2 ? 1 : 0)); return penalty < 0 ? { text: typed.length === n - penalty ? factorOf(typed[n]).whole : `${sign < 0 ? "-" : ""}${written(cost, at, sign < 0 ? 2 : 0)}` } : penalty === 0 && plan.l1 ? { text: "lambda*abs(w)", label: "penalty L1" } : { text: "lambda*abs(w)^2", label: "penalty L2" }; }),
    lossSwitch: (n) => { const own = lossParts.length - (plan.l1 ? 1 : 0) - (plan.l2 ? 1 : 0); return n >= own ? { [n === own && plan.l1 ? "l1" : "l2"]: 0 } : own > 1 && typed.length === own ? { loss: typed.filter((_, k) => k !== n).join(" ").replace(/^\+\s*/, "") } : null; },
    // The number that somebody has written in front of a term, or 1.
    lossFactor: (n) => { const own = lossParts.length - (plan.l1 ? 1 : 0) - (plan.l2 ? 1 : 0); if (n >= own || typed.length !== own) return null;
      const { sign, much, rest } = factorOf(typed[n]);
      return { value: much, change: (v) => ({ loss: typed.map((one, k) => (k === n ? `${sign}${k ? " " : ""}${v} * ${rest}` : one)).join(" ").replace(/^\+\s*/, "") }) }; },
    chance: model.classes && isScore(cost) ? (v) => 1 / (1 + Math.exp(-v)) : (v) => v,
    equation: equation && { run, names: inside.names, texts: equation.texts, weights: result.equations.map(({ weight }) => weight),
      // The term of the data and the penalties stand beside the equations. Only a model with a loss of its own can have the first.
      data: plan.law || !plan.loss ? null : { text: plan.loss, on: result.both }, l1: plan.l1, l2: plan.l2 },
  });
  if (equation) {
    const laws = equation.kinds.flatMap((kind, k) => (kind === "law" ? [k] : [])), start = said({ result }, run, 0).weights, off = laws.flatMap((k) => [...equation.sides[k]({ ...start, ...seen.columns }, seen.y.length)]).filter(Number.isFinite), most = off.reduce((top, v) => Math.max(top, Math.abs(v)), 1e-9);
    equation.heights = [-1.1 * most, 1.1 * most];
    // There is no y. What the network says at the end tells how high the pictures have to be.
    const table = things.table ?? desk.board.table;
    if (result.solves && !result.each.some((_, k) => equation.kinds[k] === "measured")) { const end = said({ result }, run, run.path.length - 1).predict(seen.columns, seen.y.length); things.table = { ...table, y: Array.from(result.truth ? result.truth(seen.columns, seen.y.length) : end) }; }
  }
  desk.put({ ...things, equation: equation || null, target: !result.solves || null, rows: !result.solves || null, model, training: wayOf(result), sheet: plan.data.kind === "table" && state.table?.sheet ? state.table : null, ...now() });
  desk.looked();
  shelf.fresh();
  logs.steps(result, now().step);
  note();
  troubled();
}

/** A function of the weights alone. It has no rows, so there is only its surface, its value and the way to its minimum. */
function showFunction() {
  const { result, plan } = page.state, { runs } = result, [run] = runs, last = run.path.length - 1, named = (w) => Object.fromEntries(result.learned.map((name, i) => [name, w[i]]));
  const model = { exact: result.exact, used: [], weights: [...result.learned, ...Object.keys(result.fixed)], off: plan.off ?? {}, color: run.color, run, last, costs: run.cost, ended: named(run.path[last]), weightsAt: (step) => named(run.path[Math.min(step, last)]),
    classes: false, chance: (v) => v, at: (step) => runs.map((one) => said({ result }, one, step)), before: () => [] };
  before = null;
  page.state.earlier = null;
  desk.put({ table: null, target: null, rows: null, equation: null, sheet: null, given: {}, row: null, held: null, moved: false, model, training: wayOf(result), ...now() });
  desk.looked();
  shelf.fresh();
  logs.steps(result, now().step);
  note();
  troubled();
}

const now = () => { const { time, playing, result } = page.state; return { step: Math.floor(time), time, playing, last: result.last }; };
export function stepLab() { if (desk.board.model) desk.put(now()); if (page.state.result) logs.steps(page.state.result, now().step); showTurn(); }

function showTurn() {
  const { turn } = page.state.plan, { step, last } = now(), able = step < last;
  undo.hidden = !!turn || !page.state.earlier;
  undo.textContent = `Undo: ${page.state.earlier?.label}`;
  stepIn.disabled = !turn && !able;
  stepIn.textContent = turn ? `Undo change at step ${turn.step}` : "Change from here";
  stepIn.title = turn ? "Restore the original run" : able ? "Change a weight or the algorithm at this step and continue training" : "Select an earlier step first";
}

/** The bar of the steps has the colours of the cost, as on the surface. */
export function showWay({ result, plan: { turn } }) {
  const { runs, before: old, last } = result, [run] = runs, alone = runs.length === 1, checked = alone && run.valid?.some(Number.isFinite), cut = turn ? old : [];
  const strips = [...runs, ...cut].map(({ cost }) => cost).concat(checked ? [run.valid] : []).map((costs) => [...costs].slice(0, last + 1));
  const names = runs.map(({ name }) => name).join(", "), what = [alone ? "the cost" : `the cost of ${names}, from top to bottom`, cut.length ? "below it without the change" : "", checked ? "at the bottom that of the validation rows" : ""].filter(Boolean).join(", ");
  showCourse($("time"), strips, { what, places: last + 1 });
  $("time").style.setProperty("--cut", turn ? `${(100 * turn.step) / Math.max(last, 1)}%` : "-9px");
}
