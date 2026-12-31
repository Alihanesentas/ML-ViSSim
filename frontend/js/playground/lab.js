// The lab: brings what the page of the playground knows onto a desk of screens, and holds the one bar of steps.
import { drawing, element } from "../core/format.js";
import { listed, worked } from "../core/formula.js";
import { prepare } from "../core/neurons.js";
import { $ } from "../core/page.js";
import { cssColor, onTheme } from "../core/theme.js";
import { Desk } from "../screens/desk.js";
import { LAYOUTS, SOLVING } from "../screens/index.js";
import { summands, written } from "../core/algebra.js";
import { middleRow } from "./profile.js";

let page, desk, before, stepIn, undo;

export function begin(given) {
  page = given;
  document.body.dataset.lab = "";
  const icon = drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d: "M12 5v14M5 12h14" })), menu = element("div", { id: "menu", hidden: true });
  const show = (on) => { menu.hidden = !on; plus.setAttribute("aria-expanded", on); if (!on) return; menu.replaceChildren(...desk.menu(() => show(false))); menu.scrollTop = 0; if (matchMedia("(hover: hover)").matches) menu.querySelector("input").focus(); };
  const plus = element("button", { type: "button", id: "plus", "aria-label": "Add a screen", title: "Add a screen", "aria-expanded": "false", onclick: () => show(menu.hidden) }, icon);
  $("bench").querySelector(".top").append(plus, menu);
  document.addEventListener("click", ({ target }) => { if (!menu.contains(target) && !plus.contains(target)) show(false); });
  menu.addEventListener("keydown", (event) => { if (event.key === "Escape") { event.stopPropagation(); show(false); plus.focus(); } });
  const screens = element("section", { id: "screens", "aria-label": "Screens" });
  $("bench").after(screens, element("section", { id: "timeline", "aria-label": "Playback" }, element("canvas", { id: "way", "aria-hidden": "true" })));
  $("timeline").append($("player"));
  stepIn = element("button", { type: "button", id: "step-in", onclick: () => page.stepIn() });
  undo = element("button", { type: "button", id: "take-back", hidden: true, title: "Back to the model as it was", onclick: () => page.takeBack() });
  $("now").after(undo, stepIn);
  desk = new Desk(screens, { along: ({ row, held }, { table }) => (row === undefined || held ? {} : { held: rowOf(table, row), moved: false }), changed: () => { page.state.plan.screens = desk.layout; page.remember(); } });
  desk.request = page.asked;
  desk.acts = page.acts;
  onTheme(() => { desk.put({ ...desk.board }); drawWay(); });
  new ResizeObserver(drawWay).observe($("way"));
  Object.assign(window, { desk, page });
}

export function layOut(plan) {
  const wanted = Array.isArray(plan.screens) ? plan.screens : plan.law || plan.equations.length ? SOLVING : Object.values(LAYOUTS)[0];
  if (JSON.stringify(wanted) !== JSON.stringify(desk.layout)) desk.layout = wanted;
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
  const { state } = page, { result, plan } = state, { seen, runs, surface, before: old } = result, things = {}, { added = [], ...data } = plan.data;
  const sign = JSON.stringify([data, seen.y.length, seen.y[0]]), columns = Object.keys(seen.columns);
  // Other rows have nothing to compare with. A column more is not another table: whoever has chosen a row keeps it.
  if (sign !== before) state.earlier = null;
  if (sign !== before || columns.length !== Object.keys(desk.board.table.columns).length) {
    const same = sign === before;
    before = sign;
    const table = { ...seen, fresh: result.new, own: columns.slice(0, columns.length - added.reduce((sum, { count }) => sum + count - 1, 0)), spans: Object.fromEntries(Object.entries(seen.columns).map(([name, xs]) => [name, [Math.min(...xs), Math.max(...xs)]])) }, row = same ? desk.board.row : middleRow(seen.columns, seen.y.length);
    Object.assign(things, { table, ...(same ? {} : { given: {} }), row, held: rowOf(table, row), moved: false });
  }
  const first = said({ result }, runs[0], 0).predict(seen.columns, seen.y.length);
  // A colour that says how far off a row is keeps its meaning over all steps.
  const { earlier } = state;
  const model = { used: Object.keys(seen.columns).filter((name) => result.used.includes(name)), truth: result.truth, off: seen.y.reduce((most, v, i) => Math.max(most, Math.abs(v - first[i])), 0) / 2 || 1, color: runs[0].color,
    weights: [...result.learned, ...Object.keys(result.fixed)], off: plan.off ?? {}, earlier: earlier && { label: earlier.label, at: (step) => earlier.result.runs.map((run) => said(earlier, run, step)) },
    at: (step) => runs.map((run) => said({ result }, run, step)), before: (step) => earlier ? earlier.result.runs.map((run) => said(earlier, run, step)) : (plan.turn && step >= plan.turn.step ? old.map((run) => said({ result }, run, step)) : []) };
  // With y of only 0 and 1 the model says a chance, or a number that a cost with its own bend makes one of.
  model.classes = !result.solves && seen.y.every((v) => v === 0 || v === 1) && new Set(seen.y).size === 2;
  const run = runs[0], cost = costOf(result), { inside } = result, equation = result.solves && inside && { ...inside, texts: result.equations.map(({ text }) => text), solution: result.solution };
  const lossParts = summands(cost, cost.length - 1), typed = topTerms(plan.loss);
  Object.assign(model, {
    // Where the first run ended, by name, for whoever wants to look closer at it.
    run, ended: Object.fromEntries(result.learned.map((name, i) => [name, run.path.at(-1)[i]])), last: run.path.length - 1, weightsAt: (step) => Object.fromEntries(result.learned.map((name, i) => [name, run.path[Math.min(step, run.path.length - 1)][i]])),
    costs: run.cost, cost: (step) => ({ program: cost, kept: () => result.costs({ ...said({ result }, run, step).weights, ...seen.columns, y: seen.y }, seen.y.length) }),
    // The penalties come last. If the others are as many as somebody has typed, each can go by itself.
    lossNames: () => lossParts.map(({ at, sign }, n) => { const penalty = n - (lossParts.length - (plan.l1 ? 1 : 0) - (plan.l2 ? 1 : 0)); return penalty < 0 ? { text: typed.length === n - penalty ? factorOf(typed[n]).whole : `${sign < 0 ? "-" : ""}${written(cost, at, sign < 0 ? 2 : 0)}` } : penalty === 0 && plan.l1 ? { text: "lambda*abs(w)", label: "penalty L1" } : { text: "lambda*abs(w)^2", label: "penalty L2" }; }),
    lossSwitch: (n) => { const own = lossParts.length - (plan.l1 ? 1 : 0) - (plan.l2 ? 1 : 0); return n >= own ? { [n === own && plan.l1 ? "l1" : "l2"]: 0 } : own > 1 && typed.length === own ? { loss: typed.filter((_, k) => k !== n).join(" ").replace(/^\+\s*/, "") } : null; },
    // The number that somebody has written in front of a term, or 1.
    lossFactor: (n) => { const own = lossParts.length - (plan.l1 ? 1 : 0) - (plan.l2 ? 1 : 0); if (n >= own || typed.length !== own) return null;
      const { sign, much, rest } = factorOf(typed[n]);
      return { value: much, change: (v) => ({ loss: typed.map((one, k) => (k === n ? `${sign}${k ? " " : ""}${v} * ${rest}` : one)).join(" ").replace(/^\+\s*/, "") }) }; },
    chance: model.classes && isScore(cost) ? (v) => 1 / (1 + Math.exp(-v)) : (v) => v,
    equation: equation && { run, names: inside.names, texts: equation.texts, weights: result.equations.map(({ weight }) => weight) },
  });
  if (equation) {
    const laws = equation.kinds.flatMap((kind, k) => (kind === "law" ? [k] : [])), start = said({ result }, run, 0).weights, off = laws.flatMap((k) => [...equation.sides[k]({ ...start, ...seen.columns }, seen.y.length)]).filter(Number.isFinite), most = off.reduce((top, v) => Math.max(top, Math.abs(v)), 1e-9);
    equation.heights = [-1.1 * most, 1.1 * most];
    // There is no y. What the network says at the end tells how high the pictures have to be.
    const table = things.table ?? desk.board.table;
    if (!result.each.some((_, k) => equation.kinds[k] === "measured")) { const end = said({ result }, run, run.path.length - 1).predict(seen.columns, seen.y.length); things.table = { ...table, y: Array.from(result.truth ? result.truth(seen.columns, seen.y.length) : end) }; }
  }
  desk.put({ ...things, equation: equation || null, target: !result.solves || null, rows: !result.solves || null, model, training: wayOf(result), ...now() });
  drawWay();
}

const now = () => { const { time, playing, result } = page.state; return { step: Math.floor(time), time, playing, last: result.last }; };
export function stepLab() { if (desk.board.table) desk.put(now()); showTurn(); }

function showTurn() {
  const { turn } = page.state.plan, { step, last } = now(), able = step < last;
  undo.hidden = !!turn || !page.state.earlier;
  undo.textContent = `Undo: ${page.state.earlier?.label}`;
  stepIn.disabled = !turn && !able;
  stepIn.textContent = turn ? `Undo the change at step ${turn.step}` : "Step in here";
  stepIn.title = turn ? "Back to the training as it was" : able ? "Change a weight or the algorithm at this step, and the training goes on from there" : "Go to an earlier step first";
}

/** The bar of the steps is the curve of the cost. */
function drawWay() {
  const { result } = page.state;
  if (!result) return;
  const { pen, width, height } = prepare($("way")), { turn } = page.state.plan, faint = page.state.earlier?.result.runs ?? result.before, all = [...result.runs, ...faint].flatMap((one) => [...one.cost]).filter((v) => v > 0), low = Math.log(Math.min(...all)), high = Math.log(Math.max(...all));
  if (!width) return;
  const box = $("time").getBoundingClientRect(), own = $("way").getBoundingClientRect(), left = box.left - own.left, x = (k) => left + 2 + ((box.width - 4) * k) / result.last, foot = box.bottom - own.top - 7, tall = box.height - 14;
  for (const one of [...faint, ...result.runs]) {
    pen.beginPath();
    one.cost.forEach((v, k) => k <= result.last && pen.lineTo(x(k), foot - (tall * (Math.log(Math.max(v, 1e-300)) - low)) / (high - low || 1)));
    Object.assign(pen, { strokeStyle: `rgb(${cssColor(one.color)})`, lineWidth: 1.75, lineJoin: "round", globalAlpha: faint.includes(one) ? 0.4 : 1 });
    pen.stroke();
  }
  if (turn) { pen.fillStyle = `rgb(${cssColor("--run-2")})`; pen.fillRect(x(turn.step) - 1, 0, 2, height); }
}
