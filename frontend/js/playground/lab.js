// The lab: brings what the page of the playground knows onto a desk of screens, and holds the one bar of steps.
import { drawing, element } from "../core/format.js";
import { prepare } from "../core/neurons.js";
import { $ } from "../core/page.js";
import { cssColor, onTheme } from "../core/theme.js";
import { Desk } from "../screens/desk.js";
import { LAYOUTS } from "../screens/index.js";
import { middleRow } from "./profile.js";

let page, desk, before;

export function begin(given) {
  page = given;
  document.body.dataset.lab = "";
  const icon = drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d: "M12 5v14M5 12h14" })), menu = element("div", { id: "menu", hidden: true });
  const show = (on) => { menu.hidden = !on; plus.setAttribute("aria-expanded", on); if (on) menu.replaceChildren(...desk.menu(() => show(false))); };
  const plus = element("button", { type: "button", id: "plus", "aria-label": "Add a screen", title: "Add a screen", "aria-expanded": "false", onclick: () => show(menu.hidden) }, icon);
  $("bench").querySelector(".top").append(plus, menu);
  document.addEventListener("click", ({ target }) => { if (!menu.contains(target) && !plus.contains(target)) show(false); });
  const screens = element("section", { id: "screens", "aria-label": "Screens" });
  $("bench").after(screens, element("section", { id: "timeline", "aria-label": "Playback" }, element("canvas", { id: "way", "aria-hidden": "true" })));
  $("timeline").append($("player"));
  desk = new Desk(screens, { along: ({ row, held }, { table }) => (row === undefined || held ? {} : { held: rowOf(table, row), moved: false }), changed: () => { page.state.plan.screens = desk.layout; page.remember(); } });
  desk.request = page.asked;
  onTheme(() => { desk.put({ ...desk.board }); drawWay(); });
  new ResizeObserver(drawWay).observe($("way"));
  Object.assign(window, { desk, page });
}

export function layOut(plan) {
  const wanted = Array.isArray(plan.screens) ? plan.screens : Object.values(LAYOUTS)[0];
  if (JSON.stringify(wanted) !== JSON.stringify(desk.layout)) desk.layout = wanted;
}

const rowOf = ({ columns }, row) => Object.fromEntries(Object.entries(columns).map(([name, xs]) => [name, xs[row]]));

/** A new answer of the backend. The rows stay the same thing on the desk while only the model changes. */
export function showLab() {
  const { result, plan } = page.state, { seen, runs, surface } = result, sign = JSON.stringify([plan.data, seen.y.length, seen.y[0]]);
  if (sign !== before) {
    before = sign;
    const table = { ...seen, fresh: result.new, spans: Object.fromEntries(Object.entries(seen.columns).map(([name, xs]) => [name, [Math.min(...xs), Math.max(...xs)]])) }, row = middleRow(seen.columns, seen.y.length);
    desk.put({ table, given: {}, row, held: rowOf(table, row), moved: false });
  }
  const first = { ...result.fixed, ...Object.fromEntries(result.learned.map((name, i) => [name, runs[0].path[0][i]])) }, said = result.predict({ ...first, ...seen.columns }, seen.y.length);
  // A colour that says how far off a row is keeps its meaning over all steps.
  const model = { used: Object.keys(seen.columns).filter((name) => result.used.includes(name)), truth: result.truth, off: seen.y.reduce((most, v, i) => Math.max(most, Math.abs(v - said[i])), 0) / 2 || 1,
    runs: runs.map((run) => ({ name: run.name, color: run.color, predict: (given, count) => result.predict({ ...page.valuesOf(run), ...given }, count) })) };
  desk.put({ model, training: surface?.ways ? { runs, ground: surface } : null, ...now() });
  drawWay();
}

const now = () => { const { time, playing, result } = page.state; return { step: Math.floor(time), time, playing, part: time / result.last }; };
export function stepLab() { if (desk.board.table) desk.put(now()); }

/** The bar of the steps is the curve of the cost. */
function drawWay() {
  const { result } = page.state;
  if (!result) return;
  const { pen, width, height } = prepare($("way")), all = result.runs.flatMap((one) => [...one.cost]).filter((v) => v > 0), low = Math.log(Math.min(...all)), high = Math.log(Math.max(...all));
  if (!width) return;
  const box = $("time").getBoundingClientRect(), own = $("way").getBoundingClientRect(), left = box.left - own.left, x = (k) => left + 2 + ((box.width - 4) * k) / result.last, foot = box.bottom - own.top - 7, tall = box.height - 14;
  for (const one of result.runs) {
    pen.beginPath();
    one.cost.forEach((v, k) => pen.lineTo(x(k), foot - (tall * (Math.log(Math.max(v, 1e-300)) - low)) / (high - low || 1)));
    Object.assign(pen, { strokeStyle: `rgb(${cssColor(one.color)})`, lineWidth: 1.75, lineJoin: "round" });
    pen.stroke();
  }
}
