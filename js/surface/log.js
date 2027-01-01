// The table of all steps. A click on a row, or the arrow keys, lead the picture to that step.
import { element, short } from "../core/format.js";
import { $, nameOf, state } from "./state.js";

const AROUND = 40; // so many rows are kept above and below the ones in sight, however long the walk is
const table = $("log"), room = table.closest(".scroll");
let shown = null; // what the rows belong to: { runs, epochs, rows, from, until, high, now }
let onstep = () => {};

/** For a run and a row, the step it stands for: every step, or the end of every round through the data. */
const stepsOf = (run, epochs) => (epochs ? run.epoch.flatMap((epoch, k) => (Number.isInteger(epoch) ? [k] : [])) : run.cost.map((_, k) => k));

/** Shows the walk with the row of the present step in sight. */
export function showLog(step) {
  // Surfaces without data have no epochs.
  const { runs } = state, known = runs[0].epoch[0] !== null, epochs = known && document.querySelector("[name=log]:checked").value === "epoch";
  $("log-by").hidden = !known;
  if (shown?.runs !== runs || shown.epochs !== epochs) {
    const steps = runs.map((run) => stepsOf(run, epochs)), heads = runs.flatMap(({ walker }) => ["w0", "w1", "cost", "above minimum", "slope"].map((name) => element("th", { style: `--run:var(${walker.color})`, title: nameOf(walker) }, element("i", { class: "dot" }), name)));
    shown = { runs, epochs, steps, rows: Math.max(...steps.map((list) => list.length)), high: 0, now: -1 };
    table.replaceChildren(element("thead", {}, element("tr", {}, element("th", {}, epochs ? "Epoch" : "Step"), ...heads)), element("tbody"));
  }
  // The row of a round holds until the next one is over. A round of one walk may be a single step of another: the first one counts.
  const guide = epochs ? shown.steps[0] : shown.steps.reduce((most, list) => (list.length > most.length ? list : most)), at = Math.max(guide.findLastIndex((k) => k <= step), 0);
  const asked = document.activeElement?.closest?.("#log");
  shown.now = at;
  write(at);
  follow(at);
  if (asked) table.querySelector("[aria-current] button")?.focus({ preventScroll: true });
}

/** Writes the rows around the ones in sight. Empty rows stand for all others, so that the bar keeps its measure. */
function write(at) {
  const { high, rows, now } = shown, first = high ? Math.floor(room.scrollTop / high) : at, count = high ? Math.ceil(room.clientHeight / high) : 0;
  const seen = at === undefined ? [first, first + count] : [Math.min(at, high ? first : at), Math.max(at, high ? first + count : at)];
  // From far away it is enough to have the rows around the one that is wanted.
  if (at !== undefined && seen[1] - seen[0] > count + 2 * AROUND) seen.splice(0, 2, at, at);
  if (shown.from === undefined || seen[0] < shown.from || seen[1] >= Math.min(shown.until, rows)) {
    shown.from = Math.max(seen[0] - AROUND, 0);
    shown.until = Math.min(seen[1] + AROUND + 1, rows);
    const body = table.tBodies[0], blank = (lines) => element("tr", { "aria-hidden": "true", class: "blank" }, element("td", { style: `height:${lines * high}px`, colspan: 1 + 5 * shown.runs.length }));
    body.replaceChildren(blank(shown.from), ...Array.from({ length: shown.until - shown.from }, (_, i) => rowOf(shown.from + i)), blank(rows - shown.until));
    if (!high) {
      shown.high = body.rows[1].getBoundingClientRect().height;
      body.rows[0].firstChild.style.height = `${shown.from * shown.high}px`;
      body.lastChild.firstChild.style.height = `${(rows - shown.until) * shown.high}px`;
    }
  }
  for (const row of table.tBodies[0].rows) {
    if (!row.dataset.row) continue;
    const here = Number(row.dataset.row) === now, button = row.querySelector("button");
    if (here) row.setAttribute("aria-current", "step");
    else row.removeAttribute("aria-current");
    button.tabIndex = here ? 0 : -1;
  }
}

function rowOf(row) {
  const { runs, steps, epochs } = shown;
  return element("tr", { "data-row": String(row) },
    element("td", {}, element("button", { type: "button", "aria-label": `Go to ${epochs ? "epoch" : "step"} ${row}` }, String(row))),
    ...runs.flatMap((run, i) => [run.w0, run.w1, run.cost, run.excess_cost, run.gradient_norm].map((list) => element("td", { "data-run": String(i) }, row < steps[i].length ? short(list[steps[i][row]], 10) : ""))));
}

/** Brings a row into sight, if it is not there already. */
function follow(row) {
  const { high } = shown, head = table.tHead.offsetHeight, top = head + row * high;
  if (top - head < room.scrollTop) room.scrollTop = top - head - high;
  else if (top + high > room.scrollTop + room.clientHeight) room.scrollTop = top + 2 * high - room.clientHeight;
}

/** go: gets the step and the number of the run whose numbers were clicked */
export function connectLog(go) {
  onstep = go;
  const open = (row, wanted = 0) => {
    const has = (i) => shown.steps[i]?.[row] !== undefined, i = has(wanted) ? wanted : shown.steps.findIndex((_, k) => has(k));
    if (i >= 0) onstep(shown.steps[i][row], i);
  };
  table.addEventListener("click", ({ target }) => {
    const row = target.closest("tr[data-row]");
    if (row) open(Number(row.dataset.row), Number(target.closest("td")?.dataset.run ?? 0));
  });
  table.addEventListener("keydown", (event) => {
    const by = { ArrowUp: -1, ArrowDown: 1, PageUp: -10, PageDown: 10, Home: -Infinity, End: Infinity }[event.key];
    if (!by) return;
    event.preventDefault();
    open(Math.min(Math.max(shown.now + by, 0), shown.rows - 1));
  });
  room.addEventListener("scroll", () => { if (shown?.high && !$("panel-log").hidden) write(); }, { passive: true });
}
