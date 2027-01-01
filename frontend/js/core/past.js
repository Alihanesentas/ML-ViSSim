// The past of an experiment: every change of the settings can be undone and done again, and the last runs stand in a list
// with what was changed and how they ended. Nothing is stored. The list is gone when the page is left.
import { element, short } from "./format.js";
import { $ } from "./page.js";

/** So many earlier runs are listed, and so many changes can be undone. */
const LISTED = 12, KEPT = 100;
/** Changes of the same setting that follow each other so quickly, in milliseconds, are one change. */
const QUICK = 900;

// ---- What was changed, in the words of the page

/** The names of the settings and of their choices, as they stand beside the controls. */
const names = new Map();
function readNames() {
  for (const row of document.querySelectorAll("#setup [data-name], #company [data-name]")) {
    const control = row.querySelector("input:not([type=range]), select"), label = control?.getAttribute("aria-label") ?? row.firstChild?.textContent?.trim();
    if (label) names.set(row.dataset.name, { label, options: Object.fromEntries([...(control?.options ?? [])].map((one) => [one.value, one.textContent])) });
  }
  const method = $("method");
  if (method?.options) names.set("method", { label: "Method", options: Object.fromEntries([...method.options].map((one) => [one.value, one.textContent])) });
}

const plain = (name) => { const text = name.replace(/_/g, " "); return text[0].toUpperCase() + text.slice(1); };
const count = (many, what) => `${many} ${what}${many === 1 ? "" : "s"}`;

/** One change as text, such as "Learning rate 0.1 → 0.5". */
function changeOf(name, from, to) {
  const { label = plain(name), options = {} } = names.get(name) ?? {};
  const simple = (v) => v === null || v === undefined || ["string", "number", "boolean"].includes(typeof v);
  const said = (v) => (typeof v === "number" ? short(v) : v === null || v === undefined || v === "" ? "none" : options[v] ?? String(v));
  if (simple(from) && simple(to)) {
    const text = `${label} ${said(from)} → ${said(to)}`;
    return text.length > 90 ? `${label} changed` : text;
  }
  if (Array.isArray(from) && Array.isArray(to)) {
    const points = name === "added" || name === "changed", by = to.length - from.length;
    if (points) return by ? `${count(Math.abs(by), name === "added" ? "point" : "cell")} ${by > 0 ? (name === "added" ? "added" : "changed") : name === "added" ? "removed" : "restored"}` : `${label} moved`;
    if ([...from, ...to].every(simple) && from.length + to.length < 14) return `${label} ${from.map(said).join(", ") || "none"} → ${to.map(said).join(", ") || "none"}`;
  }
  return `${label} changed`;
}

/** The settings that differ: [name, before, now]. What lies one level deeper counts by itself. */
function differences(from, to) {
  const inside = (v) => v && typeof v === "object" && !Array.isArray(v), found = [];
  for (const name of new Set([...Object.keys(from ?? {}), ...Object.keys(to ?? {})])) {
    const a = from?.[name], b = to?.[name];
    if (JSON.stringify(a) === JSON.stringify(b)) continue;
    if (inside(a) && inside(b)) found.push(...differences(a, b)); else found.push([name, a, b]);
  }
  return found;
}

/**
 * The lines of the run that was seen before, pale and dashed, for the chart of the new one. What lies far beyond the
 * new lines is left out, because it would squeeze them: a run that has diverged is such a case.
 * old, lines: [{ color, points }] of both runs
 * last: where the chart ends at the right
 */
export function pale(old, lines, { last = Infinity, log = false } = {}) {
  const f = log ? (v) => Math.log(Math.max(v, 1e-300)) : (v) => v, now = lines.flatMap(({ points }) => points.map(([, y]) => f(y))).filter(Number.isFinite);
  const low = now.reduce((a, b) => Math.min(a, b), Infinity), high = now.reduce((a, b) => Math.max(a, b), -Infinity), room = 2 * (high - low || Math.abs(high) || 1);
  return old.map(({ color, points }) => ({ name: "run before", color, faded: 0.42, dashed: true, points: points.filter(([x, y]) => x <= last && Number.isFinite(y) && (!log || y > 0) && f(y) >= low - room && f(y) <= high + room) })).filter(({ points }) => points.length > 1);
}

// ---- Undo, redo and the earlier runs

/**
 * back: puts a plan in place and runs it. It gets a copy of the plan, and what was given `beside` it.
 * words: gets the differences [[name, before, now]] and gives a text, or nothing if the usual one is good
 * The object that comes back has
 *   note(plan, { end, run, beside }): called with every run that is shown, before it is drawn. `end` says how it ended,
 *     `run` is kept until the one after the next, and `beside` holds what does not fit into a plan, such as a table.
 *   before(): the run that was seen before this one
 */
export function connectPast({ back, words = () => null }) {
  const ids = new WeakMap();
  let stack = [], at = -1, runs = [], ghost = null, shown = null, since = -Infinity, held = false, number = 0;
  const idOf = (object) => { if (!object) return 0; if (!ids.has(object)) ids.set(object, ++number); return ids.get(object); };

  const button = (id, title, text, by) => element("button", { type: "button", id, title, disabled: true, onclick: () => step(by) }, text);
  const undo = button("undo-change", "Takes back the last change (Ctrl or ⌘ + Z)", "Undo", -1), redo = button("redo-change", "Makes it again (Shift + Ctrl or ⌘ + Z)", "Redo", 1);
  const list = element("ol", { id: "earlier" });
  $("time-panel").append(element("section", {}, element("h2", {}, "Earlier runs"), element("div", { class: "row-of" }, undo, redo), list));

  for (const name of ["pointerdown", "pointerup", "pointercancel"]) addEventListener(name, () => { held = name === "pointerdown"; }, true);

  function note(plan, { end = "", run = null, beside = null } = {}) {
    const key = `${JSON.stringify(plan)} ${idOf(beside)}`, now = stack[at], example = $("example");
    if (now?.key === key) {
      now.end = end;
      shown = run;
      return show();
    }
    readNames();
    const describe = (from) => {
      // Some pages leave the name of the example where it is when a setting is changed afterwards.
      if (example?.value && example.value !== from.example) return { names: ["example"], text: `Example: ${example.selectedOptions[0].textContent}` };
      const changes = differences(JSON.parse(from.plan), plan), other = from.beside !== beside;
      const said = words(changes) ?? changes.slice(0, 2).map((one) => changeOf(...one)).join(", ") + (changes.length > 2 ? ` and ${changes.length - 2} more` : "");
      return { names: changes.map(([name]) => name), text: said || (other ? "Another table" : "Changed") };
    };
    const made = { key, plan: JSON.stringify(plan), beside, end, example: example?.value }, before = stack[at - 1], time = performance.now(), recent = held || time - since < QUICK;
    since = time;
    if (!now) Object.assign(made, { text: "First run", names: [] });
    else {
      Object.assign(made, describe(now));
      // A handle that is drawn along makes many runs, but it is one change.
      if (before && recent && at === stack.length - 1 && !now.visited && now.example === example?.value && String(made.names) === String(now.names)) {
        Object.assign(made, describe(before));
        runs = runs.filter((one) => one !== now);
        stack.pop();
        at--;
        shown = ghost;
      }
    }
    ghost = shown;
    shown = run;
    if (stack[at]?.key === key) { runs = [...runs.filter((one) => one !== stack[at]), stack[at]]; return show(); }
    stack = [...stack.slice(0, at + 1), made].slice(-KEPT);
    at = stack.length - 1;
    runs = [...runs, made].slice(-LISTED);
    show();
  }

  /** Brings a run of the stack back. What the page then notes is already there. */
  function visit(place) {
    const one = stack[place];
    at = place;
    one.visited = true;
    ghost = shown;
    back(JSON.parse(one.plan), one.beside);
    show();
  }
  function step(by) {
    if (stack[at + by]) visit(at + by);
  }
  function choose(one) {
    if (one === stack[at]) return;
    stack = [...stack.slice(0, at + 1), one].slice(-KEPT);
    visit(stack.length - 1);
  }

  function show() {
    undo.disabled = at < 1;
    redo.disabled = at >= stack.length - 1;
    list.replaceChildren(...[...runs].reverse().map((one) => element("li", {}, element("button", { type: "button", "aria-current": String(one === stack[at]), onclick: () => choose(one) }, element("b", {}, one.text), element("span", {}, one.end)))));
  }

  // While somebody writes, these keys belong to the text.
  let writing = null;
  document.addEventListener("input", ({ target }) => { if (target.matches("input:not([type=range], [type=radio], [type=checkbox]), textarea")) writing = target; });
  document.addEventListener("change", ({ target }) => { if (target === writing && !target.matches("textarea, [type=text]")) writing = null; });
  document.addEventListener("focusout", () => { writing = null; });
  document.addEventListener("keydown", (event) => {
    const key = event.key.toLowerCase(), by = key === "z" ? (event.shiftKey ? 1 : -1) : key === "y" ? 1 : 0;
    if (!by || !(event.ctrlKey || event.metaKey) || event.altKey || event.defaultPrevented || writing === event.target) return;
    event.preventDefault();
    step(by);
  });
  return { note, before: () => ghost };
}
