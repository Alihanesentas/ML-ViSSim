// The panel below the desk: every step with its numbers, the checks, what went wrong, and what somebody has changed.
import { element, short } from "../core/format.js";

const TALL = 24, MOST_WEIGHTS = 30, KEPT = 60;

/** One row for every step. Only those in sight are there, so thousands of steps cost nothing. */
class Log {
  constructor(host, go) {
    Object.assign(this, { host, go });
    this.head = element("div", { class: "log-head", role: "row" });
    this.body = element("div", { class: "log-rows" });
    this.box = element("div", { class: "log steps-table", role: "grid", tabindex: 0, "aria-label": "Every step with its numbers. Up and down go to another one" }, this.head, this.body);
    host.append(this.box);
    this.box.addEventListener("scroll", () => this.#draw());
    this.box.addEventListener("keydown", (event) => {
      const by = { ArrowUp: -1, ArrowDown: 1, PageUp: -10, PageDown: 10, Home: -Infinity, End: Infinity }[event.key];
      if (!by || !this.result) return;
      event.preventDefault();
      event.stopPropagation();
      go(Math.min(Math.max(this.step + by, 0), this.result.last));
    });
    new ResizeObserver(() => this.#draw()).observe(host);
  }

  show(result, step) {
    if (result !== this.result) {
      this.result = result;
      const { runs, learned } = result, more = learned.length - MOST_WEIGHTS;
      this.columns = [["step", (k) => k],
        ...runs.flatMap((run, i) => [[runs.length > 1 ? `cost, ${run.name}` : "cost", (k) => run.cost[k], run.color], ...(i ? [] : [["change", (k) => (k && k < run.cost.length ? run.cost[k] - run.cost[k - 1] : undefined)], ["new rows", (k) => run.new?.[k]], ["slope", (k) => run.slope?.[k]]])]),
        ...learned.slice(0, MOST_WEIGHTS).map((name, i) => [name, (k) => runs[0].path[k]?.[i]])];
      this.head.replaceChildren(...this.columns.map(([name, , color]) => element("span", { role: "columnheader", ...(color ? { style: `--run:var(${color})`, class: "ran" } : {}) }, name)), ...(more > 0 ? [element("span", { class: "rest" }, `and ${more} more weights`)] : []));
      this.body.style.height = `${(result.last + 1) * TALL}px`;
      this.box.style.setProperty("--columns", this.columns.length);
      this.step = null;
    }
    if (step === this.step) return;
    this.step = step;
    // The step stays in sight, unless somebody is looking at others with the pointer over them.
    const top = step * TALL, { scrollTop, clientHeight } = this.box, room = clientHeight - TALL - 8;
    if (!this.box.matches(":hover") && room > 0 && (top < scrollTop || top + TALL > scrollTop + room)) this.box.scrollTop = Math.max(0, top - room / 2);
    this.#draw();
  }

  #draw() {
    if (!this.result || !this.box.clientHeight) return;
    const from = Math.max(0, Math.floor(this.box.scrollTop / TALL) - 2), to = Math.min(this.result.last, from + Math.ceil(this.box.clientHeight / TALL) + 3), rows = [];
    for (let k = from; k <= to; k++) {
      rows.push(element("div", { class: `log-row${k === this.step ? " now" : ""}`, role: "row", "aria-selected": String(k === this.step), style: `top:${k * TALL}px`, onclick: () => this.go(k) }, ...this.columns.map(([, of], i) => { const value = of(k); return element("span", { role: i ? "gridcell" : "rowheader" }, value === undefined || value === null ? "" : i ? short(value, 4) : String(value)); })));
    }
    this.body.replaceChildren(...rows);
  }
}

const said = (value) => (typeof value === "number" ? short(value, 4) : String(value));
const some = (list, none) => (list.length > 2 ? `${list.slice(0, 2).join(", ")} and ${list.length - 2} more` : list.join(", ") || none);

/** What is different between two plans, in a few words. */
export function difference(before, now) {
  if (!before) return "Began here";
  const found = [], same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  if (!same(before.law?.text, now.law?.text)) found.push(now.law ? "another law" : "a model without a law");
  else if (before.formula !== now.formula) found.push("another formula");
  if (before.loss !== now.loss) found.push("another cost");
  if (!same(before.equations, now.equations) && same(before.law?.text, now.law?.text)) found.push("other equations");
  const weights = Object.keys(now.weights).filter((name) => name in before.weights && before.weights[name] !== now.weights[name]);
  if (weights.length && before.formula === now.formula) found.push(weights.length > 4 ? "another start" : some(weights.map((name) => `${name} = ${said(now.weights[name])}`)));
  if (!same(before.fixed, now.fixed)) { const held = now.fixed.filter((name) => !before.fixed.includes(name)), free = before.fixed.filter((name) => !now.fixed.includes(name)); found.push(held.length ? `${some(held)} held` : `${some(free)} learns again`); }
  if (!same(before.walkers, now.walkers)) found.push(before.walkers.length !== now.walkers.length || before.walkers.some((one, k) => one.algorithm !== now.walkers[k].algorithm) ? now.walkers.map((one) => one.algorithm).join(", ") : some(now.walkers.flatMap((one, k) => Object.entries(one.settings).filter(([name, value]) => before.walkers[k].settings[name] !== value).map(([name, value]) => `${name.replaceAll("_", " ")} ${said(value)}`))));
  for (const [name, words] of [["steps", "steps"], ["l1", "penalty L1"], ["l2", "penalty L2"], ["batch", "rows per step"], ["pieces", "pieces of the range"]]) if (before[name] !== now[name]) found.push(`${words} ${said(now[name])}`);
  if (!same(before.data, now.data)) {
    const { data } = now, was = before.data;
    if (data.kind !== was.kind) found.push(data.kind === "table" ? "a table of your own" : "rows from a rule");
    else if (!same(data.added, was.added)) found.push(data.added?.length ? `${data.added[0].count} groups as columns` : "without groups");
    else if (data.formula !== was.formula) found.push("another rule for y");
    else found.push(some(Object.keys(data).filter((name) => !same(data[name], was[name])).map((name) => (typeof data[name] === "object" ? name : `${name.replaceAll("_", " ")} ${said(data[name])}`)), "other rows"));
  }
  if (!same(before.turn?.step, now.turn?.step)) found.push(now.turn ? `stepped in at step ${now.turn.step}` : "without the change on the way");
  return found.length ? found.join(", ") : null;
}

export class Logs {
  /** go(step), point(id): shows a screen, restore(entry): the model as it was */
  constructor(host, { go, point, restore, fold }) {
    Object.assign(this, { host, point, restore, entries: [], at: -1 });
    this.panels = Object.fromEntries(["Log", "Checks", "Problems", "History"].map((name) => [name, element("div", { role: "tabpanel", "aria-label": name, class: `pane ${name.toLowerCase()}`, hidden: true })]));
    this.count = element("em", { hidden: true });
    this.tabs = Object.fromEntries(Object.keys(this.panels).map((name) => [name, element("button", { type: "button", role: "tab", onclick: () => { this.open(name); this.onopen?.(); } }, name, ...(name === "Problems" ? [this.count] : []))]));
    const list = element("div", { role: "tablist", "aria-label": "Below the desk" }, ...Object.values(this.tabs));
    list.addEventListener("keydown", (event) => { const by = { ArrowRight: 1, ArrowLeft: -1 }[event.key], names = Object.keys(this.tabs); if (!by) return; event.preventDefault(); event.stopPropagation(); const next = names[(names.indexOf(this.shown) + by + names.length) % names.length]; this.open(next); this.tabs[next].focus(); });
    host.append(element("div", { class: "pane-head" }, list, fold), ...Object.values(this.panels));
    this.log = new Log(this.panels.Log, go);
    this.troubles(new Map(), []);
    this.open("Log");
  }

  open(name) {
    this.shown = name;
    for (const [one, panel] of Object.entries(this.panels)) { panel.hidden = one !== name; this.tabs[one].setAttribute("aria-selected", String(one === name)); this.tabs[one].tabIndex = one === name ? 0 : -1; }
  }

  steps(result, step) { this.log.show(result, step); }

  /** troubles: what the screens have said, more: [{ from, text }] of the page itself */
  troubles(troubles, more) {
    // The same check can lie on the desk as well.
    const all = [...(more || []), ...troubles.values()].filter(({ text }, k, list) => list.findIndex((one) => one.text === text) === k);
    this.count.hidden = !all.length;
    this.count.textContent = all.length;
    this.panels.Problems.replaceChildren(...(all.length ? all.map(({ id, from, text }) => element(id ? "button" : "div", { class: "entry-row", ...(id ? { type: "button", onclick: () => this.point(id), title: `Show ${from}` } : {}) }, element("b", {}, from), element("span", {}, text))) : [element("p", { class: "empty" }, "Nothing has failed, and no check has found anything.")]));
  }

  /** Notes a change. One that only goes back to an earlier entry is that entry again. */
  note(entry) {
    const at = this.entries.findIndex(({ sign }) => sign === entry.sign);
    if (at >= 0) { this.at = at; Object.assign(this.entries[at], { score: entry.score }); } else {
      const words = entry.words ?? difference(this.entries[this.at]?.plan, entry.plan);
      if (!words && this.entries.length) return;
      this.entries.push({ ...entry, words: words ?? "Began here", when: new Date() });
      if (this.entries.length > KEPT) this.entries.shift();
      this.at = this.entries.length - 1;
    }
    this.panels.History.replaceChildren(...this.entries.map((one, k) => element("button", { type: "button", class: `entry-row${k === this.at ? " now" : ""}`, title: k === this.at ? "This is on the desk" : "Go back to it. Nothing is lost", onclick: () => { if (k !== this.at) this.restore(one); } }, element("time", {}, one.when.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })), element("span", {}, one.words[0].toUpperCase() + one.words.slice(1)), element("b", {}, one.score))).reverse());
  }
}
