import { drawing, element, short } from "../core/format.js";
import { plot } from "../core/plot.js";
import { FIELDS, algorithmOf, bestOf, savePlans, saveReport, saveTable, scoreOf } from "../playground/journal.js";

const COLORS = ["--run-1", "--run-2", "--run-3", "--run-4", "--run-5", "--run-6"], toneOf = (n) => `var(${COLORS[n % COLORS.length]})`;
const clock = (at) => { const day = new Date(at), today = new Date().toDateString() === day.toDateString(); return day.toLocaleString([], today ? { hour: "2-digit", minute: "2-digit" } : { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }); };
const lines = (text) => text.split("\n").map((line) => element("span", {}, line));

/** Every training of this browser: to look at again, to hold against others, and to take along as a report. */
export const experiments = {
  name: "experiments", title: "Experiments", uses: "every run", group: "Validation", about: "Every run with its data, model, cost, hyperparameters, seed and result. Compare some of them, open one again, save a report.", takes: [],
  open(host, desk) {
    const { journal, reopen } = desk.does, chosen = new Set(), list = element("div", { class: "runs", role: "table", "aria-label": "Experiments" }), beside = element("div", { class: "held" }), box = element("div", { class: "experiments" });
    const some = () => journal.entries.filter(({ id }) => chosen.has(id)), those = () => { const all = some(); return all.length ? all : journal.entries; };
    const act = (label, title, onclick) => element("button", { type: "button", title, onclick }, label);
    const acts = element("div", { class: "run-acts" },
      act("Report", "Save the selected experiments, or all, as a page to read or print", () => saveReport(those())),
      act("CSV", "Save the selected experiments, or all, as a table", () => saveTable(those())),
      act("JSON", "Save the selected experiments, or all, with everything needed to run them again", () => savePlans(those(), journal.tables)));
    const remove = act("Delete", "Delete the selected experiments", () => { const ids = [...chosen]; chosen.clear(); journal.remove(ids); });
    acts.append(remove);
    box.append(acts, element("div", { class: "both" }, list, beside));
    host.append(box);

    function draw() {
      const { entries } = journal, best = bestOf(entries);
      for (const id of chosen) if (!entries.some((one) => one.id === id)) chosen.delete(id);
      for (const button of acts.children) button.disabled = !entries.length;
      remove.disabled = !chosen.size;
      if (!entries.length) { list.replaceChildren(element("p", { class: "empty" }, "No experiments yet. Every finished run is added here.")); beside.replaceChildren(); return; }
      const head = element("div", { class: "run-row heads", role: "row" }, ...["", "", "Time", "Data", "Model", "Algorithm", "Training cost", "Validation", ""].map((name) => element("span", { role: "columnheader" }, name)));
      list.replaceChildren(head, ...[...entries].reverse().map((one) => {
        const pick = element("input", { type: "checkbox", checked: chosen.has(one.id), "aria-label": `Select experiment ${one.id}`, onchange: () => { if (!chosen.delete(one.id)) chosen.add(one.id); draw(); } });
        return element("div", { class: `run-row${one.id === journal.now ? " now" : ""}`, role: "row" },
          element("span", {}, pick), element("b", {}, String(one.id)), element("span", { title: new Date(one.at).toLocaleString() }, clock(one.at)),
          element("span", { title: one.data.name }, one.data.name), element("span", { class: "typed", title: `${one.plan.law?.text ?? one.plan.formula}${one.note ? `\n${one.note}` : ""}` }, one.note ? element("em", {}, one.note) : (one.plan.law?.text ?? one.plan.formula).split("\n").at(-1)),
          element("span", { class: "many" }, ...lines(one.plan.walkers.map((walker, k) => algorithmOf(walker, k, one)).join("\n"))),
          element("span", { class: "many numbers" }, ...lines(one.runs.map(({ cost }) => short(cost, 4)).join("\n"))),
          element("span", { class: `many numbers${best.has(one.id) ? " best" : ""}`, title: best.has(one.id) ? "Best validation score among those with the same rows and split" : "" }, ...lines(one.runs.map((run) => scoreOf(run) || "–").join("\n"))),
          one.id === journal.now ? element("span", {}, "open") : element("button", { type: "button", title: "Open this experiment again with its data", onclick: () => reopen(one, journal.tables[one.data.mark]?.sheet) }, "Open"));
      }));
      compare();
    }

    /** One experiment is told whole. Of several only what differs comes first, because that is what made the difference. */
    function compare() {
      const all = some();
      box.classList.toggle("holding", !!all.length);
      if (!all.length) return beside.replaceChildren();
      const filled = FIELDS.filter(([, of]) => all.some((one) => of(one))), differs = ([, of]) => new Set(all.map(of)).size > 1, chart = drawing("svg", { id: "held-curves", role: "img", "aria-label": "Training cost over the steps" }), curves = element("div", { class: "curves" }, chart);
      const rows = (fields) => fields.map(([name, of]) => element("tr", {}, element("th", { scope: "row" }, name), ...all.map((one) => element("td", {}, ...lines(of(one))))));
      const note = all.length === 1 ? [element("label", { class: "noted" }, "Note", element("input", { type: "text", maxlength: 200, value: all[0].note ?? "", onchange: ({ target }) => journal.note(all[0].id, target.value) }))] : [], same = all.length > 1 ? filled.filter((one) => !differs(one)) : [];
      beside.replaceChildren(...note, curves, element("table", {}, element("thead", {}, element("tr", {}, element("th", {}, all.length > 1 ? "Differs" : ""), ...all.map(({ id }, n) => element("th", { scope: "col" }, element("i", { class: "swatch", style: `background:${toneOf(n)}` }), String(id))))), element("tbody", {}, ...rows(all.length > 1 ? filled.filter(differs) : filled))),
        ...(same.length ? [element("details", {}, element("summary", {}, `The same in all: ${same.length}`), element("table", {}, element("tbody", {}, ...same.map(([name, of]) => element("tr", {}, element("th", { scope: "row" }, name), element("td", {}, ...lines(of(all[0]))))))))] : []));
      plot(chart, { x: { title: "Step" }, y: { title: "Training cost", log: true }, lines: all.flatMap(({ id, runs }, n) => runs.map(({ name, curve }, k) => ({ name: runs.length > 1 ? `${id} ${name ?? k + 1}` : `${id}`, color: toneOf(n), faded: k ? 0.6 : undefined, points: curve.filter(([, v]) => v > 0) }))).filter(({ points }) => points.length > 1) });
    }

    const leave = journal.on(draw);
    draw();
    return { show() { desk.say(journal.kept === false ? `${journal.entries.length}, gone after a reload: this browser stores nothing` : `${journal.entries.length}, kept in this browser`); }, close: leave };
  },
};
