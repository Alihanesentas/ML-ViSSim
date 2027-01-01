// The experiments of the lab: every training with all that is needed to do it again, kept in this browser. Nothing leaves it.
import { element, short } from "../core/format.js";

const KEY = "lab-experiments", TABLES = "lab-experiment-tables", MOST = 200, POINTS = 80, WEIGHTS = 60, ROOM = 2_000_000;

const load = (key, usual) => { try { return JSON.parse(localStorage.getItem(key)) ?? usual; } catch { return usual; } };
const store = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; } };

/** A short name for a text. Two tables with the same content have the same one. */
export function markOf(text) {
  let a = 0xdeadbeef, b = 0x41c6ce57;
  for (let i = 0; i < text.length; i++) { const c = text.charCodeAt(i); a = Math.imul(a ^ c, 2654435761); b = Math.imul(b ^ c, 1597334677); }
  a = Math.imul(a ^ (a >>> 16), 2246822507) ^ Math.imul(b ^ (b >>> 13), 3266489909);
  b = Math.imul(b ^ (b >>> 16), 2246822507) ^ Math.imul(a ^ (a >>> 13), 3266489909);
  return (4294967296 * (2097151 & b) + (a >>> 0)).toString(36);
}

/** Some values of a long line, always with the first and the last one. */
const thinned = (line) => { const count = Math.min(POINTS, line.length); return Array.from({ length: count }, (_, k) => { const at = Math.round((k * (line.length - 1)) / Math.max(1, count - 1)), v = line[at]; return [at, v === null || !Number.isFinite(v) ? null : Number(v.toPrecision(5))]; }); };

/** What makes an experiment the one it is. The layout, the step in sight and the view are not part of it. */
export function planOfExperiment({ screens, show, sides, axes, mode, test, learns, ...plan }) { return plan; }

export class Journal {
  constructor() {
    this.heard = new Set();
    this.#read();
    addEventListener("storage", ({ key }) => { if (key === KEY || key === TABLES) { this.#read(); for (const hear of this.heard) hear(); } });
  }

  /** What is stored now. Another tab may have written something, so every change begins with this. What could not be stored stands only here. */
  #read() {
    if (this.kept === false) return;
    this.entries = load(KEY, []).filter((one) => one?.id && one.plan && Array.isArray(one.runs));
    this.tables = load(TABLES, {});
  }

  on(hear) { this.heard.add(hear); return () => this.heard.delete(hear); }

  #keep() {
    // Those with a note stay longest. A table goes with the last experiment that used it.
    while (this.entries.length > MOST) { const at = this.entries.findIndex(({ note }) => !note); this.entries.splice(Math.max(at, 0), 1); }
    for (const mark of Object.keys(this.tables)) if (!this.entries.some((one) => one.data.mark === mark)) delete this.tables[mark];
    // The oldest ones make room. Where nothing can be stored at all, they stay as long as the page is open.
    let some = this.entries;
    while (!(this.kept = store(KEY, some)) && some.length > 1) some = some.slice(1);
    if (this.kept) this.entries = some;
    store(TABLES, this.tables);
    for (const hear of this.heard) hear();
  }

  /** Puts down a training. The same one again is not another experiment: it says whether the result was the same. */
  add({ plan, runs, data, kind, exact, table, scores, searched }) {
    this.#read();
    const own = planOfExperiment(plan), sign = markOf(JSON.stringify([own, data.mark])), before = this.entries.find((one) => one.sign === sign), ends = runs.map(({ cost }) => cost.at(-1));
    if (before) {
      if (searched) { before.searched = searched; this.#keep(); }
      const off = Math.max(...ends.map((v, k) => Math.abs(v - before.runs[k]?.cost) / Math.max(Math.abs(v), 1e-12)));
      // Undo and redo ask for nothing new, so only another visit counts as another time.
      if (!this.fresh?.has(sign)) { before.again = { times: (before.again?.times ?? 0) + 1, same: off < 1e-6 }; (this.fresh ??= new Set()).add(sign); this.#keep(); }
      this.now = before.id;
      for (const hear of this.heard) hear();
      return before;
    }
    const entry = {
      id: 1 + this.entries.reduce((most, { id }) => Math.max(most, id), 0), sign, at: Date.now(), plan: structuredClone(own), data, kind: kind ?? "", exact: exact ?? null, ...(searched ? { searched } : {}),
      runs: runs.map(({ name, cost, valid, stop, path }, k) => ({ name, steps: cost.length - 1, stop, start: cost[0], cost: cost.at(-1), valid: valid?.at(-1) ?? null, lowest: valid ? Math.min(...valid.filter((v) => v !== null)) : null, ...scores[k], curve: thinned(cost), weights: path.at(-1).length <= WEIGHTS ? Array.from(path.at(-1), (w) => Number(w.toPrecision(7))) : null })),
    };
    if (table && !this.tables[data.mark] && JSON.stringify(this.tables).length + table.content.length < ROOM) this.tables[data.mark] = { name: data.name, sheet: table.sheet };
    this.entries.push(entry);
    (this.fresh ??= new Set()).add(sign);
    this.now = entry.id;
    this.#keep();
    return entry;
  }

  note(id, text) { this.#read(); const one = this.entries.find((other) => other.id === id); if (one) { one.note = text.trim().slice(0, 200); this.#keep(); } }
  remove(ids) { this.#read(); this.entries = this.entries.filter(({ id }) => !ids.includes(id)); this.#keep(); }
}

// ---- What an experiment says, for the table, the comparison and the files

const number = (v, digits = 4) => (v === null || v === undefined || !Number.isFinite(v) ? "" : short(v, digits));
const words = (name) => name.replaceAll("_", " ");
export const settingsOf = ({ algorithm, settings }) => Object.entries(settings ?? {}).map(([name, value]) => `${words(name)} ${typeof value === "number" ? Number(value.toPrecision(5)) : value}`);
export const algorithmOf = (walker, k, entry) => entry.runs[k]?.name ?? walker.algorithm;
export const costOf = ({ loss, equations = [], with_data, law }) => [...(loss && (with_data ?? !(law || equations.length)) ? [loss] : []), ...equations.map(({ text, weight }) => `${weight === 1 ? "" : `${weight} `}(${text})^2`)].join(" + ") || "the formula itself";
export const scoreOf = ({ score, classes }) => (score === null || score === undefined ? "" : classes ? `${(100 * score).toFixed(1)} %` : short(score, 4));

/** Every line of a comparison: its name, and the value of one experiment as text. */
export const FIELDS = [
  ["Time", (one) => new Date(one.at).toLocaleString([], { dateStyle: "short", timeStyle: "short" })],
  ["Note", (one) => one.note ?? ""],
  ["Data", (one) => one.data.name],
  ["Rows", (one) => [["train", one.data.train], ["validation", one.data.valid], ["test", one.data.test]].filter(([, n]) => n).map(([name, n]) => `${n} ${name}`).join(", ")],
  ["Seed of the data", (one) => String(one.plan.data.seed ?? "")],
  ["Model", (one) => one.plan.law?.text ?? one.plan.formula],
  ["Kind", (one) => one.kind],
  ["Cost", (one) => costOf(one.plan)],
  ["Penalties", (one) => [["L1", one.plan.l1], ["L2", one.plan.l2]].filter(([, v]) => v).map(([name, v]) => `${name} ${v}`).join(", ")],
  ["Algorithm", (one) => one.plan.walkers.map((walker, k) => algorithmOf(walker, k, one)).join("\n")],
  ["Hyperparameters", (one) => one.plan.walkers.map((walker) => settingsOf(walker).join(", ")).join("\n")],
  ["Found by", (one) => (one.searched ? `search, best of ${one.searched.trials} trials, ${one.searched.unit} ${number(one.searched.error)} ± ${number(one.searched.off, 2)} on ${one.searched.folds} folds` : "")],
  ["Steps", (one) => [`${one.plan.steps}`, one.plan.batch ? `batch ${one.plan.batch}` : "", one.plan.clip ? `clipping ${one.plan.clip}` : "", one.plan.patience ? `early stopping ${one.plan.patience}` : "", one.plan.pieces > 1 ? `${one.plan.pieces} time segments` : ""].filter(Boolean).join(", ")],
  ["Initial weights", (one) => { const all = Object.entries(one.plan.weights); return `${all.slice(0, 6).map(([name, w]) => `${name} = ${number(w)}`).join(", ")}${all.length > 6 ? `, and ${all.length - 6} more` : ""}`; }],
  ["Final weights", (one) => { const names = Object.keys(one.plan.weights).filter((name) => !one.plan.fixed?.includes(name)), all = one.runs.map(({ weights }) => (weights?.length === names.length ? `${weights.slice(0, 6).map((w, k) => `${names[k]} = ${number(w)}`).join(", ")}${weights.length > 6 ? `, and ${weights.length - 6} more` : ""}` : "")); return all.some(Boolean) ? all.join("\n") : ""; }],
  ["Training cost", (one) => one.runs.map(({ cost }) => number(cost, 5)).join("\n"), (one) => Math.min(...one.runs.map(({ cost }) => cost))],
  ["Validation cost", (one) => one.runs.map(({ valid }) => number(valid, 5)).join("\n"), (one) => Math.min(...one.runs.map(({ valid }) => valid ?? Infinity))],
  ["Validation score", (one) => one.runs.map(scoreOf).join("\n"), (one) => -Math.max(...one.runs.map(({ score }) => score ?? -Infinity))],
  ["Exact minimum", (one) => number(one.exact, 5)],
  ["Stopped", (one) => one.runs.map(({ steps, stop }) => `${{ diverged: "diverged", flat: "converged", early: "early stopping" }[stop] ?? "all steps"}, step ${steps}`).join("\n")],
  ["Repeated", (one) => (one.again ? `${one.again.times} ${one.again.times === 1 ? "time" : "times"}, ${one.again.same ? "same result" : "other result"}` : "")],
];

const save = (name, text, type) => { const link = element("a", { href: URL.createObjectURL(new Blob([text], { type })), download: name }); link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 1000); };
// A note that begins like a formula stays a text in a spreadsheet.
const plain = (text) => (/^[=+\-@\t\r]/.test(text) && !Number.isFinite(Number(text)) ? `'${text}` : text);
const cell = (text) => `"${plain(String(text)).replaceAll('"', '""').replaceAll("\n", " | ")}"`;
const day = () => new Date().toISOString().slice(0, 10);

export const asTable = (entries) => [["Experiment", ...FIELDS.map(([name]) => name)], ...entries.map((one) => [one.id, ...FIELDS.map(([, of]) => of(one))])].map((row) => row.map(cell).join(",")).join("\n");
export const saveTable = (entries) => save(`experiments-${day()}.csv`, `${asTable(entries)}\n`, "text/csv");
export const savePlans = (entries, tables) => save(`experiments-${day()}.json`, JSON.stringify({ made_with: "ML-ViSSim", experiments: entries, tables: Object.fromEntries(Object.entries(tables).filter(([mark]) => entries.some(({ data }) => data.mark === mark))) }, null, 1), "application/json");

const safe = (text) => String(text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

/** The best of those that can be compared: the same rows, the same split and the same score. */
export function bestOf(entries) {
  const groups = Map.groupBy ? Map.groupBy(entries, groupOf) : entries.reduce((all, one) => all.set(groupOf(one), [...(all.get(groupOf(one)) ?? []), one]), new Map()), best = new Set();
  const by = FIELDS.find(([name]) => name === "Validation score")[2];
  for (const some of groups.values()) { const able = some.filter((one) => Number.isFinite(by(one))); if (able.length > 1) best.add(able.reduce((a, b) => (by(b) < by(a) ? b : a)).id); }
  return best;
}
const groupOf = ({ data, plan, runs: [run] }) => JSON.stringify([data.mark, data.train, data.valid, plan.data.target, plan.data.seed, plan.data.share, !!run.classes]);

/** The curves of the cost as a picture that fits into a page. */
export function curvesOf(entries, width = 720, height = 220) {
  const lines = entries.flatMap((one, n) => one.runs.map(({ curve }, k) => ({ id: one.id, k, n, curve: curve.filter(([, v]) => v > 0) }))).filter(({ curve }) => curve.length > 1);
  if (!lines.length) return "";
  const all = lines.flatMap(({ curve }) => curve), last = Math.max(...all.map(([at]) => at), 1), logs = all.map(([, v]) => Math.log10(v)), low = Math.min(...logs), high = Math.max(...logs), x = (at) => 50 + ((width - 110) * at) / last, y = (v) => 10 + ((height - 40) * (high - Math.log10(v))) / (high - low || 1);
  // The names stand at the ends, one below the other where the lines end together.
  const names = lines.map((one) => ({ one, at: y(one.curve.at(-1)[1]) + 4 })).sort((a, b) => a.at - b.at);
  names.forEach((name, k) => { if (k) name.at = Math.max(name.at, names[k - 1].at + 11); });
  const over = Math.max(0, (names.at(-1).at ?? 0) - (height - 18)), stands = new Map(names.map(({ one, at }) => [one, at - over]));
  const tone = (n) => `hsl(${(n * 137 + 205) % 360} 60% 48%)`;
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Training cost over the steps"><g font-size="11" fill="currentColor"><text x="46" y="16" text-anchor="end">${safe(short(10 ** high, 2))}</text><text x="46" y="${height - 28}" text-anchor="end">${safe(short(10 ** low, 2))}</text><text x="50" y="${height - 12}">0</text><text x="${width - 60}" y="${height - 12}" text-anchor="end">step ${last}</text></g>${lines.map((one) => { const { id, k, n, curve } = one; return `<path d="M${curve.map(([at, v]) => `${x(at).toFixed(1)} ${y(v).toFixed(1)}`).join("L")}" fill="none" style="stroke:${tone(n)};stroke-width:1.6"${k ? ' stroke-dasharray="5 3"' : ""}/><text x="${(x(curve.at(-1)[0]) + 5).toFixed(1)}" y="${stands.get(one).toFixed(1)}" font-size="11" fill="${tone(n)}">${id}</text>`; }).join("")}</svg>`;
}

/** A page of its own that can be read, printed and sent without the lab. */
export function asReport(entries) {
  const best = bestOf(entries), differs = ([, of]) => new Set(entries.map(of)).size > 1, filled = ([, of]) => entries.some((one) => of(one)), table = (fields) => `<table><thead><tr><th></th>${entries.map(({ id }) => `<th>${id}${best.has(id) ? " *" : ""}</th>`).join("")}</tr></thead><tbody>${fields.map(([name, of]) => `<tr><th>${safe(name)}</th>${entries.map((one) => `<td>${safe(of(one)).replaceAll("\n", "<br>")}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  const rows = FIELDS.filter(filled), same = entries.length > 1 ? rows.filter((one) => !differs(one)) : [], other = entries.length > 1 ? rows.filter(differs) : rows;
  return `<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Experiments ${day()}</title><style>body{font:14px/1.5 system-ui,sans-serif;margin:32px auto;max-width:1100px;padding:0 20px;color:#1b1b1b;background:#fff}h1{font-size:22px}h2{font-size:16px;margin-top:28px}table{border-collapse:collapse;width:100%}th,td{text-align:left;vertical-align:top;padding:5px 10px 5px 0;border-bottom:1px solid #ddd;overflow-wrap:anywhere}tbody th{font-weight:500;color:#666;white-space:nowrap}svg{width:100%;max-width:820px}p{max-width:70ch}</style>
<h1>Experiments ${entries.map(({ id }) => id).join(", ")}</h1><p>${new Date().toLocaleString()}</p>
${other.length ? `<h2>${entries.length > 1 ? "What differs" : "Setup and result"}</h2>${table(other)}` : ""}${best.size ? "<p>* Best validation score among those with the same rows and the same split.</p>" : ""}
<h2>Training cost</h2>${curvesOf(entries)}
${same.length ? `<h2>The same in all</h2>${table(same).replace(/<thead>.*?<\/thead>/, "").replaceAll(/(<tr><th>[^<]*<\/th><td>.*?<\/td>)(<td>.*?<\/td>)*/g, "$1")}` : ""}
<h2>Method</h2><p>The cost is the mean over the training rows. The validation rows take no part in the training. The test rows are not used here, so none of these numbers says how well a chosen model does on unseen data.${entries.some(({ exact }) => exact !== null) ? " The exact minimum comes from the normal equations of a quadratic cost." : ""}</p></html>`;
}
export const saveReport = (entries) => save(`experiments-${day()}.html`, asReport(entries), "text/html");
