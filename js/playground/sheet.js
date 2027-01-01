// A table as somebody has it: words, gaps, decimal commas and all. This file says what is in it and makes the plain numbers from it
// that a model can learn from. Nothing is dropped or filled without being said. It knows no page.

export const MOST = { rows: 5000, columns: 40, words: 12 }, LEAST = 8;
const EMPTY = /^(nan|na|n\/a|null|none|-|\?|#n\/a)?$/i, COUNTS = /^(id|index|no|nr|#|row|sıra|unnamed.*|)$/i;
const ANSWER = /^(y|target|label|class|outcome|price|result|score|sales|quality|diagnosis|survived|fiyat|hedef|sonuc|sonuç|sinif|sınıf|etiket)$/i;
const DAY = 86400000;
const many = (count, one, more = `${one}s`) => `${count} ${count === 1 ? one : more}`;

// ---- Reading text

/** The cells of a text whose columns are parted by one sign. Quoted cells may hold that sign, and lines. */
function cellsOf(text, sign) {
  const rows = [[]];
  let cell = "", quoted = false;
  for (let k = 0; k < text.length; k++) {
    const c = text[k];
    if (quoted) { if (c !== '"') cell += c; else if (text[k + 1] === '"') { cell += c; k++; } else quoted = false; }
    else if (c === '"' && !cell.trim()) { quoted = true; cell = ""; }
    else if (c === sign) { rows.at(-1).push(cell); cell = ""; }
    else if (c === "\n" || c === "\r") { if (c === "\r" && text[k + 1] === "\n") k++; rows.at(-1).push(cell); cell = ""; rows.push([]); }
    else cell += c;
  }
  rows.at(-1).push(cell);
  return rows.map((row) => row.map((one) => one.trim())).filter((row) => row.some((one) => one));
}

/** The sign that parts the columns: the one that every line has as often as the others. */
function signOf(text) {
  const lines = text.split(/\r?\n/).filter((line) => line.trim()).slice(0, 20);
  const even = ["\t", ";", ","].map((sign) => { const counts = lines.map((line) => line.replace(/"[^"]*"/g, "").split(sign).length - 1), least = Math.min(...counts); return { sign, least, same: counts.every((count) => count === counts[0]) }; }).filter(({ least }) => least > 0);
  return (even.find(({ same }) => same) ?? even[0])?.sign ?? ",";
}

const WHOLE = /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i, COMMA = /^[+-]?\d*,\d+(e[+-]?\d+)?$/i, GROUPED = /^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$/, POINTS = /^[+-]?\d{1,3}(\.\d{3})+(,\d+)?$/;

/** The number in a cell, or null. comma: a comma parts the decimals here. */
export function numberIn(cell, comma) {
  let text = cell.replace(/[\s ]/g, "").replace(/%$/, "").replace("−", "-");
  if (comma) { if (POINTS.test(text) && text.includes(",")) text = text.replaceAll(".", ""); text = text.replace(",", "."); } else if (GROUPED.test(text)) text = text.replaceAll(",", "");
  if (!WHOLE.test(text)) return null;
  const value = Number(text);
  return Math.abs(value) < 1e30 ? value : null;
}

/** A day as a number of days, or null: 2024-05-31, 31.05.2024 or 31/05/2024. */
function dayIn(cell) {
  const [, y, m, d] = cell.match(/^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[T ].*)?$/) ?? [], [, d2, m2, y2] = cell.match(/^(\d{1,2})[./-](\d{1,2})[./-](\d{4})$/) ?? [];
  const [year, month, day] = [y ?? y2, m ?? m2, d ?? d2].map(Number), date = new Date(Date.UTC(year, month - 1, day));
  return year && date.getUTCMonth() === month - 1 && date.getUTCDate() === day ? date.getTime() / DAY : null;
}

/** Text from a file or from a spreadsheet. The first line gives the names, if it has a word where a number could be. */
export function sheetFrom(text, title = "") {
  const clean = text.replace(/^\ufeff/, ""), sign = signOf(clean), all = cellsOf(clean, sign), wide = Math.max(0, ...all.map((row) => row.length));
  if (!all.length) throw new Error("There is nothing in it.");
  if (wide < 2) throw new Error("There is only one column. A model needs at least one to look at and one to foretell.");
  const rows = all.map((row) => [...row, ...Array(wide - row.length).fill("")]), [first] = rows;
  const named = rows.length > 1 && first.some((cell, k) => cell && numberIn(cell, sign === ";") === null && dayIn(cell) === null && !(rows.slice(1).every((row) => numberIn(row[k], true) === null) && new Set(rows.map((row) => row[k])).size < rows.length / 2 && rows.slice(1).some((row) => row[k] === cell)));
  const body = named ? rows.slice(1) : rows;
  // With a comma between the columns none can stand in a number, unless it was quoted.
  const commas = Array.from({ length: wide }, (_, k) => { const cells = body.map((row) => row[k]).filter((cell) => cell.includes(",")); return cells.length > 0 && (sign === ";" || cells.some((cell) => COMMA.test(cell) && !GROUPED.test(cell))); });
  return settled({ title, columns: Array.from({ length: wide }, (_, k) => ({ name: (named && first[k]) || `Column ${k + 1}`, comma: commas[k], gaps: "middle" })), rows: body, target: null });
}

/** A table of plain numbers, by its columns. The last one is what is foretold. */
export function sheetOf(columns, title = "") {
  const names = Object.keys(columns), count = columns[names[0]].length;
  return settled({ title, columns: names.map((name) => ({ name, comma: false, gaps: "middle" })), rows: Array.from({ length: count }, (_, i) => names.map((name) => String(Number(columns[name][i].toPrecision(6))))), target: names.length - 1 });
}

// ---- What is in it

/** What a column holds: numbers, days, words, or nothing a model could use, with how many cells are empty or do not fit. */
export function look({ rows, columns }, k) {
  const { comma } = columns[k], cells = rows.map((row) => row[k]), filled = cells.filter((cell) => !EMPTY.test(cell)), counts = new Map();
  for (const cell of filled) counts.set(cell, (counts.get(cell) ?? 0) + 1);
  const numbers = filled.map((cell) => numberIn(cell, comma)), good = numbers.filter((v) => v !== null), base = { empty: cells.length - filled.length, odd: 0, words: [...counts].sort((a, b) => b[1] - a[1]).map(([word]) => word) };
  if (!filled.length) return { ...base, kind: "nothing", why: "it is empty" };
  if (good.length >= 0.8 * filled.length) {
    if (new Set(good).size === 1 && filled.length > 3) return { ...base, kind: "number", same: true, odd: filled.length - good.length, why: "it is the same everywhere" };
    const counting = COUNTS.test(columns[k].name.trim()) && good.length === cells.length && good.every((v, i) => i === 0 || v === good[i - 1] + 1);
    return { ...base, kind: "number", odd: filled.length - good.length, ...(counting ? { why: "it only counts the rows" } : {}) };
  }
  const days = filled.filter((cell) => dayIn(cell) !== null).length;
  if (days >= 0.8 * filled.length) return { ...base, kind: "day", odd: filled.length - days };
  if (counts.size > MOST.words) return { ...base, kind: "words", many: true, why: `it has ${counts.size} different words` };
  return { ...base, kind: "words", ...(counts.size === 1 ? { why: "it is the same everywhere" } : {}) };
}

/** Whoever has not chosen yet gets a choice: what can not be used is left out, and the most likely column is foretold. */
function settled(sheet) {
  const seen = sheet.columns.map((_, k) => look(sheet, k));
  sheet.columns.forEach((column, k) => { column.use ??= !seen[k].why; });
  if (sheet.target === null || !sheet.columns[sheet.target]?.use) {
    const able = sheet.columns.flatMap(({ use }, k) => (use ? [k] : []));
    sheet.target = able.find((k) => ANSWER.test(sheet.columns[k].name.trim())) ?? able.at(-1) ?? null;
  }
  return sheet;
}

// ---- The numbers for a model

const middleOf = (values) => { const sorted = [...values].sort((a, b) => a - b), half = sorted.length >> 1; return sorted.length % 2 ? sorted[half] : (sorted[half - 1] + sorted[half]) / 2; };
const quoted = (cell) => (/[",\n]/.test(cell) ? `"${cell.replaceAll('"', '""')}"` : cell);

/**
 * content: a CSV of plain numbers, the target last. kept: which row of the sheet each of its rows is.
 * labels: for each of its columns what it comes from. notes: everything that was done to the table, in sentences. two: y is 0 or 1
 */
export function plain(sheet) {
  const { rows, columns, target } = sheet, notes = [], out = [], left = [];
  if (target === null || target === undefined) throw new Error("No column has numbers or words that a model could foretell.");
  const seen = columns.map((_, k) => look(sheet, k)), valueOf = (k) => { const { comma } = columns[k], read = seen[k].kind === "day" ? dayIn : (cell) => numberIn(cell, comma); return rows.map((row) => (EMPTY.test(row[k]) ? null : read(row[k]))); };
  let stays = rows.map(() => true);
  columns.forEach((column, k) => {
    if (k === target) return;
    if (!column.use) { left.push(column.name); return; }
    const { kind, words, empty, odd } = seen[k];
    if (kind === "words") {
      // The word that comes most often needs no column: there all others are 0.
      const [usual, ...others] = words, lone = words.length === 2;
      if (!others.length) return void left.push(column.name);
      for (const word of others) out.push({ label: `${column.name} ${word}`, from: k, values: rows.map((row) => (row[k] === word ? 1 : 0)) });
      if (empty && column.gaps === "drop") stays = stays.map((stay, i) => stay && !EMPTY.test(rows[i][k]));
      notes.push(`${column.name} has words: ${lone ? `1 stands for ${others[0]}, 0 for ${usual}` : `${others.length} columns of 0 and 1, and ${usual} is where all are 0`}.${empty ? ` ${many(empty, "empty cell")} ${column.gaps === "drop" ? "left out with the row" : `count${empty === 1 ? "s" : ""} as ${usual}`}.` : ""}`);
      return;
    }
    const values = valueOf(k), gaps = empty + odd;
    if (gaps) {
      const what = [...(empty ? [many(empty, "empty cell")] : []), ...(odd ? [`${many(odd, "cell")} that ${odd === 1 ? "is" : "are"} no number`] : [])].join(" and ");
      if (column.gaps === "drop") { stays = stays.map((stay, i) => stay && values[i] !== null); notes.push(`${column.name} has ${what}. Those rows are left out.`); }
      else { const middle = middleOf(values.filter((v) => v !== null)); values.forEach((v, i) => { if (v === null) values[i] = middle; }); notes.push(`${column.name} has ${what}, filled with its median ${Number(middle.toPrecision(4))}.`); }
    }
    if (kind === "day") { const first = values.reduce((a, b) => Math.min(a, b ?? a), Infinity); values.forEach((v, i) => { if (v !== null) values[i] = v - first; }); notes.push(`${column.name} counts the days from the first one.`); }
    out.push({ label: column.name, from: k, values });
  });
  if (left.length) notes.push(`Left out: ${left.join(", ")}.`);
  const answer = { from: target, label: columns[target].name, values: valueOf(target) }, about = seen[target];
  if (about.kind === "words") {
    const one = about.words.length === 2 ? about.words[1] : about.words[0];
    Object.assign(answer, { label: `${answer.label} is ${one}`, values: rows.map((row) => (EMPTY.test(row[target]) ? null : row[target] === one ? 1 : 0)) });
    notes.push(`${columns[target].name} has words, so the model foretells the chance of ${one}.`);
  }
  const without = answer.values.filter((v) => v === null).length;
  if (without) { stays = stays.map((stay, i) => stay && answer.values[i] !== null); notes.push(`${many(without, "row")} without ${columns[target].name} can not be learned from.`); }
  if (!out.length) throw new Error("There is no column left to look at. Use at least one besides the target.");
  if (out.length > MOST.columns - 1) { notes.push(`Only the first ${MOST.columns - 1} of ${out.length} columns are used.`); out.length = MOST.columns - 1; }
  let kept = stays.flatMap((stay, i) => (stay ? [i] : []));
  if (kept.length < LEAST) throw new Error(`${many(kept.length, "complete row")} is too few. It takes at least ${LEAST}.`);
  if (kept.length > MOST.rows) {
    // Every so manieth one, so that they come from the whole table.
    const all = kept.length;
    kept = Array.from({ length: MOST.rows }, (_, i) => kept[Math.floor((i * all) / MOST.rows)]);
    notes.push(`${MOST.rows.toLocaleString("en")} of ${all.toLocaleString("en")} rows are used, spread over the whole table.`);
  }
  const all = [...out, answer], ys = kept.map((i) => answer.values[i]);
  return { content: `${all.map(({ label }) => quoted(label)).join(",")}\n${kept.map((i) => all.map(({ values }) => values[i]).join(",")).join("\n")}\n`, kept, labels: all.map(({ label, from }) => ({ label, from })), notes, two: ys.every((v) => v === 0 || v === 1) && new Set(ys).size === 2, mean: ys.reduce((a, b) => a + b, 0) / ys.length };
}

/** The table itself as a file, as somebody sees it. */
export const csvOf = ({ columns, rows }) => [columns.map(({ name }) => name), ...rows].map((row) => row.map(quoted).join(",")).join("\n") + "\n";

// ---- Changing it

export const changes = {
  cell(sheet, i, k, text) { sheet.rows[i][k] = text.trim(); },
  addRow(sheet) { sheet.rows.push(sheet.columns.map((_, k) => { const { kind, words } = look(sheet, k); return kind === "number" ? "" : (words[0] ?? ""); })); },
  dropRow(sheet, i) { sheet.rows.splice(i, 1); },
  addColumn(sheet) {
    let n = sheet.columns.length + 1;
    while (sheet.columns.some(({ name }) => name === `Column ${n}`)) n++;
    // It comes before the target, which stays the last thing one reads.
    const at = sheet.target === sheet.columns.length - 1 ? sheet.target : sheet.columns.length;
    sheet.columns.splice(at, 0, { name: `Column ${n}`, comma: false, gaps: "middle", use: true });
    for (const row of sheet.rows) row.splice(at, 0, "0");
    if (at <= sheet.target) sheet.target++;
    return at;
  },
  dropColumn(sheet, k) { sheet.columns.splice(k, 1); for (const row of sheet.rows) row.splice(k, 1); if (sheet.target === k) sheet.target = null; else if (sheet.target > k) sheet.target--; settled(sheet); },
  rename(sheet, k, name) { if (name.trim()) sheet.columns[k].name = name.trim(); },
};

// ---- Ready patterns

/** Numbers by chance that are the same for the same seed. */
export function dice(seed) {
  let state = (seed + 1) * 0x9e3779b9;
  const next = () => { state = (state + 0x6d2b79f5) | 0; let t = Math.imul(state ^ (state >>> 15), 1 | state); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return { even: (low = 0, high = 1) => low + (high - low) * next(), bell: () => Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next()) };
}

// How y follows x, or where the points of the two classes lie before anything disturbs them. All of them go from about −3 to 3.
const turn = (r, a) => [r * Math.cos(a), r * Math.sin(a)];
export const PATTERNS = {
  line: { title: "Line", kind: "curve", y: (x) => 0.8 * x },
  wave: { title: "Wave", kind: "curve", y: (x) => 2 * Math.sin(1.6 * x) },
  bend: { title: "Parabola", kind: "curve", y: (x) => 0.55 * x * x - 2 },
  step: { title: "Step", kind: "curve", y: (x) => (x < 0.3 ? -1.4 : 1.4) },
  series: { title: "Time series", kind: "curve", even: true, y: (x) => 0.55 * x + 0.8 * Math.sin(5 * x) },
  clusters: { title: "Clusters", kind: "classes", at: (c, d) => [(c ? 1.2 : -1.2) + 0.55 * d.bell(), (c ? 0.9 : -0.9) + 0.55 * d.bell()] },
  moons: { title: "Moons", kind: "classes", at: (c, d) => { const a = d.even(0, Math.PI); return c ? [1.6 * (1 - Math.cos(a)) - 0.8, 0.8 - 1.6 * Math.sin(a)] : [1.6 * Math.cos(a) - 0.8, 1.6 * Math.sin(a) - 0.4]; } },
  rings: { title: "Rings", kind: "classes", at: (c, d) => turn(c ? 2.3 : 0.9, d.even(0, 2 * Math.PI)) },
  corners: { title: "XOR", kind: "classes", at: (c, d) => { const x = d.even(0.25, 2.4) * (d.even() < 0.5 ? -1 : 1), y = d.even(0.25, 2.4); return [x, c ? Math.sign(x) * y : -Math.sign(x) * y]; } },
  spiral: { title: "Spiral", kind: "classes", at: (c, d) => { const t = d.even(0.1, 1); return turn(2.6 * t, 7 * t + (c ? Math.PI : 0)); } },
};

/** Points of a pattern: [x, y] or [x1, x2, class]. noise goes with the height of the pattern, outliers is a share of the points. */
export function pattern(name, { rows = 120, noise = 0.2, outliers = 0, seed = 0 } = {}) {
  const { kind, y, at, even } = PATTERNS[name], d = dice(seed);
  return Array.from({ length: rows }, (_, i) => {
    const wild = d.even() < outliers;
    if (kind === "curve") { const x = even ? -3 + (6 * i) / (rows - 1) : d.even(-3, 3), v = y(x) + noise * d.bell(); return [x, wild ? d.even(-3, 3) : v]; }
    const c = i % 2, [a, b] = at(c, d);
    return [a + noise * d.bell(), b + noise * d.bell(), wild ? 1 - c : c];
  }).map((one) => one.map((v) => Number(v.toFixed(3))));
}

/** The points as a table. drawn says that they came from the drawing, so it can go on with them. */
export function sheetOfPoints(points, kind, title = "drawn") {
  const names = kind === "curve" ? ["x", "y"] : ["x1", "x2", "class"];
  return { ...sheetOf(Object.fromEntries(names.map((name, k) => [name, points.map((one) => one[k])])), title), drawn: kind };
}
export const pointsOf = ({ rows }) => rows.map((row) => row.map(Number));
