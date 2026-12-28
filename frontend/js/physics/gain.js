// How much the equations help, as an experiment: the same comparison many times, for one setting after the other.
import { ApiError, post } from "../core/api.js";
import { element, short } from "../core/format.js";
import { $, say } from "../core/page.js";
import { plot } from "../core/plot.js";

export const REGIONS = ["Where it was measured", "In the gap", "After the last one"];
export const AXES = [
  { name: "count", label: "Number of measurements", title: "Measurements", values: [5, 8, 12, 20, 40, 80] },
  { name: "noise", label: "Noise", title: "Noise, in parts of how much the truth varies", values: [0, 0.02, 0.05, 0.1, 0.2, 0.4] },
  { name: "weight", label: "Weight of the equations", title: "All weights but those of the measurements, times", values: [1e-6, 1e-4, 1e-2, 1, 100, 1e4], log: true },
  { name: "number", label: "A wrong number", title: "The number the network is told, in parts of the one on the page", values: [0.5, 0.7, 0.85, 1, 1.2, 1.5, 2] },
];
const ENOUGH = 5;
// Those that do without equations. They are what physics has to beat.
const WITHOUT = ["plain", "regular", "simple"];

const middle = (list) => { const s = [...list].sort((a, b) => a - b), half = s.length >> 1; return s.length % 2 ? s[half] : (s[half - 1] + s[half]) / 2; };
const usable = (list) => list.filter((v) => v !== null && Number.isFinite(v));

let turn = 0;
export const stop = () => { turn++; showRunning(false); };

function showRunning(on) {
  $("measure").textContent = on ? "Stop" : "Measure it";
  $("measured").hidden = !on;
}

/** Asks for one value after the other and shows what is there. `body` is the plan as the backend takes it. */
export async function measure(body, { axis, number, repeats }, ondone) {
  const mine = ++turn, { values } = AXES.find((one) => one.name === axis), found = [];
  showRunning(true);
  try {
    for (const value of values) {
      $("measured").value = found.length / values.length;
      // Without equations nothing depends on their weight, or on their numbers. It is calculated once.
      const again = found.length && (axis === "weight" || axis === "number");
      const answer = await post("measure_physics", { ...body, axis, value, repeats, ...(axis === "number" ? { number } : {}), ...(again ? { only: ["physics"] } : {}) });
      if (mine !== turn) return;
      if (again) for (const [name, one] of Object.entries(found[0].methods)) if (name !== "physics" && !(axis === "number" && name === "solver") && name !== "only" && name !== "conditions") answer.methods[name] = one;
      found.push({ value, ...answer });
      ondone([...found]);
    }
  } catch (error) {
    if (mine !== turn) return;
    if (!(error instanceof ApiError)) throw error;
    say(error.message);
  }
  if (mine === turn) showRunning(false);
}

/** The errors of one method at one value in one region, one for every set of measurements. */
export const errorsOf = (level, name, region) => usable((level.methods[name]?.off ?? []).map((one) => (one.truth ?? one.held)[region]));

/** What the equations change at one value, pair by pair with the best that does without them. */
export function gainAt(level, region) {
  const physics = errorsOf(level, "physics", region), others = WITHOUT.map((name) => [name, errorsOf(level, name, region)]).filter(([, list]) => list.length === physics.length && list.length);
  if (!physics.length || !others.length) return null;
  const [name, best] = others.reduce((a, b) => (middle(b[1]) < middle(a[1]) ? b : a));
  const wins = physics.filter((v, i) => v < best[i]).length, times = middle(best) / middle(physics);
  // Five pairs that all say the same happen by chance once in 16 times, three once in 4.
  return { name, wins, of: physics.length, times, clear: physics.length < ENOUGH ? 0 : wins === physics.length ? 1 : wins === 0 ? -1 : 0 };
}

export function drawGain(levels, { axis, region, colors, labels, wanted }) {
  const { title, log } = AXES.find((one) => one.name === axis), names = [...new Set(levels.flatMap((level) => Object.keys(level.methods)))].filter((name) => colors[name] && wanted.has(name));
  const place = (value) => (log || axis === "count" ? Math.log10(value) : value), width = levels.length > 1 ? Math.min(...levels.slice(1).map((level, i) => place(level.value) - place(levels[i].value))) : 1;
  const lines = [];
  names.forEach((name, n) => {
    const at = (value) => { const moved = place(value) + (n - (names.length - 1) / 2) * 0.05 * width; return log || axis === "count" ? 10 ** moved : moved; };
    const rows = levels.map((level) => [level, errorsOf(level, name, region)]).filter(([, list]) => list.length);
    lines.push({ name: labels[name], color: colors[name], points: rows.map(([level, list]) => [at(level.value), middle(list)]).filter(([, v]) => v > 0) });
    for (const [level, list] of rows) if (Math.min(...list) > 0) lines.push({ name: "", color: colors[name], faded: 0.45, points: [[at(level.value), Math.min(...list)], [at(level.value), Math.max(...list)]] });
  });
  $("gain-keys").replaceChildren(...names.map((name) => element("span", { style: `--run:${colors[name]}` }, element("i"), labels[name])));
  plot($("gain"), {
    x: { title, log: log || axis === "count" }, y: { title: "Error: middle, lowest and highest", log: true }, lines,
    dots: names.map((name, n) => ({ above: true, radius: 3.2, color: colors[name], points: lines.find((line) => line.name === labels[name] && line.color === colors[name]).points })),
  });
  showTable(levels, { region, labels, names, title });
}

function showTable(levels, { region, labels, names }) {
  const cell = (level, name) => { const list = errorsOf(level, name, region); return list.length ? element("td", {}, short(middle(list), 2), " ", element("small", {}, `${short(Math.min(...list), 2)}–${short(Math.max(...list), 2)}`)) : element("td", {}, "–"); };
  const verdict = (level) => {
    const gain = gainAt(level, region);
    if (!gain) return element("td", {}, "–");
    const { wins, of, times, clear, name } = gain, much = times >= 1 ? `${short(times, 2)}× smaller` : `${short(1 / times, 2)}× larger`;
    return element("td", { class: clear > 0 ? "good" : clear < 0 ? "bad" : "" }, clear ? much : `${of < ENOUGH ? "too few to be sure" : "no clear difference"} (${much})`, " ", element("small", {}, `better in ${wins} of ${of}, against “${labels[name]}”`));
  };
  $("gain-table").replaceChildren(element("table", {},
    element("thead", {}, element("tr", {}, element("th", {}, "Value"), element("th", {}, "Error with the equations"), ...names.map((name) => element("th", {}, labels[name])))),
    element("tbody", {}, ...levels.map((level) => element("tr", { "data-value": level.value }, element("td", {}, short(level.value, 3)), verdict(level), ...names.map((name) => cell(level, name)))))));
}
