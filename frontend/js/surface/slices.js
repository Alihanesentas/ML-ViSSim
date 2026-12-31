// The cost as plain curves: along w0 and along w1 through every ball, and the loss of single rows.
import { post } from "../core/api.js";
import { unpack } from "../core/neurons.js";
import { plot } from "../core/plot.js";
import { $, nameOf, state } from "./state.js";

const AT_ONCE = 25; // places that one request asks for
const TANGENT = 0.09; // half the length of a tangent, as a share of the axis
const parts = new WeakMap(); // for every run: the answers, by their number

const numbers = (text) => new Float32Array(unpack(text).buffer);

/** The part of the answers with this step, or undefined until it is there. Then `onnews` is called. */
function partOf(run, step, onnews, onproblem) {
  if (!parts.has(run)) parts.set(run, new Map());
  const known = parts.get(run), which = Math.floor(step / AT_ONCE);
  if (!known.has(which) && step <= run.steps) {
    known.set(which, undefined);
    const from = which * AT_ONCE, places = run.w0.slice(from, from + AT_ONCE).map((w0, k) => [w0, run.w1[from + k]]);
    post("slices", { ...run.made, places }).then(({ along0, along1, loss, ...axes }) => {
      known.set(which, { ...axes, along: [numbers(along0), numbers(along1)], loss: loss && { ...loss, rows: numbers(loss.rows) } });
      if (state.runs.includes(run)) onnews();
    }).catch((error) => {
      known.delete(which);
      if (state.runs.includes(run)) onproblem(error);
    });
  }
  return known.get(which);
}

/** Draw the curves of a step. While the answer is on its way, the last picture stays. */
export function showSlices(step, onnews, onproblem) {
  const runs = state.runs.map((run) => {
    const at = Math.min(step, run.steps), ask = (k) => partOf(run, k, onnews, onproblem);
    const part = ask(at), first = ask(0);
    ask(Math.min(at + AT_ONCE, run.steps));
    return { run, at, part, first, k: at % AT_ONCE, name: nameOf(run.walker), color: `var(${run.walker.color})` };
  });
  if (runs.some(({ part, first }) => !part || !first)) return;
  for (const moved of [0, 1]) showCut(moved, runs);
  $("row-loss").toggleAttribute("hidden", !runs[0].first.loss);
  $("slices").classList.toggle("without-rows", !runs[0].first.loss);
  if (runs[0].first.loss) showRows(runs);
}

/** What the cost would be if only one of the two numbers changed. */
function showCut(moved, runs) {
  const lines = [], dots = [], tangents = [];
  for (const { run, at, part, k, name, color } of runs) {
    const axis = part[`w${moved}`], costs = part.along[moved].subarray(k * axis.length, (k + 1) * axis.length);
    lines.push({ name, color, points: axis.map((w, i) => [w, costs[i]]) });
    const w = run[`w${moved}`][at], cost = run.cost[at], slope = run[`slope${moved}`][at], half = TANGENT * (axis.at(-1) - axis[0]);
    if (!Number.isFinite(cost) || w < axis[0] || w > axis.at(-1)) continue;
    dots.push({ points: [[w, cost, `${name}, gradient ${slope}`]], color, radius: 5, above: true });
    if (slope !== null) tangents.push({ name, color: "var(--ink)", points: [[w - half, cost - slope * half], [w + half, cost + slope * half]] });
  }
  const costs = lines.flatMap(({ points }) => points.map((p) => p[1])).filter(Number.isFinite), low = Math.min(...costs), high = rounded(Math.max(...costs) - low) + low;
  const { minimum } = state.facts, axis = runs[0].part[`w${moved}`];
  plot($(`cut${moved}`), {
    x: { title: `w${moved}, with w${1 - moved} fixed`, range: [axis[0], axis.at(-1)] }, y: { title: "Cost", range: [low - 0.05 * (high - low), high] },
    lines: [...lines, ...tangents], dots,
    references: [{ axis: "x", at: minimum.places[0][moved], name: "lowest at", top: true }],
  });
}

/** What every row adds to the cost, at the place of the ball. */
function showRows(runs) {
  const { axis, x, curves, count } = runs[0].first.loss, chance = x[0] >= 0;
  const now = runs.map(({ part, k, color }) => {
    const own = part.loss.rows.subarray(2 * k * count, 2 * (k + 1) * count);
    return { color, points: Array.from({ length: count }, (_, i) => [own[i], own[count + i]]).filter((point) => point.every(Number.isFinite)) };
  });
  // The errors shrink while a model learns, and the picture comes closer with them.
  const farthest = rounded(Math.max(...now.flatMap(({ points }) => points.map(([error]) => Math.abs(error)))));
  const range = chance ? [0, 1] : [-1, 1].map((side) => side * Math.min(farthest, x.at(-1)));
  const inside = ([at]) => at >= range[0] && at <= range[1], lines = curves.map((curve) => ({ name: "loss", color: "var(--soft)", points: x.map((at, i) => [at, curve[i] ?? NaN]).filter(inside) }));
  const dots = now.map(({ points, color }) => ({ points: points.filter(inside), color, radius: 2.5, opacity: 0.7, above: true }));
  const highest = rounded(Math.max(...[...lines, ...dots].flatMap(({ points }) => points.map((point) => point[1])).filter(Number.isFinite)));
  plot($("row-loss"), { x: { title: axis, range }, y: { title: "Loss of one row", range: [0, highest] }, lines, dots });
}

/** The next larger of 1, 2, 5, 10 ..., so that an axis does not move with every step. */
function rounded(size) {
  if (!(size > 0)) return 1;
  const unit = 10 ** Math.floor(Math.log10(size));
  return [1, 1.5, 2, 3, 5, 7, 10].map((n) => n * unit).find((n) => n >= size) ?? 10 * unit;
}
