// The numbers and pictures that belong to one step, and the facts about the surface.
import { ApiError, post } from "../core/api.js";
import { element, short } from "../core/format.js";
import { showAbout } from "../core/page.js";
import { chartTime } from "../core/linked.js";
import { plot } from "../core/plot.js";
import { showLog } from "./log.js";
import { $, ENDINGS, algorithm, lastStep, nameOf, state } from "./state.js";

let time;
/** The charts lead to a step: see core/linked.js. */
export function leadBy(page) { time = chartTime(page); }
const steps = () => time?.(Array.from({ length: lastStep() + 1 }, (_, k) => k));

export function showStep(step) {
  showNumbers(step);
  if (!$("panel-cost").hidden) showCost(step);
  if (!$("panel-sizes").hidden) showSizes(step);
  if (!$("panel-log").hidden) showLog(step);
  showFit(step);
}

function showNumbers(step) {
  $("numbers").replaceChildren(...state.runs.map((run) => {
    const at = Math.min(step, run.steps), ended = step >= run.steps, { walker } = run;
    const searched = algorithm(walker).name === "BruteForce" && ended;
    const rows = [
      ["Gap to minimum", short(run.excess_cost[at])], ["Gradient norm", short(run.gradient_norm[at])],
      ["Angle between step and −gradient", run.turn[at] === null ? "–" : `${run.turn[at].toFixed(run.turn[at] < 9.95 ? 1 : 0)}°`],
      ["w₀", short(run.w0[at], 9)], ["w₁", short(run.w1[at], 9)],
    ];
    if (searched) rows.push([`Lowest cost, at step ${run.best_step}`, short(run.cost[run.best_step], 6)]);
    return element("section", { class: "run", style: `--run:var(${walker.color})` },
      element("div", { class: "top" }, element("i", { class: "dot" }), nameOf(walker)),
      element("div", { class: "value" }, `${short(run.cost[at], 10)} `, element("small", {}, "cost")),
      element("dl", {}, ...rows.flatMap(([name, value]) => [element("dt", {}, name), element("dd", {}, value)])),
      element("p", { class: `status${ended && run.stopped === "diverged" ? " bad" : ""}` }, ended ? `${ENDINGS[run.stopped]}, step ${run.steps}${epochOf(run, at)}` : `Step ${at} of ${run.steps}${epochOf(run, at)}`));
  }));
}

/** Only worth saying where a step is not a full round through the data. */
const epochOf = (run, at) => (run.epoch[at] === null || run.epoch[at] === at ? "" : `, epoch ${short(run.epoch[at], 3)}`);

function showCost(step) {
  // Where a step reads only a few rows, a fair comparison counts the rounds through the data.
  $("cost-by").hidden = !state.runs.some((run) => epochOf(run, run.steps));
  const epochs = !$("cost-by").hidden && document.querySelector("[name=cost-by]:checked").value === "epoch";
  const at = (run, k) => (epochs ? run.epoch[k] : k), most = Math.max(...state.runs.map((run) => at(run, run.steps)));
  plot($("cost"), {
    x: { title: epochs ? "Epoch" : "Step", range: [0, epochs ? most : Math.max(lastStep(), 1)] },
    y: { title: "Gap to minimum", log: true },
    lines: state.runs.map((run) => ({ name: nameOf(run.walker), color: `var(${run.walker.color})`, points: run.excess_cost.map((cost, k) => [at(run, k), cost]) })),
    references: state.facts.uncertainty ? [{ axis: "y", at: state.facts.uncertainty.cost, name: "sampling error:" }] : [],
    cursor: epochs ? undefined : step, tooltip: true, time: epochs ? undefined : steps(),
  });
}

/** How far every step went, and the learning rate it was taken with. Not every algorithm has one. */
function showSizes(step) {
  const x = { title: "Step", range: [0, Math.max(lastStep(), 1)] }, more = { cursor: step, tooltip: true, time: steps() };
  const line = (run, points) => ({ name: nameOf(run.walker), color: `var(${run.walker.color})`, points });
  plot($("lengths"), {
    x, y: { title: "Step length", log: true }, ...more,
    lines: state.runs.map((run) => line(run, run.w0.slice(1).map((w0, k) => [k + 1, Math.hypot(w0 - run.w0[k], run.w1[k + 1] - run.w1[k])]))),
  });
  const rated = state.runs.filter(({ walker }) => walker.settings.learning_rate !== undefined && walker.algorithm !== "OwnRule");
  $("rate-plan").style.display = rated.length ? "" : "none";
  if (rated.length) plot($("rate-plan"), { x, y: { title: "Learning rate" }, ...more, lines: rated.map((run) => line(run, run.cost.slice(0, -1).map((_, k) => [k + 1, run.rate ? run.rate[k] : run.walker.settings.learning_rate]))) });
}

let asking = false;
async function showFit(step) {
  const { runs, points: data } = state, needed = data !== null && runs[0].model.task !== null;
  $("fit-figure").hidden = !needed;
  if (!needed || asking) return;
  // While playing, only the newest step is worth asking for.
  asking = true;
  try {
    const lines = await Promise.all(runs.map((run) => {
      const at = Math.min(step, run.steps);
      return post("predict", { ...run.made, w: [run.w0[at], run.w1[at]] });
    }));
    if (runs === state.runs) {
      $("fit-problem").textContent = "";
      const points = data.x.map((x, i) => [x, data.y[i]]);
      // The rows that the next step looks at. A few of them lie on top of many.
      const marked = state.batches && !state.swarm ? runs.flatMap((run) => { const seen = run.seen?.(step); return seen?.length ? [{ points: seen, color: `var(${run.walker.color})`, radius: 4 }] : []; }).sort((a, b) => b.points.length - a.points.length) : [];
      const ys = points.map((p) => p[1]), low = Math.min(...ys), high = Math.max(...ys), room = (high - low) * 0.06 || 1;
      plot($("fit"), {
        x: { title: "Feature x" }, y: { title: state.data.task === "classification" ? "Class probability" : "Target y", range: [low - room, high + room] },
        dots: [{ points, color: "var(--soft)", radius: 1.8, opacity: 0.55 }, ...marked],
        lines: lines.map((line, i) => ({ name: nameOf(runs[i].walker), color: `var(${runs[i].walker.color})`, points: line.x.map((x, k) => [x, line.y[k]]) })),
      });
    }
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    // The picture stays, but nobody should take it for the one of this step.
    if (runs === state.runs) $("fit-problem").textContent = `These curves are out of date. ${error.message}`;
  } finally {
    asking = false;
  }
  if (state.shown.step !== step || state.runs !== runs) showFit(state.shown.step);
}

export function showFacts() {
  const { facts, grid } = state;
  const rows = [
    [facts.minimum.is_bottom ? "Minimum" : "Minimum in view", short(facts.minimum.cost, 6)],
    ...facts.minimum.places.map((w) => ["at w₀, w₁", w.map((value) => short(value)).join(", ")]),
    ...(facts.uncertainty ? [["95 % interval of w₀", `± ${short(1.96 * facts.uncertainty.standard_error[0], 2)}`], ["95 % interval of w₁", `± ${short(1.96 * facts.uncertainty.standard_error[1], 2)}`]] : []),
    ["Condition number κ", facts.condition_number ? short(facts.condition_number, 3) : facts.minimum.is_bottom ? "singular" : "–"],
    ["Largest stable learning rate", short(facts.learning_rate.largest_stable)],
    ["Interpolation error", grid.accuracy.max_error === null ? "–" : `≤ ${short(grid.accuracy.max_error, 2)}`],
    ["Gradient error", `≤ ${short(facts.gradient_error, 2)}`],
  ];
  $("about-edge").hidden = facts.minimum.is_bottom;
  $("about-note").hidden = !facts.uncertainty;
  showAbout(rows);
}
