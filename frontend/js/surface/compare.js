// The tabs that try many things at once: learning rates, starts, and settings of other models.
import { post } from "../core/api.js";
import { drawing, element, short } from "../core/format.js";
import { plot } from "../core/plot.js";
import { $, ENDINGS, algorithm, chosen, nameOf, state } from "./state.js";

// ---- Learning rates

export async function tryRates(current) {
  const walker = state.walkers.find((w) => w.id === Number($("rates-for").value));
  $("try").disabled = true;
  try {
    const result = await post("search_learning_rate", { ...chosen(), algorithm: walker.algorithm, hyperparameters: walker.settings, start: state.start, max_steps: 300 });
    if (!current()) return;
    state.rates = { walker, result, first: state.runs.find((run) => run.walker.id === walker.id)?.excess_cost[0] ?? 1 };
  } finally {
    $("try").disabled = false;
  }
}

/** `onpick` gets a walker whose learning rate was changed by a click. */
export function showRates(onpick) {
  if (!state.rates || !state.walkers.includes(state.rates.walker)) return $("rates").replaceChildren();
  const { walker, result } = state.rates;
  const arrived = (run) => run.stopped === "minimum" || run.stopped === "local_minimum";
  $("rates-note").textContent = "Filled points converged earlier. Click a point to use its learning rate.";
  // A diverged run ends anywhere. It is drawn at the top edge, as high as the walk began.
  const first = Math.max(state.rates.first, 1e-12), end = (run) => Math.min(Math.max(run.excess_cost ?? Infinity, 1e-14), first * 3);
  plot($("rates"), {
    x: { title: "Learning rate", log: true }, y: { title: `Cost above the minimum after ${result.max_steps} steps`, log: true },
    references: algorithm(walker).follows_slope ? [{ axis: "x", at: result.largest_stable, name: "gradient descent is stable up to" }] : [],
    dots: [{
      color: `var(${walker.color})`, radius: 5,
      points: result.runs.map((run) => [run.learning_rate, run.stopped === "diverged" ? first * 3 : end(run), `Learning rate ${short(run.learning_rate, 3)}: ${ENDINGS[run.stopped].toLowerCase()}, step ${run.steps}`, !arrived(run)]),
      onpick: (rate) => {
        walker.settings.learning_rate = Number(rate.toPrecision(3));
        walker.touched = true;
        onpick(walker);
      },
    }],
  });
}

// ---- Many starts

const MISSED = { local_minimum: "stuck too high", saddle: "stopped at a saddle point", outside: "deeper minimum outside", diverged: "diverged", step_limit: "ran out of steps", finished: "grid completed" };
export const walkFrom = (walker) => ({
  ...chosen(), algorithm: walker.algorithm, hyperparameters: walker.settings, max_steps: Math.min($("max-steps").valueAsNumber, 1000),
});

/** `show` is called whenever one more map is ready. */
export async function walkAll(current, show) {
  $("walk-all").disabled = true;
  try {
    // One after another, so that the first maps are there while the slow ones still walk.
    for (const walker of [...state.walkers]) {
      const body = walkFrom(walker), result = await post("try_starts", body);
      if (!current()) return;
      state.maps.set(walker, { key: JSON.stringify(body), result });
      show();
    }
  } finally {
    $("walk-all").disabled = false;
  }
}

/** `onpick` gets the start that belongs to a clicked tile. */
export function showMaps(onpick) {
  // A map of other settings than the present ones would mislead.
  const maps = state.walkers.flatMap((walker) => {
    const map = state.maps.get(walker);
    return map?.key === JSON.stringify(walkFrom(walker)) ? [{ walker, ...map.result }] : [];
  });
  const sample = maps[0]?.rows < state.data.size && state.model.task ? ` Evaluated on ${maps[0].rows} random rows.` : "";
  $("starts-note").textContent = maps.length
    ? `Strong colour: few steps. Empty: did not converge. Medians over the starts that converge. One evaluation reads all data once.${sample}`
    : "A single start says little. This runs each algorithm from 144 starts and shows where it converges and how fast.";
  // One scale for all maps, so that the same strength means the same number of steps.
  const needed = maps.flatMap((map) => map.steps.filter((_, i) => map.place[i] !== null)).map((steps) => Math.log1p(steps));
  const least = Math.min(...needed), span = Math.max(...needed) - least || 1;
  const strength = (steps) => 100 - (80 * (Math.log1p(steps) - least)) / span;
  $("maps").replaceChildren(...maps.map((map) => drawMap(map, strength, onpick)));
}

function drawMap({ walker, w0, w1, steps, stopped, place, arrived, median_steps, median_looks }, strength, onpick) {
  const n = w0.length, name = nameOf(walker, state.walkers), at = (i, j) => (i < n && j < n ? place[i * n + j] : null);
  const tiles = [], borders = [];
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const k = i * n + j, here = place[k], y = n - 1 - i;
      const text = here === null ? MISSED[stopped[k]] : `converges after ${steps[k]} steps`;
      tiles.push(drawing("rect", {
        x: j, y, width: 1.02, height: 1.02, ...(here === null ? { class: "missed" } : { style: `fill:color-mix(in oklab, var(${walker.color}) ${strength(steps[k])}%, var(--panel))` }),
        onclick: () => onpick([w0[j], w1[i]]),
      }, drawing("title", {}, `From ${short(w0[j], 3)}, ${short(w1[i], 3)}: ${text}`)));
      const differs = (other) => here !== null && other !== null && other !== here;
      if (differs(at(i, j + 1))) borders.push(`M${j + 1} ${y}v1`);
      if (differs(at(i + 1, j))) borders.push(`M${j} ${y}h1`);
    }
  }
  const part = (axis, w) => ((w - axis[0]) / (axis.at(-1) - axis[0])) * (n - 1) + 0.5;
  const missed = Object.entries(MISSED).map(([end, text]) => [stopped.filter((s) => s === end).length, text]).filter(([count]) => count);
  return element("section", { class: "map", style: `--run:var(${walker.color})` },
    drawing("svg", { viewBox: `0 0 ${n} ${n}`, role: "img", "aria-label": `${name}: starts that converge, over w0 and w1` }, ...tiles,
      drawing("path", { d: borders.join("") }),
      drawing("circle", { class: "here", cx: part(w0, state.start[0]), cy: n - part(w1, state.start[1]), r: 0.42, "pointer-events": "none" })),
    element("div", {},
      element("div", { class: "top" }, element("i", { class: "dot" }), name),
      element("div", { class: "value" }, `${Math.round(100 * arrived)} % `, element("small", {}, "arrive")),
      ...(median_steps === null ? [] : [
        element("p", {}, `${short(median_steps, 3)} steps`),
        element("p", {}, `${short(median_looks, 3)} evaluations`),
      ]),
      ...missed.map(([count, text]) => element("p", {}, `${count} ${text}`))));
}

// ---- Models without a surface

const other = () => state.catalog.tunables.find((t) => t.name === $("other").value);

export async function searchSettings(current) {
  $("search").disabled = true;
  try {
    const body = { model: $("other").value, data_id: state.data.id }, result = await post("search_hyperparameter", body);
    if (!current()) return;
    state.search = { ...body, result, chosen: result.simplest };
    showSearch();
  } finally {
    $("search").disabled = false;
  }
}

export function showSearch() {
  const { search, data } = state, { description, setting } = other();
  const valid = search?.data_id === data.id && search.model === $("other").value;
  $("others-note").textContent = description;
  for (const id of ["errors", "other-fit"]) if (!valid) $(id).replaceChildren();
  if (!valid) return;
  const { values, error_seen, error_unseen, standard_error, best, simplest, x, curves } = search.result, at = search.chosen;
  const classes = data.task === "classification", name = classes ? "Error rate" : "Mean squared error";
  $("others-note").textContent = `${setting}: ${values[best]} has the lowest validation error${best === simplest ? ", and no simpler setting is within the uncertainty" : `, but ${values[simplest]} is simpler and equally good within the uncertainty`}.`;
  const draw = (list) => values.map((value, i) => [value, list[i]]);
  plot($("errors"), {
    x: { title: setting, log: values.at(-1) > 20 }, y: { title: `${name}: filled = validation, hollow = training` },
    bars: values.map((value, i) => [value, error_unseen[i] - standard_error[i], error_unseen[i] + standard_error[i]]),
    lines: [{ color: "var(--soft)", faded: true, points: draw(error_seen) }, { color: "var(--run-1)", points: draw(error_unseen) }],
    dots: [
      { color: "var(--soft)", radius: 3, points: draw(error_seen).map(([a, b]) => [a, b, `${setting} ${a}: ${short(b, 3)} (training)`, true]) },
      {
        color: "var(--run-1)", radius: 4.5,
        points: draw(error_unseen).map(([a, b], i) => [a, b, `${setting} ${a}: ${short(b, 3)} ± ${short(standard_error[i], 2)} (validation)`]),
        onpick: (value) => { search.chosen = values.indexOf(value); showSearch(); },
      },
    ],
    cursor: values[at],
  });
  const points = state.points.x.map((value, i) => [value, state.points.y[i]]);
  const heights = [...points.map((p) => p[1]), ...curves[at]], low = Math.min(...heights), high = Math.max(...heights), room = (high - low) * 0.06 || 1;
  plot($("other-fit"), {
    x: { title: "Feature x" }, y: { title: `${classes ? "Class probability" : "Target y"} with ${setting.toLowerCase()} ${values[at]}`, range: [low - room, high + room] },
    dots: [{ points, color: "var(--soft)", radius: 1.8, opacity: 0.55 }],
    lines: [{ color: "var(--run-1)", points: x.map((value, i) => [value, curves[at][i]]) }],
  });
}
