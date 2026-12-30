// What the page knows, and small questions about it that several parts ask.
import { short } from "../core/format.js";
import { $ } from "../core/page.js";

export { $ };
export const COLORS = ["--way-1", "--way-2", "--way-3", "--way-4"];
export const ENDINGS = {
  minimum: "Arrived at the lowest point",
  local_minimum: "Stuck in a valley that is not the lowest",
  saddle: "Stopped on a saddle: flat, but not a valley",
  outside: "Arrived in a deeper valley outside the range",
  diverged: "Diverged: the learning rate is too large",
  step_limit: "Still moving when the steps ran out",
  finished: "Tried every point",
};

export const state = {
  own: null, // the function somebody typed in: { formula, loss, parameters, window }
  settings: {}, // what was changed about the built-in models: { neuron: { shift: 1 } }
  draft: null, // the same as the form says it, until the backend has understood it
  catalog: null, data: null, model: null, grid: null, facts: null, points: null,
  walkers: [], // { id, color, algorithm, settings }
  // The answers of the backend. Each keeps the walker, model and data it was made with, because the
  // settings may already be others while the next answer is on its way.
  runs: [],
  batches: false, // whether the rows of the next step are shown, and the ground they make
  swarm: null, // walks from many starts at once, in place of the runs
  maps: new Map(), // what came out of many starts, for every walker
  moved: false, // whether the next surface is another one, which needs a start of its own
  start: null, time: 0, playing: false, table: null,
};

/** The model and the data the settings name now. */
export const chosen = () => ({ model: state.model.name, data_id: state.data.id });
export const lastStep = () => Number($("time").max);
export const algorithm = (walker) => state.catalog.algorithms.find((a) => a.name === walker.algorithm);
export const hasRate = (walker) => algorithm(walker).hyperparameters.some((h) => h.name === "learning_rate");

/** Two walkers can use the same algorithm. Their learning rates tell them apart, or the rows of a step. */
export function nameOf(walker, among = state.runs.map((run) => run.walker)) {
  const { label } = algorithm(walker);
  const twins = among.filter((w) => w.algorithm === walker.algorithm);
  if (twins.length < 2) return label;
  const rows = walker.settings.batch_size, same = (name) => new Set(twins.map((w) => w.settings[name])).size === 1;
  if (rows && same("learning_rate") && !same("batch_size")) return `${label}, ${rows} ${rows === 1 ? "row" : "rows"}`;
  return walker.settings.learning_rate === undefined ? `${label} ${twins.indexOf(walker) + 1}` : `${label}, rate ${short(walker.settings.learning_rate)}`;
}
