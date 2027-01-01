// What the rows of one step show: the surface they make, and which points of the data they are.
import { post } from "../core/api.js";
import { unpack } from "../core/neurons.js";
import { algorithm, state } from "./state.js";

const AT_ONCE = 50; // steps that one request asks for

export const readsBatches = (walker) => algorithm(walker).hyperparameters.some((h) => h.name === "batch_size");

/**
 * Give a run `ground(step)`, the costs that the rows of its next step see, row by row, and
 * `seen(step)`, the points of those rows. Both ask the backend for what they do not have yet, answer
 * undefined meanwhile, and `onnews` is called when it is there. After the last step there is nothing.
 */
export function addGrounds(run, onnews, onproblem) {
  const parts = new Map();
  const ask = (part) => {
    if (parts.has(part) || part * AT_ONCE >= run.steps) return;
    parts.set(part, null);
    post("batch_grounds", { ...run.made, algorithm: run.walker.algorithm, hyperparameters: run.walker.settings, first: part * AT_ONCE, count: AT_ONCE }).then(({ costs, side, points }) => {
      parts.set(part, { costs: new Float32Array(unpack(costs).buffer), size: side * side, points });
      if (state.runs.includes(run)) onnews();
    }).catch((error) => { if (state.runs.includes(run)) onproblem(error); });
  };
  const find = (step, take) => {
    if (step >= run.steps) return null;
    const part = Math.floor(step / AT_ONCE);
    ask(part);
    ask(part + 1);
    const known = parts.get(part);
    return known ? take(known, step - part * AT_ONCE) : undefined;
  };
  run.ground = (step) => find(step, ({ costs, size }, k) => costs.subarray(k * size, (k + 1) * size));
  run.seen = (step) => find(step, ({ points }, k) => points[k]);
}
