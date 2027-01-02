// What the colours in the picture of a lab say, as a line under its sentence. A method has often its own drawing,
// so the page only says what a picture of the run really holds.

const DOT = "dot", RING = "ring", LINE = "line", DASH = "dash", FIELD = "field";
/** Which layers of a picture a sign stands for. */
const IS = {
  [DOT]: ({ kind, ring }) => kind === "dots" && !ring,
  [RING]: ({ kind, ring }) => kind === "dots" && ring,
  [LINE]: ({ kind, dash }) => kind === "lines" && !dash,
  [DASH]: ({ kind, dash }) => kind === "lines" && dash,
  [FIELD]: ({ kind }) => kind === "cells" || kind === "band",
};
const low = [FIELD, 0, "low cost"], lowest = [RING, 2, "minimum"];

/** For every lab: [sign, colour, words, the methods it is true for, if not for all]. The colours are those of the layers. */
const KEYS = {
  ants: [[LINE, 4, "pheromone"], [LINE, 0, "tours of this iteration", ["system", "colony", "limits", "chance"]], [DOT, 1, "ants"], [LINE, "soft", "other tours"], [LINE, 1, "current tour", ["cooling"]], [DASH, "bad", "removed edges"], [LINE, 2, "best tour"]],
  arms: [[LINE, 0, "comparators", ["foes", "store", "sample", "all", "chance"]], [DASH, "soft", "without effect"], [LINE, 1, "path of a 1", ["foes", "store", "sample", "all", "chance"]], [DOT, 2, "correct"], [DOT, 3, "wrong"], [LINE, 1, "predator", ["chase", "past"]], [LINE, 0, "prey", ["chase", "past"]]],
  asking: [[FIELD, 0, "predicted blue"], [FIELD, 1, "predicted orange"], [DOT, "soft", "unlabelled"], [RING, "ink", "next request"]],
  astray: [[LINE, "ink", "exact solution"], [LINE, 0, "ten networks"], [FIELD, 1, "size of the residual"], [DOT, 2, "collocation points"]],
  balance: [[LINE, 4, "push"], [FIELD, 0, "stabilized"], [FIELD, 1, "falls"]],
  bandits: [[DASH, "soft", "true mean"], [DOT, 0, "estimated mean"], [LINE, 0, "uncertainty"], [RING, 1, "played now"]],
  chaos: [[LINE, "ink", "true trajectory"], [LINE, 0, "forecast"], [FIELD, 0, "spread of the points"], [DASH, "bad", "forecast fails"]],
  curves: [[DASH, "soft", "true function"], [DOT, 1, "data"], [LINE, 0, "fit"], [FIELD, 0, "95 % band", ["gp", "bayes"]], [FIELD, 0, "ε-tube", ["tube"]], [RING, 1, "support vectors", ["tube"]]],
  doubt: [[LINE, "ink", "true curve"], [LINE, 0, "samples"], [DOT, "ink", "measurements"], [FIELD, 1, "uncertainty"], [DASH, 1, "next measurement"]],
  energy: [[LINE, "ink", "true motion"], [LINE, 0, "network"], [DOT, "soft", "training points"], [FIELD, 0, "energy gained"], [FIELD, 1, "energy lost"]],
  family: [[LINE, "ink", "exact solution"], [LINE, 0, "network at this k"], [FIELD, 1, "size of the residual"]],
  flow: [[DASH, "ink", "linear classifier"], [LINE, "soft", "deformed grid"]],
  forecast: [[LINE, "ink", "past"], [LINE, 0, "forecast"], [FIELD, 0, "95 % interval"], [DASH, "soft", "future values"], [DOT, 1, "actual values"]],
  forgetting: [[LINE, "ink", "target"], [LINE, 0, "network"], [FIELD, 0, "current task"], [DASH, "soft", "after each task"], [RING, 1, "stored examples"]],
  formula: [[DOT, 1, "data"], [LINE, 0, "best formula"], [LINE, "soft", "others"]],
  front: [[LINE, "ink", "true Pareto front"], [DOT, 2, "non-dominated"], [DOT, 0, "dominated by a few"], [DOT, "soft", "new solutions"], [DASH, 3, "weightings"], [LINE, 4, "equal weighted sum"]],
  genes: [[FIELD, 0, "1"], [FIELD, 1, "1 from the other parent"], [DOT, 2, "correct bit"], [DOT, 1, "wrong bit", ["genetic", "memetic", "single", "cooling", "tabu", "vector", "margins", "compact", "chance"]]],
  growing: [[LINE, 0, "positive weight"], [LINE, 1, "negative weight"], [DASH, "soft", "disabled"]],
  law: [[LINE, "ink", "true trajectory"], [DOT, 2, "measurements"], [LINE, 0, "identified equation"], [RING, "ink", "terms of the true equation"]],
  making: [[DOT, "soft", "data"], [DOT, 1, "samples"], [FIELD, 0, "density"]],
  meaning: [[DASH, "soft", "related pairs"]],
  memory: [[DOT, "soft", "input"], [DASH, 1, "target"], [LINE, 0, "output"]],
  newness: [[LINE, 0, "paths of this iteration"], [LINE, 1, "closest so far"], [DOT, 3, "final positions"], [DOT, "soft", "start and archive"], [FIELD, 0, "visited cells"]],
  offspring: [low, lowest, [DOT, "soft", "population"], [DOT, 1, "children"], [DOT, "ink", "survivors"], [LINE, "bad", "removed"], [DOT, 2, "best"]],
  operator: [[LINE, 1, "input"], [LINE, "ink", "reference solution"], [LINE, 0, "prediction"]],
  quick: [[LINE, "ink", "target"], [DOT, "ink", "known points"], [DASH, 1, "before adaptation"], [LINE, 0, "after adaptation"]],
  rules: [[FIELD, 0, "predicted blue"], [FIELD, 1, "predicted orange"], [LINE, 0, "rules"]],
  sampling: [[FIELD, 0, "high density"], [DOT, "ink", "samples"], [DOT, 1, "current positions"], [LINE, "ink", "marginal of the samples"], [LINE, 0, "exact marginal"]],
  swarms: [low, lowest, [DOT, 4, "personal best positions", ["flock", "ring"]], [DOT, "ink", "swarm"], [DOT, 1, "swarm", ["archive", "patches"]], [DOT, 1, "does not know the global best", ["ring"]], [DOT, 2, "knows the global best", ["flock", "ring"]], [DOT, 1, "searching", ["rumour"]], [DOT, 2, "satisfied", ["rumour"]], [DOT, 2, "swarm", ["lights"]], [DOT, "soft", "scouts", ["patches"]], [LINE, "bad", "abandoned"]],
  tables: [[FIELD, 0, "above average"], [FIELD, 1, "below average"]],
  ties: [[RING, "ink", "labelled"]],
  tracking: [[DASH, "soft", "true path"], [DOT, 1, "measurements"], [LINE, 0, "estimate"], [RING, "ink", "true position"]],
  twice: [[LINE, "ink", "true function"], [DOT, "ink", "data"], [LINE, 0, "networks"], [LINE, 1, "test error"]],
  unusual: [[FIELD, 1, "anomalous"], [FIELD, 0, "normal"], [DOT, 1, "true anomalies"], [RING, 4, "flagged"]],
  world: [[FIELD, 0, "high value"], [FIELD, 1, "low value"], [LINE, 4, "path of this episode"]],
  zoo: [low, lowest, [RING, 4, "centre of the range"], [DOT, "ink", "population"]],
};

/** What is to be said about a run: [{ sign, color, words }] */
export function keyOf(name, { plan, layers }) {
  // A table is blue above 0 and orange below it, unless it has one colour.
  const inTable = ({ values, gray, tint }, color) => !gray && (tint !== undefined ? tint === color : values.some((v) => (color ? v < -0.05 : v > 0.05)));
  const holds = (sign, color) => layers.some((layer) => IS[sign](layer) && (layer.kind === "cells" ? inTable(layer, color) : Array.isArray(layer.color) ? layer.color.includes(color) : layer.color === color));
  return (KEYS[name] ?? []).filter(([sign, color, , methods]) => (!methods || methods.includes(plan.method)) && holds(sign, color)).map(([sign, color, words]) => ({ sign, color, words }));
}

/** What one dot of a picture is called in that line, or nothing. */
export function wordsFor(name, { plan }, layer, i) {
  const color = Array.isArray(layer.color) ? layer.color[i] : layer.color;
  return (KEYS[name] ?? []).find(([sign, one, , methods]) => (!methods || methods.includes(plan.method)) && one === color && IS[sign](layer))?.[2];
}
