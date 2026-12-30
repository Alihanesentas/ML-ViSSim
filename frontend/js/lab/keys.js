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
const low = [FIELD, 0, "low ground"], lowest = [RING, 2, "lowest place"];

/** For every lab: [sign, colour, words, the methods it is true for, if not for all]. The colours are those of the layers. */
const KEYS = {
  ants: [[LINE, 4, "scent"], [LINE, 0, "tours of this round", ["system", "colony", "limits", "chance"]], [DOT, 1, "ants"], [LINE, "soft", "other tours"], [LINE, 1, "tour of now", ["cooling"]], [DASH, "bad", "taken out"], [LINE, 2, "best tour"]],
  arms: [[LINE, 0, "comparators", ["foes", "store", "sample", "all", "chance"]], [DASH, "soft", "change nothing"], [LINE, 1, "way of a 1", ["foes", "store", "sample", "all", "chance"]], [DOT, 2, "right"], [DOT, 3, "wrong"], [LINE, 1, "hunter", ["chase", "past"]], [LINE, 0, "prey", ["chase", "past"]]],
  asking: [[FIELD, 0, "says blue"], [FIELD, 1, "says orange"], [DOT, "soft", "not asked"], [RING, "ink", "asked next"]],
  astray: [[LINE, "ink", "right"], [LINE, 0, "ten networks"], [FIELD, 1, "how much it breaks the law"], [DOT, 2, "where the law is asked"]],
  balance: [[LINE, 4, "a push"], [FIELD, 0, "starts that are saved"], [FIELD, 1, "starts that are lost"]],
  bandits: [[DASH, "soft", "really pays"], [DOT, 0, "seems to pay"], [LINE, 0, "how unsure that is"], [RING, 1, "chosen now"]],
  chaos: [[LINE, "ink", "what happens"], [LINE, 0, "forecast"], [FIELD, 0, "where the drop is"], [DASH, "bad", "no longer right"]],
  curves: [[DASH, "soft", "truth"], [DOT, 1, "points"], [LINE, 0, "found"], [FIELD, 0, "where it expects the curve", ["gp", "bayes"]], [FIELD, 0, "tube", ["tube"]], [RING, 1, "holds the curve", ["tube"]]],
  doubt: [[LINE, "ink", "what happens"], [LINE, 0, "answers that fit"], [DOT, "ink", "measured"], [FIELD, 1, "how unsure"], [DASH, 1, "measured next"]],
  energy: [[LINE, "ink", "right"], [LINE, 0, "network"], [DOT, "soft", "measured"], [FIELD, 0, "energy won"], [FIELD, 1, "energy lost"]],
  family: [[LINE, "ink", "right"], [LINE, 0, "network, for this k"], [FIELD, 1, "how much it breaks the law"]],
  flow: [[DASH, "ink", "the line that parts them"], [LINE, "soft", "a net that moves with them"]],
  forecast: [[LINE, "ink", "past"], [LINE, 0, "forecast"], [FIELD, 0, "95 % band"], [DASH, "soft", "what comes"], [DOT, 1, "what came"]],
  forgetting: [[LINE, "ink", "right"], [LINE, 0, "network"], [FIELD, 0, "learned now"], [DASH, "soft", "after each piece was learned"], [RING, 1, "kept examples"]],
  formula: [[DOT, 1, "points to hit"], [LINE, 0, "best formula"], [LINE, "soft", "others"]],
  front: [[LINE, "ink", "best possible"], [DOT, 2, "beaten by nobody"], [DOT, 0, "beaten by a few"], [DOT, "soft", "tried now"], [DASH, 3, "mixtures of the goals"], [LINE, 4, "same sum"]],
  genes: [[FIELD, 0, "1"], [FIELD, 1, "1 of the other parent"], [DOT, 2, "bit is right"], [DOT, 1, "bit is wrong", ["genetic", "memetic", "single", "cooling", "tabu", "vector", "margins", "compact", "chance"]]],
  growing: [[LINE, 0, "weight above 0"], [LINE, 1, "weight below 0"], [DASH, "soft", "switched off"]],
  law: [[LINE, "ink", "right"], [DOT, 2, "measured"], [LINE, 0, "found law"], [RING, "ink", "terms of the true law"]],
  making: [[DOT, "soft", "given"], [DOT, 1, "made"], [FIELD, 0, "likely"]],
  meaning: [[DASH, "soft", "pairs of a kind"]],
  memory: [[DOT, "soft", "what it reads"], [DASH, 1, "wanted"], [LINE, 0, "network"]],
  newness: [[LINE, 0, "ways of this round"], [LINE, 1, "nearest so far"], [DOT, 3, "where they end"], [DOT, "soft", "start and remembered places"], [FIELD, 0, "seen before"]],
  offspring: [low, lowest, [DOT, "soft", "group"], [DOT, 1, "children"], [DOT, "ink", "who lives on"], [LINE, "bad", "who goes"], [DOT, 2, "best"]],
  operator: [[LINE, 1, "push"], [LINE, "ink", "right"], [LINE, 0, "network"]],
  quick: [[LINE, "ink", "right"], [DOT, "ink", "known points"], [DASH, 1, "where it begins"], [LINE, 0, "after a few steps"]],
  rules: [[FIELD, 0, "says blue"], [FIELD, 1, "says orange"], [LINE, 0, "rules"]],
  sampling: [[FIELD, 0, "high"], [DOT, "ink", "visited"], [DOT, 1, "walkers now"], [LINE, "ink", "share of the visits"], [LINE, 0, "how it should be"]],
  swarms: [low, lowest, [DOT, 4, "best place each has seen", ["flock", "ring"]], [DOT, "ink", "swarm"], [DOT, 1, "swarm", ["archive", "patches"]], [DOT, 1, "has not heard of the best", ["ring"]], [DOT, 2, "knows of the best", ["flock", "ring"]], [DOT, 1, "looks on", ["rumour"]], [DOT, 2, "content", ["rumour"]], [DOT, 2, "swarm", ["lights"]], [DOT, "soft", "scouts", ["patches"]], [LINE, "bad", "given up"]],
  tables: [[FIELD, 0, "above the average"], [FIELD, 1, "below the average"]],
  ties: [[RING, "ink", "known from the start"]],
  tracking: [[DASH, "soft", "truth"], [DOT, 1, "seen, blurred"], [LINE, 0, "where the method says it is"], [RING, "ink", "where it is"]],
  twice: [[LINE, "ink", "right"], [DOT, "ink", "points"], [LINE, 0, "networks"], [LINE, 1, "error at new places"]],
  unusual: [[FIELD, 1, "strange"], [FIELD, 0, "usual"], [DOT, 1, "thrown in"], [RING, 4, "named by the method"]],
  world: [[FIELD, 0, "good to be there"], [FIELD, 1, "bad to be there"], [LINE, 4, "way of this episode"]],
  zoo: [low, lowest, [RING, 4, "middle of the ground"], [DOT, "ink", "group"]],
};

/** What is to be said about a run: [{ sign, color, words }] */
export function keyOf(name, { plan, layers }) {
  // A table is blue above 0 and orange below it, unless it has one colour.
  const inTable = ({ values, gray, tint }, color) => !gray && (tint !== undefined ? tint === color : values.some((v) => (color ? v < -0.05 : v > 0.05)));
  const holds = (sign, color) => layers.some((layer) => IS[sign](layer) && (layer.kind === "cells" ? inTable(layer, color) : Array.isArray(layer.color) ? layer.color.includes(color) : layer.color === color));
  return (KEYS[name] ?? []).filter(([sign, color, , methods]) => (!methods || methods.includes(plan.method)) && holds(sign, color)).map(([sign, color, words]) => ({ sign, color, words }));
}
