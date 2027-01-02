// The three models of the sine, as the page calculates them. The weights were found by the backend.
import { short } from "../core/format.js";

const signed = (v) => `${v < 0 ? "−" : "+"} ${short(Math.abs(v), 3)}`;
export const MODELS = {
  sine: { predict: ([a, b], x) => a * Math.sin(b * x), text: ([a, b]) => `p = ${short(a, 3)} sin(${short(b, 3)} x)` },
  shifted: { predict: ([a, b, c], x) => a * Math.sin(b * x) + c, text: ([a, b, c]) => `p = ${short(a, 3)} sin(${short(b, 3)} x) ${signed(c)}` },
  line: { predict: ([a, b], x) => a * x + b, text: ([a, b]) => `p = ${short(a, 3)} x ${signed(b)}` },
};
export const COSTS = { squared: (off) => (off * off) / 2, absolute: Math.abs };

/** The rows of one part: "t" to learn from, "v" for validation, "h" held back for the test. */
export const rowsOf = (data, kind, part) => data.x.flatMap((x, k) => (data.parts[k] === part ? [[x, data.y[kind][k]]] : []));

/** The squared cost of every pair of weights. */
export const costsOf = (rows, predict, w0, w1) => w1.map((b) => w0.map((a) => rows.reduce((sum, [x, y]) => sum + COSTS.squared(predict([a, b], x) - y), 0) / rows.length));
