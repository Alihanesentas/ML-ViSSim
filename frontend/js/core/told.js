// The equations of the step a page shows, for the screen Math of the lab. They come from the backend, with the numbers
// the step was calculated with: backend/core/told.py. Nothing is calculated here.
import { short } from "./format.js";

let now = null;

/** What the page shows now: { step, equations }, or nothing. A step that is no step is told in words, such as "epoch 3". */
export function tell(equations, step = null) {
  now = equations?.length ? { step, equations: equations.map(open) } : null;
  dispatchEvent(new Event("told"));
}
// The lab stands in another window and asks here.
globalThis.told = () => now;
// A page by itself folds them up below its results.
const facts = self === top && document.getElementById("facts");
if (facts) addEventListener("told", () => import("./math-beside.js").then(({ mathBeside }) => mathBeside(facts, globalThis.told)).catch(() => {}), { once: true });

/** A line as the backend sends it, for a page that has the numbers of its steps already. */
export const line = (text, value, given) => ({ text, value, given });

const digits = (v) => (Number.isInteger(v) && Math.abs(v) < 1e6 ? String(v).replace("-", "−") : short(v, 3));
const closed = (v) => (v < 0 ? `(${digits(v)})` : digits(v));
const SIGNS = { "*": " × ", "-": " − ", "+": " + ", "<": " < ", ">": " > " }, POWERS = { 2: "²", 3: "³" };

/** The right side of a formula with numbers in place of its names. */
export function numbered(text, given) {
  const right = text.slice(text.indexOf(" = ") < 0 ? 0 : text.indexOf(" = ") + 3).replaceAll(" ", "");
  let before = "";
  const put = right.replace(/\^([23])(?![\d.])|([\d.]+(?:e-?\d+)?)|([\p{L}_][\p{L}\p{Nd}_]*)|([-+*<>])/gu, (all, power, number, name, sign, at) => {
    before = right[at - 1] ?? "(";
    if (power) return POWERS[power];
    if (number) return digits(Number(number));
    // What stands first in its brackets needs none of its own, but a power does.
    if (name) return given[name] === undefined ? { sqrt: "√", pi: "π" }[name] ?? name : "(,".includes(before) && right[at + all.length] !== "^" ? digits(given[name]) : closed(given[name]);
    // A minus in front of a number is not one between two.
    return sign === "-" && "(,*/^".includes(before) ? "−" : SIGNS[sign];
  });
  return put.replaceAll(",", ", ");
}

/** As core/algebra.js gives its terms. A line of a sum has a bar, one that stands for itself has none. */
function open({ lead, rows, total, choice }) {
  return { lead, rows: rows.map((row, k) => rowOf(row, k, !total && !choice)), ...(total ? { total: { ...total, numbers: "", mark: markOf(`${total.text} = `, `=${total.text}`, total.mark) } } : {}) };
}
/** What a line says something about: the letter that stands for its value, and what the page or the backend has marked. */
function markOf(text, key, mark) {
  const [symbol] = text.match(/^[\p{L}_][\p{L}\p{Nd}_]*(?= = )/u) ?? [];
  return { row: key, ...(symbol ? { symbol } : {}), ...mark };
}
function rowOf({ text, value, given, numbers = "", words, best, below, mark }, k, bare) {
  // The numbers stand in a line of their own if both together are too long for one. The formula is written larger. This
  // is asked with numbers of a usual length, so that a row stays as it is from step to
  // step, and all terms of a sum look alike.
  const usual = given && numbered(text, Object.fromEntries(Object.keys(given).map((name) => [name, 0.123])));
  const long = !!numbers || (!!given && 6.5 * text.replace(/_\d+/g, "i").replace(/[_ ]/g, "").length + 5 * usual.length > 155);
  const key = `${k} ${text}`;
  return { long, key, text, value: value ?? NaN, words, best, bare, given, ...(words ? {} : { mark: markOf(text, key, mark), uses: new Set(Object.keys(given ?? {})) }), numbers: given ? numbered(text, given) : numbers, ...(below ? { below: () => below.map(({ rows, total }) => ({ rows: rows.map((one, i) => rowOf(one, i, false)), total: total && { ...total, numbers: "" } })) } : {}) };
}
