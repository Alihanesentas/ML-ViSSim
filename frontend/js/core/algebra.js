// A model that came as a list of steps, taken apart as one does it on paper: a sum, its terms, and what is inside a term.
import { short } from "./format.js";

const BINDS = { "+": 1, "-": 1, "*": 2, "/": 2, "^": 3 };
const plain = (program, at) => program[at][0] === "name" || program[at][0] === "number";
const digits = (v) => short(v, 3);
const closed = (v) => (v < 0 ? `(${digits(v)})` : digits(v));

/** What is added up at a step: [{ at, sign }]. */
export function summands(program, at, sign = 1) {
  const [kind, a, b] = program[at];
  if (kind === "+" || kind === "-") return [...summands(program, a, sign), ...summands(program, b, kind === "-" ? -sign : sign)];
  return [{ at, sign }];
}

/** What is multiplied at a step. */
export function factors(program, at) {
  const [kind, a, b] = program[at];
  return kind === "*" ? [...factors(program, a), ...factors(program, b)] : [at];
}

/** The names that a step needs. */
export function namesIn(program, at) {
  const [kind, ...parts] = program[at];
  if (kind === "name") return new Set(parts);
  if (kind === "number") return new Set();
  return new Set((kind === "call" || kind === "if" ? parts.slice(1) : parts).flatMap((one) => [...namesIn(program, one)]));
}

/** A step as somebody would type it. A long sum inside it becomes three dots. */
export function written(program, at, outer = 0) {
  const [kind, ...parts] = program[at];
  if (kind === "name") return parts[0];
  if (kind === "number") return parts[0] < 0 && outer > 1 ? `(${parts[0]})` : String(Number(parts[0].toPrecision(4)));
  if (kind === "if") return "if(…)";
  const inner = (one, bound) => {
    const many = summands(program, one).length, text = many > 3 ? "" : written(program, one, bound);
    return many > 3 || (many > 1 && text.length > 12) ? (bound > 1 ? "(…)" : "…") : text;
  };
  if (kind === "call") return `${parts[0]}(${parts.slice(1).map((one) => inner(one, 0)).join(", ")})`;
  const [a, b] = parts, bound = BINDS[kind];
  if (kind === "*" && program[a][0] === "number" && program[a][1] === -1) return outer > 1 ? `(-${inner(b, 2)})` : `-${inner(b, 2)}`;
  const text = `${inner(a, kind === "^" ? 4 : bound)}${{ "+": " + ", "-": " - " }[kind] ?? kind}${inner(b, bound === 1 || kind === "*" ? bound + (kind === "-") : 4)}`;
  return bound < outer ? `(${text})` : text;
}

/** A step with the numbers in place of what is in it, but without what is deeper inside. */
function numbered(program, kept, at) {
  const [kind, ...parts] = program[at];
  if (kind === "name" || kind === "number") return digits(kept[at]);
  if (kind === "call") return `${parts[0]}(${parts.slice(1).map((one) => digits(kept[one])).join(", ")})`;
  if (kind === "if") return digits(kept[at]);
  if (kind === "*") return factors(program, at).map((one) => closed(kept[one])).join(" × ");
  const [a, b] = parts.map((one) => kept[one]);
  return kind === "^" ? `${closed(a)}${b === 2 ? "²" : b === 3 ? "³" : ` ^ ${closed(b)}`}` : `${closed(a)} ${kind === "-" ? "−" : kind} ${closed(b)}`;
}

/**
 * The terms of a sum, each with its numbers: [{ key, text, numbers, value, uses, at, sign, below }].
 * below() gives [{ rows, total }] for everything inside a term that can be taken apart further, or it is missing.
 */
export function terms(program, kept, at = program.length - 1) {
  return listOf(program, kept, summands(program, at));
}

const listOf = (program, kept, all) => all.map(({ at, sign }) => {
  const deep = factors(program, at).filter((one) => !plain(program, one)).map((one) => {
    const [kind, ...parts] = program[one], inner = kind === "call" ? parts.slice(1) : kind === "if" ? parts.slice(1) : parts;
    const rows = kind === "+" || kind === "-" ? summands(program, one) : inner.flatMap((part) => summands(program, part));
    return { one, rows, open: rows.some((row) => !plain(program, row.at)) };
  }).filter(({ open }) => open);
  return {
    key: `${at}`, at, sign, text: `${sign < 0 ? "-" : ""}${written(program, at, sign < 0 ? 2 : 0)}`, value: sign * kept[at], uses: namesIn(program, at),
    numbers: plain(program, at) ? "" : `${sign < 0 ? "−" : ""}${numbered(program, kept, at)}`,
    ...(deep.length ? { below: () => deep.map(({ one, rows }) => ({ rows: listOf(program, kept, rows), total: { text: written(program, one), numbers: numbered(program, kept, one), value: kept[one] } })) } : {}),
  };
});
