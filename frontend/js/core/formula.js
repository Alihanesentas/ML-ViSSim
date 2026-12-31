// Formulas that the backend has taken apart, calculated here for the pictures.
const CALLS = {
  sin: Math.sin, cos: Math.cos, tan: Math.tan, tanh: Math.tanh, atan: Math.atan, exp: Math.exp, log: Math.log, ln: Math.log, sqrt: Math.sqrt,
  abs: Math.abs, sign: Math.sign, max: Math.max, min: Math.min, relu: (v) => Math.max(v, 0),
  sigmoid: (v) => 1 / (1 + Math.exp(-v)), softplus: (v) => Math.max(v, 0) + Math.log1p(Math.exp(-Math.abs(v))),
};
const SIGNS = { "+": (a, b) => a + b, "-": (a, b) => a - b, "*": (a, b) => a * b, "/": (a, b) => a / b, "^": (a, b) => a ** b };

/** A function of the values by name, such as built(tree)({ x: 2, w0: 1 }). */
export function built([kind, ...parts]) {
  if (kind === "number") return () => parts[0];
  if (kind === "name") return (values) => values[parts[0]];
  if (kind === "call") {
    const [name, ...given] = parts, work = CALLS[name], [a, b] = given.map(built);
    return b ? (values) => work(a(values), b(values)) : (values) => work(a(values));
  }
  const work = SIGNS[kind], [a, b] = parts.map(built);
  return (values) => work(a(values), b(values));
}

const MORE = {
  sinh: Math.sinh, cosh: Math.cosh, asin: Math.asin, acos: Math.acos, floor: Math.floor, gauss: (v) => Math.exp((-v * v) / 2), step: (v) => (v > 0 ? 1 : 0),
};
const WHEN = { "<": (a, b) => a < b, ">": (a, b) => a > b, "<=": (a, b) => a <= b, ">=": (a, b) => a >= b };

/** What one step does with the numbers of earlier steps. */
function workOf([kind, name]) {
  if (kind === "call") return CALLS[name] ?? MORE[name];
  if (kind === "if") return (a, b, then, other) => (WHEN[name](a, b) ? then : other);
  return SIGNS[kind];
}

/**
 * A model that came as a list of steps. The function that comes back gets the values by name, each one number
 * or a list of numbers, and gives a list of `count` results.
 */
export function running(steps) {
  const work = worked(steps);
  return (values, count) => listed(work(values, count).at(-1), count);
}

export const listed = (found, count) => (typeof found === "number" ? new Float64Array(count).fill(found) : found);

/** The same, but it gives what comes out of every single step. */
export function worked(steps) {
  const ready = steps.map((step) => {
    const [kind, ...parts] = step;
    return kind === "number" || kind === "name" ? { [kind]: parts[0] } : { work: workOf(step), from: kind === "call" || kind === "if" ? parts.slice(1) : parts };
  });
  return (values, count) => {
    const kept = [];
    for (const { name, number, work, from } of ready) {
      if (!work) { kept.push(name === undefined ? number : values[name]); continue; }
      const given = from.map((place) => kept[place]);
      if (given.every((one) => typeof one === "number")) { kept.push(work(...given)); continue; }
      const [a, b, c, d] = given.map((one) => (typeof one === "number" ? new Float64Array(count).fill(one) : one)), out = new Float64Array(count);
      if (!b) for (let i = 0; i < count; i++) out[i] = work(a[i]);
      else if (!c) for (let i = 0; i < count; i++) out[i] = work(a[i], b[i]);
      else for (let i = 0; i < count; i++) out[i] = work(a[i], b[i], c[i], d[i]);
      kept.push(out);
    }
    return kept;
  };
}
