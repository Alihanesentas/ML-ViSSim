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
