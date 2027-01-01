// Numbers and small helpers for building the page.

/** Four significant digits, or as many as asked for, with powers of ten only where a plain number would be hard to read. */
export function short(value, digits = 4) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "–";
  if (value === 0) return "0";
  const size = Math.abs(value);
  if (size >= 1e5 || size < 1e-3) {
    const [number, power] = value.toExponential(digits > 6 ? digits - 1 : Math.min(digits - 1, 2)).split("e");
    const front = Number(number) === 1 ? "" : `${minus(String(Number(number)))}×`;
    return `${front}10${raised(Number(power))}`;
  }
  return minus(String(Number(value.toPrecision(digits))));
}

const minus = (text) => text.replace("-", "−");
const raised = (n) => [...String(n)].map((c) => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)]).join("");

/** An element with attributes and children. Strings become text, never markup. */
export function element(name, attributes = {}, ...children) {
  return fill(document.createElement(name), attributes, children);
}

export function drawing(name, attributes = {}, ...children) {
  return fill(document.createElementNS("http://www.w3.org/2000/svg", name), attributes, children);
}

function fill(node, attributes, children) {
  for (const [key, value] of Object.entries(attributes)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== null && value !== undefined && value !== false) node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children);
  return node;
}

/** The parameters as they are printed: w₀ and w₁. What somebody types keeps the plain digits. */
export const printed = (formula) => formula.replace(/\bw([0-9])(?![0-9A-Za-z_])/g, (_, k) => `w${"₀₁₂₃₄₅₆₇₈₉"[k]}`);
