// The signs to choose from, and larger pieces with weights of their own. A □ is a box that is still empty.
import { element } from "../core/format.js";
import { read } from "./boxes.js";
import { draw } from "./draw.js";

const key = (sign, means) => ({ key: sign, means });
const put = (text, means, look = text) => ({ text, means, look });
const call = (name, means) => put(`${name}(□)`, means);

const BASICS = [
  ..."789".split("").map((n) => key(n)), key("+", "plus"), key("-", "minus"), put("(□)/(□)", "Fraction. The selection becomes the numerator."), put("^(□)", "Power", "x^(□)"),
  ..."456".split("").map((n) => key(n)), key("*", "times"), key(",", "Comma"), put("√(□)", "Square root"), put("^2", "Square", "x^2"),
  ..."123".split("").map((n) => key(n)), key("0"), key(".", "Decimal point"), put("(□)", "Brackets"), put("abs(□)", "Absolute value"),
  // A phone has no keys for these.
  { move: "ArrowLeft", look: "←", means: "Move left" }, { move: "ArrowRight", look: "→", means: "Move right, and out of a box" }, { move: "Backspace", look: "⌫", means: "Delete" },
  key("="), key("<", "Less than"), key(">", "Greater than"), { move: "Enter", look: "↵", means: "New line" },
];
const FUNCTIONS = [
  call("exp", "Exponential function"), call("log", "Natural logarithm"), call("sin", "Sine"), call("cos", "Cosine"), call("tan", "Tangent"),
  call("tanh", "Hyperbolic tangent, between −1 and 1"), call("sigmoid", "Sigmoid, between 0 and 1"), call("relu", "ReLU: 0 below 0, x above"), call("softplus", "Softplus: a smooth ReLU"), call("gauss", "Gaussian of height 1 at 0"),
  call("step", "Step function: 0 up to 0, 1 above"), call("sign", "Sign: −1, 0 or 1"), put("floor(□)", "Round down"), put("max(□, □)", "Maximum of two values"), put("min(□, □)", "Minimum of two values"),
  call("sinh", "Hyperbolic sine"), call("cosh", "Hyperbolic cosine"), call("asin", "Arcsine"), call("acos", "Arccosine"), call("atan", "Arctangent"),
];
const LARGE = [
  put("sum(i, 1, 3, □)", "Sum: i runs from the lower to the upper number"), put("prod(i, 1, 3, □)", "Product: i runs from the lower to the upper number"), put("[□]", "Index: w with the index i is a separate weight for every i", "w[□]"),
  put("int(t, 0, x, □)", "Integral, computed with 16-point Gauss–Legendre quadrature"), put("diff(□, x)", "Exact derivative with respect to x"), put("at(□, x, 0)", "Value at a given point, for example at x = 0"), { ...put("if(□ > 0, □, □)", "Conditional value"), wide: true },
  put("≤", "Less than or equal"), put("≥", "Greater than or equal"),
  { line: "= □", means: "A named expression on its own line", look: "q = …" }, { line: "f(u) = □", means: "Your own function, used as f(x)", look: "f(u) = …" }, { line: "h[i] = □", means: "One line for every i, used as h with an index", look: "h[i] = …" },
];
const GREEK = "α β γ δ θ λ μ σ φ ω".split(" ");

/** Pieces with fresh weights. A name in braces becomes one that nobody uses yet. */
const PIECES = [
  ["A line", "{a} + {b}*X", "An intercept and a slope for the column"],
  ["All columns", "{b} + sum(j, 1, columns, {w}[j]*x[j])", "One weight for every column of the data"],
  ["Polynomial", "sum(k, 0, 3, {a}[k]*X^k)", "Powers of the column. The number above the sign is the highest power."],
  ["Fourier series", "{c} + sum(k, 1, 3, {a}[k]*cos(k*X) + {b}[k]*sin(k*X))", "The first terms of a Fourier series"],
  ["Neuron", "{v}*tanh({w}*X + {b})", "A single neuron with its weights"],
  ["Hidden layer", "{h}[i] = tanh(sum(j, 1, columns, {a}[i, j]*x[j]) + {b}[i])\nsum(i, 1, 4, {v}[i]*{h}[i]) + {c}", "A layer of 4 neurons that take every column, on its own line"],
  ["Radial basis functions", "sum(k, 1, 3, {a}[k]*gauss((X - {c}[k])/{s}[k]))", "Gaussians with a height, a centre and a width each"],
  ["Logistic curve", "{a}/(1 + exp(-{b}*(X - {c})))", "Logistic growth"],
  ["Damped oscillation", "{a}*exp(-{b}*X)*sin({c}*X + {d})", "Amplitude, damping, frequency and phase"],
  ["Network", "{h}[i] = tanh(INPUTS + {b}[i])\nsum(i, 1, 8, {v}[i]*{h}[i]) + {c}", "8 neurons that take every column by its name, as for an equation"],
  ["Piecewise linear", "{a} + {b}*X + {c}*relu(X - {d})", "Two straight lines that meet at a trained breakpoint"],
];
const SPARE = "abcdghkqrsuvwz";

function piece(text, used, columns) {
  const names = {}, [column] = columns;
  // Every column gets weights of its own.
  text = text.replace("INPUTS", columns.map((name, k) => `{${"adgkqruz"[k % 8]}}[i]*${name}`).join(" + "));
  const free = (wish) => names[wish] ??= [wish, ...SPARE, ...[...SPARE].flatMap((a) => [...SPARE].map((b) => a + b))].find((name) => !used.has(name) && !Object.values(names).includes(name));
  return text.replace(/\{(\w)\}/g, (_, wish) => free(wish)).replaceAll("X", column);
}

const look = (text) => element("span", { class: "look", "aria-hidden": "true" }, ...read(text).map((line) => draw(line)));

/**
 * box: where the signs go, below the tabs
 * now: gives { editor, columns, weights, cost } for the field that somebody is in
 */
export class Palette {
  constructor(tabs, box, now) {
    Object.assign(this, { tabs, box, now, open: "Basics" });
    const names = ["Basics", "Functions", "Σ ∫ if", "Names", "Building blocks"];
    tabs.replaceChildren(...names.map((name) => element("button", { type: "button", "aria-pressed": name === this.open, onpointerdown: (event) => event.preventDefault(), onclick: () => { this.open = name; this.show(); } }, name)));
    this.show();
  }

  show() {
    for (const tab of this.tabs.children) tab.setAttribute("aria-pressed", tab.textContent === this.open);
    const lists = { Basics: () => BASICS, Functions: () => FUNCTIONS, "Σ ∫ if": () => LARGE, Names: () => this.names(), "Building blocks": () => this.pieces() };
    const { editor, columns } = this.now();
    this.box.className = this.open === "Basics" ? "keypad" : this.open === "Building blocks" ? "pieces" : "";
    this.box.replaceChildren(...lists[this.open]().filter((one) => !one.line || editor?.lines).map((one) => this.button(one, columns[0] ?? "x")));
  }

  button({ key: sign, text, line, means, look: shown, name, wide, move }, column) {
    // A press must not take the place in the formula away.
    const act = () => {
      const { editor } = this.now(), used = editor.text;
      if (move) editor.press(move);
      else if (sign) editor.type(sign);
      else if (line) editor.addLine(line);
      else editor.insert(name ? piece(text, new Set([...used.matchAll(/[^\W\d]\w*/g)].flatMap(([word]) => [word, word.replace(/[\d_]+$/, "")]).concat(this.now().columns)), this.now().columns) : text.replace(/\bx\b/g, column));
    };
    const plain = shown ? shown.replaceAll("□", "…") : sign;
    return element("button", { type: "button", class: wide ? "double" : null, title: means ?? null, "aria-label": name ?? (means ? `${plain.replace("*", "·")}: ${means}` : plain), onpointerdown: (event) => event.preventDefault(), onclick: act },
      ...(name ? [element("strong", {}, name)] : []), look(sign ?? shown.replace("INPUTS", "…").replaceAll("X", column).replace(/[{}]/g, "")));
  }

  names() {
    const { columns, weights, cost } = this.now();
    return [
      ...(cost ? [put("p", "The prediction"), put("y", "Value of the equation: true"), key("=", "is"), ...columns.slice(0, 3).flatMap((x) => [put(`diff(p, ${x})`, `Derivative of the prediction with respect to ${x}`), put(`diff(diff(p, ${x}), ${x})`, `Second derivative with respect to ${x}`), put(`at(p, ${x}, 0)`, `Prediction at ${x} = 0`)]), put(`at(diff(p, ${columns.at(-1)}), ${columns.at(-1)}, 0)`, "Derivative at one point")] : []),
      ...columns.map((name) => put(name, "Column of the data")),
      ...["a", "b", "c", "w", "v"].filter((name) => !weights.includes(name)).map((name) => put(name, "New weight")),
      ...weights.slice(0, 40).map((name) => put(name, "Weight of the model")), ...GREEK.filter((name) => !weights.includes(name)).map((name) => put(name, "New weight")),
      put("pi", "3.14159…"), put("e", "2.71828…"),
    ];
  }

  pieces() { return PIECES.filter(([, text]) => this.now().editor?.lines || !text.includes("\n")).map(([name, text, means]) => ({ name, text, means, look: text.split("\n").at(-1) })); }
}
