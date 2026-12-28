// The signs to choose from, and larger pieces with weights of their own. A □ is a box that is still empty.
import { element } from "../core/format.js";
import { read } from "./boxes.js";
import { draw } from "./draw.js";

const key = (sign, means) => ({ key: sign, means });
const put = (text, means, look = text) => ({ text, means, look });
const call = (name, means) => put(`${name}(□)`, means);

const BASICS = [
  ..."789".split("").map((n) => key(n)), key("+", "plus"), key("-", "minus"), put("(□)/(□)", "A fraction. It takes what is chosen as its upper part."), put("^(□)", "A power", "x^(□)"),
  ..."456".split("").map((n) => key(n)), key("*", "times"), key(",", "a comma"), put("√(□)", "The square root"), put("^2", "The square", "x^2"),
  ..."123".split("").map((n) => key(n)), key("0"), key(".", "the point of a number"), put("(□)", "Brackets"), put("abs(□)", "Without its sign"),
  // A phone has no keys for these.
  { move: "ArrowLeft", look: "←", means: "One place back" }, { move: "ArrowRight", look: "→", means: "One place on, and out of a box" }, { move: "Backspace", look: "⌫", means: "Delete" },
  key("="), key("<", "less than"), key(">", "greater than"), { move: "Enter", look: "↵", means: "A new line" },
];
const FUNCTIONS = [
  call("exp", "e to the power of it"), call("log", "The natural logarithm"), call("sin", "The sine"), call("cos", "The cosine"), call("tan", "The tangent"),
  call("tanh", "Bends to a value between −1 and 1"), call("sigmoid", "Bends to a value between 0 and 1"), call("relu", "0 below 0, and itself above"), call("softplus", "A soft bend at 0"), call("gauss", "A bump of height 1 at 0"),
  call("step", "0 up to 0, and 1 above"), call("sign", "−1, 0 or 1"), put("floor(□)", "The whole number below"), put("max(□, □)", "The larger of two"), put("min(□, □)", "The smaller of two"),
  call("sinh", "The hyperbolic sine"), call("cosh", "The hyperbolic cosine"), call("asin", "The angle with this sine"), call("acos", "The angle with this cosine"), call("atan", "The angle with this tangent"),
];
const LARGE = [
  put("sum(i, 1, 3, □)", "A sum: i counts from the lower to the upper number"), put("prod(i, 1, 3, □)", "A product: i counts from the lower to the upper number"), put("[□]", "An index: w with the index i is another weight for every i", "w[□]"),
  put("int(t, 0, x, □)", "An integral, taken at 16 places after Gauss and Legendre"), put("diff(□, x)", "The exact slope in x"), put("at(□, x, 0)", "Something at one place, such as at the beginning"), { ...put("if(□ > 0, □, □)", "One thing or the other, by a comparison"), wide: true },
  put("≤", "at most"), put("≥", "at least"),
  { line: "= □", means: "A line above that names a part", look: "q = …" }, { line: "f(u) = □", means: "A function of your own, to use as f(x)", look: "f(u) = …" }, { line: "h[i] = □", means: "A line for every i, to use as h with an index", look: "h[i] = …" },
];
const GREEK = "α β γ δ θ λ μ σ φ ω".split(" ");

/** Pieces with fresh weights. A name in braces becomes one that nobody uses yet. */
const PIECES = [
  ["A line", "{a} + {b}*X", "A weight alone and one times the column"],
  ["All columns", "{b} + sum(j, 1, columns, {w}[j]*x[j])", "A weight for every column of the data"],
  ["Polynomial", "sum(k, 0, 3, {a}[k]*X^k)", "Powers of the column. The number above the sign is the highest one."],
  ["Waves", "{c} + sum(k, 1, 3, {a}[k]*cos(k*X) + {b}[k]*sin(k*X))", "The first part of a Fourier series"],
  ["Neuron", "{v}*tanh({w}*X + {b})", "One neuron with its weights"],
  ["Hidden layer", "{h}[i] = tanh(sum(j, 1, columns, {a}[i, j]*x[j]) + {b}[i])\nsum(i, 1, 4, {v}[i]*{h}[i]) + {c}", "A layer of 4 neurons that see every column, in a line of its own"],
  ["Bumps", "sum(k, 1, 3, {a}[k]*gauss((X - {c}[k])/{s}[k]))", "Bells with a height, a place and a width each"],
  ["Growth to a limit", "{a}/(1 + exp(-{b}*(X - {c})))", "The logistic curve"],
  ["Dying wave", "{a}*exp(-{b}*X)*sin({c}*X + {d})", "Height, damping, speed and shift"],
  ["Network", "{h}[i] = tanh(INPUTS + {b}[i])\nsum(i, 1, 8, {v}[i]*{h}[i]) + {c}", "8 neurons that see every column by its name, as for an equation"],
  ["A bend", "{a} + {b}*X + {c}*relu(X - {d})", "Two straight parts that meet at a place that is learned"],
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
      ...(cost ? [put("p", "The prediction"), put("y", "What is true"), key("=", "is"), ...columns.slice(0, 3).flatMap((x) => [put(`diff(p, ${x})`, `The slope of the prediction in ${x}`), put(`diff(diff(p, ${x}), ${x})`, `How this slope changes with ${x}`), put(`at(p, ${x}, 0)`, `The prediction where ${x} is 0`)]), put(`at(diff(p, ${columns.at(-1)}), ${columns.at(-1)}, 0)`, "The slope at one place")] : []),
      ...columns.map((name) => put(name, "A column of the data")),
      ...["a", "b", "c", "w", "v"].filter((name) => !weights.includes(name)).map((name) => put(name, "A new weight")),
      ...weights.slice(0, 40).map((name) => put(name, "A weight of the model")), ...GREEK.filter((name) => !weights.includes(name)).map((name) => put(name, "A new weight")),
      put("pi", "3.14159…"), put("e", "2.71828…"),
    ];
  }

  pieces() { return PIECES.filter(([, text]) => this.now().editor?.lines || !text.includes("\n")).map(([name, text, means]) => ({ name, text, means, look: text.split("\n").at(-1) })); }
}
