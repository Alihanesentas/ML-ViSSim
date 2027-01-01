// Draws a formula made of boxes, so that it looks as in a book.
import { element } from "../core/format.js";
import { isWord, write } from "./boxes.js";

const UPRIGHT = new Set("sin cos tan tanh sinh cosh atan asin acos exp log ln sign sigmoid softplus relu gauss step columns".split(" "));
const GREEK = { alpha: "α", beta: "β", gamma: "γ", delta: "δ", theta: "θ", lambda: "λ", mu: "μ", sigma: "σ", omega: "ω", phi: "φ", pi: "π" };
const TALL = new Set(["over", "sum", "prod", "int", "if", "diff"]);
const OPERATORS = "+−·*=<>≤≥";

// The row somebody writes in. What is made shorter for the eye stands in full there.
let written = null;

/** The node of a line. `here` is the row somebody writes in, if there is one. */
export function draw(line, here = null) {
  written = here;
  return drawn(line);
}

/** The node of a row. Rows and items keep their nodes, to be found again from a place on the screen. */
function drawn(row) {
  const node = element("span", { class: "strip" }), { items } = row;
  Object.assign(row, { node });
  node.source = row;
  if (!items.length) node.append(element("span", { class: "hole" }));
  for (let i = 0; i < items.length;) {
    if (isWord(items[i])) i = word(node, items, i);
    else {
      items[i].node = items[i].box ? boxed(items[i]) : sign(items, i);
      if (items[i].box === "high" && items[i - 1]?.rows?.some((one) => one.items.some((item) => TALL.has(item.box)))) items[i].node.classList.add("after-tall");
      node.append(items[i++].node);
    }
  }
  return node;
}

function sign(items, i) {
  const { sign: text } = items[i], before = items[i - 1];
  if (text === " ") return element("span", { class: "gap" });
  // A minus in front of a number is not one between two.
  const alone = !before || (before.sign && ("(,".includes(before.sign) || OPERATORS.includes(before.sign)));
  return element("span", { class: OPERATORS.includes(text) && !alone ? "operator" : text === "," ? "comma" : "" }, text);
}

/** Letters and digits that stand together: numbers upright, names slanted with their digits set low. */
function word(node, items, from) {
  let to = from;
  while (isWord(items[to])) to++;
  const text = items.slice(from, to).map((item) => item.sign).join(""), number = text.match(/^[\d.]*/)[0].length, name = text.slice(number);
  const low = number + name.match(/^[^\d_]*/)[0].length;
  items.slice(from, to).forEach((item, k) => {
    item.node = element("span", { class: k < number ? "number" : k >= low ? "low" : UPRIGHT.has(name) ? "upright" : "name" }, item.sign === "_" ? (k === low ? "" : ",") : item.sign);
    node.append(item.node);
  });
  if (GREEK[name.slice(0, low - number)]) {
    // The first letter shows the sign for all of them.
    items.slice(from + number, from + low).forEach((item, k) => { item.node.textContent = k ? "" : GREEK[name.slice(0, low - number)]; });
  }
  return to;
}

const part = (name, ...children) => element("span", { class: name }, ...children);
const fence = (left, inside, right) => [part("fence", left), inside, part("fence", right)];
/** A sum in a sum needs brackets, or nobody could see where it ends. */
const loose = (row) => row.items.some((item, i) => i > 0 && "+−".includes(item.sign ?? " "));

function boxed({ box, rows }) {
  const [a, b, c, d] = rows.map(drawn), shell = (...children) => part(`box ${box}`, ...children);
  const body = (row, node) => (loose(row) ? fence("(", node, ")") : [node]);
  if (box === "over") return shell(part("above", a), part("below", b));
  if (box === "high" || box === "low") return shell(a);
  if (box === "sqrt") return shell(part("hook", "√"), part("under", a));
  if (box === "brackets") return shell(...fence("(", a, ")"));
  if (box === "abs") return shell(...fence("|", a, "|"));
  if (box === "floor") return shell(...fence("⌊", a, "⌋"));
  if (box === "max" || box === "min") return shell(part("upright", box), ...fence("(", a, ""), part("comma", ","), b, part("fence", ")"));
  if (box === "sum" || box === "prod") return shell(part("stack", part("small", c), part("big", box === "sum" ? "∑" : "∏"), part("small", a, part("operator", "="), b)), ...body(rows[3], d));
  if (box === "int") return shell(part("big", "∫"), part("stack side", part("small", c), part("small", b)), ...body(rows[3], d), part("name d", "d"), a);
  if (box === "at") return shell(...body(rows[0], a), part("bar", ""), part("small there", b, part("operator", "="), c));
  const inner = box === "diff" && rows[0].items.length === 1 && rows[0].items[0].box === "diff" ? rows[0].items[0] : null;
  if (inner && ![rows[0], inner.rows[1]].includes(written) && write(inner.rows[1]) === write(rows[1])) {
    return shell(part("over", part("above", part("name", "d"), part("high", "2")), part("below", part("name", "d"), b, part("high", "2"))), ...body(inner.rows[0], inner.rows[0].node));
  }
  if (box === "diff") return shell(part("over", part("above", part("name", "d")), part("below", part("name", "d"), b)), ...body(rows[0], a));
  return shell(part("fence tall", "{"), part("cases", b, part("when", "if ", a), c, part("when", "otherwise")));
}
