// Formulas as boxes inside each other, as they stand in a book, and the same formulas as text.
//
// A row is a list of items. An item is one sign, { sign: "x" }, or a box with rows of its own,
// { box: "over", rows: [above, below] }. The text is what the backend reads.

/** The boxes that are written as a word with brackets, with the number of their rows. */
const WORDS = { sqrt: 1, abs: 1, floor: 1, sum: 4, prod: 4, int: 4, diff: 2, if: 3, at: 3, max: 2, min: 2 };
const HOLE = "□";
const SHOWN = { "*": "·", "-": "−", "<=": "≤", ">=": "≥", "**": "^", "×": "·", "⋅": "·", "–": "−", "÷": "/" };
const WRITTEN = { "·": "*", "−": "-", "≤": "<=", "≥": ">=" };
const POWERS = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const TOKEN = /\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+)|([\p{L}_][\p{L}\p{Nd}_]*)|(\*\*|<=|>=|\S))/uy;

export const isWord = (item) => !!item?.sign && /[\p{L}\p{Nd}_.]/u.test(item.sign);
export const signs = (text) => [...text].map((sign) => ({ sign }));
export const boxOf = (box, ...rows) => adopt({ box, rows: rows.map((items) => ({ items })) });

/** Every row knows its box, and every item its row. */
function adopt(item) {
  for (const row of item.rows) { row.box = item; own(row); }
  return item;
}
export function own(row) {
  for (const item of row.items) item.row = row;
  return row;
}

// ---- From text to boxes

function tokens(text) {
  const found = [];
  text = text.replace(/[₀-₉]/g, (sign) => "₀₁₂₃₄₅₆₇₈₉".indexOf(sign));
  TOKEN.lastIndex = 0;
  while (TOKEN.lastIndex < text.trimEnd().length) {
    const [, number, word, sign] = TOKEN.exec(text);
    found.push(number ? { number } : word ? { word } : { sign: SHOWN[sign] ?? sign });
  }
  return found;
}

class Reader {
  constructor(text) {
    this.list = tokens(text);
    this.at = 0;
  }
  next(sign) { return sign === undefined ? this.list[this.at] : this.list[this.at]?.sign === sign; }
  take(sign) {
    if (!this.next(sign)) throw new Error(`${sign} is missing`);
    return this.list[this.at++];
  }

  /** Everything up to one of these signs, or to the end. */
  row(...ends) {
    const items = [];
    while (this.next() && !ends.includes(this.next().sign)) {
      if (this.next("/")) {
        this.at++;
        const above = bare(lastTerm(items));
        items.push(boxOf("over", above, bare(this.term())));
      } else this.single(items);
    }
    return items;
  }

  /** What a power or a fraction takes: one thing with its sign, its index and its power. */
  term() {
    const items = [];
    while (this.next("−") || this.next("+")) items.push(this.take());
    this.single(items);
    if (this.next("(") && isWord(items.at(-1)) && !/^[\d.]+$/.test(lastWord(items))) this.single(items);
    while (this.next("[") || this.next("^") || POWERS.includes(this.next()?.sign ?? " ")) this.single(items);
    return items;
  }

  single(items) {
    const token = this.next();
    if (!token) return;
    this.at++;
    if (token.number || token.word) {
      if (WORDS[token.word] && this.next("(")) { items.push(this.box(token.word)); return; }
      if (isWord(items.at(-1))) items.push({ sign: " " });
      items.push(...signs(token.word ?? plain(token.number)));
    } else if (token.sign === "(") items.push(boxOf("brackets", this.closed(")")));
    else if (token.sign === "[") items.push(boxOf("low", this.closed("]")));
    else if (token.sign === "^") items.push(boxOf("high", bare(this.term())));
    else if (token.sign === "√") items.push(boxOf("sqrt", bare(this.term())));
    else if (POWERS.includes(token.sign)) items.push(boxOf("high", signs(String(POWERS.indexOf(token.sign)))));
    else if (token.sign !== HOLE) items.push({ sign: token.sign });
  }

  closed(end) {
    const items = this.row(end);
    this.take(end);
    return items;
  }

  box(word) {
    this.take("(");
    const rows = [this.row(",", ")")];
    while (this.next(",")) { this.at++; rows.push(this.row(",", ")")); }
    this.take(")");
    if (rows.length !== WORDS[word]) throw new Error(`${word} needs ${WORDS[word]} arguments`);
    return boxOf(word, ...rows);
  }
}

const plain = (number) => (/e/i.test(number) ? Number(number).toLocaleString("en", { useGrouping: false, maximumFractionDigits: 20 }) : number);

/** Brackets are not needed around what stands above or below a line. */
const bare = (items) => (items.length === 1 && items[0].box === "brackets" ? items[0].rows[0].items : items);

function lastWord(items) {
  let from = items.length;
  while (isWord(items[from - 1])) from--;
  const text = items.slice(from).map((item) => item.sign).join("");
  // 2x is a number and a name.
  return text.replace(/^[\d.]+(?=[\p{L}_])/u, "");
}

/** Takes the last thing out of a row: a name or a number, or a box, with its index and its power. */
export function lastTerm(items) {
  let from = items.length;
  while (["high", "low"].includes(items[from - 1]?.box)) from--;
  const last = items[from - 1];
  if (last?.box === "brackets") from -= 1 + lastWord(items.slice(0, from - 1)).length;
  else if (last?.box) from--;
  else if (isWord(last)) from -= lastWord(items.slice(0, from)).length;
  return items.splice(from);
}

/** The lines of a model, which may begin its last one with p =. */
export const readModel = (text) => read(text.replace(/(^|[\n;])\s*p\s*=(?!=)(?=[^\n;]*\s*$)/, "$1"));

/** The lines of a text as rows. Throws an Error if brackets do not close. */
export function read(text) {
  return text.split(/[\n;]/).filter((line, i, all) => line.trim() || all.length === 1).map((line) => {
    const reader = new Reader(line);
    const items = reader.row();
    return own({ items });
  });
}

// ---- From boxes to text

const SIMPLE = /^(\d+\.?\d*|\.\d+|[\p{L}_][\p{L}\p{Nd}_]*)$/u;
const held = (text) => (SIMPLE.test(text) ? text : `(${text})`);

export function write(row) {
  let text = "", before = null;
  row.items.forEach((item, i) => {
    const attached = item.box === "high" || item.box === "low";
    // Things beside each other are a product. A name with brackets can be a function.
    if ((before?.box && !attached && (item.box || isWord(item))) || (isWord(before) && item.box && !attached && item.box !== "brackets")) text += "*";
    let more = item.box ? BOXES[item.box](...item.rows.map((one) => write(item.box === "over" || item.box === "high" ? { items: bare(one.items) } : one))) : WRITTEN[item.sign] ?? item.sign;
    if (item.box === "over" && row.items[i + 1]?.box === "high") more = `(${more})`;
    const first = !before || /[-+*=<>,·−≤≥]/.test(before.sign ?? "");
    text += /^[-+*=<>]/.test(more) && !item.box && !first ? ` ${more} ` : more === "," ? ", " : more;
    before = item;
  });
  return text.replace(/ {2,}/g, " ").trim();
}
const BOXES = {
  over: (above, below) => `${held(above)}/${held(below)}`, high: (power) => `^${held(power)}`, low: (index) => `[${index}]`, brackets: (inside) => `(${inside})`,
  ...Object.fromEntries(Object.keys(WORDS).map((word) => [word, (...rows) => `${word}(${rows.join(", ")})`])),
};

/** The rows of a row, itself first, in the order in which they are read. */
export const rowsIn = (row) => [row, ...row.items.flatMap((item) => (item.rows ?? []).flatMap(rowsIn))];
export const copy = (row) => own({ items: row.items.map((item) => (item.box ? boxOf(item.box, ...item.rows.map((one) => copy(one).items)) : { sign: item.sign })) });
