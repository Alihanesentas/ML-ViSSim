// A field in which a formula is built from signs and boxes, with the mouse or with the keyboard.
import { boxOf, copy, isWord, lastTerm, own, read, readModel, rowsIn, signs, write } from "./boxes.js";
import { draw } from "./draw.js";
import { element } from "../core/format.js";

const TYPED = { "*": "·", "-": "−" };
const JOINED = { "<": "≤", ">": "≥" };
const OPENS = { sqrt: "√(□)", abs: "abs(□)", floor: "floor(□)", sum: "sum(□, □, □, □)", prod: "prod(□, □, □, □)", int: "int(□, □, □, □)", diff: "diff(□, □)", if: "if(□, □, □)", at: "at(□, □, □)", max: "max(□, □)", min: "min(□, □)" };
const MOST_UNDO = 200;

export class Editor {
  /**
   * host: the element that becomes the field, with an aria-label
   * lines: whether there can be more than one line
   * front: what stands before the last line, such as "p ="
   * onchange: called after every change by hand
   */
  constructor(host, { lines = false, front = () => "", onchange }) {
    Object.assign(this, { host, lines, front, onchange, label: host.getAttribute("aria-label"), rows: [own({ items: [] })], past: [], future: [] });
    this.go(this.rows[0], 0);
    for (const [name, value] of Object.entries({ role: "textbox", tabindex: 0, "aria-multiline": lines })) host.setAttribute(name, value);
    host.classList.add("editor");
    host.addEventListener("keydown", (event) => this.key(event));
    host.addEventListener("pointerdown", (event) => this.point(event));
    host.addEventListener("dblclick", () => this.chooseTerm());
    host.addEventListener("focus", () => this.show());
    host.addEventListener("blur", () => this.show());
    host.addEventListener("copy", (event) => this.clip(event));
    host.addEventListener("cut", (event) => { if (this.clip(event)) this.change(() => this.drop()); });
    host.addEventListener("paste", (event) => { event.preventDefault(); this.insert(event.clipboardData.getData("text").trim()); });
    this.show();
  }

  get text() { return this.rows.map(write).join("\n"); }
  get every() { return this.rows.flatMap(rowsIn); }
  /** Whether a box is still empty. */
  get open() { return this.every.some((row) => !row.items.length); }

  /** Another formula, which somebody chose or typed as text. Throws an Error if its brackets do not close. */
  set(text) {
    if (text === this.text) return;
    this.rows = this.lines ? readModel(text) : read(text);
    this.past = [];
    this.future = [];
    this.go(this.rows.at(-1), this.rows.at(-1).items.length);
    this.show();
  }

  // ---- Where one is: in a row, before the item `at`. From `mark` to there is chosen.

  go(row, at, mark = at) { Object.assign(this, { row, at, mark }); }
  get chosen() { return [Math.min(this.at, this.mark), Math.max(this.at, this.mark)]; }

  /** Every change goes through here, so that it can be taken back. */
  change(work) {
    this.past.push(this.kept());
    if (this.past.length > MOST_UNDO) this.past.shift();
    this.future = [];
    work();
    this.show();
    this.onchange();
  }
  kept() { return { rows: this.rows.map(copy), place: this.every.indexOf(this.row), at: this.at }; }
  undo(from = this.past, to = this.future) {
    const then = from.pop();
    if (!then) return;
    to.push(this.kept());
    this.rows = then.rows;
    this.go(this.every[Math.max(then.place, 0)], then.at);
    this.show();
    this.onchange();
  }
  redo() { this.undo(this.future, this.past); }

  show() {
    const { host, rows, row, at } = this, [from, to] = this.chosen, last = rows.length - 1;
    host.replaceChildren(...rows.map((line, i) => element("div", { class: "line" }, element("span", { class: "front", "aria-hidden": "true" }, i === last ? this.front() : ""), draw(line, this.row))));
    host.setAttribute("aria-label", `${this.label}: ${this.text || "empty"}`);
    for (const { node } of row.items.slice(from, to)) node.classList.add("chosen");
    if (document.activeElement !== host) return;
    row.node.classList.add("here");
    const caret = element("span", { class: "caret" });
    if (row.items.length) row.node.insertBefore(caret, at < row.items.length ? row.items[at].node : null);
    else row.node.firstChild.append(caret);
    caret.scrollIntoView({ block: "nearest", inline: "nearest" });
  }

  // ---- Changing

  put(items) {
    this.row.items.splice(this.at, 0, ...items);
    own(this.row);
    this.go(this.row, this.at + items.length);
  }
  /** Takes out what is chosen. */
  drop() {
    const [from, to] = this.chosen, gone = this.row.items.splice(from, to - from);
    this.go(this.row, from);
    return gone;
  }

  /** Puts in a formula. What is chosen goes into its first empty box, and one goes on in the next one. */
  insert(text) {
    let rows;
    try { rows = read(text); } catch { return; }
    this.change(() => {
      const chosen = this.drop(), { row, at } = this, last = rows.pop();
      if (rows.length && this.lines) this.rows.splice(this.rows.indexOf(this.topOf(row)), 0, ...rows);
      const { items } = last, holes = rowsIn(last).filter((one) => one !== last && !one.items.length);
      if (chosen.length && holes.length) {
        // The base of a power stands before it, not in it.
        if (items[0]?.box === "high" || items[0]?.box === "low") items.unshift(...(chosen.length > 1 && !chosen.every(isWord) ? [boxOf("brackets", chosen)] : chosen));
        else { const first = holes.shift(); first.items = chosen; own(first); }
      }
      if (isWord(row.items[at - 1]) && isWord(items[0])) items.unshift({ sign: " " });
      if (isWord(row.items[at]) && isWord(items.at(-1))) items.push({ sign: " " });
      this.put(items);
      if (holes.length) this.go(holes[0], 0);
    });
    this.host.focus();
  }

  topOf(row) {
    while (row.box) row = row.box.row;
    return row;
  }

  /** One key, or a button that stands for one. */
  type(sign) {
    if (sign === ")" || (sign === "|" && this.row.box?.box === "abs")) { if (this.row.box && this.at === this.row.items.length) { this.leave(1); return this.show(); } }
    if (sign === "|") return this.insert("abs(□)");
    if (sign === "," && this.row.box && !["brackets", "low"].includes(this.row.box.box)) return this.nextPart();
    if (sign === "[" || sign === "_") return this.insert("[□]");
    if (sign === "]") { if (this.row.box?.box === "low") { this.leave(1); this.show(); } return; }
    if (sign === "^") return this.insert("^(□)");
    this.change(() => {
      if (sign === "/") return this.over();
      if (sign === "(") return this.openBrackets();
      const gone = this.at !== this.mark;
      if (gone) this.drop();
      const before = this.row.items[this.at - 1];
      if (sign === "=" && JOINED[before?.sign]) { this.go(this.row, this.at - 1, this.at); this.drop(); return this.put(signs(JOINED[before.sign])); }
      this.put(signs(TYPED[sign] ?? sign));
    });
    this.host.focus();
  }

  /** A fraction takes what is chosen, or the last thing before it. */
  over() {
    let above = this.drop();
    if (!above.length) {
      const before = this.row.items.splice(0, this.at);
      above = lastTerm(before);
      this.row.items.unshift(...before);
      this.go(this.row, before.length);
    }
    if (above.length === 1 && above[0].box === "brackets") above = above[0].rows[0].items;
    const box = boxOf("over", above, []);
    this.put([box]);
    this.go(box.rows[above.length ? 1 : 0], 0);
  }

  /** Brackets after a word such as sqrt make the box of that name. */
  openBrackets() {
    const chosen = this.drop(), { items } = this.row;
    let from = this.at;
    while (isWord(items[from - 1])) from--;
    const word = items.slice(from, this.at).map((item) => item.sign).join("");
    const box = OPENS[word] ? read(OPENS[word])[0].items[0] : boxOf("brackets", []);
    if (OPENS[word]) { items.splice(from, this.at - from); this.go(this.row, from); }
    this.put([box]);
    box.rows[0].items = chosen;
    own(box.rows[0]);
    this.go(box.rows[0], chosen.length);
  }

  erase() {
    const { row, at } = this;
    if (at !== this.mark) return this.change(() => this.drop());
    const before = row.items[at - 1];
    if (before?.box) {
      // A full box is chosen first, so that one key does not take away much.
      if (before.rows.some((one) => one.items.length)) { this.go(row, at, at - 1); return this.show(); }
      return this.change(() => { this.go(row, at - 1, at); this.drop(); });
    }
    if (before) return this.change(() => { this.go(row, at - 1, at); this.drop(); });
    if (row.box) return this.change(() => this.unwrap(row.box, row));
    const line = this.rows.indexOf(row);
    if (line > 0) this.change(() => {
      const above = this.rows[line - 1], end = above.items.length;
      above.items.push(...row.items);
      this.rows.splice(line, 1);
      this.go(own(above), end);
    });
  }
  /** Takes a box away and leaves what stood in it. */
  unwrap(box, from) {
    const { row } = box, place = row.items.indexOf(box);
    const before = box.rows.slice(0, box.rows.indexOf(from)).flatMap((one) => one.items), items = box.rows.flatMap((one) => one.items);
    row.items.splice(place, 1, ...items);
    this.go(own(row), place + before.length);
  }

  /** Another line: a definition that the last line can use. */
  addLine(text) {
    if (!this.lines) return;
    this.change(() => {
      const [line] = read(text);
      this.rows.splice(-1, 0, line);
      this.go(line, line.items[0]?.sign === "=" ? 0 : line.items.length);
    });
    this.host.focus();
  }
  split() {
    if (!this.lines || this.row.box) return;
    this.change(() => {
      this.drop();
      const rest = this.row.items.splice(this.at), line = own({ items: rest });
      this.rows.splice(this.rows.indexOf(this.row) + 1, 0, line);
      this.go(line, 0);
    });
  }

  // ---- Moving

  leave(way) {
    const { box } = this.row, { row } = box;
    this.go(row, row.items.indexOf(box) + (way > 0 ? 1 : 0));
  }
  nextPart() {
    const { rows } = this.row.box, next = rows[rows.indexOf(this.row) + 1];
    if (next) this.go(next, next.items.length);
    else this.leave(1);
    this.show();
  }

  step(way) {
    const { row, at } = this, item = row.items[way > 0 ? at : at - 1];
    if (item?.box) { const inside = way > 0 ? item.rows[0] : item.rows.at(-1); this.go(inside, way > 0 ? 0 : inside.items.length); }
    else if (item) this.go(row, at + way);
    else if (row.box) {
      const { rows } = row.box, next = rows[rows.indexOf(row) + way];
      if (next) this.go(next, way > 0 ? 0 : next.items.length);
      else this.leave(way);
    } else {
      const next = this.rows[this.rows.indexOf(row) + way];
      if (next) this.go(next, way > 0 ? 0 : next.items.length);
    }
  }

  /** The nearest row above or below on the screen. */
  climb(way) {
    const caret = this.host.querySelector(".caret").getBoundingClientRect(), middle = caret.top + caret.height / 2;
    const others = this.every.filter((row) => row !== this.row).map((row) => {
      const box = row.node.getBoundingClientRect(), far = way * (box.top + box.height / 2 - middle);
      return { row, far, wide: box.width, aside: Math.max(box.left - caret.left, caret.left - box.right, 0) };
    }).filter(({ far, wide }) => wide && far > 5).sort((a, b) => a.far + 2 * a.aside - b.far - 2 * b.aside);
    if (others.length) this.go(others[0].row, this.placeIn(others[0].row, caret.left));
  }

  toHole(way) {
    const all = this.every, here = all.indexOf(this.row), empty = all.map((row, i) => [row, i]).filter(([row, i]) => !row.items.length && (way > 0 ? i > here : i < here));
    const [next] = way > 0 ? empty : empty.reverse();
    if (next) this.go(next[0], 0);
    else if (this.row.box && way > 0) this.leave(1);
    else return false;
    return true;
  }

  /** A button that stands for a key which makes no sign. */
  press(key) {
    this.host.focus();
    this.key(new KeyboardEvent("keydown", { key }));
  }

  key(event) {
    const { key, shiftKey } = event;
    if (event.altKey && !/^.$/u.test(key)) return;
    if (event.metaKey || event.ctrlKey) {
      if (event.altKey) return;
      const letter = key.toLowerCase();
      if (letter === "z") shiftKey ? this.redo() : this.undo();
      else if (letter === "y") this.redo();
      else if (letter === "a") { const top = this.topOf(this.row); this.go(top, top.items.length, 0); this.show(); }
      else return;
      return event.preventDefault();
    }
    const moves = {
      ArrowLeft: () => this.move(-1, shiftKey), ArrowRight: () => this.move(1, shiftKey), ArrowUp: () => this.climb(-1), ArrowDown: () => this.climb(1),
      Home: () => this.go(this.row, 0), End: () => this.go(this.row, this.row.items.length),
    };
    if (moves[key]) { moves[key](); this.show(); }
    // At the end Tab goes on to the next part of the page, as everywhere.
    else if (key === "Tab") { if (!this.toHole(shiftKey ? -1 : 1)) return; this.show(); }
    else if (key === "Backspace") this.erase();
    else if (key === "Delete") { if (this.at !== this.mark) this.erase(); else if (this.at < this.row.items.length) { this.go(this.row, this.at + 1); this.erase(); } }
    else if (key === "Enter") this.split();
    else if (key === " ") this.space();
    else if (/^[\p{L}\p{Nd}.+\-*/^(),[\]_|<>=·−√π]$/u.test(key)) key === "√" ? this.insert("√(□)") : this.type(key);
    else return;
    event.preventDefault();
    event.stopPropagation();
  }
  move(way, choosing) {
    if (choosing) { this.at = Math.min(Math.max(this.at + way, 0), this.row.items.length); return; }
    if (this.at !== this.mark) return this.go(this.row, this.chosen[way > 0 ? 1 : 0]);
    this.step(way);
  }
  /** At the end of a box the space bar leaves it. Between two names it keeps them apart. */
  space() {
    if (this.row.box && this.at === this.row.items.length) { this.leave(1); this.show(); }
    else if (isWord(this.row.items[this.at - 1])) this.change(() => this.put([{ sign: " " }]));
  }

  // ---- The mouse

  placeIn(row, x) {
    const at = row.items.findIndex(({ node }) => { const box = node.getBoundingClientRect(); return x < box.left + box.width / 2; });
    return at < 0 ? row.items.length : at;
  }
  /** The row under a place on the screen, or the nearest line. */
  rowAt(x, y) {
    const node = document.elementFromPoint(x, y)?.closest(".strip");
    if (node?.source && this.host.contains(node)) return node.source;
    const far = (row) => { const box = row.node.getBoundingClientRect(); return Math.max(box.top - y, y - box.bottom, 0); };
    return this.rows.reduce((best, row) => (far(row) < far(best) ? row : best));
  }
  point(event) {
    if (event.button) return;
    event.preventDefault();
    const start = this.rowAt(event.clientX, event.clientY), from = this.placeIn(start, event.clientX);
    this.go(start, from);
    this.host.focus({ preventScroll: true });
    this.show();
    const move = ({ clientX: x, clientY: y }) => { this.choose(start, from, x, y); this.show(); };
    const end = () => { removeEventListener("pointermove", move); removeEventListener("pointerup", end); removeEventListener("pointercancel", end); };
    addEventListener("pointermove", move);
    addEventListener("pointerup", end);
    addEventListener("pointercancel", end);
  }
  /** From one place to another. If they lie in different rows, whole boxes are chosen in the row that holds both. */
  choose(row, from, x, y) {
    const ways = (one) => { const found = [one]; while (one.box) found.push(one = one.box.row); return found; };
    const other = this.rowAt(x, y), first = ways(row), second = ways(other), both = first.find((one) => second.includes(one));
    if (!both) return;
    const inner = (list) => both.items.indexOf(list[list.indexOf(both) - 1]?.box);
    const a = row === both ? [from, from] : [inner(first), inner(first) + 1], place = other === both ? this.placeIn(both, x) : null;
    const b = place === null ? [inner(second), inner(second) + 1] : [place, place];
    if (b[1] > a[0]) this.go(both, Math.max(a[1], b[1]), a[0]);
    else this.go(both, b[0], a[1]);
  }
  chooseTerm() {
    const { items } = this.row, end = Math.min(this.at + (isWord(items[this.at]) || this.at === 0 ? 1 : 0), items.length);
    let to = end;
    while (isWord(items[to]) && isWord(items[to - 1])) to++;
    const size = lastTerm(items.slice(0, to)).length;
    this.go(this.row, to, to - size);
    this.show();
  }
  clip(event) {
    const [from, to] = this.chosen;
    if (from === to) return false;
    event.preventDefault();
    event.clipboardData.setData("text/plain", write({ items: this.row.items.slice(from, to) }));
    return true;
  }
}
