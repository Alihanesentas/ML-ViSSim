// What a step holds, written beside its dot after a click on it: w0 and w1 in brackets, and the cost.
import { left } from "../core/camera.js";
import { element, short } from "../core/format.js";
import { calm } from "../core/page.js";

const CELL = 6; // pixels: how finely it knows where the paths run
const AWAY = 12, AIR = 4; // pixels from the dot, and from everything it must not cover
// Where it can stand beside the dot, as parts of its own size: the four corners first, then the four sides.
const SIDES = [[0, -1], [-1, -1], [0, 0], [-1, 0], [0, -0.5], [-1, -0.5], [-0.5, -1], [-0.5, 0]];
const FURTHER = [0, 16, 36, 62, 95]; // pixels further out, if there is no room beside the dot
const GLIDE = 60, GONE = 200; // milliseconds: to another side of the dot, and until an old one is away

const moved = (x, y) => `translate(${x.toFixed(2)}px,${y.toFixed(2)}px)`;

export class Note {
  /** labels: what stands over the picture. The note comes right behind it. */
  constructor(labels) {
    this.hint = element("i", { class: "step-dot hint", hidden: true });
    this.host = element("div", { class: "step-notes" }, this.hint);
    labels.after(this.host);
    this.shown = null; // { i, k, ... } while one is open
  }

  /** run: the walk with the numbers, i: which one it is, k: the step, color: a colour of the page */
  open(run, i, k, color) {
    if (this.shown?.i === i && this.shown.k === k) return;
    this.close();
    const numbers = [run.w0[k], run.w1[k]].map((value) => element("span", {}, short(value, 4)));
    const dot = element("i", { class: "step-dot" }), line = element("i", { class: "step-line" });
    const words = element("p", { class: "step-words", role: "status" }, element("span", {}, `step ${k}`), element("b", {}, ...numbers), element("span", {}, `cost ${short(run.cost[k], 4)}`));
    const root = element("div", { class: "step-note", style: `--run:var(${color})` }, line, dot, words);
    this.host.append(root);
    this.shown = { i, k, root, dot, line, words, wide: words.offsetWidth, high: words.offsetHeight };
  }

  close() {
    if (!this.shown) return;
    const { root } = this.shown;
    root.classList.remove("on");
    setTimeout(() => root.remove(), GONE);
    this.shown = null;
  }

  /** Shows that a dot can be clicked, or null for none. */
  point(at) {
    this.hint.hidden = !at;
    if (at) this.hint.style.transform = moved(...at);
  }

  /**
   * at: where the step is on the screen, or null when it is out of sight or not reached yet
   * covers: boxes it may not lie on
   * trace: calls line(x, y, toX, toY) for every piece of what it should not lie on either: the paths
   * Returns whether it still glides.
   */
  place(at, { width, height, covers, trace, ms }) {
    const { shown } = this;
    if (!shown) return false;
    shown.root.classList.toggle("on", !!at);
    if (!at) return false;
    const { wide, high } = shown, crossed = this.#paths(width, height, trace);
    const boxAt = (side) => {
      const [across, down] = SIDES[side % SIDES.length], out = AWAY + FURTHER[Math.floor(side / SIDES.length)], flat = across !== -0.5 && down !== -0.5 ? 0.6 : 1;
      const x = at[0] + across * wide + (across === 0 ? out : across === -1 ? -out : 0), y = at[1] + down * high + (down === 0 ? out : down === -1 ? -out : 0) * flat;
      return { left: x, right: x + wide, top: y, bottom: y + high };
    };
    // Every place has a price, and the cheapest one is taken. Where it stands now is a little cheaper.
    const priceOf = (side) => {
      const box = boxAt(side), hidden = covers.filter((one) => box.left < one.right + AIR && box.right > one.left - AIR && box.top < one.bottom + AIR && box.bottom > one.top - AIR).length;
      const outside = Math.max(0, 4 - box.left, box.right - width + 4) + Math.max(0, 4 - box.top, box.bottom - height + 4);
      return 40 * hidden + 20 * outside + 2 * crossed(box) + 0.4 * Math.floor(side / SIDES.length) + 0.02 * side - (side === shown.side ? 0.7 : 0);
    };
    let side = 0, price = Infinity;
    for (let s = 0; s < SIDES.length * FURTHER.length; s++) {
      const own = priceOf(s);
      if (own < price) [side, price] = [s, own];
    }
    shown.side = side;
    const box = boxAt(side), goal = [box.left - at[0], box.top - at[1]], keep = calm() ? 0 : left(ms, GLIDE);
    const now = shown.now = shown.now ? shown.now.map((v, c) => goal[c] + (v - goal[c]) * keep) : goal, still = Math.hypot(now[0] - goal[0], now[1] - goal[1]) < 0.3;
    if (still) shown.now = goal;
    const [x, y] = [at[0] + shown.now[0], at[1] + shown.now[1]];
    shown.dot.style.transform = moved(...at);
    shown.words.style.transform = moved(x, y);
    // A thin line leads from the dot to its numbers.
    const dx = Math.min(Math.max(at[0], x), x + wide) - at[0], dy = Math.min(Math.max(at[1], y), y + high) - at[1], long = Math.hypot(dx, dy);
    shown.line.style.transform = `${moved(...at)} rotate(${Math.atan2(dy, dx)}rad) translateX(6px) scaleX(${Math.max(long - 7, 0)})`;
    return !still;
  }

  /** Tells how many cells of a box the paths run through. Counted once, as sums over the picture from its upper left. */
  #paths(width, height, trace) {
    const wide = Math.ceil(width / CELL) + 1, high = Math.ceil(height / CELL) + 1;
    if (this.sums?.length !== wide * high) this.sums = new Uint32Array(wide * high);
    const { sums } = this;
    sums.fill(0);
    trace((x, y, toX, toY) => {
      if (Math.max(x, toX) < 0 || Math.max(y, toY) < 0 || Math.min(x, toX) > width || Math.min(y, toY) > height) return;
      const count = Math.min(Math.ceil(Math.max(Math.abs(toX - x), Math.abs(toY - y)) / CELL), 600) || 1;
      for (let c = 0; c <= count; c++) {
        const i = Math.floor((x + (c / count) * (toX - x)) / CELL) + 1, j = Math.floor((y + (c / count) * (toY - y)) / CELL) + 1;
        if (i > 0 && j > 0 && i < wide && j < high) sums[j * wide + i] = 1;
      }
    });
    for (let j = 1; j < high; j++) for (let i = 1, row = 0; i < wide; i++) sums[j * wide + i] = (row += sums[j * wide + i]) + sums[(j - 1) * wide + i];
    const until = (x, y) => sums[Math.min(Math.max(y, 0), high - 1) * wide + Math.min(Math.max(x, 0), wide - 1)];
    return ({ left: a, right: b, top: c, bottom: d }) => {
      const [x, y, toX, toY] = [Math.floor(a / CELL), Math.floor(c / CELL), Math.ceil(b / CELL), Math.ceil(d / CELL)];
      return until(toX, toY) - until(x, toY) - until(toX, y) + until(x, y);
    };
  }
}
