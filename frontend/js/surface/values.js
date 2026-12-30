// The numbers of the steps, written into the picture beside the dots where the steps are: w0 and w1 in brackets.
// As on a map, whoever looks from far away reads a few of them, and more come in with every bit nearer.
import { left } from "../core/camera.js";
import { short } from "../core/format.js";
import { Letters } from "./letters.js";

const SCALES = [1000, 500, 200, 100, 50, 20, 10, 5, 2, 1];
const PARTS = 5; // so many steps of a walk are named when the whole surface is seen
const FINER = 2.2; // how fast smaller steps come in on the way to the surface
const COME = 170, GO = 80; // milliseconds in which one comes or goes
const LINE = 15, GAP = 11, AIR = 5; // pixels
const LETTERS = 12, SMALL = 10.5;
const CELL = 6; // pixels: how finely the page knows where the paths run
// Where numbers can stand beside their dot, as parts of their own size: the four corners first, then the four sides.
const SIDES = [[0, -1], [-1, -1], [0, 0], [-1, 0], [0, -0.5], [-1, -0.5], [-0.5, -1], [-0.5, 0]];
const FAR = [0, 15, 34, 58]; // pixels further out, if there is no room beside the dot
const smooth = (from, to, v) => { const t = Math.min(Math.max((v - from) / (to - from), 0), 1); return t * t * (3 - 2 * t); };

/** The largest round number of steps that a step is a multiple of: 50 for step 150, 1 for step 7. */
const scaleOf = (step) => (step ? SCALES.find((scale) => step % scale === 0) : Infinity);

export class Values {
  /** onfont: is called when the letters look different, because their font has arrived */
  constructor(family, onfont) {
    this.letters = new Letters(family);
    this.letters.onfont = () => { onfont(); };
    this.on = true;
    this.kept = new Map(); // what is seen now or still fades: by walk and step
    this.steps = ""; // which ones are written
  }

  /** Other walks: nothing of the old ones may fade over them. */
  forget() { this.kept.clear(); }

  /**
   * walks: [{ run, color, step, ball }], `step` is the present one and `ball` its place on the screen or null
   * placeOf(i, k): where step k of walk i is on the screen, [x, y, strength], or null out of sight
   * near: how far away the viewer is, 1 where the whole surface is seen
   * covers: boxes that no number may lie on
   * trace: calls line(x, y, toX, toY) for every piece of what the numbers may not lie on either: the paths
   * Returns whether something still comes or goes.
   */
  draw(renderer, { width, height, walks, placeOf, near, covers, trace, stage, soft, ms }) {
    const { letters, kept } = this;
    const most = width < 640 ? 14 : 40, steps = Math.max(...walks.map(({ run }) => run.cost.length - 1), 1);
    const scale = Math.max(steps / PARTS, 1) * near ** FINER, wishes = [];
    // The present step comes first, then the round ones. Who is there already stays rather than give way.
    if (this.on) walks.forEach(({ step, ball }, i) => {
      if (ball) wishes.push({ i, k: step, key: `${i}`, at: ball, strong: 1, rank: 100, away: GAP + 5 });
      for (let k = 0; k < step; k++) {
        const own = scaleOf(k), strong = own === Infinity ? 1 : smooth(-0.6, 0.7, Math.log2(own / scale));
        if (strong < 0.03) continue;
        const at = placeOf(i, k);
        if (!at || at[0] < 0 || at[1] < 0 || at[0] > width || at[1] > height) continue;
        const key = `${i}:${k}`;
        wishes.push({ i, k, key, at, strong: strong * at[2], rank: Math.min(Math.log2(own), 12) + (kept.get(key)?.alpha > 0.05 ? 1.5 : 0), away: GAP });
      }
    });
    wishes.sort((a, b) => b.rank - a.rank || a.k - b.k || a.i - b.i);

    const lines = this.#linesOn(width, height, trace), taken = [...covers, ...walks.flatMap(({ ball }) => (ball ? [{ left: ball[0] - 9, right: ball[0] + 9, top: ball[1] - 9, bottom: ball[1] + 9 }] : []))];
    const free = (box) => !lines(box) && box.left > 2 && box.right < width - 2 && box.top > 2 && box.bottom < height - 2 && !taken.some((one) => box.left < one.right + AIR && box.right > one.left - AIR && box.top < one.bottom + AIR && box.bottom > one.top - AIR);
    for (const one of kept.values()) one.goal = 0;
    const said = [];
    for (const wish of wishes) {
      if (said.length >= most) break;
      const { i, k, key, at, strong, away } = wish, { run } = walks[i];
      // Walks that begin at the same place say it once.
      if (said.some((other) => other.k === k && Math.hypot(other.at[0] - at[0], other.at[1] - at[1]) < 3)) continue;
      const words = this.#words(run, k, near), one = kept.get(key) ?? { alpha: 0 };
      // The first sides are beside the dot, the later ones further out.
      const boxAt = (side) => {
        const [across, down] = SIDES[side % SIDES.length], out = away + FAR[Math.floor(side / SIDES.length)], corner = across !== -0.5 && down !== -0.5;
        const x = at[0] + across * words.width + (across === 0 ? out : across === -1 ? -out : 0), y = at[1] + down * words.height + (down === 0 ? 1 : down === -1 ? -1 : 0) * out * (corner ? 0.6 : 1);
        return { left: x, right: x + words.width, top: y, bottom: y + words.height };
      };
      // Whoever has a place keeps it, unless there is now room nearer to the dot.
      const stays = one.side !== undefined && free(boxAt(one.side)), until = stays ? SIDES.length * Math.floor(one.side / SIDES.length) : SIDES.length * FAR.length;
      let side = stays ? one.side : undefined;
      for (let s = 0; s < until; s++) if (free(boxAt(s))) { side = s; break; }
      if (side === undefined) continue;
      const box = boxAt(side), off = [box.left - at[0], box.top - at[1]];
      taken.push(box);
      said.push(wish);
      kept.set(key, Object.assign(one, { side, off, goal: strong, at, words, i, k, now: one.now && one.alpha > 0.02 ? one.now : off }));
    }

    letters.begin();
    const keep = left(ms, COME), lose = left(ms, GO), names = [];
    let moving = false;
    for (const [key, one] of kept) {
      const { i, k } = one, still = one.goal > 0 || (key.includes(":") && walks[i] && k < walks[i].step ? placeOf(i, k) : null);
      if (one.goal === 0 && Array.isArray(still)) one.at = still;
      one.alpha = one.goal + (one.alpha - one.goal) * (one.goal < one.alpha ? lose : keep);
      one.now = one.now.map((v, c) => one.off[c] + (v - one.off[c]) * keep);
      if (Math.abs(one.alpha - one.goal) > 0.01 || Math.hypot(one.now[0] - one.off[0], one.now[1] - one.off[1]) > 0.3) moving = true;
      else Object.assign(one, { alpha: one.goal, now: one.off });
      if (one.alpha < 0.01 && one.goal === 0) { kept.delete(key); continue; }
      if (walks[i]) this.#write(one, walks[i].color, soft);
      if (one.goal > 0.5) names.push(k);
    }
    this.steps = names.sort((a, b) => a - b).join(" ");
    letters.draw(renderer, width, height, stage);
    return moving;
  }

  /** Asks whether a path runs through a box. Counted once for all boxes, as sums over the picture from its upper left. */
  #linesOn(width, height, trace) {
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
    const at = (x, y) => sums[Math.min(Math.max(y, 0), high - 1) * wide + Math.min(Math.max(x, 0), wide - 1)];
    return ({ left, right, top, bottom }) => {
      const [x, y, toX, toY] = [Math.floor(left / CELL), Math.floor(top / CELL), Math.ceil(right / CELL), Math.ceil(bottom / CELL)];
      return at(toX, toY) - at(x, toY) - at(toX, y) + at(x, y) > 0;
    };
  }

  /** What is said about a step: from nearer more of it, and with more digits. */
  #words(run, k, near) {
    const digits = near > 0.6 ? 3 : near > 0.28 ? 4 : 6, cost = smooth(0.66, 0.5, near), slope = run.bare ? 0 : smooth(0.34, 0.24, near);
    const column = (list) => list.map((value) => short(value, digits)), w = column([run.w0[k], run.w1[k]]), s = slope ? column([run.slope0[k], run.slope1[k]]) : [];
    const wide = (texts) => Math.max(...texts.map((text) => this.letters.measure(text, LETTERS))), first = wide(w) + 10, second = slope ? wide(s) + 10 : 0;
    const under = `cost ${short(run.cost[k], digits)}`, heads = slope > 0.01 ? LINE - 2 : 0;
    return {
      head: `step ${k}`, w, s, under, cost, slope, first, second, heads: heads * slope,
      width: Math.max(first + slope * (second + 14), this.letters.measure(`step ${k}`, SMALL), cost * this.letters.measure(under, SMALL)), height: LINE - 1 + 2 * LINE + cost * LINE + heads * slope,
    };
  }

  #write({ at, now, words, alpha }, color, soft) {
    const { letters } = this, x = at[0] + now[0], y = at[1] + now[1], pale = color.map((c) => c + (255 - c) * 0.5);
    // A thin line leads from the dot to its numbers.
    const near = [Math.min(Math.max(at[0], x), x + words.width), Math.min(Math.max(at[1], y), y + words.height)], long = Math.hypot(near[0] - at[0], near[1] - at[1]);
    if (long > 4) letters.line(at[0] + ((near[0] - at[0]) * 3) / long, at[1] + ((near[1] - at[1]) * 3) / long, ...near, 1.1, pale, 0.6 * alpha);
    letters.text(words.head, x, y + LINE / 2, SMALL, soft, 0.9 * alpha);
    const top = y + LINE - 1 + words.heads;
    const matrix = (numbers, from, wide, ink, strong) => {
      numbers.forEach((number, row) => letters.text(number, from + wide - 5 - letters.measure(number, LETTERS), top + LINE * (row + 0.5), LETTERS, ink, strong));
      for (const [edge, way] of [[from, 1], [from + wide, -1]]) {
        letters.line(edge, top + 1, edge, top + 2 * LINE - 1, 1.1, ink, 0.8 * strong);
        for (const end of [top + 1, top + 2 * LINE - 1]) letters.line(edge, end, edge + 3.5 * way, end, 1.1, ink, 0.8 * strong);
      }
    };
    matrix(words.w, x, words.first, pale, 0.92 * alpha);
    if (words.slope > 0.01) {
      const strong = alpha * words.slope, second = x + words.first + 14, heads = alpha * smooth(0.6, 1, words.slope);
      letters.text("w", x, top - LINE / 2 + 1, SMALL, soft, 0.75 * heads);
      letters.text("slope", second, top - LINE / 2 + 1, SMALL, soft, 0.75 * heads);
      matrix(words.s, second, words.second, soft, 0.9 * strong);
    }
    if (words.cost > 0.01) letters.text(words.under, x, top + 2 * LINE + LINE / 2 + 1, SMALL, soft, 0.9 * alpha * words.cost);
  }
}
