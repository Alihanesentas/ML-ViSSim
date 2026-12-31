// The points of a training, parted into train, validation and test, with the score of every part. Below,
// the scores of sixteen networks: they show how far a score can lie from what it is meant to tell.
import { calm } from "../core/page.js";
import { TONES, picture, prepare, unpack } from "../core/neurons.js";
import { waiting } from "./wall.js";

/** The parts, in the order in which the backend counts them, and the points that none of them holds. */
export const PARTS = [
  { name: "train", label: "Train", color: "--run-3" },
  { name: "validation", label: "Validation", color: "--run-4" },
  { name: "test", label: "Test", color: "--run-5" },
  { name: "world", label: "New points", color: "--ink" },
];
const REACH = 1.8, GAP = 12, WORDS = 40, FLIGHT = 900;
const LOWEST = 0.5; // guessing gets as much right

export const percent = (share) => `${(100 * share).toFixed(1)} %`;

/** What the backend sent, unpacked. */
export const open = (split) => ({ ...split, parts: unpack(split.parts), pictures: split.pictures.map(unpack), hits: split.hits.map(unpack) });

/** The network whose loss on the validation points is the lowest. */
export function winner({ best, loss }) {
  const lowest = best.map((k, i) => loss.validation[k][i]);
  return lowest.indexOf(Math.min(...lowest));
}

export class Split {
  constructor(canvas, onpick) {
    Object.assign(this, { canvas, split: undefined, i: 0, k: 0, started: 0 });
    canvas.addEventListener("click", ({ clientX, clientY }) => {
      const box = canvas.getBoundingClientRect(), seed = this.seedAt(clientX - box.left, clientY - box.top);
      if (seed !== undefined) onpick(seed);
    });
  }

  /** split: as open() gives it, null while the networks still learn, or undefined when there is none. */
  set(split, seed, k) {
    const i = split ? Math.max(split.seeds.indexOf(seed), 0) : 0;
    if (split && (split !== this.split || i !== this.i)) this.#part(split, i);
    Object.assign(this, { split, i, k });
    this.draw();
  }

  /** The points leave the places where they stand and fly to their new part. */
  #part(split, i) {
    const count = split.points.y.length, now = split.parts.subarray(i * count, (i + 1) * count);
    const before = this.member?.length === count ? this.member : null;
    this.before = before ?? new Uint8Array(count).fill(1);
    this.member = now;
    this.started = calm() || (before && now.every((part, n) => part === before[n])) ? 0 : performance.now();
  }

  /** Three squares side by side, and below them a line for every part where the canvas has room for it. */
  #places() {
    const { clientWidth: width, clientHeight: height } = this.canvas, small = width < 560 || height < 400;
    const top = small ? 62 : 92, room = height - top - document.getElementById("player").offsetHeight - (small ? 18 : 30);
    const line = small ? 17 : 24, lines = 4 * line + 38;
    const across = Math.min((width - 24 - 2 * GAP) / 3, 300), rich = room - WORDS - lines >= 84;
    const size = Math.max(Math.min(across, room - WORDS - (rich ? lines : 0)), 0);
    const left = (width - 3 * size - 2 * GAP) / 2, used = size + WORDS + (rich ? lines : 0), start = top + Math.max(room - used, 0) / 2;
    const begin = small ? 108 : 150, wide = Math.min(width - begin - 28, 620), from = small ? begin : (width - wide - begin) / 2 + begin;
    return {
      size, rich, small, line,
      square: (part) => [left + part * (size + GAP), start + WORDS],
      from, wide, row: (part) => start + WORDS + size + 38 + part * line,
      share: (right) => from + (wide * (Math.max(right, LOWEST) - LOWEST)) / (1 - LOWEST),
    };
  }

  /** Dots with the same score lie next to each other, and the one of the shown network on its line. */
  #dot(places, part, i) {
    const right = this.split.right[PARTS[part].name][this.k];
    if (i === this.i) return [places.share(right[i]), places.row(part)];
    const same = right.slice(0, i).filter((share) => Math.abs(places.share(share) - places.share(right[i])) < 3).length;
    return [places.share(right[i]), places.row(part) + (same % 2 ? -1 : 1) * Math.ceil(same / 2) * (places.small ? 1.6 : 2.2)];
  }

  draw() {
    const { canvas, split, i, k } = this, { pen, width, height } = prepare(canvas);
    cancelAnimationFrame(this.next);
    if (split === undefined || !width) return;
    if (!split) return waiting(canvas, pen);
    const places = this.#places(), { size, small } = places;
    if (size < 40) return;
    const style = getComputedStyle(canvas), color = (name) => style.getPropertyValue(name), font = (weight, px) => `${weight} ${px}px ${style.fontFamily}`;
    const { side, points } = split, cells = side * side, networks = split.seeds.length, count = points.y.length;
    const says = split.pictures[k].subarray(i * cells, (i + 1) * cells), bytes = Math.ceil(count / 8), hits = split.hits[k].subarray(i * bytes, (i + 1) * bytes);
    const way = this.started ? Math.min((performance.now() - this.started) / FLIGHT, 1) : 1, part = way < 1 ? way * way * (3 - 2 * way) : 1;
    const answer = picture(says, side, 0.5);

    pen.textAlign = "left";
    PARTS.slice(0, 3).forEach(({ name, label, color: tone }, p) => {
      const [x, y] = places.square(p);
      pen.save();
      pen.beginPath();
      pen.roundRect(x, y, size, size, 2);
      pen.clip();
      pen.drawImage(answer, x, y, size, size);
      pen.restore();
      pen.beginPath();
      pen.roundRect(x, y, size, size, 2);
      Object.assign(pen, { strokeStyle: color(tone), lineWidth: 1.5 });
      pen.stroke();
      Object.assign(pen, { fillStyle: color(tone), font: font(600, small ? 12 : 13) });
      pen.fillText(label, x + 2, y - 25);
      Object.assign(pen, { fillStyle: color("--soft"), font: font(400, small ? 11 : 13), textAlign: "right" });
      if (size > 86) pen.fillText(split.sizes[name], x + size - 2, y - 25);
      Object.assign(pen, { fillStyle: color("--ink"), font: font(600, small ? 15 : 18), textAlign: "left" });
      pen.fillText(percent(split.right[name][k][i]), x + 2, y - 7);
    });

    // A point with a wrong answer is hollow and larger.
    const radius = Math.min(count > 500 ? 1.8 : 3.2, size / 45), [low, none, high] = TONES.map((tone) => `rgb(${tone})`);
    const inside = (value) => Math.min(Math.max((value + REACH) / (2 * REACH), 0.01), 0.99);
    for (let n = 0; n < count; n++) {
      const [a, b] = points.x[n], [x0, y0] = places.square(this.before?.[n] ?? this.member[n]), [x1, y1] = places.square(this.member[n]);
      const x = x0 + (x1 - x0) * part + inside(a) * size, y = y0 + (y1 - y0) * part + (1 - inside(b)) * size;
      const good = (hits[n >> 3] >> (7 - (n & 7))) & 1, own = points.y[n] ? high : low;
      pen.beginPath();
      pen.arc(x, y, good ? radius : radius * 1.35, 0, 7);
      Object.assign(pen, { fillStyle: good ? own : none, strokeStyle: good ? none : color("--ink"), lineWidth: good ? 0.8 : 1.4 });
      pen.fill();
      pen.stroke();
      if (good) continue;
      pen.beginPath();
      pen.arc(x, y, radius * 0.6, 0, 7);
      pen.fillStyle = own;
      pen.fill();
    }

    if (places.rich) {
      const mine = places.share(split.right.world[k][i]), first = places.row(0) - 14, last = places.row(3) + 8;
      Object.assign(pen, { fillStyle: color("--soft"), font: font(400, small ? 11 : 12), textAlign: "left" });
      pen.fillText(split.vary === "split" ? "Accuracy over 16 splits" : "Accuracy over 16 initializations", places.from, first - 4);
      pen.textAlign = "right";
      pen.fillText("100 %", places.from + places.wide, last + 11);
      pen.textAlign = "left";
      pen.fillText("50 %", places.from, last + 11);
      // What the test of this network is meant to tell
      Object.assign(pen, { strokeStyle: color("--soft"), lineWidth: 1 });
      pen.setLineDash([2, 4]);
      pen.beginPath();
      pen.moveTo(mine, first);
      pen.lineTo(mine, last);
      pen.stroke();
      pen.setLineDash([]);
      PARTS.forEach(({ label, color: tone }, p) => {
        const y = places.row(p);
        Object.assign(pen, { fillStyle: color(tone), font: font(p === 3 ? 400 : 600, small ? 11 : 13), textAlign: "right" });
        pen.fillText(label, places.from - 12, y + 4);
        pen.fillStyle = color("--grid");
        pen.fillRect(places.from, y - 0.5, places.wide, 1);
        for (const one of [...Array(networks).keys()].filter((one) => one !== i).concat(i)) {
          const [x, middle] = this.#dot(places, p, one);
          pen.beginPath();
          pen.arc(x, middle, one === i ? (small ? 4.5 : 5.5) : small ? 2.6 : 3.4, 0, 7);
          pen.globalAlpha = one === i ? 1 : 0.55;
          pen.fillStyle = color(tone);
          pen.fill();
          pen.globalAlpha = 1;
          if (one !== i) continue;
          Object.assign(pen, { strokeStyle: p === 3 ? color("--panel") : "#fff", lineWidth: 2 });
          pen.stroke();
        }
      });
    }
    if (way < 1) this.next = requestAnimationFrame(() => this.draw());
    this.ondrawn?.();
  }

  /** The seed of the network whose dot is nearest to a place of the canvas, or undefined far from all. */
  seedAt(left, top) {
    if (!this.split) return undefined;
    const places = this.#places();
    if (!places.rich) return undefined;
    let nearest = 14, seed;
    PARTS.forEach((_, p) => this.split.seeds.forEach((one, i) => {
      const [x, y] = this.#dot(places, p, i), far = Math.hypot(x - left, y - top);
      if (far < nearest) [nearest, seed] = [far, one];
    }));
    return seed;
  }
}

/** What the scores come to, in a sentence or two. */
export function meaning(split, i, k) {
  const { right, best, sizes, vary, seeds, loss } = split, score = (name, one) => right[name][best[one]][one];
  // The number and its sign stay in one line.
  const share = (value) => `${(100 * value).toFixed(0)}\u00a0%`;
  if (vary === "start") {
    const first = winner(split);
    return `The validation set selects initialization ${seeds[first]} with ${share(score("validation", first))}. This value is biased because it was used for the selection: the test accuracy is ${share(score("test", first))}, and on 2,000 new points it is ${share(score("world", first))}.`;
  }
  const tests = seeds.map((_, one) => score("test", one)), low = Math.min(...tests), high = Math.max(...tests);
  const late = k > best[i] && loss.validation[k][i] > 1.2 * loss.validation[best[i]][i] ? `The validation loss was lowest at epoch ${split.epochs[best[i]]} (early stopping). ` : "";
  return `${late}The same training with 16 different splits: the test accuracy ranges from ${share(low)} to ${share(high)}. With ${sizes.test} test points, one point is ${(100 / sizes.test).toFixed(1)}\u00a0%.`;
}
