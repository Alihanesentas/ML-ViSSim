// Whoever comes near a step sees its two numbers over it, as the matrix they are. The nearer, the clearer, and never
// quite solid, so that the paths below stay in sight. A click on the step shows the same with its cost, see note.js.
import { element, short } from "../core/format.js";

const MOST = 6; // so many at once
const FULL = 0.78; // how much of it is there from close up
const [BEGINS, THERE] = [0.66, 0.42]; // how far the viewer is, in parts of the usual distance
const [EDGE, INSIDE] = [75, 18]; // how far the pointer is, in pixels
const ABOVE = 13, AIR = 5; // pixels to the step, and to each other

const between = (from, to, at) => { const part = Math.min(Math.max((at - from) / (to - from), 0), 1); return part * part * (3 - 2 * part); };

export class Near {
  constructor(host) {
    this.host = element("div", { class: "near-steps", "aria-hidden": "true" });
    host.append(this.host);
    this.drawn = new Map();
  }

  /**
   * steps: those on the screen, { key, run, k, color, at, far, first }: far as BEGINS, first for the one a ball stands at,
   * open for one whose numbers stand beside it already
   * pointer: where the mouse is, or null. covers: boxes nothing may lie on
   */
  show(steps, pointer, { width, height, covers }) {
    const away = ([x, y], [toX, toY]) => Math.hypot(x - toX, y - toY), middle = pointer ?? [width / 2, height / 2];
    const seen = steps.map((step) => ({ ...step, off: away(step.at, middle), clear: between(BEGINS, THERE, step.far) }));
    // The pointer speaks of one step only, or a dense path would be buried.
    const nearest = pointer && seen.reduce((best, step) => (!best || step.off < best.off ? step : best), null);
    if (nearest) nearest.clear = Math.max(nearest.clear, between(EDGE, INSIDE, nearest.off));
    const taken = [...covers], kept = new Set();
    for (const step of seen.filter(({ clear, open }) => clear > 0.02 && !open).sort((a, b) => (b === nearest) - (a === nearest) || b.first - a.first || a.off - b.off)) {
      if (kept.size === MOST) break;
      const one = this.drawn.get(step.key) ?? this.#draw(step), left = step.at[0] - one.wide / 2, top = step.at[1] - ABOVE - one.high;
      const box = { left, right: left + one.wide, top, bottom: top + one.high };
      if (left < 2 || top < 2 || box.right > width - 2 || taken.some((other) => box.left < other.right + AIR && box.right > other.left - AIR && box.top < other.bottom + AIR && box.bottom > other.top - AIR)) continue;
      taken.push(box);
      kept.add(step.key);
      one.root.style.transform = `translate(${left.toFixed(1)}px,${top.toFixed(1)}px)`;
      one.root.style.opacity = (FULL * step.clear).toFixed(3);
    }
    for (const [key, { root }] of this.drawn) {
      if (kept.has(key)) continue;
      root.remove();
      this.drawn.delete(key);
    }
  }

  /** Other walks have other numbers. */
  forget() {
    for (const { root } of this.drawn.values()) root.remove();
    this.drawn.clear();
  }

  #draw({ key, run, k, color }) {
    const root = element("p", { class: "step-words near-step", style: `--run:var(${color})` }, element("span", {}, `step ${k}`), element("b", {}, ...[run.w0[k], run.w1[k]].map((value) => element("span", {}, short(value, 3)))));
    this.host.append(root);
    const one = { root, wide: root.offsetWidth, high: root.offsetHeight };
    this.drawn.set(key, one);
    return one;
  }
}
