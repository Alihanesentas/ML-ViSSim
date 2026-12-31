// Where the mouse comes near to a step, its two numbers appear above it, as the matrix they are: the nearer, the
// clearer, and never quite solid, so that the paths below stay in sight. A click on the step shows the same with its cost, see note.js.
import { element, short } from "../core/format.js";

const AWAY = 13, AIR = 4; // pixels to the step, and to what it must not cover
const ON = 12, FULL = 0.8; // pixels: as near as on the step, and how much of the numbers is there then
export const NEAR = 60; // pixels: where they begin to appear

export class Near {
  constructor(host) {
    this.host = host;
    this.shown = null;
  }

  /** step: { i, k, at, far, run }, far in pixels from the mouse, or null for none. covers: boxes the numbers may not lie on. */
  show(step, { width, covers }) {
    if (this.shown && !(step && this.shown.run === step.run && this.shown.k === step.k)) {
      this.shown.root.remove();
      this.shown = null;
    }
    if (!step) return;
    this.shown ??= this.#draw(step);
    const { root, wide, high } = this.shown, part = Math.min(Math.max((NEAR - step.far) / (NEAR - ON), 0), 1), [x, y] = step.at, left = Math.min(Math.max(x - wide / 2, 2), width - wide - 2);
    // Above the step, or below it where there is no room.
    const above = y - AWAY - high, hidden = above < 2 || covers.some((one) => left < one.right + AIR && left + wide > one.left - AIR && above < one.bottom + AIR && above + high > one.top - AIR);
    root.style.opacity = (FULL * part * part * (3 - 2 * part)).toFixed(3);
    root.style.transform = `translate(${left.toFixed(1)}px,${(hidden ? y + AWAY : above).toFixed(1)}px)`;
  }

  #draw({ run, k }) {
    const root = element("p", { class: "step-words near-step", "aria-hidden": "true", style: `--run:var(${run.color})` }, element("span", {}, `step ${k}`), element("b", {}, ...[run.w0[k], run.w1[k]].map((value) => element("span", {}, short(value, 3)))));
    this.host.append(root);
    return { root, run, k, wide: root.offsetWidth, high: root.offsetHeight };
  }
}
