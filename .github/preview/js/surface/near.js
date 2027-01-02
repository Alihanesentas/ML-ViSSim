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
  show(step, { width, height, zoom, covers }) {
    if (!step) {
      this.shown?.root.remove();
      this.shown = null;
      return;
    }
    if (!this.shown) {
      const label = element("span", {}), values = [0, 1].map(() => element("span", {}));
      const root = element("p", { class: "step-words near-step", "aria-hidden": "true" },
        label, element("b", {}, ...values));
      this.host.append(root);
      this.shown = { root, label, values };
    }
    const panel = this.shown, { root } = panel, { run, k, at: [x, y] } = step;
    if (panel.run !== run || panel.k !== k) {
      panel.run = run;
      panel.k = k;
      root.style.setProperty("--run", `var(${run.color})`);
      panel.label.textContent = `step ${k}`;
      panel.values[0].textContent = short(run.w0[k], 4);
      panel.values[1].textContent = short(run.w1[k], 4);
      root.hidden = false;
      panel.wide = root.offsetWidth;
      panel.high = root.offsetHeight;
    }
    const scale = 1 + Math.min(0.35, Math.max(0, zoom - 1) * 0.18);
    const w = panel.wide * scale, h = panel.high * scale;
    const left = Math.max(2, Math.min(x - w / 2, width - w - 2));
    const top = Math.max(2, Math.min(y - h / 2, height - h - 2));
    const spots = [[left, y - h - AWAY], [left, y + AWAY], [x + AWAY, top], [x - w - AWAY, top]];
    const spot = spots.find(([a,b]) => a >= 2 && b >= 2 && a+w <= width-2 && b+h <= height-2 &&
      !covers.some(box => a < box.right+AIR && a+w > box.left-AIR && b < box.bottom+AIR && b+h > box.top-AIR));
    root.hidden = !spot;
    if (!spot) return;
    const part = step.strength ?? Math.min(Math.max((NEAR - step.far) / (NEAR - ON), 0), 1);
    root.style.opacity = (FULL * part * part * (3 - 2 * part)).toFixed(3);
    root.style.transform = `translate(${spot[0].toFixed(1)}px,${spot[1].toFixed(1)}px) scale(${scale})`;
  }
}
