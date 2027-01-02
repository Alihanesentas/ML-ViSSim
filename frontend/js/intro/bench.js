// What stands below the words of a slide that calculates while somebody works with it: its sliders, the way back, the calculation of this
// moment and a small chart. The slide says what is in them. All of it shows the same moment as the picture.
import { drawing, element, short } from "../core/format.js";
import { plot } from "../core/plot.js";
import { scale, slider } from "../core/slider.js";
import { cssLight } from "../core/spectrum.js";
import { onTheme } from "../core/theme.js";

const VALUES = 41; // of a slider, for its colours
const PATIENCE = 6; // ms of calculating at once. Then the picture has its turn.
const SETTLED = 300; // ms without another change until it counts as one
const WIDE = 50; // from this ratio on the colours follow the powers of ten, as in the bar of the player
const NARROW = matchMedia("(max-width: 760px), (max-width: 1000px) and (orientation: portrait), (max-height: 480px) and (orientation: landscape)");
const idle = () => new Promise((go) => (globalThis.requestIdleCallback ? requestIdleCallback(go, { timeout: 120 }) : setTimeout(go, 24)));

/** Single letters lean, and the names of functions stand upright. */
const leaning = (text) => text.split(/(?<!\p{L})(\p{L})(?!\p{L})/u).map((part, k) => (k % 2 ? element("i", {}, part) : part));
/** A formula as it is printed. The fonts have no small letters that stand low, so these are written as what they are. */
const LOW = { ᵢ: "i", ⱼ: "j" };
const printed = (text) => text.split(/([ᵢⱼ]+)/).flatMap((part, k) => (k % 2 ? element("sub", {}, element("i", {}, [...part].map((one) => LOW[one]).join(""))) : leaning(part)));

/** A depth from 0 (red, the worst) to 1 (violet) for every outcome, and null where the run diverges. */
function depthsOf(found) {
  const all = found.filter(Number.isFinite), high = Math.max(...all), least = Math.min(...all), above = Math.max(Math.min(...all.filter((v) => v > 0)), high * 1e-6), powers = least >= 0 && high / above > WIDE;
  const low = powers ? above : least, f = powers ? (v) => Math.log(Math.max(v, low)) : (v) => v, room = f(high) - f(low) || 1;
  return found.map((v) => (Number.isFinite(v) ? 1 - (f(v) - f(low)) / room : null));
}

export class Bench {
  /**
   * words: the panel of the slide. show: the slide itself. chip(value?): reads or sets the chosen chip. bar: the keys above its picture
   * renew(): everything has to be drawn again. goTo(part): somebody points at another moment
   */
  constructor(words, show, { chip, bar, renew, goTo }) {
    Object.assign(this, { show, chip, renewAll: renew, goTo, part: 0, past: [], future: [], asked: 0, sliders: new Map() });
    this.knobs = element("div", { class: "knobs" });
    this.undo = element("button", { type: "button", title: "Undo (Ctrl+Z)", disabled: true, onclick: () => this.back() }, "Undo");
    this.over = element("button", { type: "button", disabled: true, onclick: () => this.again() }, "Start over");
    this.sum = element("div", { class: "sum", role: "group", "aria-label": "The calculation of this moment" });
    this.trace = drawing("svg", { id: `trace-${words.parentElement.dataset.show}`, role: "img" });
    this.mark = element("i", { class: "at", "aria-hidden": "true" });
    this.chart = element("div", { class: "trace", hidden: true }, this.trace, this.mark);
    this.root = element("div", { class: "bench" }, this.knobs, this.sum, this.chart);
    words.append(this.root);
    if (show.state) {
      // Beside the other keys of the picture, and on a phone, where these have no room, below the sliders.
      const past = element("div", { class: "past", role: "group", "aria-label": "Changes" }, this.undo, this.over), put = () => { if (bar && !NARROW.matches) bar.lastElementChild.before(past); else this.knobs.after(past); };
      NARROW.addEventListener("change", put);
      put();
    }
    this.kept = this.first = this.#now();
    this.#listen();
    this.#build();
    onTheme(() => { this.#paint(); });
    new ResizeObserver(() => this.#draw()).observe(this.chart);
  }

  // ---- What was changed, and the way back

  #now() { return this.show.state ? JSON.stringify({ chip: this.chip(), state: this.show.state() }) : ""; }
  /** A change is over: from here one can go back to what was before it. */
  settle() {
    clearTimeout(this.waits);
    const now = this.#now();
    if (now === this.kept) return;
    this.past.push(this.kept);
    this.future = [];
    this.kept = now;
    this.#buttons();
  }
  #soon() { clearTimeout(this.waits); this.waits = setTimeout(() => this.settle(), SETTLED); }
  #go(to) {
    const { chip, state } = JSON.parse(to);
    this.kept = to;
    if (chip !== this.chip()) { this.chip(chip); this.show.choose?.(chip); }
    this.show.restore(state);
    this.#build();
    this.#buttons();
    this.renewAll();
  }
  back() { this.settle(); if (this.past.length) { this.future.push(this.kept); this.#go(this.past.pop()); } }
  forth() { this.settle(); if (this.future.length) { this.past.push(this.kept); this.#go(this.future.pop()); } }
  again() { this.settle(); if (this.kept !== this.first) { this.past.push(this.kept); this.future = []; this.#go(this.first); } }
  #buttons() { this.undo.disabled = !this.past.length; this.over.disabled = this.kept === this.first; }

  // ---- The sliders. Each has the colours of what would come out with its values.

  #build() {
    this.sliders.clear();
    this.knobs.replaceChildren(...(this.show.knobs ?? []).map((knob) => {
      const row = slider(knob, knob.value, (value, live) => {
        this.show.set(knob.name, value);
        this.renewAll();
        if (live) this.#soon(); else this.settle();
      });
      this.sliders.set(knob.name, { row, knob });
      return row;
    }));
    this.#paint();
  }
  /** Asks what would come out, a little at a time, and never while something newer waits. */
  async colour() {
    const mine = ++this.asked, { show } = this;
    if (!show.effect) return;
    await new Promise((go) => setTimeout(go, 160));
    let begun = performance.now();
    for (const [name, one] of this.sliders) {
      const { value } = scale(one.knob), found = [];
      for (let k = 0; k < VALUES; k++) {
        if (performance.now() - begun > PATIENCE) { await idle(); begun = performance.now(); }
        if (mine !== this.asked) return;
        const outcome = show.effect(name, value(k / (VALUES - 1)));
        if (outcome === undefined || outcome === null) break;
        found.push(outcome);
      }
      one.found = found.length === VALUES && found.some(Number.isFinite) ? found : null;
      this.#paint();
    }
  }
  #paint() {
    for (const { row, found } of this.sliders.values()) {
      const range = row.querySelector("[type=range]");
      range.toggleAttribute("data-known", !!found);
      range.title = found ? `Colour: ${this.show.effects ?? "the outcome"} for every value. Red is the highest, violet the lowest${found.every(Number.isFinite) ? "" : ", and a gap where it diverges"}.` : "";
      if (found) range.style.setProperty("--effect", `linear-gradient(90deg, ${depthsOf(found).map((depth) => (depth === null ? "transparent" : cssLight(depth))).join(", ")})`);
    }
  }

  // ---- The calculation

  /** The moment that the picture shows. */
  at(part) {
    this.part = part;
    this.#tell();
    this.#cursor();
  }
  #tell() {
    const lines = this.show.sum?.(this.part) ?? [];
    this.sum.hidden = !lines.length;
    // The lines stay while only their numbers change, so nothing jumps under the pointer.
    const shape = lines.map(({ key, text, numbers }) => `${key}|${text}|${numbers !== undefined}`).join("\n");
    if (shape !== this.shape) {
      this.shape = shape;
      this.sum.replaceChildren(...lines.map(({ key, text, numbers, words }) => element("button", { type: "button", "data-key": key, class: "line" },
        element("span", { class: words ? "said" : "of" }, ...(words ? [text] : printed(text))), element("b"), ...(numbers === undefined ? [] : [element("small")]))));
    }
    lines.forEach(({ numbers, value }, k) => {
      const [, out, small] = this.sum.children[k].children, says = typeof value === "number" ? short(value, 4) : value ?? "";
      if (out.textContent !== says) out.textContent = says;
      if (small && small.textContent !== numbers) small.textContent = numbers;
    });
  }

  // ---- The chart

  #draw() {
    const spec = this.show.chart?.(this.part);
    this.chart.hidden = !spec;
    if (!spec || !this.chart.clientHeight) return;
    const { title, lines, log } = spec, fits = (v) => Number.isFinite(v) && (!log || v > 0);
    this.last = Math.max(...lines.map(({ values }) => values.length)) - 1;
    this.trace.setAttribute("aria-label", `${title} after every step`);
    plot(this.trace, {
      x: { title: spec.across ?? "Step", range: [0, Math.max(this.last, 1)] }, y: { title, log }, legend: lines.filter(({ before }) => !before).length > 1,
      lines: lines.map(({ name, color, values, before }) => ({ name, color: color.startsWith("--") ? `var(${color})` : color, points: Array.from(values, (v, k) => [k, v]).filter(([, v]) => fits(v)), faded: before ? 0.45 : false, dashed: !!before })),
    });
    this.#cursor();
  }
  #frame() { const box = this.trace.querySelector(".frame rect"); return box ? [Number(box.getAttribute("x")), Number(box.getAttribute("width"))] : null; }
  #stepAt(part) { return this.show.stepOf?.(part) ?? part * Math.max(this.last, 1); }
  #cursor() {
    const frame = this.chart.hidden ? null : this.#frame();
    this.mark.hidden = !frame;
    if (frame) this.mark.style.translate = `${frame[0] + (frame[1] * Math.min(this.#stepAt(this.part) / Math.max(this.last, 1), 1))}px 0`;
  }

  /** The run is another one. */
  renew({ sliders = false } = {}) {
    const now = this.show.knobs ?? [];
    // Another chip has other sliders, and a run that was moved by hand other values.
    if (sliders || now.length !== this.sliders.size || now.some(({ name, value, low, high }) => { const one = this.sliders.get(name); return !one || one.knob.low !== low || one.knob.high !== high || (Number(one.row.querySelector("[type=number]").value) !== value && !one.row.contains(document.activeElement)); })) this.#build();
    this.#draw();
    this.colour();
  }

  #listen() {
    let lit = null;
    const light = (key) => { if (key !== lit) { lit = key; this.show.lit?.(key); } }, keyAt = ({ target }) => target.closest?.(".line")?.dataset.key ?? null;
    this.sum.addEventListener("pointerover", (event) => light(keyAt(event)));
    this.sum.addEventListener("pointerleave", () => light(null));
    this.sum.addEventListener("focusin", (event) => light(keyAt(event)));
    this.sum.addEventListener("focusout", () => light(null));
    let held = false;
    const go = (event) => {
      const frame = this.#frame();
      if (!frame) return;
      const step = Math.round(Math.min(Math.max((event.clientX - this.trace.getBoundingClientRect().left - frame[0]) / frame[1], 0), 1) * this.last);
      this.goTo(this.show.partOf?.(step) ?? step / Math.max(this.last, 1));
    };
    this.chart.addEventListener("pointerdown", (event) => { if (event.button || event.target.closest("button, a, [role=button]")) return; held = true; this.chart.setPointerCapture(event.pointerId); go(event); });
    this.chart.addEventListener("pointermove", (event) => { if (held) go(event); });
    for (const kind of ["pointerup", "pointercancel"]) this.chart.addEventListener(kind, () => { held = false; });
  }
}
