// The panels around the desk of the lab. Each is open, a thin strip, or away, and as wide as somebody pulls it.
import { drawing, element } from "../core/format.js";

const NAMES = ["left", "right", "bottom"], KEYS = { left: "1", bottom: "2", right: "3" };
const USUAL = { left: { open: true, size: 288 }, right: { open: false, size: 292 }, bottom: { open: false, size: 210 } }, ENDS = { left: [240, 460], right: [220, 560], bottom: [110, 520] };
/** Below this width the desk needs the room more than the panels. */
const TIGHT = 1100, STEP = 24;
const WORDS = { left: "settings", right: "shelf", bottom: "log" };
export const icon = (d) => drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d }));
const ARROWS = { left: "m14 6-6 6 6 6", right: "m10 6 6 6-6 6", bottom: "m6 10 6 6 6-6" }, BACK = { left: "m10 6 6 6-6 6", right: "m14 6-6 6 6 6", bottom: "m6 14 6-6 6 6" };

const kept = () => { try { return JSON.parse(localStorage.getItem("lab-panels")) ?? {}; } catch { return {}; } };

export class Panels {
  /** main: the grid they lie in. areas: { left, right, bottom }, the elements whose edge can be pulled */
  constructor(main) {
    this.main = main;
    this.folds = Object.fromEntries(NAMES.map((name) => [name, new Set()]));
    const known = kept(), tight = innerWidth <= TIGHT;
    this.state = Object.fromEntries(NAMES.map((name) => [name, { ...USUAL[name], ...(tight ? { open: false } : {}), ...(Number.isFinite(known[name]?.size) && !(tight && name === "right") ? known[name] : {}) }]));
    this.away = false;
    for (const name of NAMES) main.append(this.#edge(name));
    addEventListener("keydown", (event) => {
      if (event.metaKey || event.ctrlKey || event.altKey || event.target.closest?.("input, textarea, select, .editor, [contenteditable]")) return;
      const name = NAMES.find((one) => KEYS[one] === event.key);
      if (name) this.set(name, this.away || !this.state[name].open); else if (event.key === "0") this.hide(!this.away); else return;
      event.preventDefault();
    });
    this.#lay();
  }

  open(name) { return !this.away && this.state[name].open; }
  set(name, open) { this.away = false; this.state[name].open = open; this.#keep(); }
  /** All of them out of the way, down to the strips. */
  hide(away) { this.away = away; this.#lay(); }

  /** A button that folds a panel or opens it again. */
  fold(name) {
    const button = element("button", { type: "button", class: "fold", onclick: () => this.set(name, !this.open(name)) });
    this.folds[name].add(button);
    this.#name(button, name);
    return button;
  }

  #name(button, name) {
    const open = this.open(name), words = `${open ? "Fold" : "Open"} the ${WORDS[name]}`;
    button.setAttribute("aria-label", words);
    button.setAttribute("aria-expanded", String(open));
    button.title = `${words} (${KEYS[name]})`;
    button.replaceChildren(icon(open ? ARROWS[name] : BACK[name]));
  }

  #keep() {
    try { localStorage.setItem("lab-panels", JSON.stringify(this.state)); } catch { /* Not every browser keeps things. */ }
    this.#lay();
  }

  #lay() {
    for (const name of NAMES) {
      const { open, size } = this.state[name];
      document.body.dataset[name] = this.away ? "away" : open ? "open" : "strip";
      this.main.style.setProperty(`--${name}`, `${size}px`);
      for (const button of this.folds[name]) this.#name(button, name);
    }
    this.onlay?.();
  }

  #edge(name) {
    const across = name !== "bottom", line = element("div", { class: `edge at-${name}`, role: "separator", tabindex: 0, "aria-orientation": across ? "vertical" : "horizontal", "aria-label": `Make the ${WORDS[name]} larger or smaller`, title: "Drag to resize. Double-click to fold" });
    const size = (value) => { const [low, high] = ENDS[name]; this.state[name].size = Math.min(Math.max(value, low), high); this.#lay(); }, by = name === "left" ? 1 : -1;
    line.addEventListener("pointerdown", (event) => {
      if (event.button) return;
      event.preventDefault();
      line.setPointerCapture(event.pointerId);
      const from = across ? event.clientX : event.clientY, before = this.state[name].size;
      document.body.classList.add("carrying");
      const pull = (now) => {
        const wanted = before + by * ((across ? now.clientX : now.clientY) - from);
        // Pulled far beyond its smallest size it folds, and back again it opens.
        const open = wanted > ENDS[name][0] * 0.6;
        if (open !== this.state[name].open) this.state[name].open = open;
        size(open ? wanted : before);
      };
      line.addEventListener("pointermove", pull);
      line.addEventListener("lostpointercapture", () => { line.removeEventListener("pointermove", pull); document.body.classList.remove("carrying"); this.#keep(); }, { once: true });
    });
    line.addEventListener("keydown", (event) => {
      const way = (across ? { ArrowRight: 1, ArrowLeft: -1 } : { ArrowDown: 1, ArrowUp: -1 })[event.key];
      if (!way) return;
      event.preventDefault();
      event.stopPropagation();
      size(this.state[name].size + by * way * STEP);
      this.#keep();
    });
    line.addEventListener("dblclick", () => this.set(name, !this.open(name)));
    return line;
  }
}

/** The thin strip that is left of a panel: a button for every part of it. parts: [[name, picture, what it does]] */
export const stripOf = (id, label, panel, parts) => element("nav", { id, class: "rail", "aria-label": label }, panel, ...parts.map(([name, sign, act]) => element("button", { type: "button", "aria-label": name, title: name, onclick: act }, icon(sign))));
