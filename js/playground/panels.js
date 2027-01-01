// The panels around the desk of the lab. Each is open, a thin strip, or away, and as wide as somebody pulls it.
import { drawing, element } from "../core/format.js";
import { phone } from "../screens/phone.js";

const NAMES = ["left", "right", "bottom"], KEYS = { left: "1", bottom: "2", right: "3" };
const USUAL = { left: { open: true, size: 288 }, right: { open: false, size: 292 }, bottom: { open: false, size: 210 } }, ENDS = { left: [240, 460], right: [220, 560], bottom: [110, 520] };
/** Below this width the desk needs the room more than the panels. */
const TIGHT = 1100, STEP = 24;
const WORDS = { left: "settings", right: "shelf", bottom: "log" };
/** What the panels are called at the foot of a phone, with their picture. */
const FOOT = { left: ["Settings", "M4 7h9M17 7h3M4 17h3M11 17h9M15 4.5v5M9 14.5v5"], right: ["Screens", "M4 5h16v14H4zM12 9v6M9 12h6"], bottom: ["Log", "M5 7h14M5 12h14M5 17h9"] };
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
    if (phone.matches) this.#shut();
    this.away = false;
    this.feet = {};
    phone.addEventListener("change", () => { if (phone.matches) this.#shut(); this.#lay(); });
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
  set(name, open) { this.away = false; if (phone.matches) this.#shut(); this.state[name].open = open; this.#keep(); }
  /** One of them alone, or none. */
  show(name) { this.#shut(); if (this.state[name]) this.state[name].open = true; this.#lay(); }
  #shut() { for (const name of NAMES) this.state[name].open = false; }

  /** On a phone every panel is a sheet that comes from below, one at a time. The buttons for them stand at the foot, and whoever pulls a sheet down closes it. sheets: { name: [the sheet, the part of it that is pulled] } */
  foot(sheets) {
    const close = () => { const name = NAMES.find((one) => this.open(one)); if (name) this.set(name, false); };
    this.main.append(element("div", { id: "behind", onclick: close }));
    addEventListener("keydown", (event) => { if (event.key === "Escape" && phone.matches && !event.defaultPrevented) close(); });
    for (const [name, [sheet, head]] of Object.entries(sheets)) {
      const grip = element("div", { class: "grip", "aria-hidden": "true" });
      sheet.prepend(grip);
      for (const part of [grip, head]) part.addEventListener("pointerdown", (event) => { if (phone.matches && event.isPrimary) pulled(event, sheet, () => this.set(name, false)); });
      drawn(sheet, [grip, head], () => this.set(name, false));
    }
    return element("div", { id: "foot", role: "group", "aria-label": "Panels" }, ...NAMES.map((name) => this.feet[name] = element("button", { type: "button", title: FOOT[name][0], onclick: () => this.set(name, !this.open(name)) }, icon(FOOT[name][1]), element("span", {}, FOOT[name][0]))));
  }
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
    button.replaceChildren(icon(phone.matches ? ARROWS.bottom : open ? ARROWS[name] : BACK[name]));
  }

  #keep() {
    // What is open on a phone is open for a moment only.
    if (!phone.matches) try { localStorage.setItem("lab-panels", JSON.stringify(this.state)); } catch { /* Not every browser keeps things. */ }
    this.#lay();
  }

  #lay() {
    for (const name of NAMES) {
      const { open, size } = this.state[name];
      document.body.dataset[name] = this.away ? "away" : open ? "open" : "strip";
      this.main.style.setProperty(`--${name}`, `${size}px`);
      for (const button of this.folds[name]) this.#name(button, name);
      this.feet[name]?.setAttribute("aria-expanded", String(this.open(name)));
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

/** A sheet follows the finger down. Far enough, or fast enough, it goes, and otherwise it comes back. */
function following(sheet, { clientY: from, begin }, close) {
  let by = 0;
  return {
    move(y) { by = Math.max(y - from, 0); if (by > 6) { sheet.style.transition = "none"; sheet.style.transform = `translateY(${by}px)`; } },
    /** Whether it has been moved at all. */
    end(at) { sheet.style.transition = sheet.style.transform = ""; if (by > 90 || (by > 30 && by / (at - begin) > 0.6)) close(); return by > 6; },
  };
}

/** The rest of a sheet follows as well, if what is under the finger is at its beginning and has nothing to scroll back. */
function drawn(sheet, parts, close) {
  let from = null, going = null;
  const atTop = (node) => { for (let one = node; one; one = one === sheet ? null : one.parentElement) if (one.scrollTop > 0) return false; return true; };
  sheet.addEventListener("touchstart", (event) => {
    const { target, touches: [{ clientX, clientY }], timeStamp } = event;
    going = null;
    from = phone.matches && event.touches.length === 1 && !parts.some((part) => part.contains(target)) && !target.closest("input, textarea, .editor") && atTop(target) ? { clientX, clientY, begin: timeStamp } : null;
  }, { passive: true });
  sheet.addEventListener("touchmove", (event) => {
    if (!from) return;
    const { touches: [{ clientX, clientY }] } = event, down = clientY - from.clientY;
    if (!going) {
      if (!event.cancelable || down <= Math.abs(clientX - from.clientX)) return void (from = null);
      going = following(sheet, from, close);
    }
    event.preventDefault();
    going.move(clientY);
  }, { passive: false });
  for (const name of ["touchend", "touchcancel"]) sheet.addEventListener(name, ({ timeStamp }) => { going?.end(timeStamp); going = from = null; });
}

function pulled(event, sheet, close) {
  const follows = following(sheet, { clientY: event.clientY, begin: event.timeStamp }, close), move = (now) => follows.move(now.clientY);
  const end = (now) => {
    removeEventListener("pointermove", move);
    removeEventListener("pointerup", end);
    removeEventListener("pointercancel", end);
    if (!follows.end(now.timeStamp)) return;
    // The button under the finger is not pressed by that.
    const none = (click) => { click.stopPropagation(); click.preventDefault(); };
    addEventListener("click", none, true);
    setTimeout(() => removeEventListener("click", none, true), 0);
  };
  addEventListener("pointermove", move);
  addEventListener("pointerup", end);
  addEventListener("pointercancel", end);
}

/** The thin strip that is left of a panel: a button for every part of it. parts: [[name, picture, what it does]] */
export const stripOf = (id, label, panel, parts) => element("nav", { id, class: "rail", "aria-label": label }, panel, ...parts.map(([name, sign, act]) => element("button", { type: "button", "aria-label": name, title: name, onclick: act }, icon(sign))));
