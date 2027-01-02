// How a picture of the introduction is held: turned, brought nearer and moved, with the mouse, two fingers or the keys.
// From the front it is the flat picture of a paper. Turned, the third number of every place shows as its height.
import { element } from "../core/format.js";
import { calm } from "../core/page.js";

const NEAREST = 1 / 14, FURTHEST = 1.5;
const LIFTED = 0.95; // how far a flat picture leans back as soon as somebody takes hold of it
const STEEPEST = 1.42, LOWEST = -0.25;
const ROOM = { z: 0.42, y: 0.3 }; // how much smaller a turned picture is, so that its corners stay inside
const PACE = 75; // ms in which two thirds of a movement are done
const HOME = { turn: 0, tilt: 0, far: 1, x: 0, y: 0, z: 0 };
const clamp = (v, low, high) => Math.min(Math.max(v, low), high);
const { sin, cos } = Math;

/** The directions to the right, up and towards the viewer. `up` says which axis of the picture stands upright when it is turned. */
function directions(up, { turn: t, tilt: p }) {
  if (up === "z") return [[cos(t), -sin(t), 0], [sin(t) * cos(p), cos(t) * cos(p), sin(p)], [-sin(t) * sin(p), -cos(t) * sin(p), cos(p)]];
  return [[cos(t), 0, sin(t)], [sin(t) * sin(p), cos(p), -cos(t) * sin(p)], [-sin(t) * cos(p), sin(p), cos(t) * cos(p)]];
}
const along = ([a, b, c], x, y, z) => a * x + b * y + c * z;
/** How much of the third axis is seen: 0 from the front, 1 from the side. */
const liftOf = (ways) => Math.sqrt(Math.max(1 - ways[2][2] ** 2, 0));
const sizeOf = (state, ways, up) => (1 - (ROOM[up] ?? 0) * liftOf(ways)) / state.far;

export class View {
  /**
   * up: "z" for a picture that lies on a table, "y" for one that stands, and null for one that can only be moved and brought nearer
   * height: says what the third axis stands for
   * does, taps: what else can be done to it, with the mouse and with a finger. Then two clicks are two, and no way back
   */
  constructor(host, { up = "z", height = "", does = "", taps = does }, onmove) {
    Object.assign(this, { host, up, onmove, height, now: { ...HOME }, goal: { ...HOME }, touched: false });
    this.ways = directions(up, this.now);
    this.back = element("button", { type: "button", class: "back", "aria-label": "Front view", hidden: true, onclick: () => this.home() }, "Front view");
    const fingers = matchMedia("(hover: none)").matches, turns = up ? "turn" : "move";
    this.busy = !!does;
    this.does = fingers ? taps : does;
    this.rest = fingers ? `Two fingers ${turns}${does ? "" : " and zoom"}` : `Drag ${/^Drag/.test(does) ? "elsewhere " : ""}to ${turns}, scroll to zoom`;
    this.undo = element("button", { type: "button", class: "back", hidden: true }, "Reset");
    this.hint = element("span", {}, this.how);
    this.middle = null; // of the picture, if it is not that of its frame
    this.bar = element("div", { class: "hold", role: "group", "aria-label": "View of the picture" },
      element("button", { type: "button", "aria-label": "Zoom out", onclick: () => this.closer(1 / 1.5) }, "−"), element("button", { type: "button", "aria-label": "Zoom in", onclick: () => this.closer(1.5) }, "+"), this.undo, this.back, this.hint);
    host.after(this.bar);
    host.dataset.live = "";
    this.#listen();
  }

  get how() { return [this.does, this.rest].filter(Boolean).join(". "); }
  /** Says what can be done now. */
  offer(does, taps = does) {
    const fingers = matchMedia("(hover: none)").matches;
    this.does = fingers ? taps : does;
    if (!fingers) this.rest = `Drag ${/^Drag/.test(does) ? "elsewhere " : ""}to ${this.up ? "turn" : "move"}, scroll to zoom`;
    this.#say();
  }
  /** A key that takes back what somebody has changed. */
  changed(takeBack) { this.undo.hidden = false; this.undo.onclick = () => { this.undo.hidden = true; takeBack(); }; }

  get flat() { return !this.now.turn && !this.now.tilt; }
  get lift() { return liftOf(this.ways); }
  get size() { return sizeOf(this.now, this.ways, this.up); }
  /** How much larger dots and lines are. They grow less than the picture, so that one sees more from near. */
  get bold() { return Math.max(this.size, 0.6) ** 0.3; }

  /** Where a place of the picture is seen, in pixels from its middle to the right and up, and how near it is. */
  see(x, y, z = 0) {
    const { now, ways, size } = this, a = x - now.x, b = y - now.y, c = z - now.z;
    return [along(ways[0], a, b, c) * size, along(ways[1], a, b, c) * size, along(ways[2], a, b, c)];
  }

  // ---- Moving

  turn(right, down) {
    if (!this.up) return this.move(right, down);
    const { goal } = this, lying = this.up === "z", fresh = !goal.turn && !goal.tilt;
    // Seen from straight above, nothing stands out. So it leans back first.
    if (lying && fresh) goal.tilt = LIFTED;
    goal.turn += right * 0.0065;
    goal.tilt = clamp(goal.tilt + (lying ? -down : down) * 0.0055, lying ? 0 : LOWEST, STEEPEST);
    this.#go();
  }
  /** Turns it on the spot, as with two fingers on a map. */
  twist(angle) { if (this.up === "z" && this.goal.tilt) { this.goal.turn -= angle; this.#go(); } }
  move(right, down) {
    const ways = directions(this.up, this.goal), size = sizeOf(this.goal, ways, this.up);
    this.#shift(ways, -right / size, down / size);
    this.#go();
  }
  /** So many times nearer, while the place under the pointer stays where it is. */
  closer(factor, [right, down] = [0, 0]) {
    const { goal } = this, ways = directions(this.up, goal), before = sizeOf(goal, ways, this.up);
    goal.far = clamp(goal.far / factor, NEAREST, FURTHEST);
    const gone = 1 / before - 1 / sizeOf(goal, ways, this.up);
    this.#shift(ways, right * gone, -down * gone);
    // From far away all of it comes back into the middle.
    if (goal.far >= 1 && factor < 1) for (const axis of ["x", "y", "z"]) goal[axis] *= 0.5;
    this.#go();
  }
  home() {
    // The short way round
    this.now.turn -= 2 * Math.PI * Math.round(this.now.turn / (2 * Math.PI));
    Object.assign(this.goal, HOME);
    this.#go();
    this.touched = false;
  }
  /** Nearly from the front is from the front. */
  settle() {
    const { goal } = this;
    if (this.up === "z" ? goal.tilt < 0.07 : Math.abs(goal.tilt) < 0.04 && Math.abs(goal.turn) < 0.04) { goal.turn = goal.tilt = 0; this.#go(); }
  }

  #shift([right, up], x, y) {
    const { clientWidth: wide, clientHeight: high } = this.host, { goal } = this, most = { x: wide / 2, y: high / 2, z: Math.min(wide, high) / 2 };
    ["x", "y", "z"].forEach((axis, k) => { goal[axis] = clamp(goal[axis] + right[k] * x + up[k] * y, -most[axis], most[axis]); });
  }
  /** Says what the heights stand for. */
  tell(height) { this.height = height; this.#say(); }
  #say() { const { goal } = this; this.hint.textContent = this.height && (goal.turn || goal.tilt) ? this.height : this.how; }

  #go() {
    const { goal } = this;
    this.touched = true;
    const moved = Object.entries(HOME).some(([name, value]) => Math.abs(goal[name] - value) > 1e-3);
    this.back.hidden = !moved;
    this.#say();
    this.before = performance.now();
    this.waiting ??= requestAnimationFrame((ms) => this.#step(ms));
  }
  #step(ms) {
    const { now, goal } = this, left = calm() ? 0 : Math.exp(-clamp(ms - this.before, 4, 60) / PACE);
    this.before = ms;
    let going = false;
    for (const name in goal) {
      const off = (now[name] - goal[name]) * left, small = { far: 1e-4 * goal.far, turn: 2e-4, tilt: 2e-4 }[name] ?? 0.02;
      now[name] = Math.abs(off) < small ? goal[name] : goal[name] + off;
      going ||= now[name] !== goal[name];
    }
    this.ways = directions(this.up, now);
    this.waiting = going ? requestAnimationFrame((next) => this.#step(next)) : undefined;
    this.onmove();
  }

  // ---- The mouse and the fingers. One finger goes on turning the slides.

  #at({ clientX, clientY }) {
    const { left, top, width, height } = this.host.getBoundingClientRect(), [x, y] = this.middle ?? [width / 2, height / 2];
    return [clientX - left - x, clientY - top - y];
  }
  #listen() {
    const { host } = this;
    let held = null;
    host.addEventListener("pointerdown", (event) => {
      if (event.pointerType === "touch" || held) return;
      event.preventDefault();
      held = { id: event.pointerId, x: event.clientX, y: event.clientY, moves: event.button > 0 || event.shiftKey, far: 0 };
      host.setPointerCapture(event.pointerId);
    });
    host.addEventListener("pointermove", (event) => {
      if (event.pointerId !== held?.id) return;
      const right = event.clientX - held.x, down = event.clientY - held.y;
      // A hand that only clicks trembles a little.
      if (!held.far && Math.hypot(right, down) < 4) return;
      Object.assign(held, { x: event.clientX, y: event.clientY, far: 1 });
      host.dataset.held = "";
      this[held.moves ? "move" : "turn"](right, down);
    });
    for (const kind of ["pointerup", "pointercancel"]) host.addEventListener(kind, (event) => {
      if (event.pointerId !== held?.id) return;
      held = null;
      delete host.dataset.held;
      this.settle();
    });
    host.addEventListener("contextmenu", (event) => event.preventDefault());
    host.addEventListener("dblclick", () => { if (!this.busy) this.home(); });

    let pair = null;
    const read = ([a, b]) => ({ x: (a.clientX + b.clientX) / 2, y: (a.clientY + b.clientY) / 2, wide: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY), angle: Math.atan2(b.clientY - a.clientY, b.clientX - a.clientX) });
    const touch = (event) => {
      if (event.targetTouches.length !== 2) {
        if (pair) this.settle();
        pair = null;
        return;
      }
      if (event.cancelable) event.preventDefault();
      const found = read(event.targetTouches);
      if (pair && event.type === "touchmove") {
        const way = found.angle - pair.angle;
        this.closer(found.wide / Math.max(pair.wide, 1), this.#at({ clientX: found.x, clientY: found.y }));
        this.turn(found.x - pair.x, found.y - pair.y);
        this.twist(Math.atan2(sin(way), cos(way)));
      }
      pair = found;
    };
    for (const kind of ["touchstart", "touchmove", "touchend", "touchcancel"]) host.addEventListener(kind, touch, { passive: false });
  }
  wheel(event) {
    const far = event.deltaY * (event.deltaMode === 1 ? 24 : 1) * (event.ctrlKey ? 0.012 : 0.0022);
    this.closer(Math.exp(-clamp(far, -0.6, 0.6)), this.#at(event));
  }
}
