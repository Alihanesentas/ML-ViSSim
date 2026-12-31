// Lays things side by side so that no room is left over. It knows only their ids, not what they are.
//
// A tree says what lies where:
//   { row: [part, ...], sizes }     beside each other
//   { column: [part, ...], sizes }  below each other
//   { tabs: [id, ...], front }      one place, where one of several is seen
// On a phone all of them share one place, and the tree waits for a wider window.
// Nothing is ever moved within the document, because a page in a frame would begin again. Every element only gets its rectangle.
import { drawing, element } from "../core/format.js";
import { phone } from "./phone.js";

const GAP = 2, REACH = 4, STRIP = 30, FINGER = 44, NARROW = 150, LOW = 90;
/** So much of a place counts as its edge, and so many pixels at the border of the desk as the edge of all. */
const EDGE = 0.27, BORDER = 14, STEP = 24;
const kindOf = (node) => (node.row ? "row" : node.column ? "column" : null);
const partsOf = (node) => node[kindOf(node)];
const inside = ({ x, y, width, height }, left, top) => left >= x && left < x + width && top >= y && top < y + height;

export const row = (...parts) => ({ row: parts, sizes: parts.map(() => 1) });
export const column = (...parts) => ({ column: parts, sizes: parts.map(() => 1) });
export const sized = (node, ...sizes) => ({ ...node, sizes });

export class Dock {
  /**
   * elementOf(id): what lies there, titleOf(id): its name on a tab
   * onclose(id): the cross on a tab, onfront(id): somebody has chosen it, changed(): something lies elsewhere, laid(): every element has its rectangle
   */
  constructor(host, { elementOf, titleOf, onclose, onfront, changed, laid = () => {} }) {
    Object.assign(this, { host, elementOf, titleOf, onclose, onfront, changed, laid, tree: null, places: [], full: null });
    this.mark = element("div", { class: "landing", hidden: true });
    this.over = element("div", { class: "seams" });
    host.append(this.over, this.mark);
    this.narrow = phone;
    this.narrow.addEventListener("change", () => this.lay());
    new ResizeObserver(() => this.lay()).observe(host);
  }

  // ---- What lies where

  #leaves(node = this.tree, found = []) { if (node?.tabs) found.push(node); else if (node) for (const part of partsOf(node)) this.#leaves(part, found); return found; }
  /** On a phone: all screens as the tabs of one place. `near` is the one that is seen. */
  #one() {
    const leaves = this.#leaves(), tabs = leaves.flatMap((leaf) => leaf.tabs);
    if (!tabs.includes(this.near)) this.near = leaves[0].tabs[leaves[0].front];
    return { tabs, front: tabs.indexOf(this.near) };
  }
  leafOf(id) { return this.#leaves().find(({ tabs }) => tabs.includes(id)); }
  /** What can be seen, for whoever wants to put something beside it. */
  get fronts() { return this.#leaves().map(({ tabs, front }) => tabs[front]); }

  #above(node, from = this.tree) {
    if (!from || from.tabs) return null;
    const parts = partsOf(from);
    if (parts.includes(node)) return from;
    for (const part of parts) { const found = this.#above(node, part); if (found) return found; }
    return null;
  }

  /** side: "left", "right", "top", "bottom" or "middle" of a leaf, or without a leaf of the whole desk. Without a place it goes where most room is. */
  insert(id, { leaf, side } = {}) {
    const added = { tabs: [id], front: 0 };
    if (!this.tree) this.tree = added;
    else {
      if (!side) [leaf, side] = this.#roomiest();
      if (side === "middle") { leaf.tabs.push(id); leaf.front = leaf.tabs.length - 1; }
      else this.#split(leaf ?? this.tree, added, side);
    }
    this.full = null;
    this.near = id;
  }

  /** Whoever sees one screen at a time adds it where a usual window would have room for it. */
  #roomiest() {
    if (this.narrow.matches) { this.places = []; this.seams = []; this.#walk(this.tree, { x: 0, y: 0, width: 1200, height: 800 }); } else this.lay();
    const [best] = [...this.places].sort((a, b) => b.width * b.height - a.width * a.height);
    if (!best) return [this.#leaves()[0], "right"];
    return [best.leaf, best.width > 1.25 * best.height ? "right" : "bottom"];
  }

  #split(node, added, side) {
    const way = side === "left" || side === "right" ? "row" : "column", first = side === "left" || side === "top", above = this.#above(node);
    if (above && kindOf(above) === way) {
      const at = above[way].indexOf(node), half = above.sizes[at] / 2;
      above[way].splice(first ? at : at + 1, 0, added);
      above.sizes.splice(at, 1, half, half);
      return;
    }
    if (node === this.tree && kindOf(node) === way) {
      node[way][first ? "unshift" : "push"](added);
      node.sizes[first ? "unshift" : "push"](node.sizes.reduce((a, b) => a + b, 0) / node.sizes.length);
      return;
    }
    const made = { [way]: first ? [added, node] : [node, added], sizes: [1, 1] };
    if (above) partsOf(above)[partsOf(above).indexOf(node)] = made; else this.tree = made;
  }

  remove(id) {
    const leaf = this.leafOf(id);
    if (!leaf) return;
    if (this.full === id) this.full = null;
    if (this.near === id) { const { tabs, front } = this.#one(); this.near = tabs[front + 1] ?? tabs[front - 1]; }
    const at = leaf.tabs.indexOf(id);
    leaf.tabs.splice(at, 1);
    if (at < leaf.front || leaf.front === leaf.tabs.length) leaf.front = Math.max(leaf.front - 1, 0);
    if (!leaf.tabs.length) this.#drop(leaf);
  }

  /** What is left of a split with one part takes its place, and rows within rows are one row. */
  #drop(node) {
    const above = this.#above(node);
    if (!above) return void (this.tree = null);
    const parts = partsOf(above), at = parts.indexOf(node);
    parts.splice(at, 1);
    above.sizes.splice(at, 1);
    if (parts.length > 1) return;
    const [left] = parts, higher = this.#above(above);
    if (!higher) return void (this.tree = left);
    const all = partsOf(higher), place = all.indexOf(above);
    if (kindOf(left) && kindOf(left) === kindOf(higher)) {
      const whole = left.sizes.reduce((a, b) => a + b, 0), part = higher.sizes[place];
      all.splice(place, 1, ...partsOf(left));
      higher.sizes.splice(place, 1, ...left.sizes.map((size) => (part * size) / whole));
    } else all[place] = left;
  }

  move(id, target) {
    const from = this.leafOf(id);
    if (from === target.leaf && (from.tabs.length === 1 || target.side === "middle")) return;
    this.remove(id);
    this.insert(id, target);
    this.lay();
    this.changed();
  }

  /** With the keys: to the edge of the neighbour on this side, or of the desk if there is none. */
  shift(id, side) {
    const own = this.leafOf(id), here = this.places.find(({ leaf }) => leaf === own);
    if (!here) return;
    const [x, y] = { left: [here.x - GAP - 2, here.y + 8], right: [here.x + here.width + GAP + 2, here.y + 8], top: [here.x + 8, here.y - GAP - 2], bottom: [here.x + 8, here.y + here.height + GAP + 2] }[side], other = this.places.find((one) => inside(one, x, y));
    this.move(id, other ? { leaf: other.leaf, side } : own.tabs.length > 1 ? { leaf: own, side } : { side });
  }

  bring(id) {
    const leaf = this.leafOf(id);
    if (!leaf) return;
    leaf.front = leaf.tabs.indexOf(id);
    this.near = id;
    this.lay();
    this.changed();
  }

  /** On a phone: the next screen, or with -1 the one before. */
  turn(by) { const { tabs, front } = this.#one(), id = tabs[front + by]; if (id) { this.bring(id); this.onfront(id); } }

  /** Twice the same one makes it small again. Its element knows first, because that can change how much room there is. */
  enlarge(id) {
    this.full = this.full === id ? null : id;
    for (const { tabs } of this.#leaves()) for (const one of tabs) this.elementOf(one)?.classList.toggle("full", this.full === one);
    this.lay();
  }

  // ---- The rectangles

  /** While somebody pulls a line, the lines and the strips stay the same ones and only move. */
  lay(pulled = false) {
    const { host, tree } = this, single = this.narrow.matches, { clientWidth: width, clientHeight: height } = host;
    this.places = [];
    this.seams = [];
    if (tree && width && height) { const whole = { x: 0, y: 0, width, height }; if (single) this.places.push({ leaf: this.#one(), ...whole }); else this.#walk(tree, whole); }
    const seen = new Map();
    for (const place of this.places) {
      const { leaf, x, y } = place, strip = single ? FINGER : leaf.tabs.length > 1 ? STRIP : 0;
      seen.set(leaf.tabs[leaf.front], { x, y: y + strip, width: place.width, height: place.height - strip, tabbed: !!strip });
    }
    if (this.full) { seen.clear(); seen.set(this.full, { x: 0, y: 0, width, height, tabbed: false }); }
    for (const { tabs } of this.#leaves()) for (const id of tabs) {
      const node = this.elementOf(id), rect = seen.get(id);
      if (!node) continue;
      node.hidden = !rect;
      node.classList.toggle("tabbed", !!rect?.tabbed);
      node.classList.toggle("full", this.full === id);
      Object.assign(node.style, rect ? { left: `${rect.x}px`, top: `${rect.y}px`, width: `${rect.width}px`, height: `${rect.height}px` } : { left: "", top: "", width: "", height: "" });
    }
    if (pulled) this.#seat(); else this.#draw(single);
    this.laid();
  }

  #walk(node, { x, y, width, height }) {
    if (node.tabs) return void this.places.push({ leaf: node, x, y, width, height });
    const flat = kindOf(node) === "row", parts = partsOf(node), whole = node.sizes.reduce((a, b) => a + b, 0), room = (flat ? width : height) - GAP * (parts.length - 1);
    let from = flat ? x : y;
    parts.forEach((part, k) => {
      const size = (room * node.sizes[k]) / whole;
      this.#walk(part, flat ? { x: from, y, width: size, height } : { x, y: from, width, height: size });
      from += size;
      if (k < parts.length - 1) this.seams.push({ node, k, room, whole, flat, x: flat ? from : x, y: flat ? y : from, width: flat ? GAP : width, height: flat ? height : GAP });
      from += GAP;
    });
  }

  /** The strips of tabs, and the lines between two places that can be moved. */
  #draw(single) {
    const { activeElement } = document, held = this.over.contains(activeElement) ? activeElement.dataset.key : null;
    this.over.replaceChildren();
    this.strips = [];
    this.lines = [];
    if (this.full) return;
    for (const place of this.places) {
      const { leaf } = place;
      if (leaf.tabs.length < 2 && !single) continue;
      const strip = element("div", { class: "docktabs", role: "tablist" }, ...leaf.tabs.map((id, k) => {
        const tab = element("button", { type: "button", role: "tab", "data-key": `tab ${id}`, "aria-selected": String(k === leaf.front), tabindex: k === leaf.front ? 0 : -1, onclick: () => { this.bring(id); this.onfront(id); } }, this.titleOf(id));
        tab.addEventListener("pointerdown", (event) => this.drag(event, { id, title: this.titleOf(id) }));
        tab.addEventListener("keydown", (event) => { const by = { ArrowRight: 1, ArrowLeft: -1 }[event.key]; if (!by || event.altKey) return; event.preventDefault(); const next = leaf.tabs[(k + by + leaf.tabs.length) % leaf.tabs.length]; this.bring(next); this.over.querySelector(`[data-key="tab ${next}"]`)?.focus(); });
        return element("span", {}, tab, element("button", { type: "button", class: "off", tabindex: -1, "aria-label": `Close ${this.titleOf(id)}`, title: "Close", onclick: () => this.onclose(id) }, drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d: "M6 6l12 12M18 6 6 18" }))));
      }));
      this.strips.push(strip);
    }
    this.seams.forEach((seam, k) => {
      const { flat: beside, node } = seam, line = element("div", { class: `seam ${beside ? "beside" : "stacked"}`, role: "separator", tabindex: 0, "data-key": `seam ${k}`, "aria-orientation": beside ? "vertical" : "horizontal", "aria-label": "Move the line between two screens", title: "Drag to resize. Double-click for equal sizes" });
      line.addEventListener("pointerdown", (event) => {
        if (event.button) return;
        event.preventDefault();
        line.setPointerCapture(event.pointerId);
        const begin = beside ? event.clientX : event.clientY, sizes = [...node.sizes];
        this.host.classList.add("pulling");
        const pull = (now) => { this.#pull(seam, sizes, (beside ? now.clientX : now.clientY) - begin); this.lay(true); };
        line.addEventListener("pointermove", pull);
        line.addEventListener("lostpointercapture", () => { line.removeEventListener("pointermove", pull); this.host.classList.remove("pulling"); this.lay(); this.changed(); }, { once: true });
      });
      line.addEventListener("dblclick", () => { node.sizes = node.sizes.map(() => 1); this.lay(); this.changed(); });
      line.addEventListener("keydown", (event) => { const by = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key]; if (!by) return; event.preventDefault(); event.stopPropagation(); this.#pull(seam, [...node.sizes], by * STEP); this.lay(); this.changed(); });
      this.lines.push(line);
    });
    this.over.append(...this.strips, ...this.lines);
    this.#seat();
    // More names than fit are pushed sideways, and the chosen one is in sight.
    if (single) for (const strip of this.strips) { const at = strip.querySelector("[aria-selected=true]")?.parentElement; if (at) strip.scrollLeft = at.offsetLeft - (strip.clientWidth - at.offsetWidth) / 2; }
    if (held) this.over.querySelector(`[data-key="${held}"]`)?.focus({ preventScroll: true });
  }

  #seat() {
    const box = (node, { x, y, width, height }) => Object.assign(node.style, { left: `${x}px`, top: `${y}px`, width: `${width}px`, height: `${height}px` });
    const single = this.narrow.matches;
    this.places.filter(({ leaf }) => single || leaf.tabs.length > 1).forEach((place, k) => box(this.strips[k], { ...place, height: single ? FINGER : STRIP }));
    // They can be taken a little beside the line as well.
    this.seams.forEach(({ x, y, width, height, flat }, k) => box(this.lines[k], flat ? { x: x - REACH, y, width: width + 2 * REACH, height } : { x, y: y - REACH, width, height: height + 2 * REACH }));
  }

  #pull({ node, k, room, whole, flat }, sizes, by) {
    const unit = whole / room, both = sizes[k] + sizes[k + 1], least = Math.min((flat ? NARROW : LOW) * unit, both / 2), first = Math.min(Math.max(sizes[k] + by * unit, least), both - least);
    node.sizes[k] = first;
    node.sizes[k + 1] = both - first;
  }

  // ---- Dragging

  /** Where something would land that is let go at this point, or null. */
  #at(left, top) {
    const { x, y, width, height } = this.host.getBoundingClientRect(), at = [left - x, top - y];
    if (at[0] < 0 || at[1] < 0 || at[0] > width || at[1] > height) return null;
    if (!this.tree) return { side: "middle", box: { x: 0, y: 0, width, height } };
    if (this.#leaves().length > 1) {
      const side = at[0] < BORDER ? "left" : at[0] > width - BORDER ? "right" : at[1] < BORDER ? "top" : at[1] > height - BORDER ? "bottom" : null;
      if (side) return { side, box: half({ x: 0, y: 0, width, height }, side, 0.3) };
    }
    const place = this.places.find((one) => inside(one, ...at)) ?? this.places.find((one) => inside({ x: one.x - GAP, y: one.y - GAP, width: one.width + 2 * GAP, height: one.height + 2 * GAP }, ...at));
    if (!place) return null;
    const { leaf } = place, u = (at[0] - place.x) / place.width, v = (at[1] - place.y) / place.height;
    const near = [["left", u], ["right", 1 - u], ["top", v], ["bottom", 1 - v]].sort(([, a], [, b]) => a - b)[0];
    const side = near[1] > EDGE || (leaf.tabs.length > 1 && at[1] - place.y < STRIP) ? "middle" : near[0];
    return { leaf, side, box: half(place, side, 0.5) };
  }

  /** what: { id } for something that lies here, or anything else with a title and drop(target). A click stays a click. */
  drag(event, what) {
    if (event.button || event.pointerType === "touch" || this.narrow.matches) return;
    const { clientX, clientY } = event, label = element("div", { class: "carried" }, what.title);
    let going = false, target = null;
    const move = (now) => {
      if (!going) {
        if (Math.hypot(now.clientX - clientX, now.clientY - clientY) < 6) return;
        going = true;
        this.full = null;
        this.lay();
        document.body.append(label);
        document.body.classList.add("carrying");
      }
      now.preventDefault();
      label.style.transform = `translate(${now.clientX + 12}px, ${now.clientY + 10}px)`;
      target = this.#at(now.clientX, now.clientY);
      const own = what.id !== undefined && target && target.leaf === this.leafOf(what.id) && (target.leaf.tabs.length === 1 || target.side === "middle");
      this.mark.hidden = !target || own;
      if (own) target = null;
      if (target) { const { x, y, width, height } = target.box; Object.assign(this.mark.style, { left: `${x}px`, top: `${y}px`, width: `${width}px`, height: `${height}px` }); }
    };
    const end = (now) => {
      for (const [name, act] of [["pointermove", move], ["pointerup", end], ["pointercancel", stop], ["keydown", key]]) removeEventListener(name, act, true);
      label.remove();
      document.body.classList.remove("carrying");
      this.mark.hidden = true;
      if (!going) return;
      // The button under it is not clicked by letting go.
      const none = (click) => { click.stopPropagation(); click.preventDefault(); };
      addEventListener("click", none, true);
      setTimeout(() => removeEventListener("click", none, true), 0);
      if (now && target) { if (what.drop) what.drop(target); else this.move(what.id, target); }
    };
    const stop = () => end(null), key = (now) => { if (now.key === "Escape") { now.stopPropagation(); stop(); } };
    for (const [name, act] of [["pointermove", move], ["pointerup", end], ["pointercancel", stop], ["keydown", key]]) addEventListener(name, act, true);
  }
}

function half({ x, y, width, height }, side, part) {
  if (side === "left") return { x, y, width: width * part, height };
  if (side === "right") return { x: x + width * (1 - part), y, width: width * part, height };
  if (side === "top") return { x, y, width, height: height * part };
  if (side === "bottom") return { x, y: y + height * (1 - part), width, height: height * part };
  return { x, y, width, height };
}
