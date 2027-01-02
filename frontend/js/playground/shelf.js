// The shelf at the right side of the lab: everything that can be put on the desk, filled from what the screens say of themselves.
import { element } from "../core/format.js";
import { isLight, onTheme } from "../core/theme.js";
import { LAYOUTS, SCREENS } from "../screens/index.js";
import { FIRST, byJob } from "../screens/jobs.js";
import { EXAMPLES } from "./examples.js";
import { icon } from "./panels.js";

const OWN = "lab-layouts", MOST = 24;
const own = () => { try { const kept = JSON.parse(localStorage.getItem(OWN)); return Array.isArray(kept) ? kept.filter((one) => typeof one?.name === "string" && one.layout) : []; } catch { return []; } };
const keep = (list) => { try { localStorage.setItem(OWN, JSON.stringify(list.slice(0, MOST))); } catch { /* Not every browser keeps things. */ } };

/** A small plan of what lies where. */
function planOf(layout) {
  const plan = element("i", { class: "plan", "aria-hidden": "true" });
  const walk = (node, x, y, w, h) => {
    const way = node.row ? "row" : node.column ? "column" : null;
    if (!way) return void plan.append(element("i", { style: `left:${x}%;top:${y}%;width:calc(${w}% - 2px);height:calc(${h}% - 2px)` }));
    const sizes = node.sizes ?? node[way].map(() => 1), whole = sizes.reduce((a, b) => a + b, 0);
    let from = 0;
    node[way].forEach((part, k) => { const size = sizes[k] / whole; walk(part, way === "row" ? x + w * from : x, way === "row" ? y : y + h * from, way === "row" ? w * size : w, way === "row" ? h : h * size); from += size; });
  };
  walk(layout, 0, 0, 100, 100);
  return plan;
}

export class Shelf {
  /** desk: where things go. example(i): opens one of the examples */
  constructor(host, desk, { data, example, algorithms = [], fold, taken = () => {} }) {
    Object.assign(this, { host, desk, data, example, algorithms, taken });
    this.search = element("input", { type: "search", placeholder: "Search", "aria-label": "Search the shelf" });
    this.none = element("p", { class: "empty", hidden: true }, "No match.");
    this.list = element("div", { class: "goods" });
    host.append(element("div", { class: "find" }, this.search, fold), this.list, this.none);
    this.search.addEventListener("input", () => this.#find());
    this.search.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        // New data takes the place of what is on the desk, so a word that means a screen as well means the screen.
        const all = this.#shown(), others = all.filter((one) => !one.closest("[data-part=data]"));
        (others.find((one) => !one.lack?.textContent) ?? others[0] ?? all[0])?.dispatchEvent(new CustomEvent("take"));
      }
      if (event.key === "Escape" && this.search.value) { event.stopPropagation(); this.search.value = ""; this.#find(); }
    });
    // Up and down go from one thing to the next, whatever stands beside it.
    this.list.addEventListener("keydown", (event) => {
      const by = { ArrowDown: 1, ArrowUp: -1, ArrowRight: 1, ArrowLeft: -1 }[event.key], all = this.#shown(), at = all.indexOf(document.activeElement);
      if (!by || at < 0) return;
      event.preventDefault();
      (all[at + by] ?? this.search).focus();
    });
    this.#fill();
    onTheme(() => { for (const picture of this.list.querySelectorAll("img")) picture.src = picture.dataset[isLight() ? "light" : "dark"]; });
  }

  #shown() { return [...this.list.querySelectorAll(".good")].filter((one) => !one.hidden && one.closest("details").open && !one.closest("details").hidden); }

  /** Something that can be dragged, clicked twice, or taken with Enter. On a phone a tap is enough. */
  #good({ words, title, about = "", picture, drop, take = drop, ...more }) {
    const node = element("button", { type: "button", class: `good ${picture ? "tile" : "bar"}`, title: about ? `${about} Drag it in, or double-click.` : "Drag it in, or double-click.", ...more }, ...(picture ? [picture] : []), element("span", {}, title));
    let touched = false;
    node.words = `${title} ${about} ${words ?? ""}`.toLowerCase();
    const taken = () => { take(); this.taken(); };
    node.addEventListener("pointerdown", (event) => { touched = event.pointerType === "touch"; this.desk.dock.drag(event, { title, drop }); });
    node.addEventListener("click", ({ detail }) => { if (detail === 0 || touched) taken(); });
    node.addEventListener("dblclick", () => { if (!touched) taken(); });
    node.addEventListener("take", taken);
    return node;
  }

  #screen(kind, job) {
    const folder = kind.whole ? "assets/gallery" : "assets/lab", dark = `${folder}/${kind.name}.webp`, light = `${folder}/${kind.name}-light.webp`;
    const picture = element("img", { src: isLight() ? light : dark, "data-dark": dark, "data-light": light, alt: "", loading: "lazy", draggable: "false", onerror: ({ target }) => target.classList.add("gone") });
    const node = this.#good({ title: kind.title, about: kind.about, words: `${job} ${kind.group}`, picture, drop: (place) => { const one = this.desk.add(kind.name, { place }); this.desk.point(one.id); }, take: () => this.desk.point(this.desk.add(kind.name).id) });
    node.kind = kind;
    node.append(node.lack = element("small", {}));
    return node;
  }

  #part(name, title, goods, open) {
    const part = element("details", { "data-part": name, ...(open ? { open: "" } : {}) }, element("summary", {}, title), element("div", { class: goods[0]?.classList.contains("tile") ? "tiles" : "lines" }, ...goods));
    part.usual = open;
    return part;
  }

  #fill() {
    this.mine = element("details", { "data-part": "layouts", open: "" }, element("summary", {}, "Layouts"), element("div", { class: "lines" }));
    this.#layouts();
    this.list.replaceChildren(
      this.#part("data", "New data", this.data.map((one) => this.#good(one)), true),
      ...byJob(SCREENS).map(([job, kinds], k) => this.#part(k ? `screens ${k}` : "screens", job, kinds.map((kind) => this.#screen(kind, job)), FIRST.includes(job))),
      this.#part("algorithms", "Algorithms for your model", this.algorithms.map((one) => this.#good(one)), false),
      this.mine,
      this.#part("examples", "Examples", EXAMPLES.map(([title, about], i) => this.#good({ title, about: about.split(/(?<=\.) /)[0], drop: () => this.example(i) })), false),
    );
    for (const part of this.list.querySelectorAll("details")) part.addEventListener("toggle", () => { if (!this.search.value) part.usual = part.open; });
  }

  /** The layouts that came with the lab, those somebody has kept, and a line to keep the one on the desk. */
  #layouts() {
    const use = (layout) => () => { this.desk.layout = structuredClone(layout); }, given = Object.entries(LAYOUTS).map(([title, layout]) => this.#good({ title, picture: planOf(layout), drop: use(layout) }));
    const mine = own().map(({ name, layout }) => element("div", { class: "ours" }, this.#good({ title: name, picture: planOf(layout), drop: use(layout) }), element("button", { type: "button", class: "off", "aria-label": `Delete the layout ${name}`, title: "Delete", onclick: () => { keep(own().filter((one) => one.name !== name)); this.#layouts(); } }, icon("M6 6l12 12M18 6 6 18"))));
    const name = element("input", { type: "text", placeholder: "Name", "aria-label": "Name of the layout on the desk", maxlength: 40 }), save = element("form", { class: "save", onsubmit: (event) => {
      event.preventDefault();
      const wanted = name.value.trim(), { layout } = this.desk;
      if (!wanted || !layout) return name.focus();
      keep([{ name: wanted, layout }, ...own().filter((one) => one.name !== wanted)]);
      this.#layouts();
    } }, name, element("button", { type: "submit" }, "Save layout"));
    this.mine.lastElementChild.className = "tiles plans";
    this.mine.lastElementChild.replaceChildren(...given, ...mine, save);
  }

  /** Whatever the data on the desk are, every screen can be put there. One that they do not fit says what it lacks. */
  fresh() {
    for (const one of this.list.querySelectorAll(".good")) if (one.kind) { const lack = this.desk.lacks(one.kind); one.lack.textContent = lack ? `needs ${lack.short}` : ""; one.title = `${one.kind.about ?? ""} ${lack ? `Needs ${lack.text}. ` : ""}Drag it in, or double-click.`.trim(); }
  }

  #find() {
    const wanted = this.search.value.toLowerCase().split(/\s+/).filter(Boolean);
    for (const part of this.list.querySelectorAll("details")) {
      const goods = [...part.querySelectorAll(".good")];
      for (const one of goods) { one.hidden = !wanted.every((word) => one.words.includes(word)); const { parentElement: around } = one; if (around.className === "ours") around.hidden = one.hidden; }
      part.hidden = goods.every((one) => one.hidden);
      part.open = wanted.length ? true : part.usual;
    }
    this.none.hidden = [...this.list.children].some((part) => !part.hidden);
  }

  /** Opens a part and shows it, or goes to the search. */
  show(name) {
    if (!name) return this.search.focus();
    const part = this.list.querySelector(`[data-part="${name}"]`);
    part.open = true;
    part.scrollIntoView({ block: "start" });
    part.querySelector("summary").focus({ preventScroll: true });
  }
}
