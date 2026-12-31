// The desk of the lab: it lays screens side by side and hands each of them what it has said it takes. It knows no screen.
//
// A screen is one file that says
//   name, title, group
//   takes:    what has to be there: "table" (the rows), "model", "training" (its steps), "rows" (somebody has measured or made them), "target" (a y to be foretold), "equation" (a law to be fulfilled). Nothing for one with a world of its own
//   gives:    a word for what it hands on, one value for every row, or nothing
//   time:     true if it has steps. Then it can follow the shared bar, or go its own way with a bar of its own
//   follows:  what else makes it draw again: "row", "held", "given"
//   settings: [{ name, label, options(board), usual }], shown above it and kept with the layout.
//             Or { name, label, sign }: a button that is on or off, with its picture
//   acts:     [{ label, act(does, settings, screen) }], buttons with words above it. `does` is what the page can do to the model
//   size:     [columns, rows] on the desk at first
//   reads:    true if it shows what another screen says, and not something of its own
//   open(host, desk): gives { show(board, { large, changed }), math(board), close() }. The step on the board is the one it has to show
//   math(board): its equations with the numbers of this step, or nothing: [{ lead, rows, total }], as in core/algebra.js.
//             A row can say what it means in the picture as `mark`. While somebody points at it, that is board.marked, and the
//             other way round: a screen that puts { marked } on the desk lights up the rows with that key or that name
// and nothing else about it is known here. The list of all screens is index.js.
import { ApiError, post } from "../core/api.js";
import { drawing, element } from "../core/format.js";
import { say } from "../core/page.js";
import { fill } from "../core/slider.js";
import { SCREENS, LAYOUTS } from "./index.js";

const ACROSS = 6, FEWEST = 2, ROWS = 2;
const icon = (d) => drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d }));
const LINKED = "M10 14a4 4 0 0 0 6 0l3-3a4 4 0 0 0-6-6l-1 1M14 10a4 4 0 0 0-6 0l-3 3a4 4 0 0 0 6 6l1-1", PLAY = "M7 4v16l13-8z", PAUSE = "M7 5h3v14H7zM14 5h3v14h-3z";
/** How long a whole run is played, in milliseconds, and what the speeds are called. */
const WHOLE = 9000, SPEEDS = { 0.3: "Slow", 1: "Normal", 3: "Fast" };
const WORDS = { table: "a table", model: "a model", training: "a training", target: "a column to foretell", rows: "rows of data", equation: "an equation" };

export class Desk {
  /** changed(): the layout is another one, so the page can remember it. along(things, board): what else changes with them */
  constructor(host, { changed, along = () => ({}) }) {
    Object.assign(this, { host, changed, along, open: [], board: { given: {} }, answers: new Map(), latest: 0 });
    this.watcher = new ResizeObserver((all) => this.#of(all, (one) => this.#show(one, ["size"])));
    // What nobody sees is not drawn: on a phone that is most of it.
    this.sight = new IntersectionObserver((all) => this.#of(all, (one, { isIntersecting }) => { one.seen = isIntersecting; if (isIntersecting && one.missed.size) this.#show(one, []); }));
  }

  #of(entries, act) { for (const entry of entries) { const one = this.open.find(({ host }) => host === entry.target); if (one) act(one, entry); } }

  // ---- What the screens share

  /** Puts things on the desk. Whoever takes or follows one of them draws again. */
  put(some) {
    const things = { ...some, ...this.along(some, this.board) };
    if (things.table && things.table !== this.board.table) this.answers.clear();
    Object.assign(this.board, things);
    if (things.table && this.board.marked) things.marked = this.board.marked = null;
    const names = Object.keys(things);
    for (const one of this.open) if (names.some((name) => one.kind.takes.includes(name) || one.kind.follows?.includes(name) || (name === "step" && one.kind.time && !one.clock))) this.#show(one, names);
  }

  /** What a screen can do besides drawing. */
  #reach(one) {
    return {
      put: (things) => this.put(things),
      say: (text) => { if (one.said.textContent !== text) one.said.textContent = text; },
      settings: one.settings,
      /** The same question is asked only once, whoever asks it. It carries only what the screen has said it takes. */
      ask: (path, more = {}, earlier = false) => {
        const { data, ...model } = this.request(earlier), body = { data, ...(one.kind.takes.includes("model") ? model : {}), ...more }, key = JSON.stringify([path, body]);
        if (!this.answers.has(key)) this.answers.set(key, post(path, body).catch((error) => { this.answers.delete(key); throw error; }));
        return this.answers.get(key);
      },
      /** One value for every row: the number of a group, or with a scale how much. It is gone when the screen is closed. */
      give: (values, label, scale = false) => { this.board.given = { ...this.board.given, [one.id]: { label, values, scale, from: one.id } }; this.put({ given: this.board.given }); },
      /** How many steps it has. Without a word it has those of the training. */
      steps: (last) => { if (one.last !== last) { if (one.last === undefined && one.clock) one.clock.time = last; one.last = last; this.#bar(one); this.#show(one, ["step"]); } },
      again: () => this.#show(one, []),
      does: this.acts,
      /** What the screen says that somebody has touched last, or else the first one that has something to say. */
      told: () => {
        const other = this.open.find(({ id }) => id === this.board.chosen) ?? this.open.find(({ screen, kind }) => screen?.math && !kind.reads);
        if (!other) return null;
        const board = this.#seenBy(other), without = other.kind.takes.some((name) => !this.board[name]);
        return { title: other.kind.title, id: other.id, step: other.kind.time && !other.kind.counts ? board.step : null, equations: without ? null : other.screen.math?.(board) };
      },
    };
  }

  #show(one, changed) {
    for (const name of changed) one.missed.add(name);
    const without = one.kind.takes.find((name) => !this.board[name]);
    one.host.classList.toggle("without", !!without);
    if (without) return void one.reach.say(`needs ${WORDS[without]}`);
    if (one.said.textContent.startsWith("needs ")) one.reach.say("");
    if (!one.seen) return;
    const all = [...one.missed];
    one.missed.clear();
    if (all.some((name) => name === "given" || name === "table" || name === "model")) this.#controls(one);
    if (one.clock) this.#bar(one);
    // What a screen can not do is said on that screen, and the others go on.
    const failed = (error) => { if (!(error instanceof ApiError)) throw error; one.host.classList.add("without"); one.reach.say(error.message); };
    try { Promise.resolve(one.screen.show(this.#seenBy(one), { large: one.at[0] > 3 && one.at[1] > 1, changed: all })).then(() => this.#read(one, all), failed); } catch (error) { failed(error); }
  }

  /** Whoever reads what this screen says has to read again. */
  #read(one, changed) {
    if (one.kind.reads) return;
    for (const other of this.open) if (other.kind.reads) this.#show(other, changed.length ? changed : ["read"]);
  }

  /** The screen that is spoken of, wherever one screen reads another. */
  #choose(one) {
    if (one.kind.reads || this.board.chosen === one.id) return;
    this.board.marked = null;
    this.board.chosen = one.id;
    for (const other of this.open) other.host.classList.toggle("chosen", other === one);
    this.#read(one, ["chosen"]);
  }

  #controls(one) {
    one.more.replaceChildren(...(one.kind.settings ?? []).map(({ name, label, options, sign }) => {
      if (sign) return element("button", { type: "button", "aria-label": label, title: label, "aria-pressed": String(!!one.settings[name]), onclick: ({ currentTarget }) => { currentTarget.setAttribute("aria-pressed", String(one.settings[name] = !one.settings[name])); this.#show(one, [name]); this.changed(); } }, icon(sign));
      const list = Object.entries(options(this.board));
      if (!list.some(([value]) => value === String(one.settings[name]))) one.settings[name] = list[0][0];
      return element("select", { "aria-label": label, title: label, onchange: ({ target }) => { one.settings[name] = target.value; this.#controls(one); this.#show(one, [name]); this.changed(); } }, ...list.map(([value, text]) => element("option", { value, selected: value === String(one.settings[name]) }, text)));
    }));
    one.strip?.replaceChildren(one.said, ...one.kind.acts.filter(({ when }) => !when || when(one.settings)).map(({ label, act }) => element("button", { type: "button", class: "text", onclick: () => act(this.acts, one.settings, one.screen) }, label)));
  }

  // ---- Time

  #lastOf(one) { return one.last ?? (one.kind.takes.length ? this.board.last ?? 0 : 0); }

  /** The board with the step a screen has to show. One that has fewer steps than the training waits at its end. */
  #seenBy(one) {
    const { time = 0, playing = false } = one.clock ?? this.board, now = Math.min(time, this.#lastOf(one));
    return { ...this.board, time: now, step: Math.floor(now), playing };
  }

  #free(one, on) {
    const { time } = this.#seenBy(one);
    one.clock = on ? { time, playing: false, speed: 1 } : null;
    one.link.setAttribute("aria-pressed", !on);
    one.link.title = on ? "Goes its own way. Follow the shared bar" : "Follows the shared bar. Let it go its own way";
    one.bar.hidden = !on;
    if (on) this.#bar(one);
    this.#show(one, ["step"]);
    this.changed();
  }

  #bar(one) {
    if (!one.clock) return;
    const [play, time, said] = one.bar.children, { step } = this.#seenBy(one), last = this.#lastOf(one);
    Object.assign(time, { max: Math.max(last, 1), value: one.clock.playing ? one.clock.time : step });
    fill(time);
    play.setAttribute("aria-label", one.clock.playing ? "Pause" : "Play");
    play.querySelector("path").setAttribute("d", one.clock.playing ? PAUSE : PLAY);
    said.textContent = last ? `${step} of ${last}` : "";
  }

  #barOf(one) {
    const turn = () => { const { clock } = one; clock.playing = !clock.playing; if (clock.playing && clock.time >= this.#lastOf(one)) clock.time = 0; this.#bar(one); this.#tick(); };
    return element("div", { class: "own-bar", hidden: true }, element("button", { type: "button", "aria-label": "Play", onclick: turn }, icon(PLAY)),
      element("input", { type: "range", min: 0, max: 1, step: "any", "aria-label": "Its own step", oninput: ({ target }) => { Object.assign(one.clock, { time: Math.round(target.valueAsNumber), playing: false }); this.#show(one, ["step"]); } }), element("output", {}),
      element("select", { "aria-label": "Its speed", onchange: ({ target }) => { one.clock.speed = Number(target.value); } }, ...Object.entries(SPEEDS).map(([value, label]) => element("option", { value, selected: value === "1" }, label))));
  }

  /** One clock for all screens that go their own way. */
  #tick() {
    if (this.ticking) return;
    let before = performance.now();
    const next = (at) => {
      const passed = Math.max(at - before, 0), going = this.open.filter(({ clock }) => clock?.playing);
      before = at;
      for (const one of going) {
        const last = this.#lastOf(one);
        one.clock.time = Math.min(one.clock.time + (passed * Math.max(last, 20) * one.clock.speed) / WHOLE, last);
        if (one.clock.time >= last) one.clock.playing = false;
        this.#show(one, ["step"]);
      }
      this.ticking = going.length ? requestAnimationFrame(next) : null;
    };
    this.ticking = requestAnimationFrame(next);
  }

  // ---- What lies where

  fits(kind) { return kind.takes.every((name) => this.board[name]); }

  add(name, { at, settings, free } = {}) {
    const kind = SCREENS.find((one) => one.name === name);
    if (!kind) return null;
    const id = `${name}-${++this.latest}`, button = (label, d, onclick) => element("button", { type: "button", "aria-label": `${label} ${kind.title}`, title: label, onclick }, icon(d));
    const one = { id, kind, seen: true, missed: new Set(["table", "model", "training", "given"]), settings: { ...Object.fromEntries((kind.settings ?? []).map((one) => [one.name, one.usual])), ...settings }, at: [...(at ?? kind.size)], said: element("p", { class: "said" }), more: element("div", { class: "more" }) };
    const body = element("div", { class: "body" }), corner = element("i", { class: "corner", "aria-hidden": "true" });
    const head = element("header", {}, element("h2", {}, kind.title), kind.acts ? element("p", {}) : one.said, one.more, ...(kind.time ? [one.link = element("button", { type: "button", class: "link", "aria-label": `${kind.title} follows the shared bar`, "aria-pressed": "true", title: "Follows the shared bar. Let it go its own way", onclick: () => this.#free(one, !one.clock) }, icon(LINKED))] : []), button("Enlarge", "M14 4h6v6M10 20H4v-6", () => this.#large(one)), button("Close", "M6 6l12 12M18 6 6 18", () => this.close(one)));
    one.host = element("section", { class: "screen", "data-screen": name, "aria-label": kind.title }, head, ...(kind.acts ? [one.strip = element("div", { class: "deeds" }, one.said)] : []), body, ...(kind.time ? [one.bar = this.#barOf(one)] : []), corner);
    this.host.append(one.host);
    this.open.push(one);
    one.reach = this.#reach(one);
    one.screen = kind.open(body, one.reach);
    this.#movable(one, head, corner);
    for (const kind of ["pointerdown", "focusin"]) one.host.addEventListener(kind, () => this.#choose(one));
    this.#lay(one);
    this.watcher.observe(one.host);
    this.sight.observe(one.host);
    this.#show(one, []);
    if (kind.time && (free ?? kind.free)) this.#free(one, true);
    this.changed();
    return one;
  }

  close(one) {
    this.watcher.unobserve(one.host);
    this.sight.unobserve(one.host);
    one.screen.close?.();
    one.host.remove();
    this.open.splice(this.open.indexOf(one), 1);
    if (this.board.chosen === one.id) this.board.chosen = this.board.marked = null;
    this.#read(one, ["chosen"]);
    if (one.id in this.board.given) { const { [one.id]: gone, ...given } = this.board.given; this.put({ given }); }
    this.changed();
  }

  #lay(one) { one.host.style.gridColumn = `span ${one.at[0]}`; one.host.style.gridRow = `span ${one.at[1]}`; }

  #large(one) {
    const was = one.before;
    for (const other of this.open) if (other.before) { other.at = other.before; other.before = null; this.#lay(other); }
    if (!was) { one.before = one.at; one.at = [4, 2]; this.#lay(one); }
    this.changed();
  }

  /** The head moves a screen to the place of another one, the corner makes it larger or smaller. */
  #movable(one, head, corner) {
    const drag = (grip, move) => {
      grip.addEventListener("pointerdown", (event) => {
        if (event.target.closest("button, select") || event.pointerType === "touch" || event.button) return;
        grip.setPointerCapture(event.pointerId);
        one.host.classList.add("moving");
        const go = (now) => move(now), end = () => { grip.removeEventListener("pointermove", go); one.host.classList.remove("moving"); this.changed(); };
        grip.addEventListener("pointermove", go);
        grip.addEventListener("lostpointercapture", end, { once: true });
        event.preventDefault();
      });
    };
    drag(head, ({ clientX, clientY }) => {
      const other = this.open.find(({ host }) => { const box = host.getBoundingClientRect(); return host !== one.host && clientX > box.left && clientX < box.right && clientY > box.top && clientY < box.bottom; });
      if (!other) return;
      const from = this.open.indexOf(one), to = this.open.indexOf(other);
      this.open.splice(from, 1);
      this.open.splice(to, 0, one);
      other.host[to > from ? "after" : "before"](one.host);
    });
    drag(corner, ({ clientX, clientY }) => {
      const box = one.host.getBoundingClientRect(), unit = this.host.clientWidth / ACROSS, tall = box.height / one.at[1];
      const at = [Math.min(Math.max(Math.round((clientX - box.left) / unit), FEWEST), ACROSS), Math.min(Math.max(Math.round((clientY - box.top) / tall), 1), ROWS)];
      if (at.join() === one.at.join()) return;
      one.at = at;
      this.#lay(one);
    });
  }

  /** The layout as something that fits into an address. */
  get layout() { return this.open.map(({ kind, at, before, settings, clock }) => [kind.name, ...(before ?? at), settings, ...(clock ? ["free"] : kind.free ? ["linked"] : [])]); }
  set layout(list) {
    for (const one of [...this.open]) this.close(one);
    for (const [name, across, down, settings, how] of list) this.add(name, { at: [across, down], settings, free: how && how === "free" });
  }

  // ---- The plus

  /** What can be added, in the words of the screens themselves. What does not fit the model does not appear. Those with a world of their own are many, so one can look for a word. */
  menu(chosen) {
    const groups = new Map(), near = [], far = [];
    for (const kind of SCREENS) if (this.fits(kind)) groups.set(kind.group, [...(groups.get(kind.group) ?? []), kind]);
    const list = (title, items) => element("div", { role: "group", "aria-label": title }, element("h3", {}, title), ...items);
    const entry = (words, text, act) => Object.assign(element("button", { type: "button", title: words, onclick: () => { chosen(); act(); } }, text), { words: `${text} ${words ?? ""}`.toLowerCase() });
    for (const [title, kinds] of groups) (kinds[0].takes.length || !kinds[0].about ? near : far).push(list(title, kinds.map((kind) => entry(kind.about, kind.title, () => this.add(kind.name).host.scrollIntoView({ block: "nearest" })))));
    near.push(list("Layouts", Object.entries(LAYOUTS).map(([name, layout]) => entry(null, name, () => { this.layout = layout; }))));
    const all = [...near, ...far], search = element("input", { type: "search", placeholder: "Find a screen", "aria-label": "Find a screen" });
    const buttons = () => all.flatMap((one) => [...one.querySelectorAll("button")]);
    search.addEventListener("input", () => {
      const wanted = search.value.toLowerCase().split(/\s+/).filter(Boolean);
      for (const one of all) {
        const title = one.getAttribute("aria-label").toLowerCase();
        for (const button of one.querySelectorAll("button")) button.hidden = !wanted.every((word) => button.words.includes(word) || title.includes(word));
        one.hidden = !one.querySelector("button:not([hidden])");
      }
      none.hidden = buttons().some((one) => !one.hidden);
    });
    search.addEventListener("keydown", (event) => { if (event.key === "Enter") { event.preventDefault(); const left = buttons().filter((one) => !one.hidden); (left.find((one) => one.textContent.toLowerCase().startsWith(search.value.trim().toLowerCase())) ?? left[0])?.click(); } });
    const none = element("p", { hidden: true }, "No screen with this word.");
    return [search, element("div", { class: "near" }, ...near), element("div", { class: "far" }, ...far), none];
  }
}
