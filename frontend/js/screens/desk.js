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
//   about:    what is to be seen, in a sentence
//   from:     what its head says it is calculated from, and `why` in a sentence, if that does not follow from `takes`
//   lacks(board): what the data on the desk have not, as [in two words, in a sentence], or null. It can be put there all the same,
//             says so, and offers its `example`: the name of one that has it
//   reads:    true if it shows what another screen says, and not something of its own
//   open(host, desk): gives { show(board, { large, changed }), math(board), close() }. The step on the board is the one it has to show
//   math(board): its equations with the numbers of this step, or nothing: [{ lead, rows, total }], as in core/algebra.js.
//             A row can say what it means in the picture as `mark`. While somebody points at it, that is board.marked, and the
//             other way round: a screen that puts { marked } on the desk lights up the rows with that key or that name
//   step():   the step these equations belong to, if it is not the one on the board
// and nothing else about it is known here. The list of all screens is index.js.
import { ApiError, post } from "../core/api.js";
import { drawing, element } from "../core/format.js";
import { fill } from "../core/slider.js";
import { Dock } from "./dock.js";
import { SCREENS } from "./index.js";

const icon = (d) => drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d }));
const LINKED = "M10 14a4 4 0 0 0 6 0l3-3a4 4 0 0 0-6-6l-1 1M14 10a4 4 0 0 0-6 0l-3 3a4 4 0 0 0 6 6l1-1", PLAY = "M7 4v16l13-8z", PAUSE = "M7 5h3v14H7zM14 5h3v14h-3z";
/** How long a whole run is played, in milliseconds, and what the speeds are called. */
const WHOLE = 9000, SPEEDS = { 0.3: "Slow", 1: "Normal", 3: "Fast" };
const WORDS = { table: "a table", model: "a model", training: "a training", target: "a target column y", rows: "rows of data", equation: "an equation" };
/** For a screen that names none of its own. */
const EXAMPLE = "Friedman function, ten features";

/** Layouts of before were a list of [name, how many of 6 columns, rows, settings, time]. Those that filled a line stay beside each other. */
function packed(list) {
  const lines = [];
  for (const [name, across, down = 1, settings, how] of list) {
    const leaf = settings || how ? [name, settings ?? {}, ...(how ? [how] : [])] : name;
    if (!lines.length || lines.at(-1).room < across) lines.push({ room: 6, parts: [], sizes: [], down });
    const line = lines.at(-1);
    line.parts.push(leaf);
    line.sizes.push(across);
    line.room -= across;
  }
  return { column: lines.map(({ parts, sizes }) => ({ row: parts, sizes })), sizes: lines.map(({ down }) => down) };
}

/** What a screen is calculated from, for its head. */
const usesOf = ({ uses, from, takes, reads }) => from ?? uses ?? (reads ? "" : ["model", "training"].some((name) => takes.includes(name)) ? "data, model, cost" : takes.length ? "data only" : "");
const WHY = "What this screen is calculated from";

export class Desk {
  /**
   * changed(): the layout is another one, so the page can remember it. along(things, board): what else changes with them
   * troubled(): something has failed on a screen, or works again
   * looked(): other screens are seen, or what is seen on them comes from elsewhere
   */
  constructor(host, { changed, along = () => ({}), troubled = () => {}, looked = () => {} }) {
    Object.assign(this, { host, changed, along, troubled, looked, open: [], board: { given: {} }, answers: new Map(), troubles: new Map(), latest: 0 });
    const by = (id) => this.open.find((one) => one.id === id);
    this.dock = new Dock(host, { elementOf: (id) => by(id)?.host, titleOf: (id) => by(id)?.kind.title, onclose: (id) => this.close(by(id)), onfront: (id) => this.#choose(by(id)), changed, laid: () => this.looked() });
    this.watcher = new ResizeObserver((all) => this.#of(all, (one) => this.#show(one, ["size"])));
    // What nobody sees is not drawn: on a phone that is most of it.
    this.sight = new IntersectionObserver((all) => this.#of(all, (one, { isIntersecting }) => { one.seen = isIntersecting; if (isIntersecting && one.missed.size) this.#show(one, []); }));
  }

  #of(entries, act) { for (const entry of entries) { const one = this.open.find(({ host }) => host === entry.target); if (one) act(one, entry); } }

  // ---- What the screens share

  /** Puts things on the desk. Whoever takes or follows one of them draws again. */
  put(some) {
    const things = { ...some, ...this.along(some, this.board) };
    const others = things.table && things.table !== this.board.table;
    // What was asked about a model that is gone need not be calculated any more.
    if (others || things.model) for (const [key, { about, over }] of this.answers) if (others || (about && about !== things.model.sign)) { over(); this.answers.delete(key); }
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
      /** What somebody should look at, or nothing if it is well again. The name tells several of one screen apart. */
      trouble: (name, text) => this.#trouble(one, name, text),
      /** The same question is asked only once, whoever asks it. It carries only what the screen has said it takes. */
      ask: (path, more = {}, earlier = false) => {
        const { data, ...model } = this.request(earlier), body = { data, ...(one.kind.takes.includes("model") ? model : {}), ...more }, key = JSON.stringify([path, body]);
        if (!this.answers.has(key)) {
          const way = new AbortController(), about = one.kind.takes.includes("model") && !earlier ? this.board.model?.sign : null;
          this.answers.set(key, { about, over: () => way.abort(), answer: post(path, body, way.signal).catch((error) => { this.answers.delete(key); throw error; }) });
        }
        return this.answers.get(key).answer;
      },
      /** One value for every row: the number of a group, or with a scale how much. It is gone when the screen is closed. */
      give: (values, label, scale = false) => { this.board.given = { ...this.board.given, [one.id]: { label, values, scale, from: one.id } }; this.put({ given: this.board.given }); },
      /** How many steps it has. Without a word it has those of the training. */
      steps: (last) => { if (one.last !== last) { if (one.last === undefined && one.clock) one.clock.time = last; one.last = last; this.#bar(one); this.#show(one, ["step"]); } },
      /** With true its menus are made again as well. */
      again: (menus) => this.#show(one, menus ? ["given"] : []),
      does: this.acts,
      /** Something that belongs to the layout has changed. */
      keep: () => this.changed(),
      /** What the screen says that somebody has touched last, or else the first one that has something to say. */
      told: () => {
        const able = this.open.filter(({ screen, kind, aside }) => screen?.math && !kind.reads && !aside), chosen = able.find(({ id }) => id === this.board.chosen);
        // Without a word the model speaks for itself, and so it does if there is nothing to calculate on the chosen screen.
        const all = [...(chosen ? [chosen] : []), ...able.filter((one) => one !== chosen).sort((a, b) => b.kind.takes.includes("model") - a.kind.takes.includes("model"))];
        for (const other of all) {
          const board = this.#seenBy(other), equations = other.kind.takes.some((name) => !this.board[name]) ? null : other.screen.math(board);
          if (equations?.length) return { title: other.kind.title, id: other.id, step: other.screen.step ? other.screen.step() : other.kind.time && !other.kind.counts ? board.step : null, equations };
        }
        return all.length ? { title: all[0].kind.title, id: all[0].id, step: null, equations: null } : null;
      },
    };
  }

  /** The screens that are seen now, each as the one that what it shows comes from: a screen that reads another one stands for that one. */
  get seen() {
    return this.open.filter(({ host, aside }) => !aside && !host.hidden).map((one) => ({ ...one, source: (one.kind.reads && this.open.find(({ id }) => id === one.from)) || one }));
  }

  #show(one, changed) {
    for (const name of changed) one.missed.add(name);
    const without = this.lacks(one.kind);
    one.host.classList.toggle("without", !!without);
    one.host.classList.toggle("lacking", !!without);
    if (without) { one.reach.say(""); return void this.#offer(one, without); }
    if (!one.seen) return;
    const all = [...one.missed];
    one.missed.clear();
    if (all.some((name) => ["given", "table", "model", "sheet"].includes(name))) this.#controls(one);
    if (one.clock) this.#bar(one);
    // What a screen can not do is said on that screen, and the others go on.
    // An answer that comes after a newer question says nothing about the desk as it is now.
    const turn = one.turn = (one.turn ?? 0) + 1, failed = (error) => { if (!(error instanceof ApiError)) throw error; if (turn !== one.turn) return; one.host.classList.add("without"); one.reach.say(error.message); this.#trouble(one, "", error.message); };
    try { Promise.resolve(one.screen.show(this.#seenBy(one), { large: one.host.clientWidth > 620 && one.host.clientHeight > 380, changed: all })).then(() => { if (turn !== one.turn) return; this.#trouble(one, "", null); this.#read(one, all); }, failed); } catch (error) { failed(error); }
  }

  /** Instead of a picture: what is missing, and an example that has it. Nobody's data change before the button is pressed. */
  #offer(one, { text, example }) {
    if (one.lack.dataset.said === text) return;
    one.lack.dataset.said = text;
    one.lack.replaceChildren(element("p", {}, `Needs ${text}.`), element("button", { type: "button", onclick: () => this.acts.fitting(example) }, `Open the example “${example}”`), element("small", {}, "It brings its own data, model and cost. Undo brings yours back."));
  }

  #trouble(one, name, text) {
    const key = `${one.id} ${name}`;
    if (this.troubles.get(key)?.text === (text ?? undefined)) return;
    if (text) this.troubles.set(key, { id: one.id, from: one.kind.title, text }); else this.troubles.delete(key);
    this.troubled();
  }

  /** Whoever reads what this screen says has to read again. */
  #read(one, changed) {
    if (one.kind.reads) return;
    for (const other of this.open) if (other.kind.reads) this.#show(other, changed.length ? changed : ["read"]);
  }

  /** The screen that is spoken of, wherever one screen reads another. */
  #choose(one) {
    if (one.aside || one.kind.reads || this.board.chosen === one.id) return;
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
    one.strip?.replaceChildren(one.said, ...one.kind.acts.filter(({ when }) => !when || when(one.settings, this.board)).map(({ label, act }) => element("button", { type: "button", class: "text", onclick: () => act(this.acts, one.settings, one.screen) }, label)));
  }

  // ---- Time

  #lastOf(one) { return one.last ?? (one.kind.takes.length || one.kind.follows?.includes("model") ? this.board.last ?? 0 : 0); }

  /** The board with the step a screen has to show. One that has fewer steps than the training waits at its end. `trained` is the step of the shared bar. */
  #seenBy(one) {
    const { time = 0, playing = false } = one.clock ?? this.board, now = Math.min(time, this.#lastOf(one));
    return { ...this.board, time: now, step: Math.floor(now), playing, trained: this.board.step ?? 0 };
  }

  #free(one, on) {
    const { time } = this.#seenBy(one);
    one.clock = on ? { time, playing: false, speed: 1 } : null;
    one.link.setAttribute("aria-pressed", !on);
    one.link.title = on ? "Unlinked. Click to follow the timeline" : "Linked to the timeline. Click to unlink";
    one.bar.hidden = !on;
    this.looked();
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
      element("input", { type: "range", min: 0, max: 1, step: "any", "aria-label": "Step", oninput: ({ target }) => { Object.assign(one.clock, { time: Math.round(target.valueAsNumber), playing: false }); this.#show(one, ["step"]); } }), element("output", {}),
      element("select", { "aria-label": "Speed", onchange: ({ target }) => { one.clock.speed = Number(target.value); } }, ...Object.entries(SPEEDS).map(([value, label]) => element("option", { value, selected: value === "1" }, label))));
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

  /** What a screen needs and is not there: in two words, in a sentence, and the example that has it. Or null. */
  lacks(kind) {
    const name = kind.takes.find((one) => !this.board[one]), lack = name ? [WORDS[name], WORDS[name]] : kind.lacks?.(this.board);
    return lack ? { short: lack[0], text: lack[1], example: kind.example ?? EXAMPLE } : null;
  }

  /** place: where the dock puts it. Without one it goes where most room is. */
  add(name, { place, settings, free, still = false } = {}) {
    const one = this.#make(name, settings);
    if (!one) return null;
    if (!still) this.dock.insert(one.id, place);
    this.#begin(one, free);
    if (!still) { this.dock.lay(); this.changed(); }
    return one;
  }

  /** A screen that does not lie on the desk but in a host of its own. */
  mount(name, host) {
    const one = this.#make(name, {});
    one.aside = true;
    host.append(one.host);
    this.#begin(one, false);
    return one;
  }

  #make(name, settings) {
    const kind = SCREENS.find((one) => one.name === name);
    if (!kind) return null;
    const id = `${name}-${++this.latest}`, button = (label, d, onclick) => element("button", { type: "button", "aria-label": `${label} ${kind.title}`, title: label, onclick }, icon(d));
    const one = { id, kind, seen: true, missed: new Set(["table", "model", "training", "given"]), settings: { ...Object.fromEntries((kind.settings ?? []).map((one) => [one.name, one.usual])), ...settings }, said: element("p", { class: "said" }), more: element("div", { class: "more" }), lack: element("div", { class: "lack" }) };
    one.body = element("div", { class: "body" });
    const head = element("header", { tabindex: 0, title: "Drag to move. Keyboard: Alt and an arrow" }, element("h2", {}, kind.title), element("small", { class: "uses", title: kind.why ?? WHY }, usesOf(kind)), kind.acts ? element("p", {}) : one.said, one.more, ...(kind.time ? [one.link = element("button", { type: "button", class: "link", "aria-label": `${kind.title} follows the shared bar`, "aria-pressed": "true", title: "Linked to the timeline. Click to unlink", onclick: () => this.#free(one, !one.clock) }, icon(LINKED))] : []), ...(kind.whole ? [element("button", { type: "button", class: "text to-lab", onclick: () => this.dock.enlarge(id) }, "Back to the lab")] : []), button("Enlarge", "M14 4h6v6M10 20H4v-6", () => this.dock.enlarge(id)), button("Close", "M6 6l12 12M18 6 6 18", () => this.close(one)));
    one.host = element("section", { class: "screen", "data-screen": name, "aria-label": kind.title }, head, ...(kind.acts ? [one.strip = element("div", { class: "deeds" }, one.said)] : []), one.body, one.lack, ...(kind.time ? [one.bar = this.#barOf(one)] : []));
    head.addEventListener("pointerdown", (event) => { if (!event.target.closest("button, select")) this.dock.drag(event, { id, title: kind.title }); });
    // On a phone a finger that is drawn along the head goes to the next screen.
    let from = null;
    head.addEventListener("pointerdown", ({ pointerType, clientX, clientY }) => { from = pointerType === "touch" ? [clientX, clientY] : null; });
    head.addEventListener("pointerup", ({ clientX, clientY }) => { if (!from || !this.dock.narrow.matches || this.dock.full) return; const [x, y] = [clientX - from[0], clientY - from[1]]; from = null; if (Math.abs(x) > 50 && Math.abs(x) > 2 * Math.abs(y)) this.dock.turn(x < 0 ? 1 : -1); });
    head.addEventListener("dblclick", (event) => { if (!event.target.closest("button, select") && (kind.whole || !this.dock.narrow.matches)) this.dock.enlarge(id); });
    head.addEventListener("keydown", (event) => { const side = { ArrowLeft: "left", ArrowRight: "right", ArrowUp: "top", ArrowDown: "bottom" }[event.key]; if (!side || !event.altKey) return; event.preventDefault(); this.dock.shift(id, side); head.focus(); });
    return one;
  }

  #begin(one, free) {
    if (!one.host.parentElement) this.host.append(one.host);
    this.open.push(one);
    one.reach = this.#reach(one);
    // Whom it reads is known as soon as it has read.
    const { told } = one.reach;
    one.reach.told = () => { const found = told(); if (one.from !== found?.id) { one.from = found?.id; this.looked(); } return found; };
    one.screen = one.kind.open(one.body, one.reach);
    for (const what of ["pointerdown", "focusin"]) one.host.addEventListener(what, () => this.#choose(one));
    this.watcher.observe(one.host);
    if (!one.aside) this.sight.observe(one.host);
    this.#show(one, []);
    if (one.kind.time && (free ?? one.kind.free)) this.#free(one, true);
  }

  close(one, still = false) {
    this.watcher.unobserve(one.host);
    this.sight.unobserve(one.host);
    one.screen.close?.();
    this.dock.remove(one.id);
    one.host.remove();
    this.open.splice(this.open.indexOf(one), 1);
    for (const [key, { id }] of this.troubles) if (id === one.id) this.troubles.delete(key);
    this.troubled();
    if (this.board.chosen === one.id) this.board.chosen = this.board.marked = null;
    if (still) return;
    this.#read(one, ["chosen"]);
    if (one.id in this.board.given) { const { [one.id]: gone, ...given } = this.board.given; this.put({ given }); }
    this.dock.lay();
    this.changed();
  }

  /** Brings a screen to the front and chooses it, for whoever speaks of it elsewhere. */
  point(id) {
    const one = this.open.find((other) => other.id === id);
    if (!one) return;
    this.dock.bring(id);
    this.#choose(one);
    one.host.scrollIntoView({ block: "nearest" });
  }

  /** The layout as something that fits into an address. A screen is its name, or [name, settings, how it goes in time]. */
  get layout() {
    const told = (id) => { const { kind, settings, clock } = this.open.find((one) => one.id === id), free = clock ? "free" : kind.free ? "linked" : null, own = Object.keys(settings).some((name) => settings[name] !== kind.settings.find((one) => one.name === name)?.usual); return own || (free && free !== "free") || (clock && !kind.free) ? [kind.name, settings, ...(free ? [free] : [])] : kind.name; };
    const walk = (node) => (node.tabs?.length === 1 ? told(node.tabs[0]) : node.tabs ? { tabs: node.tabs.map(told), front: node.front } : { [node.row ? "row" : "column"]: (node.row ?? node.column).map(walk), sizes: node.sizes.map((size) => Number(size.toPrecision(3))) });
    return this.dock.tree && walk(this.dock.tree);
  }
  set layout(plan) {
    for (const one of [...this.open]) if (this.dock.leafOf(one.id)) this.close(one, true);
    const put = (told) => { const [name, settings, how] = [told].flat(), one = this.add(name, { settings, free: how && how === "free", still: true }); return one?.id; };
    const walk = (node) => {
      if (typeof node === "string" || Array.isArray(node)) node = { tabs: [node] };
      if (node.tabs) { const tabs = node.tabs.map(put).filter(Boolean); return tabs.length ? { tabs, front: Math.min(node.front ?? 0, tabs.length - 1) } : null; }
      const way = node.row ? "row" : "column", all = node[way].map((part, k) => [walk(part), node.sizes?.[k] ?? 1]).filter(([part]) => part);
      return all.length < 2 ? all[0]?.[0] ?? null : { [way]: all.map(([part]) => part), sizes: all.map(([, size]) => size) };
    };
    this.dock.tree = plan ? walk(Array.isArray(plan) && Array.isArray(plan[0]) ? packed(plan) : plan) : null;
    this.dock.full = null;
    this.dock.lay();
    if (Object.keys(this.board.given).length) this.put({ given: Object.fromEntries(Object.entries(this.board.given).filter(([id]) => this.open.some((one) => one.id === id))) });
    this.changed();
  }
}
