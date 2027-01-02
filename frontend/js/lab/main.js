// The page of all labs. What there is to set, to see and to say comes from the backend: backend/labs.
import { ApiError, get, post } from "../core/api.js";
import { showChecked } from "../core/checked.js";
import { onContext, stamp } from "../core/context.js";
import { filmButton } from "../core/film.js";
import { drawing, element } from "../core/format.js";
import { mine, myBorder, myCurve, onMine, wordsOfMine } from "../core/mine.js";
import { chartTime } from "../core/linked.js";
import { keyOf } from "./keys.js";
import { inspector } from "./inspect.js";
import { showOutcome } from "./outcome.js";
import { lineKey, linkPlane } from "./links.js";
import { LabPlane } from "./plane.js";
import { sensitivity } from "./sweep.js";
import { $, connectTabs, openTab, say, showAbout, showScores } from "../core/page.js";
import { showPages } from "../core/pages.js";
import { connectPlayer, flatScene, newest, player, showTime } from "../core/player.js";
import { showCourse } from "../core/course.js";
import { readPlaces } from "../core/paper.js";
import { connectPast, pale } from "../core/past.js";
import { plot } from "../core/plot.js";
import { ends, slider } from "../core/slider.js";
import { offerTour } from "../core/tour.js";
import { onTheme } from "../core/theme.js";

const name = new URLSearchParams(location.search).get("page") ?? "curves";
const MOST_ADDED = 60, DRAWN = 40;  // a drawn curve is kept at 41 places
const plane = new LabPlane($("plane"));
const state = { lab: null, plan: null, table: null, run: null, frame: 0, playing: false, cross: null };
let inspect, past;

const method = () => state.lab.methods.find((m) => m.name === state.plan.method);
const usual = (settings) => Object.fromEntries(settings.map((one) => [one.name, one.options ? Object.keys(one.options)[0] : one.value]));

/** The settings of a method, all at their usual values except those given. */
function planOf(wanted, other = {}) {
  const { lab } = state, own = lab.methods.find((m) => m.name === wanted).settings;
  return { method: wanted, added: [], ...usual(lab.settings), ...usual(own), ...other };
}

/** What a request carries besides the settings: a table of one's own. It never gets into the address. */
const given = () => (state.table ? { table: state.table.content } : {});

// ---- One run

const run = newest({
  state,
  ask: async (plan) => {
    const answer = await post(`run_lab/${name}`, { ...plan, ...given() });
    return () => {
      if (state.run && state.run.plan.method !== plan.method) inspect.forget();
      state.run = { ...answer, plan };
      past.note(plan, { end: answer.frames.at(-1).scores[0].join(" "), run: state.run, beside: state.table });
      $("time").max = Math.max(answer.frames.length - 1, 1);
      const [left, bottom, right, top] = answer.frames.at(-1).box;
      if (answer.equal) $("stage").style.setProperty("--shape", (right - left) / (top - bottom));
      else $("stage").style.removeProperty("--shape");
    };
  },
  then: () => setFrame(lastFrame()),
  after: remember,
});
const lastFrame = () => state.run.frames.length - 1;

function remember() {
  const tab = ["all", "sense"].find((one) => !$(`panel-${one}`).hidden), asks = tab === "sense" ? sense.asked() : undefined;
  history.replaceState(null, "", state.table ? location.pathname + location.search : `#${encodeURIComponent(JSON.stringify({ ...state.plan, tab, sense: asks }))}`);
}

/** How far the rows of the lab reach in the pictures that learn their y: services/data/given.py and the modules in backend/labs. */
const MINE = { curves: () => myCurve({ across: 1.5, up: 1.5, from: -1.6, to: 1.6 }), twice: () => myCurve({ across: 1, up: 1 }), formula: () => myCurve({ across: 2, up: 1.7 }), asking: () => myBorder({ edge: 1.5, reach: 2.2 }) };

/** What the colours of this run say. */
function showKey(run) {
  const own = MINE[name] && mine() ? [{ sign: "dash", color: "ink", words: wordsOfMine() }] : [];
  $("key").replaceChildren(...[...keyOf(name, run), ...own].map(({ sign, color, words }) => element("li", {}, element("i", { class: sign, style: `--run:var(${typeof color === "number" ? `--run-${color + 1}` : `--${color}`})` }), words)));
}

/** The bar has the colours of the first number that the charts below follow. */
function showRun(run) {
  const title = run.frames.flatMap((f) => Object.keys(f.marks))[0], marks = run.frames.map((f) => f.marks[title]), several = marks.find((mark) => mark && typeof mark === "object");
  const names = several ? Object.keys(several) : [title], values = (name) => marks.map((mark) => (several ? mark?.[name] : mark) ?? NaN);
  showCourse($("time"), title ? names.slice(0, 3).map(values) : [], { what: several ? `${title}: ${names.slice(0, 3).join(", below it ")}` : title,
    names: several ? names.map((one) => `${title}, ${one}`) : [title], either: true, steps: run.frames.map((f) => f.step) });
}

function setFrame(frame) {
  const { run } = state;
  if (!run) return;
  state.frame = Math.min(Math.max(frame, 0), run.frames.length - 1);
  const k = Math.floor(state.frame), now = run.frames[k];
  showTime(state, k, now.step, run.frames.at(-1).step);
  if (state.shown?.run === run && state.shown.k === k) return;
  if (state.shown?.run !== run) {
    showKey(run);
    showRun(run);
    showOutcome($("outcome"), run.outcome);
  }
  state.shown = { run, k };
  drawPicture();
  showScores(now.scores);
  $("say").textContent = now.say;
  showAbout(now.facts);
  inspect.tell(run, k);
  drawCharts(run, k);
}

/** The picture alone, for another step of the model in the lab: nothing else speaks of it. */
function drawPicture() {
  const { run, k } = state.shown;
  plane.draw(inspect.over(run, k), k, state.cross, MINE[name]?.());
}

function redraw() {
  state.shown = null;
  setFrame(state.frame);
}

// ---- Charts

const COLORS = ["var(--run-1)", "var(--run-2)", "var(--run-3)", "var(--run-4)", "var(--run-5)", "var(--run-6)"];

function drawCharts(run, k) {
  if (!$("panel-all").hidden) return showAll(run);
  if (!$("panel-sense").hidden) return sense.show(run, k);
  const names = [...new Set(run.frames.flatMap((f) => Object.keys(f.marks)))], host = $("charts");
  while (host.children.length > names.length) host.lastChild.remove();
  while (host.children.length < names.length) host.append(drawing("svg", { id: `chart-${host.children.length}`, role: "img" }));
  names.forEach((title, c) => {
    const marked = (of) => of?.frames.filter((f) => f.marks[title] !== null && f.marks[title] !== undefined) ?? [], kept = marked(run), old = marked(past.before());
    const several = typeof kept[0]?.marks[title] === "object", last = Math.max(run.frames.at(-1).step, 1);
    const linesOf = (kept) => (several ? Object.keys(kept[0].marks[title]) : [title]).map((one, i) => ({
      name: one, key: lineKey(title, several ? one : undefined), color: COLORS[(several ? i : c) % COLORS.length],
      points: kept.map((f) => [f.step, several ? f.marks[title][one] : f.marks[title]]).filter(([, v]) => v !== null),
    }));
    const now = linesOf(kept), lines = [...(old.length && (typeof old[0].marks[title] === "object") === several ? pale(linesOf(old), now, { last }) : []), ...now];
    host.children[c].setAttribute("aria-label", `${title} after every step`);
    plot(host.children[c], { x: { title: "Step", range: [0, last] }, y: { title: title[0].toUpperCase() + title.slice(1) }, lines, cursor: run.frames[k].step, tooltip: true, legend: several && now.length < 4, time: time(run.frames.map((f) => f.step)) });
  });
}

// ---- All methods on the same data

const all = { key: null, runs: [], working: false };

async function showAll(run) {
  const { lab } = state, shared = Object.fromEntries([...lab.settings.map((one) => one.name), "added"].map((one) => [one, run.plan[one]]));
  const key = JSON.stringify([shared, state.table?.at]), list = $("ends");
  if (all.key !== key) {
    Object.assign(all, { key, shared, runs: [], drawn: null });
    list.replaceChildren();
  }
  for (const button of list.children) button.setAttribute("aria-pressed", button.dataset.method === run.plan.method);
  if (all.working) return;
  all.working = true;
  try {
    while (all.runs.length < lab.methods.length) {
      const asked = all.key, one = lab.methods[all.runs.length];
      const answer = await post(`run_lab/${name}`, { ...planOf(one.name, all.shared), ...given(), last: true });
      if (asked !== all.key) continue;
      all.runs.push(answer);
      const canvas = element("canvas", { "aria-hidden": "true" }), [value, what] = answer.frames[0].scores[0];
      list.append(element("button", { type: "button", "data-method": one.name, "aria-pressed": String(one.name === state.plan.method), onclick: () => adopt(planOf(one.name, all.shared)) }, canvas, one.label, element("small", {}, `${value} ${what}`)));
      new LabPlane(canvas, true).draw(answer, 0);
    }
  } catch (error) {
    all.key = null;
    if (!(error instanceof ApiError)) throw error;
    say(error.message);
  } finally {
    all.working = false;
  }
}

// ---- What every setting does to the result

const sense = sensitivity({
  host: $("panel-sense"), state,
  settings: () => [["Method", method().settings], ["Data", state.lab.settings]],
  ask: (plan, signal) => post(`lab_numbers/${name}`, { ...plan, ...given() }, signal),
  about: () => `${state.table?.at ?? ""} ${stamp()}`,
  set: (one, value) => adopt({ ...state.plan, [one]: value }),
  changed: remember,
});

// ---- Playback

// A few frames are shown slowly, many of them in about twelve seconds.
const play = player({ state, setFrame, last: lastFrame, pace: () => Math.min(900, 12000 / state.run.frames.length) / Number($("speed").value) });

const time = chartTime({ state, play, setFrame });

const flat = flatScene($("plane"));

function filmOf() {
  const { run } = state;
  if (!run) return null;
  play(false);
  setFrame(0);
  const { label } = method(), words = () => {
    const now = run.frames[Math.floor(state.frame)], [value, what] = now.scores[0];
    return [{ color: "--run-1", text: `${label}, step ${now.step}: ${value} ${what}` }];
  };
  return { scene: flat, words, play: () => play(true), over: () => !state.playing, gone: () => state.run !== run };
}

// ---- Settings

function adopt(plan, then) {
  $("example").value = "";
  $("example-text").textContent = "";
  play(false);
  state.plan = plan;
  showControls();
  run(then);
}

function control(one) {
  const { plan } = state, set = (value) => {
    $("example").value = "";
    $("example-text").textContent = "";
    play(false);
    plan[one.name] = value;
    sense.colour();
    run();
  };
  if (!one.options) return slider(one, plan[one.name], set);
  return element("label", { class: "row", "data-name": one.name }, one.label, element("select", { "aria-label": one.label, onchange: (event) => set(event.target.value) },
    ...Object.entries(one.options).map(([value, label]) => element("option", { value, selected: value === plan[one.name] }, label))));
}

function showControls() {
  const { plan, lab } = state;
  $("method").value = plan.method;
  $("method-text").textContent = method().about;
  showChecked({ subject: `lab ${name} ${plan.method}` });
  $("method-controls").replaceChildren(...method().settings.map(control));
  $("data-controls").replaceChildren(...lab.settings.map(control));
  sense.colour();
  $("clear").hidden = !plan.added.length;
  $("clear").textContent = lab.draws ? "Remove my drawing" : `Remove my ${plan.added.length === 1 ? "point" : `${plan.added.length} points`}`;
}

// ---- A table of a person

function showTable() {
  $("file-note").textContent = state.table?.name ?? state.lab.table;
  $("no-table").hidden = !state.table;
}

function takeTable(table) {
  state.table = table;
  showTable();
  adopt({ ...state.plan });
}

async function readFile() {
  const [file] = $("file").files;
  if (file) takeTable({ name: file.name, content: await file.text(), at: Date.now() });
  $("file").value = "";
}

// ---- Points of a person

function click(at) {
  const { plan } = state, [x, y] = plane.at(at);
  const near = plan.added.findIndex((one) => { const [a, b] = plane.at(one); return Math.hypot(a - x, b - y) < 9; });
  if (near >= 0) plan.added.splice(near, 1);
  else {
    const [left, bottom, right, top] = state.run.frames.at(-1).box, [a, b] = at;
    if (plan.added.length >= MOST_ADDED || a < left || a > right || b < bottom || b > top) return;
    plan.added.push(at.map((v) => Number(v.toFixed(3))));
  }
  adopt(plan, undefined);
}

/** A curve drawn by hand replaces what was there before, at the places it goes over. */
function bend(path) {
  const { plan } = state, [left, , right] = state.run.frames.at(-1).box, [low, high] = state.lab.draws;
  const wide = (right - left) / DRAWN, spot = ([x]) => Math.min(Math.max(Math.round((x - left) / wide), 0), DRAWN);
  const kept = new Map(plan.added.map((one) => [spot(one), one[1]]));
  let before = null;
  for (const one of path) {
    const now = spot(one), y = Math.min(Math.max(one[1], low), high);
    // A quick hand leaves gaps, which are filled with a straight line.
    const [from, height] = before ?? [now, y];
    for (let k = 0; k <= Math.abs(now - from); k++) kept.set(from + Math.sign(now - from) * k, height + ((y - height) * k) / Math.max(Math.abs(now - from), 1));
    before = [now, y];
  }
  plan.added = [...kept].sort(([a], [b]) => a - b).map(([k, y]) => [left + k * wide, y].map((v) => Number(v.toFixed(3))));
  adopt(plan, undefined);
}

function connectDrawing(canvas, here) {
  let path = null;
  canvas.style.touchAction = "none";
  canvas.addEventListener("pointerdown", (event) => {
    if (!state.run || event.button) return;
    canvas.setPointerCapture(event.pointerId);
    play(false);
    path = [here(event)];
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!path) return;
    path.push(here(event));
    redraw();
    plane.trace(path);
  });
  canvas.addEventListener("pointerup", () => {
    if (path) bend(path);
    path = null;
  });
  canvas.addEventListener("pointercancel", () => { path = null; redraw(); });
}

function connectPlane() {
  const canvas = $("plane"), here = (event) => {
    const box = canvas.getBoundingClientRect();
    return plane.place(event.clientX - box.left, event.clientY - box.top);
  };
  canvas.style.cursor = "crosshair";
  if (state.lab.draws) connectDrawing(canvas, here);
  else canvas.addEventListener("click", (event) => { if (state.run) click(here(event)); });
  const move = (cross) => { state.cross = cross; redraw(); };
  canvas.addEventListener("blur", () => move(null));
  canvas.addEventListener("keydown", (event) => {
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key];
    if (step) {
      const [left, bottom, right, top] = state.run.frames.at(-1).box, sides = [[left, right], [bottom, top]], from = state.cross ?? [(left + right) / 2, (bottom + top) / 2];
      move(from.map((v, i) => Math.min(Math.max(v + (step[i] * (sides[i][1] - sides[i][0])) / (event.shiftKey ? 400 : 80), sides[i][0]), sides[i][1])));
    } else if (event.key === "Enter" && state.cross) state.lab.draws ? bend([state.cross]) : click(state.cross);
    else return;
    event.preventDefault();
    event.stopPropagation();
  });
}

// ---- The page

function recall() {
  try {
    const kept = JSON.parse(decodeURIComponent(location.hash.slice(1))), { lab } = state;
    if (!lab.methods.some((m) => m.name === kept.method)) return;
    const plan = planOf(kept.method);
    for (const one of [...lab.settings, ...lab.methods.find((m) => m.name === kept.method).settings]) {
      const value = kept[one.name], [least, most] = ends(one);
      const fits = one.options ? Object.hasOwn(one.options, value) : Number.isFinite(value) && value >= least && value <= most && (!one.whole || Number.isInteger(value));
      if (fits) plan[one.name] = value;
    }
    const good = (p) => Array.isArray(p) && p.length === 2 && p.every((v) => Number.isFinite(v) && Math.abs(v) <= 5);
    if (lab.clicks && Array.isArray(kept.added) && kept.added.length <= MOST_ADDED && kept.added.every(good)) plan.added = kept.added;
    state.plan = plan;
    if (kept.tab === "all") openTab($("tab-all"));
    if (kept.tab === "sense") {
      if (Array.isArray(kept.sense)) sense.recall(kept.sense);
      openTab($("tab-sense"));
    }
  } catch {
    // An address from elsewhere, or none.
  }
}

function connect() {
  const { lab } = state;
  document.title = `${lab.title} – ML-ViSSim`;
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  $("method").append(...lab.methods.map(({ name, label, about }) => element("option", { value: name, "data-about": about }, label)));
  $("method").addEventListener("change", (event) => {
    const shared = Object.fromEntries([...lab.settings.map((one) => one.name), "added"].map((one) => [one, state.plan[one]]));
    adopt(planOf(event.target.value, shared));
  });
  $("example").append(...lab.examples.map(({ label }, i) => element("option", { value: i }, label)));
  $("example").addEventListener("change", (event) => {
    const { text, method, settings } = lab.examples[event.target.value], { value } = event.target;
    // An example speaks of its own data.
    state.table = null;
    showTable();
    adopt(planOf(method, settings));
    event.target.value = value;
    $("example-text").textContent = text;
  });
  $("clicks").textContent = lab.clicks;
  $("clicks").hidden = !lab.clicks;
  $("own-table").hidden = !lab.table;
  showTable();
  $("file").addEventListener("change", readFile);
  $("no-table").addEventListener("click", () => takeTable(null));
  $("clear").addEventListener("click", () => adopt({ ...state.plan, added: [] }, undefined));
  connectPlayer({ state, play, setFrame });
  past = connectPast({ back: (plan, table) => { state.table = table; showTable(); adopt(plan); } });
  filmButton($("film"), filmOf, say);
  inspect = inspector({ name, state, plane, redraw, alone: !lab.clicks, hint: () => method().asks || "a place", body: () => ({ ...state.run.plan, ...given() }) });
  onTheme(redraw);
  readPlaces($("plane"));
  linkPlane({ canvas: $("plane"), plane, name, now: () => state.shown });
  connectTabs(() => { if (!$("panel-sense").hidden) sense.opened(); redraw(); remember(); });
  if (lab.clicks) connectPlane();
  const watcher = new ResizeObserver(redraw);
  for (const id of ["stage", "record"]) watcher.observe($(id));
}

showPages();
// A link to certain settings is there to show them, not the tour.
const shared = location.hash.length > 1;
onContext(() => { all.key = null; run(); });
if (MINE[name]) onMine(() => { if (state.shown) { showKey(state.run); drawPicture(); } });
state.lab = await get(`lab_choices/${name}`).catch((error) => { say(error.message); throw error; });
state.plan = planOf(state.lab.methods[0].name);
connect();
if (shared) recall();
showControls();
run(() => {
  setFrame(lastFrame());
  offerTour(`lab-${name}`, [
    ["#stage", state.lab.title, state.lab.about],
    ["#player", "Playback", "Play, pause or move through the steps. Every frame is a real step of the computation.", () => { play(false); setFrame(0); play(true); }],
    ["#method", "Methods", `${state.lab.methods.length} methods on the same data, each with its own settings.`],
    ["#record", "Charts", "The charts follow every step. “All methods” compares the final results."],
    ["#example", "Examples", state.lab.draws ? "Each example has a short explanation. You can also draw your own input in the picture." : state.lab.clicks ? "Each example has a short explanation. You can also click in the picture to add points." : "Each example has a short explanation of what to look for."],
  ], !shared);
});
