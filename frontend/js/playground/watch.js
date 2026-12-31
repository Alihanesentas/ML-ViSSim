// How two models of a test learn its first split, next to each other and step by step.
import { ApiError, post } from "../core/api.js";
import { element, short } from "../core/format.js";
import { $ } from "../core/page.js";
import { plot } from "../core/plot.js";
import { fill } from "../core/slider.js";

const LAST = 39, PACE = 110, MOST_DOTS = 500;
const STEP = { steps: (at, last) => `step ${at} of ${last}`, trees: (at, last) => `${at} of ${last} trees`, depth: (at, last) => `depth ${at} of ${last}`, "": () => "found in one step" };
const TITLES = { steps: "Step", trees: "Trees", depth: "Depth" };

// `now()` gives what is watched, or null: { run, about, own, rival, column, body, figure }. The place of the slider goes from 0 to LAST.
let page, place = LAST, timer = null, turn = 0;

export function connectWatch(given) {
  page = given;
  fill($("watch-time"));
  $("watch-time").addEventListener("input", () => { pause(); go($("watch-time").valueAsNumber); });
  $("watch-play").addEventListener("click", () => (timer ? pause() : play()));
  $("watch-column").addEventListener("change", (event) => page.choose(event.target.value));
}

function play() {
  if (place === LAST) go(0);
  timer = setInterval(() => { go(place + 1); if (place === LAST) pause(); }, PACE);
  $("watch-play").textContent = "Pause";
}

export function pause() {
  clearInterval(timer);
  timer = null;
  $("watch-play").textContent = "Play";
}

function go(to) {
  place = to;
  $("watch-time").value = to;
  $("watch-time").setAttribute("aria-valuetext", $("watch-own").querySelector(".at").textContent);
  fill($("watch-time"));
  draw();
}

/** Learns the first split once more with every step kept, unless that was done before. */
export async function showWatch() {
  const now = page.now(), mine = ++turn;
  if (!now) return pause();
  const { run, about, own, rival, column, body } = now, names = Object.keys(about.columns), known = (run.watched ??= new Map());
  $("watch-column").replaceChildren(...names.map((name) => element("option", { value: name, selected: name === column }, name)));
  $("watch-column").parentElement.hidden = names.length < 2;
  $("watch-says").textContent = `The first of ${about.splits} splits. The line is what a model says, a dot is a row, and the strong dots are the rows held back.${names.length > 1 ? ` All columns but ${column} stay in their middle.` : ""}`;
  for (const [id, model] of [["watch-own", own], ["watch-rival", rival]]) {
    const key = keyOf(model, column);
    $(id).hidden = !model;
    if (!model || known.has(key)) continue;
    $(id).querySelector(".at").textContent = "learning once more";
    try {
      const told = await post("watch_model", { ...body, watch: model.name, column, begun: run.begun, ...(model.name === "own" ? {} : { values: model.values }) });
      known.set(key, told);
    } catch (error) {
      if (!(error instanceof ApiError)) throw error;
      known.set(key, { says: error.message });
    }
    if (mine !== turn) return;
  }
  draw();
}

const keyOf = (model, column) => model && JSON.stringify([model.name, model.values, column]);

/** Not more dots than one can see, and always the same ones. */
const some = (rows) => rows.filter((_, i) => i % Math.ceil(rows.length / MOST_DOTS) === 0);

function draw() {
  const now = page.now();
  if (!now) return;
  const { run, about, own, rival, column, figure } = now, xs = about.columns[column], held = new Set(run.held);
  const rows = xs.map((_, i) => i), dots = (list) => some(list).map((i) => [xs[i], about.y[i]]);
  const seen = dots(rows.filter((i) => !held.has(i))), unseen = dots(run.held);
  const both = [[own, "watch-own", "var(--run-1)"], [rival, "watch-rival", "var(--run-2)"]].map(([model, id, color]) => ({ model, color, host: $(id), told: run.watched?.get(keyOf(model, column)) }));
  const lasts = both.flatMap(({ told }) => (told?.frames ? [told.frames.at(-1)] : [])), errors = both.flatMap(({ told }) => (told?.frames ?? []).flatMap((one) => [one.seen, one.new]));
  // A model that begins far off would press all that comes later against the axis.
  const high = Math.min(Math.max(...errors), 2.5 * Math.max(...lasts.flatMap((one) => [one.seen, one.new]))) || 1;
  const low = Math.min(...about.y), top = Math.max(...about.y), room = 0.12 * (top - low || 1);
  for (const { model, color, host, told } of both) {
    if (!model) continue;
    host.style.setProperty("--run", color);
    host.querySelector(".who").textContent = model.label;
    const [at, sums, curve, course] = [".at", ".sums", ".curve", ".course"].map((name) => host.querySelector(name));
    if (!told?.frames) {
      at.textContent = told?.says ?? at.textContent;
      sums.textContent = "";
      if (told) for (const svg of [curve, course]) svg.replaceChildren();
      continue;
    }
    const { frames, word, places } = told, frame = frames[Math.round((place / LAST) * (frames.length - 1))], end = frames.at(-1).at;
    at.textContent = STEP[word](frame.at, end);
    sums.textContent = `${about.classes ? "Wrong" : "Error"}: ${figure(frame.seen)} on learned rows, ${figure(frame.new)} on new ones`;
    plot(curve, {
      x: { title: column }, y: { title: "y", range: [low - room, top + room] },
      dots: [{ points: seen, color: "var(--soft)", radius: 2, opacity: 0.45 }, { points: unseen, color: "var(--ink)", radius: 2.5, opacity: 0.8 }],
      lines: [{ name: model.label, color, points: places.map((x, i) => [x, frame.line[i]]) }],
    });
    const many = word === "steps" && end > 30, from = many ? frames.filter((one) => one.at) : frames;
    course.style.display = from.length < 2 ? "none" : "";
    if (from.length < 2) continue;
    plot(course, {
      x: { title: TITLES[word], log: many }, y: { title: about.classes ? "Share wrong" : "Error", range: [0, 1.05 * high] }, legend: true,
      lines: [{ name: "learned rows", color: "var(--soft)", points: from.map((one) => [one.at, one.seen]) }, { name: "new rows", color, points: from.map((one) => [one.at, one.new]) }],
      cursor: many ? Math.max(frame.at, 1) : frame.at,
    });
  }
}
