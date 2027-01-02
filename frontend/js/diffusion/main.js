// The page on which a diffusion model learns a shape and makes new points of it out of noise.
import { ApiError, get, post } from "../core/api.js";
import { showChecked } from "../core/checked.js";
import { onContext } from "../core/context.js";
import { WITHIN } from "../core/transport.js";
import { Cloud, colours } from "./cloud.js";
import { EXAMPLES, USUAL } from "./examples.js";
import { filmButton } from "../core/film.js";
import { element, short } from "../core/format.js";
import { chartTime } from "../core/linked.js";
import { $, grouped, pause, floats, say, showScores, showAbout, connectTabs, connectKeys, showPlaying } from "../core/page.js";
import { showCourse } from "../core/course.js";
import { connectPast } from "../core/past.js";
import { connectTime } from "../core/travel.js";
import { plot } from "../core/plot.js";
import { connectPad } from "../core/pad.js";
import { showPages } from "../core/pages.js";
import { trainOnCard } from "./card.js";
import { TEXT, amount, fine, pick, recall, remember, showForm, whole } from "../core/planform.js";
import { drawPoints } from "../core/sketch.js";
import { fill } from "../core/slider.js";
import { tell } from "../core/told.js";
import { offerTour } from "../core/tour.js";
import { onTheme } from "../core/theme.js";

const CONTROLS = {
  "shape-controls": [
    pick("shape", "Shape"), TEXT, amount("thickness", "Thickness", 0, 0.3, fine),
    amount("rows", "Training points", 5, 10000, { ...whole, fine: true }), amount("data_seed", "Seed of the points", 0, 99, whole),
  ],
  "walk-controls": [
    pick("kind", "Sampler"), amount("walk_steps", "Steps", 1, 200, whole), amount("points", "Points", 100, 2000, whole), amount("walk_seed", "Seed of the noise", 0, 99, whole),
  ],
  "noise-controls": [pick("schedule", "Noise schedule"), amount("noise_steps", "Noise steps", 5, 200, whole)],
  "network-controls": [amount("layers", "Hidden layers", 1, 6, whole), amount("neurons", "Neurons per layer", 2, 256, whole), amount("waves", "Fourier features of the position", 0, 5, whole)],
  "training-controls": [
    amount("steps", "Training steps", 10, 10000, { ...whole, fine: true }), amount("batch", "Batch size", 8, 1024, { ...whole, fine: true }),
    amount("rate", "Learning rate", 0.0001, 0.1, fine), amount("seed", "Seed of the training", 0, 99, whole),
  ],
};
const WALK = CONTROLS["walk-controls"].map((control) => control.name);

const state = { plan: structuredClone(USUAL), drawing: [], choices: null, job: null, loss: [], moment: 0, walk: null, noise: null, playing: false, way: "back" };
const walks = new Map();
const cloud = new Cloud($("surface"), $("labels"));
const pad = connectPad({ state, drop, play, showControls, changed, begins: "training" }), { sketch } = pad;

// ---- Training. Every change begins a new turn; what an older turn still gets is thrown away.

let turn = 0, past;
/** In the list of earlier runs, with its strokes if somebody has drawn the shape. */
const note = (end) => { const { plan, drawing, walk } = state; past.note({ ...plan, ...(plan.shape === "drawing" && { drawing }) }, { end, run: end && { walk } }); };
/** Ends the training: nothing goes on that the page does not ask for. */
function drop() {
  $("learning").hidden = true;
  return ++turn;
}

/** `same` keeps the network as it is, also a stopped one, and only lets it lead other walks. */
async function learn({ wait = 0, then, same = false } = {}) {
  const mine = drop();
  if (then) learn.then = then;
  document.body.setAttribute("aria-busy", "true");
  if (wait) await pause(wait);
  if (mine !== turn) return;
  try {
    const { plan, drawing } = state, job = await post("begin_diffusion", { ...plan, drawing });
    if (mine !== turn) return;
    walks.clear();
    Object.assign(state, { job, loss: job.loss, moment: -1, shown: null, stopped: same && state.stopped && job.id === state.job?.id });
    remember(plan, drawing);
    note("");
    say("");
    const noise = await post("noise_diffusion", { id: job.id, points: plan.points });
    if (mine !== turn) return;
    state.noise = { ...noise, path: floats(noise.path), most: plan.noise_steps, count: noise.points };
    const real = state.noise.path.subarray(0, 2 * noise.points);
    sketch.setPlaces(real);
    cloud.setReal(real);
    for (const id of ["stage", "facts", "record"]) $(id).inert = false;
    if (await goOn(mine)) await finish(mine);
  } catch (error) {
    if (mine !== turn) return;
    $("learning").hidden = true;
    document.body.removeAttribute("aria-busy");
    if (!(error instanceof ApiError)) throw error;
    say(error.message);
  }
}

/** Trains one part after the other and shows what the network can do so far. */
async function goOn(mine) {
  let seen = -1;
  if (WITHIN && state.job.state === "learning" && !state.job.step && !state.stopped) {
    const showStep = (step) => {
      $("learning").hidden = false;
      $("learned").value = step / state.job.steps;
      $("learning-text").textContent = `Step ${grouped(step)} of ${grouped(state.job.steps)} (GPU)`;
    };
    const taken = await trainOnCard(state.job, showStep, () => mine !== turn || state.stopped).catch((error) => { console.warn(error); });
    if (mine !== turn) return false;
    // Without a card, or if it fails, Python trains as before.
    if (taken) Object.assign(state, { job: taken, loss: taken.loss });
  }
  while (state.job.state === "learning" && !state.stopped) {
    const { job } = state, newest = job.moments.length - 1;
    $("learning").hidden = false;
    $("learned").value = job.step / job.steps;
    $("learning-text").textContent = `Step ${grouped(job.step)} of ${grouped(job.steps)}`;
    if (newest > seen) await showMoment(seen = newest, mine, !state.playing);
    if (mine !== turn) return false;
    const next = await post("train_diffusion", { id: job.id, since: state.loss.length });
    if (mine !== turn) return false;
    state.loss = state.loss.concat(next.loss);
    state.job = next;
    if (!$("panel-loss").hidden) drawCharts();
  }
  $("learning").hidden = true;
  if (state.job.state === "diverged") say("Training diverged. Try a lower learning rate.");
  return true;
}

async function finish(mine) {
  const last = state.job.moments.length - 1;
  await showMoment(last, mine, true);
  if (mine !== turn) return;
  note(state.job.state === "diverged" ? "diverged" : `distance ${state.walk.distance.at(-1).toFixed(3)}`);
  document.body.removeAttribute("aria-busy");
  const { then } = learn;
  learn.then = null;
  then?.();
  $("strip").setAttribute("aria-busy", "true");
  for (let moment = 0; moment <= last; moment++) {
    await walkOf(moment).catch(() => {});
    if (mine !== turn) return;
    drawStrip();
  }
  $("strip").removeAttribute("aria-busy");
}

// ---- One moment of the training

/** The way of all points from noise to the shape, led by the network of one moment. */
async function walkOf(moment) {
  const kept = walks.get(moment);
  if (kept) return kept;
  const { job } = state, { kind, walk_steps, points, walk_seed } = state.plan;
  const walk = await post("walk_diffusion", { id: job.id, moment, kind, walk_steps, points, walk_seed });
  const path = floats(walk.path), most = state.plan.noise_steps;
  const whole = { ...walk, path, most, count: points, colour: colours(path, points) };
  if (job.id === state.job.id && WALK.every((name) => state.plan[name] === { kind, walk_steps, points, walk_seed }[name])) walks.set(moment, whole);
  return whole;
}

async function showMoment(moment, mine = turn, atEnd = false) {
  const walk = await walkOf(moment);
  if (mine !== turn) return;
  const again = state.walk, end = atEnd || !again || state.frame >= again.levels.length - 1;
  Object.assign(state, { moment, walk, shown: null });
  $("moment").max = state.job.moments.length - 1;
  $("moment").value = moment;
  $("moment").setAttribute("aria-valuetext", `${walk.step} steps`);
  fill($("moment"));
  $("moment-text").textContent = `${grouped(walk.step)} steps`;
  if (state.way === "back") {
    cloud.setWalk(walk);
    setFrame(end ? walk.levels.length - 1 : state.frame);
  } else if (cloud.walk !== state.noise) {
    cloud.setWalk(state.noise);
    setFrame(state.noise.levels.length - 1);
  }
  drawStrip();
  drawCharts();
  loadArrows();
}

async function loadArrows() {
  const { walk, job, moment, way } = state, wanted = $("arrows").checked && way === "back";
  $("arrow-hint").hidden = !wanted;
  cloud.show({ arrows: wanted });
  if (!wanted) return;
  if (!walk.field) {
    const field = await post("arrows_diffusion", { id: job.id, moment, walk_steps: state.plan.walk_steps }).catch(() => null);
    if (!field) return;
    walk.field = { ...field, noise: floats(field.noise) };
  }
  if (cloud.walk === walk) cloud.setField(walk.field);
}

// ---- One step of a walk. There is nothing between two steps, so nothing is shown there.

const played = () => (state.way === "back" ? state.walk : state.noise);

function setFrame(frame) {
  const walk = played();
  if (!walk) return;
  const last = walk.levels.length - 1, k = Math.min(Math.max(Math.round(frame), 0), last), t = walk.levels[k];
  state.frame = k;
  $("time").max = last;
  if (state.painted !== walk) {
    state.painted = walk;
    showCourse($("time"), [walk.distance ?? walk.kept.map((kept) => 1 - kept)], { what: walk.distance ? "the distance between the generated and the real points" : "how much of the points is noise",
      names: [walk.distance ? "distance to the real points" : "share of noise"] });
  }
  $("time").value = k;
  $("time").setAttribute("aria-valuetext", `Step ${k} of ${last}`);
  fill($("time"));
  cloud.setFrame(k);
  $("now").textContent = `t = ${t} · ${Math.round(100 * (1 - walk.kept[k]))} % noise`;
  if (state.shown === `${state.way} ${k}`) return;
  state.shown = `${state.way} ${k}`;
  drawFacts(k);
}

function drawFacts(k) {
  const { job, walk, moment, way, noise } = state, now = played(), learned = job.moments[moment];
  tell(now.math?.[k - 1], k);
  const { floor } = walk, end = walk.distance.at(-1);
  showScores([[end.toFixed(3), "from generated points"], [floor.mean.toFixed(3), "between two samples of real points"]]);
  $("say").textContent = verdict(walk, learned);
  const back = way === "back", rows = [
    back ? ["Sampling step", `${k} of ${now.levels.length - 1}`] : ["Noise added", `${k} of ${now.levels.length - 1} times`],
    ...(back ? [["Distance moved in this step", short(walk.distance[k], 3)]] : []),
    ["Distance to the shape, generated", short(walk.off, 2)], ["Distance to the shape, real", short(walk.floor_off, 2)],
    ["Training loss", short(learned.loss_own, 4)], ["Test loss", short(learned.loss_new, 4)], ["Lowest possible training loss", short(job.lowest_loss, 4)],
    ["Parameters", grouped(job.numbers)],
  ];
  showAbout(rows);
  const line = (name, color, part) => ({ name, color, points: noise.kept.map((a, t) => [t, Math.sqrt(part(a))]) });
  plot($("mix"), { x: { title: "Noise step t", range: [0, noise.most] }, y: { title: "", range: [0, 1] }, lines: [line("shape", "var(--run-1)", (a) => a), line("noise", "var(--run-2)", (a) => 1 - a)], cursor: now.levels[k], tooltip: true, time: time(now.levels) });
  if (!$("panel-distance").hidden) drawCharts();
}

function verdict({ distance, floor, off, floor_off: real }, { step, loss_own: own, loss_new: fresh }) {
  const end = distance.at(-1);
  if (!step) return "Untrained. The predictions are only clipped to the range of the real points.";
  if (fresh > 1.25 * own) return "Overfitting: it reproduces the few training points instead of the shape.";
  const thick = off > 2 * real ? ` The generated points are ${(off / real).toFixed(1)} times as far from the shape as real ones.` : "";
  if (end <= floor.worst) return `As close to the real points as two samples of real points are to each other.${thick}`;
  return `${(end / floor.mean).toFixed(1)} times the distance between two samples of real points.`;
}

function drawCharts() {
  const { job, loss, walk, moment } = state;
  if (!job || !walk) return;
  if (!$("panel-loss").hidden) {
    const at = (name, color, key) => ({ name, color, points: job.moments.map((m) => [m.step, m[key]]) });
    const lines = [at("training points", "var(--run-1)", "loss_own"), at("test points", "var(--run-2)", "loss_new")];
    plot($("loss"), {
      x: { title: "Training step", range: [0, job.steps] }, y: { title: "MSE of the predicted noise", log: true },
      lines: [{ name: "this step", color: "var(--soft)", points: loss.map((value, k) => [k + 1, value]), faded: true }, ...lines],
      dots: lines.map(({ points, color }) => ({ points, color, radius: 3 })),
      references: [{ axis: "y", at: job.lowest_loss, name: "lowest possible" }], cursor: job.moments[moment]?.step, tooltip: true,
    });
  }
  if (!$("panel-distance").hidden) {
    plot($("distance"), {
      x: { title: "Sampling step", range: [0, walk.levels.length - 1] }, y: { title: "Distance to real points", log: true },
      lines: [{ name: "generated points", color: "var(--run-1)", points: walk.distance.map((value, k) => [k, value]) }],
      references: [{ axis: "y", at: walk.floor.mean, name: "real points" }], cursor: state.way === "back" ? state.frame : undefined, tooltip: true, time: state.way === "back" ? time(walk.levels.map((_, k) => k)) : undefined,
    });
  }
}

/** The small pictures show the range of the real points and a little more. */
function stripReach() {
  const most = 1.1 * state.noise.path.subarray(0, 2 * state.noise.count).reduce((high, value) => Math.max(high, Math.abs(value)), 0);
  return [most, most];
}

/** One small picture for every moment of the training. */
function drawStrip() {
  const { job, moment } = state, strip = $("strip");
  if (strip.dataset.job !== job.id || strip.children.length !== job.moments.length) {
    strip.dataset.job = job.id;
    strip.replaceChildren(...job.moments.map(({ step }, k) => element("button", { type: "button", onclick: () => { play(false); turnless(k); } }, element("canvas"), element("span", {}, `${grouped(step)} steps`), element("small", {}, "\u00a0"))));
  }
  if ($("panel-strip").hidden) return;
  const reach = stripReach();
  [...strip.children].forEach((button, k) => {
    button.setAttribute("aria-pressed", k === moment);
    const walk = walks.get(k), [canvas, , distance] = button.children;
    if (!walk) return;
    drawPoints(canvas, walk.path.subarray(-2 * walk.count), walk.colour, reach, canvas.clientWidth > 160 ? 1.1 : 0.8);
    distance.textContent = `distance ${walk.distance.at(-1).toFixed(3)}`;
  });
}

const turnless = (moment) => showMoment(moment).catch((error) => say(error.message));

function redraw() {
  if (!state.walk) return;
  state.shown = null;
  setFrame(state.frame);
  drawStrip();
  drawCharts();
}

// ---- Playback

let moving;
/** Steps per second. */
const rate = () => Math.min(Math.max(((played()?.levels.length ?? 1) - 1) / 3.4, 4), 60) * Number($("speed").value);
function play(on, then) {
  state.playing = on;
  cancelAnimationFrame(moving);
  showPlaying(on);
  if (!on || !played()) return;
  if (state.frame >= played().levels.length - 1) setFrame(0);
  const from = state.frame, begun = performance.now();
  const tick = (now) => {
    const last = played().levels.length - 1, pace = rate();
    const k = Math.min(from + Math.max(Math.floor(((now - begun) / 1000) * pace), 0), last);
    if (k !== state.frame) setFrame(k);
    if (k < last) return void (moving = requestAnimationFrame(tick));
    play(false);
    then?.();
  };
  moving = requestAnimationFrame(tick);
}

const time = chartTime({ state, play, setFrame, run: () => played() });

function goTo(frame) {
  play(false);
  setFrame(frame);
}

// ---- Settings

function changed({ wait = 250, name } = {}) {
  $("example").value = "";
  $("example-text").textContent = "";
  play(false);
  learn({ wait: name === "text" ? 600 : wait, same: WALK.includes(name) });
}

function showControls() {
  showForm(CONTROLS, state.plan, state.choices, (name) => (name === "shape" ? pad.choose() : changed({ name })));
  pad.showHint();
}

function setLook(name) {
  for (const radio of document.getElementsByName("look")) radio.checked = radio.value === name;
  cloud.setSpace(name === "time");
}

function setWay(name) {
  for (const radio of document.getElementsByName("way")) radio.checked = radio.value === name;
  state.way = name;
  $("arrows").disabled = $("moment").disabled = name === "forth";
  if (!state.walk) return;
  play(false);
  cloud.setWalk(played());
  setFrame(played().levels.length - 1);
  loadArrows();
  drawCharts();
}

function connect() {
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  $("example").append(...EXAMPLES.map(([label], i) => element("option", { value: i }, label)));
  $("example").addEventListener("change", (event) => {
    const [, text, plan, look = "flat"] = EXAMPLES[event.target.value];
    state.plan = structuredClone({ ...USUAL, ...plan });
    showControls();
    $("example-text").textContent = text;
    play(false);
    setWay("back");
    learn({ then: () => setLook(look) });
  });
  $("cancel").addEventListener("click", () => { state.stopped = true; $("learning").hidden = true; });
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => goTo(0));
  connectTime((by) => goTo(state.frame + by), { rate });
  past = connectPast({ back: ({ drawing = state.drawing, ...plan }) => { Object.assign(state, { plan, drawing }); sketch.strokes = drawing; sketch.draw(); showControls(); changed({ wait: 0 }); } });
  $("time").addEventListener("input", (event) => goTo(event.target.valueAsNumber));
  $("moment").addEventListener("input", (event) => { fill($("moment")); play(false); turnless(event.target.valueAsNumber); });
  for (const radio of document.getElementsByName("way")) radio.addEventListener("change", () => setWay(radio.value));
  for (const radio of document.getElementsByName("look")) radio.addEventListener("change", () => setLook(radio.value));
  for (const name of ["paths", "real"]) $(name).addEventListener("change", () => cloud.show({ [name]: $(name).checked }));
  $("arrows").addEventListener("change", loadArrows);
  filmButton($("film"), walkFilm, say);
  connectTabs(() => { if (state.job) drawStrip(); drawCharts(); });
  connectKeys({ " ": () => play(!state.playing), ArrowRight: () => goTo(state.frame + 1), ArrowLeft: () => goTo(state.frame - 1), r: () => goTo(0) }, played);
  onTheme(() => {
    cloud.recolour();
    if (!state.noise) return;
    for (const walk of walks.values()) walk.colour = colours(walk.path, walk.count);
    cloud.setReal(state.noise.path.subarray(0, 2 * state.noise.count));
    const { walk, field } = cloud;
    if (walk) cloud.setWalk(walk);
    if (field) cloud.setField(field);
    sketch.draw();
    redraw();
  });
  const watcher = new ResizeObserver(redraw);
  for (const id of ["record", "mix"]) watcher.observe($(id));
}

/** The walk from its beginning, as it is looked at. */
function walkFilm() {
  if (!played()) return null;
  play(false);
  setFrame(0);
  const from = played(), noisy = () => Math.round(100 * (1 - from.kept[state.frame]));
  const words = () => [
    { color: "--run-1", text: `Step ${state.frame} of ${from.levels.length - 1}: ${noisy()} % noise` },
    ...(state.way === "back" ? [{ color: "--run-2", text: `${from.distance[state.frame].toFixed(3)} from real points, after ${grouped(from.step)} training steps` }] : []),
  ];
  return { scene: cloud, words, play: () => play(true), over: () => !state.playing, gone: () => played() !== from };
}

const TOUR = [
  ["#stage", "Sampling from noise", "A small network is trained in the browser. Then a thousand points start as Gaussian noise. At every step the network predicts the noise, and a part of it is removed."],
  ["#player", "Two sliders", "The upper slider moves through the sampling steps, from noise to shape. The lower one selects an earlier state of the training.", () => { if (state.walk) play(true); }],
  ["#pad-frame", "Training data", "Draw your own shape here, choose one, or type a word. The network is then trained from scratch."],
  ["#view", "Views", "“Through time” uses the noise step as the third axis: every line is the path of one point. “Shape → noise” shows the forward process.", () => setLook("time")],
  ["#scores", "Evaluation", "The distance between generated and real points, compared with the distance between two samples of real points. If both are similar, the distribution is learned."],
];

showPages();
showChecked({ subject: "page diffusion" });
state.choices = await get("diffusion_choices").catch((error) => { say(error.message); throw error; });
// A link to certain settings is there to show them, not the tour.
const shared = location.hash.length > 1;
if (shared) state.drawing = recall(CONTROLS, state.plan, state.choices);
sketch.strokes = state.drawing;
showControls();
connect();
onContext(() => learn());
learn();
offerTour("diffusion", TOUR, !shared);
