// The page on which two networks play against each other: one makes points, the other judges them.
import { ApiError, get, post } from "../core/api.js";
import { showChecked } from "../core/checked.js";
import { onContext } from "../core/context.js";
import { filmButton } from "../core/film.js";
import { element, short } from "../core/format.js";
import { EXAMPLES, USUAL } from "./examples.js";
import { chartTime } from "../core/linked.js";
import { $, grouped, pause, floats, say, showScores, showAbout, connectTabs, connectKeys, clock } from "../core/page.js";
import { connectPad } from "../core/pad.js";
import { showPages } from "../core/pages.js";
import { TEXT, amount, fine, pick, recall, remember, showForm, whole } from "../core/planform.js";
import { showCourse } from "../core/course.js";
import { connectPast } from "../core/past.js";
import { connectTime } from "../core/travel.js";
import { plot } from "../core/plot.js";
import { RivalScene } from "./scene.js";
import { fill } from "../core/slider.js";
import { tell } from "../core/told.js";
import { offerTour } from "../core/tour.js";
import { onTheme } from "../core/theme.js";

const many = { ...whole, ...fine };
const CONTROLS = {
  "shape-controls": [pick("shape", "Shape"), TEXT, amount("thickness", "Thickness", 0, 0.3, fine)],
  "game-controls": [
    pick("loss", "Loss"), amount("penalty", "Penalty λ", 0, 20, { ...fine, when: (plan) => plan.loss === "wgan" }), amount("steps", "Steps", 10, 10000, many),
    amount("batch", "Batch size", 8, 512, many), amount("momentum", "Momentum β₁ of both", 0, 0.99), amount("seed", "Seed", 0, 99, whole),
  ],
  "generator-controls": [amount("noise", "Noise dimensions", 2, 16, whole), amount("g_layers", "Hidden layers", 1, 5, whole), amount("g_neurons", "Neurons per layer", 2, 128, whole), amount("g_rate", "Learning rate", 0.0001, 0.1, fine)],
  "discriminator-controls": [
    amount("d_steps", "Discriminator steps per generator step", 1, 10, whole), amount("d_layers", "Hidden layers", 1, 5, whole), amount("d_neurons", "Neurons per layer", 2, 128, whole),
    amount("d_rate", "Learning rate", 0.0001, 0.1, fine), amount("d_waves", "Fourier features of the position", 0, 4, whole),
  ],
};
const SHOWN = ["real", "arrows", "sheet", "trail"];
const DRAWN = ["made", "made_opinion", "real_opinion", "push", "sheet", "sheet_opinion", "ground"];
const MEAN = 25; // steps of the smooth line of a loss

const state = { plan: structuredClone(USUAL), drawing: [], choices: null, run: null, frame: 0, playing: false };
const scene = new RivalScene($("surface"), $("labels"));
const pad = connectPad({ state, drop, play, showControls, changed, begins: "game" }), { sketch } = pad;
const unpacked = (frame) => ({ ...frame, ...Object.fromEntries(DRAWN.map((name) => [name, floats(frame[name])])) });

// ---- The game. Every change begins a new turn; what an older turn still gets is thrown away.

let turn = 0, past;
/** In the list of earlier runs, with its strokes if somebody has drawn the shape. */
const note = (run, end) => past.note({ ...run.plan, ...(run.plan.shape === "drawing" && { drawing: run.drawing }) }, { end, run });
/** Ends the game: nothing goes on that the page does not ask for. */
function drop() {
  $("cancel").hidden = true;
  return ++turn;
}

async function learn({ wait = 0, then } = {}) {
  const mine = drop();
  if (then) learn.then = then;
  document.body.setAttribute("aria-busy", "true");
  if (wait) await pause(wait);
  if (mine !== turn) return;
  try {
    const { plan, drawing } = state, begun = await post("begin_gan", { ...plan, drawing });
    if (mine !== turn) return;
    const run = { ...begun, real: floats(begun.real), frames: begun.frames.map(unpacked), losses: begun.losses, plan: { ...plan }, drawing, stopped: false };
    state.run = run;
    note(run, "");
    remember(plan, drawing);
    say("");
    sketch.setPlaces(run.real);
    scene.setRun(run);
    for (const id of ["stage", "facts", "record"]) $(id).inert = false;
    setFrame(0);
    showRun();
    // Whoever presses Play already now sees the game while it is played, everybody else its end.
    await goOn(run, mine);
    if (mine !== turn) return;
    note(run, run.state === "diverged" ? "diverged" : `distance ${run.frames.at(-1).distance.toFixed(3)}`);
    if (!state.playing && !state.frame) setFrame(run.frames.length - 1);
    redraw();
    document.body.removeAttribute("aria-busy");
    const { then: after } = learn;
    learn.then = null;
    after?.();
  } catch (error) {
    if (mine !== turn) return;
    $("cancel").hidden = true;
    document.body.removeAttribute("aria-busy");
    if (!(error instanceof ApiError)) throw error;
    say(error.message);
  }
}

/** Lets both learn, one part after the other. */
async function goOn(run, mine) {
  while (open(run)) {
    $("cancel").hidden = run.state !== "learning" || run.stopped;
    const next = await post("train_gan", { id: run.id, since: run.losses.length, frames: run.frames.length });
    if (mine !== turn) return;
    run.losses = run.losses.concat(next.losses);
    run.frames.push(...next.frames.map(unpacked));
    Object.assign(run, { state: next.state, more: next.more, step: next.step });
    showTime();
    showRun();
    drawCharts();
  }
  $("cancel").hidden = true;
  if (run.state === "diverged") say("Training diverged. Try lower learning rates.");
}

/** Whether more moments are still to come. */
const open = (run) => (run.state === "learning" && !run.stopped) || run.more;

// ---- One moment. There is nothing between two moments, so nothing is shown there.

function showTime() {
  const { run, frame } = state, { step } = run.frames[frame];
  // While both still learn, the bar has room for all that is to come.
  $("time").max = Math.max(open(run) ? run.moments - 1 : run.frames.length - 1, 1);
  $("time").value = frame;
  $("time").setAttribute("aria-valuetext", `Step ${step}`);
  fill($("time"));
  $("now").textContent = `Step ${grouped(step)} of ${grouped(run.steps)}`;
}

const showRun = () => showCourse($("time"), [state.run.frames.map(({ distance }) => distance)], { what: "the distance between the generated and the real points", places: Number($("time").max) + 1, names: ["distance to the real points"], steps: state.run.frames.map(({ step }) => step) });

function setFrame(frame) {
  const { run } = state;
  if (!run) return;
  state.frame = Math.min(Math.max(Math.round(frame), 0), run.frames.length - 1);
  scene.setFrame(state.frame);
  showTime();
  drawFacts();
  drawCharts();
}

const percent = (part) => `${Math.round(100 * part)} %`;

function drawFacts() {
  const { run, frame } = state, now = run.frames[frame], [d, g] = run.losses[now.step - 1] ?? [null, null], scores = run.plan.loss === "wgan";
  tell(now.math, now.step);
  const close = now.counts.reduce((sum, count) => sum + count, 0) / (now.made.length / 2);
  const tiles = [
    [now.distance.toFixed(3), "from generated to real points"], [run.floor.toFixed(3), "between two samples of real points"],
    [`${now.covered} of ${run.parts}`, `${run.dots ? "modes" : "parts of the shape"} covered`], [percent(close), "of the generated points lie close to it"],
  ];
  showScores(tiles);
  $("say").textContent = verdict(run, now, close);
  const answer = (value) => (scores ? short(value, 3) : percent(value));
  const rows = [
    ["Generator loss", short(g, 3)], ["Discriminator loss", short(d, 3)],
    [scores ? "Mean score of real points" : "Output for real points (mean)", answer(now.answer_real)], [scores ? "Mean score of generated points" : "Output for generated points (mean)", answer(now.answer_made)],
    ["Mean gradient on a generated point", short(now.pushed, 2)], ["Revolutions of the mean", turns(run, frame).toFixed(1)],
    ["Parameters", run.numbers.map(grouped).join(" and ")],
  ];
  showAbout(rows);
  $("ground-hint").textContent = scores
    ? "Background: the critic score. Only differences matter, so it is centred between the two point sets."
    : "Background: the discriminator output. On the pale line it is 0.5.";
  $("sheet-hint").hidden = !$("sheet").checked;
  $("sheet-hint").textContent = `The grid is a regular grid in noise space from −1 to 1.${run.plan.noise > 2 ? ` It varies the first two noise dimensions, the other ${run.plan.noise - 2} are 0.` : ""}`;
}

/** How often the middle of the made points has gone round the origin, one way or the other. */
function turns(run, last) {
  let angle = 0, low = 0, high = 0;
  for (let k = 1; k <= last; k++) {
    const [[a, b], [c, d]] = [run.frames[k - 1].middle, run.frames[k].middle];
    angle += Math.atan2(a * d - b * c, a * c + b * d);
    [low, high] = [Math.min(low, angle), Math.max(high, angle)];
  }
  return (high - low) / (2 * Math.PI);
}

function verdict(run, now, close) {
  const { floor, floor_worst: worst, parts, dots } = run, what = dots ? "dots" : "parts of the shape", ratio = now.distance / floor;
  if (!now.step) return "Untrained: the generator maps all noise to one small cluster.";
  if (now.pushed < 1e-3 && ratio > 3) return "The discriminator separates the points perfectly. Its output is saturated, the gradient is almost zero, and the generator cannot learn.";
  if (now.covered <= parts / 2 && close > 0.6) return `Mode collapse: the points are realistic but cover only ${now.covered} of ${parts} ${what}.`;
  if (now.covered < parts) return `${now.covered} of ${parts} ${what} are covered, and ${percent(close)} of the points lie close to the shape.`;
  if (now.distance <= worst) return `All ${parts} ${what} are covered, and the distance to the real points is as small as between two samples of real points.`;
  return `All ${parts} ${what} are covered. The distance to the real points is ${ratio.toFixed(1)} times that between two samples of real points.`;
}

function drawCharts() {
  const { run, frame } = state;
  if (!run) return;
  const cursor = run.frames[frame].step, more = { cursor, tooltip: true, time: time(run.frames.map(({ step }) => step)) }, x = { title: "Step", range: [0, run.steps] };
  if (!$("panel-loss").hidden) {
    const lines = [["discriminator", "var(--run-1)", 0], ["generator", "var(--run-2)", 1]].flatMap(([name, color, i]) => {
      const every = run.losses.map((pair) => pair[i]);
      let sum = 0;
      const mean = every.map((value, k) => { sum += value - (every[k - MEAN] ?? 0); return [k + 1, sum / Math.min(k + 1, MEAN)]; });
      return [{ name: `${name}, this step`, color, points: every.map((value, k) => [k + 1, value]), faded: true }, { name: `${name}, mean of ${MEAN} steps`, color, points: mean }];
    });
    const same = run.plan.loss === "wgan" ? [] : [{ axis: "y", at: 2 * Math.log(2), name: "discriminator output 0.5" }];
    plot($("loss"), { x, y: { title: "Loss" }, lines, references: same, ...more });
  }
  if (!$("panel-distance").hidden) {
    plot($("distance"), { x, y: { title: "Sliced Wasserstein distance", log: true }, lines: [{ name: "generated points", color: "var(--run-2)", points: run.frames.map(({ step, distance }) => [step, distance]) }], references: [{ axis: "y", at: run.floor, name: "real points" }], ...more });
  }
  if (!$("panel-shares").hidden) {
    plot($("covered"), { x, y: { title: run.dots ? "Modes covered" : "Parts covered", range: [0, run.parts] }, lines: [{ name: "covered", color: "var(--run-2)", points: run.frames.map(({ step, covered }) => [step, covered]) }], ...more });
    drawShares(run, run.frames[frame]);
  }
}

/** How many made points lie close to every part, next to an even share. */
function drawShares(run, { counts, made }) {
  const total = made.length / 2, fair = total / run.parts, most = Math.max(2 * fair, ...counts);
  const bars = counts.map((count, i) => element("div", { class: count >= fair / 4 ? "bar" : "bar missed", title: `${count} points` }, element("i", { style: `height:${(100 * count) / most}%` }), element("span", {}, String(i + 1))));
  $("shares").replaceChildren(element("p", { class: "title" }, "Generated points near each part"), ...bars, element("p", { class: "axis" }, run.dots ? "Mode, counted from the right" : "Part, along the strokes"));
  const { offsetHeight: high } = bars[0];
  $("shares").append(element("div", { class: "fair", title: `Uniform share: ${Math.round(fair)} points`, style: `bottom:${34 + (high * fair) / most}px` }));
}

function redraw() {
  if (state.run) setFrame(state.frame);
}

// ---- Playback

let due = 0;
const moving = clock((passed) => {
  const { run: game } = state, last = game.frames.length - 1;
  due += (passed / 1000) * Number($("speed").value);
  const steps = Math.floor(due);
  if (steps && state.frame < last) setFrame(Math.min(state.frame + steps, last));
  // At the newest moment it waits for the next one, as long as both still learn.
  due = state.frame < last ? due - steps : Math.min(due, 1);
  if (state.frame >= last && !open(game)) play(false);
  return state.playing;
});
function play(on) {
  const { run: game } = state;
  state.playing = on && !!game;
  if (!state.playing) return moving(false);
  if (state.frame >= game.frames.length - 1 && !open(game)) setFrame(0);
  due = 0;
  moving(true);
}

const time = chartTime({ state, play, setFrame });

function goTo(frame) {
  play(false);
  setFrame(frame);
}

/** The game from its beginning, as it is looked at. */
function gameFilm() {
  const { run } = state;
  if (!run) return null;
  play(false);
  setFrame(0);
  const words = () => {
    const now = run.frames[state.frame];
    return [
      { color: "--run-2", text: `Generator, step ${grouped(now.step)}: ${now.covered} of ${run.parts} ${run.dots ? "dots" : "parts"}, distance ${now.distance.toFixed(3)}` },
      { color: "--run-1", text: run.plan.loss === "wgan" ? `Critic: score difference ${short(now.answer_real - now.answer_made, 2)}` : `Discriminator output for generated points: ${percent(now.answer_made)}` },
    ];
  };
  return { scene, words, play: () => play(true), over: () => !state.playing, gone: () => state.run !== run };
}

// ---- Settings

function changed({ wait = 250, name } = {}) {
  $("example").value = "";
  $("example-text").textContent = "";
  if (name === "loss") showControls();
  play(false);
  learn({ wait: name === "text" ? 600 : wait });
}

function showControls() {
  showForm(CONTROLS, state.plan, state.choices, (name) => (name === "shape" ? pad.choose() : changed({ name })));
  pad.showHint();
}

function setLook(name) {
  for (const radio of document.getElementsByName("look")) radio.checked = radio.value === name;
  $("opinion").hidden = name === "hills";
  scene.setFlat(name === "flat");
}

function setShown(name, on) {
  $(name).checked = on;
  scene.show({ [name]: on });
  if (state.run) drawFacts();
}

function connect() {
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  $("example").append(...EXAMPLES.map(([label], i) => element("option", { value: i }, label)));
  $("example").addEventListener("change", (event) => {
    const [, text, plan, { look = "flat", show = [] } = {}] = EXAMPLES[event.target.value];
    state.plan = structuredClone({ ...USUAL, ...plan });
    showControls();
    $("example-text").textContent = text;
    play(false);
    setLook(look);
    for (const name of SHOWN) setShown(name, name === "real" || show.includes(name));
    learn();
  });
  $("cancel").addEventListener("click", () => { state.run.stopped = true; $("cancel").hidden = true; });
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => goTo(0));
  connectTime((by) => goTo(state.frame + by), { rate: () => Number($("speed").value) });
  past = connectPast({ back: ({ drawing = state.drawing, ...plan }) => { Object.assign(state, { plan, drawing }); sketch.strokes = drawing; sketch.draw(); showControls(); changed({ wait: 0 }); } });
  $("time").addEventListener("input", (event) => goTo(event.target.valueAsNumber));
  $("whole").addEventListener("click", () => scene.whole());
  for (const radio of document.getElementsByName("look")) radio.addEventListener("change", () => setLook(radio.value));
  for (const name of SHOWN) $(name).addEventListener("change", () => setShown(name, $(name).checked));
  filmButton($("film"), gameFilm, say);
  connectTabs(drawCharts);
  connectKeys({ " ": () => play(!state.playing), ArrowRight: () => goTo(state.frame + 1), ArrowLeft: () => goTo(state.frame - 1), r: () => goTo(0), 0: () => scene.whole() }, () => state.run, (key, down) => scene.cameras.press(key, down));
  onTheme(() => { scene.recolour(); sketch.draw(); if (state.run) { scene.setRun(state.run); redraw(); } });
  new ResizeObserver(drawCharts).observe($("record"));
}

const TOUR = [
  ["#stage", "Generator and discriminator", "The generator maps noise to the orange points. The discriminator is trained to separate them from the real, blue ones. Background: blue where it predicts real, orange where it predicts generated."],
  ["#player", "Adversarial training", "Both networks are updated in turns: the generator moves its points to where the discriminator predicts real, and the discriminator adapts. You can go back to any step."],
  ["#view", "Views", "“Hills” shows the discriminator output as a surface. “Gradients” shows the training signal of the generator, “Noise grid” how it deforms a square into the shape.", () => setLook("hills")],
  ["#pad-frame", "Real data", "Draw a shape, choose one, or type a word. Both networks are then trained from scratch."],
  ["#example", "Failure modes", "GAN training is unstable. The examples show mode collapse, a vanishing gradient, and oscillation.", () => setLook("flat")],
];

showPages();
showChecked({ subject: "page gan" });
state.choices = await get("gan_choices").catch((error) => { say(error.message); throw error; });
// A link to certain settings is there to show them, not the tour.
const shared = location.hash.length > 1;
if (shared) state.drawing = recall(CONTROLS, state.plan, state.choices);
sketch.strokes = state.drawing;
showControls();
connect();
onContext(() => learn());
learn();
offerTour("two-rivals", TOUR, !shared);
