// The page on which two networks play against each other: one makes points, the other judges them.
import { ApiError, get, post } from "./api.js";
import { calm } from "./camera.js";
import { filmButton } from "./film.js";
import { element, short } from "./format.js";
import { EXAMPLES, USUAL } from "./ganexamples.js";
import { showPages } from "./pages.js";
import { TEXT, amount, fine, pick, recall, remember, showForm, whole } from "./planform.js";
import { plot } from "./plot.js";
import { RivalScene } from "./rivalscene.js";
import { Sketch } from "./sketch.js";
import { fill } from "./slider.js";
import { offerTour } from "./tour.js";

const $ = (id) => document.getElementById(id);
const many = { ...whole, ...fine };
const CONTROLS = {
  "shape-controls": [pick("shape", "Shape"), TEXT, amount("thickness", "Thickness", 0, 0.3, fine)],
  "game-controls": [
    pick("loss", "Loss"), amount("penalty", "Penalty λ", 0, 20, { ...fine, when: (plan) => plan.loss === "wgan" }), amount("steps", "Steps", 10, 10000, many),
    amount("batch", "Points per step", 8, 512, many), amount("momentum", "Momentum of both", 0, 0.99), amount("seed", "Seed", 0, 99, whole),
  ],
  "generator-controls": [amount("noise", "Numbers of noise", 2, 16, whole), amount("g_layers", "Hidden layers", 1, 5, whole), amount("g_neurons", "Neurons per layer", 2, 128, whole), amount("g_rate", "Learning rate", 0.0001, 0.1, fine)],
  "discriminator-controls": [
    amount("d_steps", "Its steps per step", 1, 10, whole), amount("d_layers", "Hidden layers", 1, 5, whole), amount("d_neurons", "Neurons per layer", 2, 128, whole),
    amount("d_rate", "Learning rate", 0.0001, 0.1, fine), amount("d_waves", "Waves of the position", 0, 4, whole),
  ],
};
const SHOWN = ["real", "arrows", "sheet", "trail"];
const DRAWN = ["made", "made_opinion", "real_opinion", "push", "sheet", "sheet_opinion", "ground"];
const MEAN = 25; // steps of the smooth line of a loss

const state = { plan: structuredClone(USUAL), drawing: [], choices: null, run: null, frame: 0, playing: false };
const scene = new RivalScene($("surface"), $("labels"));
const sketch = new Sketch($("pad"), { onbegin: beginDrawing, onstroke: () => changed({ wait: 900 }) });
const unpack = (text) => new Float32Array(Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer);
const pause = (ms) => new Promise((done) => setTimeout(done, ms));
const unpacked = (frame) => ({ ...frame, ...Object.fromEntries(DRAWN.map((name) => [name, unpack(frame[name])])) });

// ---- The game. Every change begins a new turn; what an older turn still gets is thrown away.

let turn = 0;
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
    const run = { ...begun, real: unpack(begun.real), frames: begun.frames.map(unpacked), losses: begun.losses, plan: { ...plan }, stopped: false };
    state.run = run;
    remember(plan, drawing);
    say("");
    sketch.setPlaces(run.real);
    scene.setRun(run);
    for (const id of ["stage", "facts", "record"]) $(id).inert = false;
    setFrame(0);
    // The game is shown while it is played. Who wants no movement sees its end.
    if (!calm()) play(true);
    await goOn(run, mine);
    if (mine !== turn) return;
    if (calm()) setFrame(run.frames.length - 1);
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
    drawCharts();
  }
  $("cancel").hidden = true;
  if (run.state === "diverged") say("The numbers became too large. Try smaller learning rates.");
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
  $("now").textContent = `Step ${step.toLocaleString("en")} of ${run.steps.toLocaleString("en")}`;
}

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
  const close = now.counts.reduce((sum, count) => sum + count, 0) / (now.made.length / 2);
  const tiles = [
    [now.distance.toFixed(3), "from made points to real ones"], [run.floor.toFixed(3), "from real points to other real ones"],
    [`${now.covered} of ${run.parts}`, `${run.dots ? "dots" : "parts of the shape"} get points`], [percent(close), "of the made points lie close to it"],
  ];
  $("scores").replaceChildren(...tiles.map(([value, text]) => element("div", {}, element("strong", {}, value), element("span", {}, text))));
  $("say").textContent = verdict(run, now, close);
  const answer = (value) => (scores ? short(value, 3) : percent(value));
  const rows = [
    ["Loss of the generator", short(g, 3)], ["Loss of the discriminator", short(d, 3)],
    [scores ? "Mean score of real points" : "It takes real points for real", answer(now.answer_real)], [scores ? "Mean score of made points" : "It takes made points for real", answer(now.answer_made)],
    ["Mean push on a made point", short(now.pushed, 2)], ["Times round the middle", turns(run, frame).toFixed(1)],
    ["Numbers learned", run.numbers.map((n) => n.toLocaleString("en")).join(" and ")],
  ];
  $("about").replaceChildren(...rows.flatMap(([name, value]) => [element("dt", {}, name), element("dd", {}, value)]));
  $("ground-hint").textContent = scores
    ? "The ground shows the scores. Only their differences mean something, so they count from the middle between both clouds."
    : "The ground shows how sure the discriminator is. On the pale line it cannot tell.";
  $("sheet-hint").hidden = !$("sheet").checked;
  $("sheet-hint").textContent = `The net is a regular grid of noise from −1 to 1.${run.plan.noise > 2 ? ` It changes the first two numbers, the other ${run.plan.noise - 2} are 0.` : ""}`;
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
  if (!now.step) return "Nothing is learned yet: the generator puts all its points into one small lump.";
  if (now.pushed < 1e-3 && ratio > 3) return "The discriminator is sure of everything, so its answer is flat where the made points are. It pushes them nowhere, and the generator cannot learn.";
  if (now.covered <= parts / 2 && close > 0.6) return `Mode collapse: the points lie well, but they reach only ${now.covered} of ${parts} ${what}.`;
  if (now.covered < parts) return `${now.covered} of ${parts} ${what} get points, and ${percent(close)} of the points lie close to the shape.`;
  if (now.distance <= worst) return `All ${parts} ${what} get points, and they are no further from the real ones than some clouds of real points are from each other.`;
  return `All ${parts} ${what} get points. They are ${ratio.toFixed(1)} times as far from the real ones as other real points are.`;
}

function drawCharts() {
  const { run, frame } = state;
  if (!run) return;
  const cursor = run.frames[frame].step, x = { title: "Step", range: [0, run.steps] };
  if (!$("panel-loss").hidden) {
    const lines = [["discriminator", "var(--run-1)", 0], ["generator", "var(--run-2)", 1]].flatMap(([name, color, i]) => {
      const every = run.losses.map((pair) => pair[i]);
      let sum = 0;
      const mean = every.map((value, k) => { sum += value - (every[k - MEAN] ?? 0); return [k + 1, sum / Math.min(k + 1, MEAN)]; });
      return [{ name: `${name}, this step`, color, points: every.map((value, k) => [k + 1, value]), faded: true }, { name: `${name}, mean of ${MEAN} steps`, color, points: mean }];
    });
    const same = run.plan.loss === "wgan" ? [] : [{ axis: "y", at: 2 * Math.log(2), name: "discriminator that cannot tell" }];
    plot($("loss"), { x, y: { title: "Loss" }, lines, references: same, cursor, tooltip: true });
  }
  if (!$("panel-distance").hidden) {
    plot($("distance"), { x, y: { title: "Sliced Wasserstein distance", log: true }, lines: [{ name: "made points", color: "var(--run-2)", points: run.frames.map(({ step, distance }) => [step, distance]) }], references: [{ axis: "y", at: run.floor, name: "real points" }], cursor, tooltip: true });
  }
  if (!$("panel-shares").hidden) {
    plot($("covered"), { x, y: { title: run.dots ? "Dots that get points" : "Parts that get points", range: [0, run.parts] }, lines: [{ name: "covered", color: "var(--run-2)", points: run.frames.map(({ step, covered }) => [step, covered]) }], cursor, tooltip: true });
    drawShares(run, run.frames[frame]);
  }
}

/** How many made points lie close to every part, next to an even share. */
function drawShares(run, { counts, made }) {
  const total = made.length / 2, fair = total / run.parts, most = Math.max(2 * fair, ...counts);
  const bars = counts.map((count, i) => element("div", { class: count >= fair / 4 ? "bar" : "bar missed", title: `${count} points` }, element("i", { style: `height:${(100 * count) / most}%` }), element("span", {}, String(i + 1))));
  $("shares").replaceChildren(element("p", { class: "title" }, "Made points close to each part"), ...bars, element("p", { class: "axis" }, run.dots ? "Dot, counted from the right" : "Part, along the strokes"));
  const { offsetHeight: high } = bars[0];
  $("shares").append(element("div", { class: "fair", title: `An even share: ${Math.round(fair)} points`, style: `bottom:${34 + (high * fair) / most}px` }));
}

function redraw() {
  if (state.run) setFrame(state.frame);
}

// ---- Playback

let moving;
function play(on) {
  const { run } = state;
  state.playing = on && !!run;
  cancelAnimationFrame(moving);
  $("play").setAttribute("aria-label", state.playing ? "Pause" : "Play");
  $("play-icon").setAttribute("d", state.playing ? "M7 5h3v14H7zM14 5h3v14h-3z" : "M7 4v16l13-8z");
  if (!state.playing) return;
  if (state.frame >= run.frames.length - 1 && !open(run)) setFrame(0);
  let before = performance.now(), due = 0;
  const tick = (now) => {
    due += (Math.max(now - before, 0) / 1000) * Number($("speed").value);
    before = now;
    const last = run.frames.length - 1, steps = Math.floor(due);
    if (steps && state.frame < last) setFrame(Math.min(state.frame + steps, last));
    // At the newest moment it waits for the next one, as long as both still learn.
    due = state.frame < last ? due - steps : Math.min(due, 1);
    if (state.frame >= last && !open(run)) return play(false);
    moving = requestAnimationFrame(tick);
  };
  moving = requestAnimationFrame(tick);
}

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
      { color: "--run-2", text: `Generator, step ${now.step.toLocaleString("en")}: ${now.covered} of ${run.parts} ${run.dots ? "dots" : "parts"}, distance ${now.distance.toFixed(3)}` },
      { color: "--run-1", text: run.plan.loss === "wgan" ? `Discriminator: ${short(now.answer_real - now.answer_made, 2)} between the scores` : `Discriminator takes ${percent(now.answer_made)} of the made points for real` },
    ];
  };
  return { scene, words, play: () => play(true), over: () => !state.playing, gone: () => state.run !== run };
}

// ---- Settings

let quiet;
function say(text, bad = !!text) {
  $("message").textContent = text;
  $("message").classList.toggle("bad", bad);
  clearTimeout(quiet);
  if (text && !bad) quiet = setTimeout(() => say(""), 4000);
}

function changed({ wait = 250, name } = {}) {
  $("example").value = "";
  $("example-text").textContent = "";
  if (name === "loss") showControls();
  play(false);
  learn({ wait: name === "text" ? 600 : wait });
}

function beginDrawing() {
  drop();
  play(false);
  if (state.plan.shape !== "drawing") {
    state.plan.shape = "drawing";
    state.drawing.length = 0;
    showControls();
  }
  sketch.strokes = state.drawing;
}

function showControls() {
  showForm(CONTROLS, state.plan, state.choices, (name) => (name === "shape" ? chooseShape() : changed({ name })));
  const own = state.plan.shape === "drawing";
  $("clear").hidden = !own;
  $("pad-hint").textContent = own ? "Every stroke adds to the shape and begins a new game." : "Draw here to use a shape of your own.";
}

function chooseShape() {
  showControls();
  if (state.plan.shape === "drawing" && !state.drawing.length) return emptyPad();
  changed({ wait: 0 });
}

function emptyPad() {
  drop();
  play(false);
  document.body.removeAttribute("aria-busy");
  state.drawing.length = 0;
  sketch.strokes = state.drawing;
  sketch.setPlaces([]);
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
  $("clear").addEventListener("click", emptyPad);
  $("cancel").addEventListener("click", () => { state.run.stopped = true; $("cancel").hidden = true; });
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => goTo(0));
  $("time").addEventListener("input", (event) => goTo(event.target.valueAsNumber));
  $("whole").addEventListener("click", () => scene.whole());
  for (const radio of document.getElementsByName("look")) radio.addEventListener("change", () => setLook(radio.value));
  for (const name of SHOWN) $(name).addEventListener("change", () => setShown(name, $(name).checked));
  filmButton($("film"), gameFilm, say);
  const tabs = [...document.querySelectorAll("[role=tab]")];
  tabs.forEach((tab, i) => {
    const show = () => {
      for (const other of tabs) {
        other.setAttribute("aria-selected", other === tab);
        other.tabIndex = other === tab ? 0 : -1;
        $(other.getAttribute("aria-controls")).hidden = other !== tab;
      }
      drawCharts();
    };
    tab.addEventListener("click", show);
    tab.addEventListener("keydown", (event) => {
      const by = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (!by) return;
      event.stopPropagation();
      const next = tabs[(i + by + tabs.length) % tabs.length];
      next.click();
      next.focus();
    });
  });
  document.addEventListener("keydown", (event) => {
    if (event.target.closest("input, select, button") || event.metaKey || event.ctrlKey || event.altKey) return;
    if (scene.cameras.press(event.key.toLowerCase(), true)) return;
    const action = { " ": () => play(!state.playing), ArrowRight: () => goTo(state.frame + 1), ArrowLeft: () => goTo(state.frame - 1), r: () => goTo(0), 0: () => scene.whole() }[event.key];
    if (!action || !state.run) return;
    event.preventDefault();
    action();
  });
  document.addEventListener("keyup", (event) => scene.cameras.press(event.key.toLowerCase(), false));
  new ResizeObserver(drawCharts).observe($("record"));
}

const TOUR = [
  ["#stage", "Two networks, one game", "The generator makes the orange points out of noise. The discriminator has learned to tell them from the real, blue ones: it takes blue ground for real and orange ground for made."],
  ["#player", "They learn from each other", "The generator moves its points to where they are taken for real, and the discriminator learns to see through that. The game is played right here, and you can go back in it."],
  ["#view", "Look behind it", "“Hills” shows the discriminator as a landscape. “Pushes” are what the generator learns from, “Bent noise” is how it folds a square into the shape.", () => setLook("hills")],
  ["#pad-frame", "Make your own real", "Draw something, choose a shape or type a word. Both networks begin anew."],
  ["#example", "Watch it go wrong", "Such a game is hard to keep in balance. See a generator that leaves out most dots, one that stands still, and two that run round in circles.", () => setLook("flat")],
];

showPages();
state.choices = await get("gan_choices").catch((error) => { say(error.message); throw error; });
// A link to certain settings is there to show them, not the tour.
const shared = location.hash.length > 1;
if (shared) state.drawing = recall(CONTROLS, state.plan, state.choices);
sketch.strokes = state.drawing;
showControls();
connect();
learn();
offerTour("two-rivals", TOUR, !shared);
