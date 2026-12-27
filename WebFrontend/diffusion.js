// The page on which a diffusion model learns a shape and makes new points of it out of noise.
import { ApiError, get, post } from "./api.js";
import { calm } from "./camera.js";
import { Cloud, colours } from "./cloud.js";
import { element, short } from "./format.js";
import { plot } from "./plot.js";
import { showPages } from "./pages.js";
import { Sketch, drawPoints, strokesFromText, strokesToText } from "./sketch.js";
import { fill, slider } from "./slider.js";
import { record } from "./video.js";

const $ = (id) => document.getElementById(id);
const pick = (name, label) => ({ name, label, pick: true });
const amount = (name, label, low, high, more = {}) => ({ name, label, low, high, ...more });
const whole = { whole: true }, fine = { fine: true };
const CONTROLS = {
  "shape-controls": [
    pick("shape", "Shape"), { name: "text", label: "Text", words: true }, amount("thickness", "Thickness", 0, 0.3, fine),
    amount("rows", "Points it learns from", 5, 10000, { ...whole, fine: true }), amount("data_seed", "Seed of the points", 0, 99, whole),
  ],
  "walk-controls": [
    pick("kind", "Method"), amount("walk_steps", "Steps", 1, 200, whole), amount("points", "Points", 100, 2000, whole), amount("walk_seed", "Seed of the noise", 0, 99, whole),
  ],
  "noise-controls": [pick("schedule", "Schedule"), amount("noise_steps", "Noise steps", 5, 200, whole)],
  "network-controls": [amount("layers", "Hidden layers", 1, 6, whole), amount("neurons", "Neurons per layer", 2, 256, whole), amount("waves", "Waves of the position", 0, 5, whole)],
  "training-controls": [
    amount("steps", "Training steps", 10, 10000, { ...whole, fine: true }), amount("batch", "Points per step", 8, 1024, { ...whole, fine: true }),
    amount("rate", "Learning rate", 0.0001, 0.1, fine), amount("seed", "Seed of the training", 0, 99, whole),
  ],
};
const WALK = CONTROLS["walk-controls"].map((control) => control.name);
const USUAL = {
  shape: "spiral", text: "HELLO", thickness: 0.02, rows: 4000, data_seed: 0, kind: "ddim", walk_steps: 100, points: 1000, walk_seed: 1,
  schedule: "linear", noise_steps: 100, layers: 3, neurons: 128, waves: 3, steps: 3000, batch: 256, rate: 0.004, seed: 0,
};
const EXAMPLES = [
  ["Out of noise, a heart", "A cloud without any order finds its way into a heart. Nobody tells a point where to go: in every step the network only says which noise it sees.", { shape: "heart" }],
  ["Paths through time", "The same walk with the noise step as the third axis. DDIM adds no new noise, so every path is smooth, and its start alone decides where it ends.", { shape: "butterfly", points: 1500 }, "time"],
  ["Fresh noise in every step", "DDPM, the original method, shakes every point again in each step. The paths are wild, and yet they end on the same shape.", { shape: "butterfly", points: 1500, kind: "ddpm" }, "time"],
  ["Write a word", "The word is a shape like any other. Type your own under “Text”.", { shape: "text", text: "HELLO", steps: 5000, batch: 512, waves: 4 }],
  ["Learned by heart", "Only twenty points to learn from. The loss on its own points is low, on new ones high: instead of the heart, it makes the same twenty points again.", { shape: "heart", rows: 20, neurons: 128, steps: 5000 }],
  ["Too small a network", "Two layers of eight neurons without waves of the position. It finds the rough place of the rings, not the rings.", { shape: "rings", layers: 2, neurons: 8, waves: 0 }],
  ["Ten steps instead of a hundred", "The same network, asked only ten times. It is ten times as fast, and the points do not quite reach the lines.", { shape: "flower", walk_steps: 10 }],
];

const state = { plan: structuredClone(USUAL), drawing: [], choices: null, job: null, loss: [], moment: 0, walk: null, noise: null, playing: false, way: "back" };
const walks = new Map();
const cloud = new Cloud($("surface"), $("labels"));
const sketch = new Sketch($("pad"), { onbegin: beginDrawing, onstroke: () => changed({ wait: 900 }) });
const unpack = (text) => new Float32Array(Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer);
const pause = (ms) => new Promise((done) => setTimeout(done, ms));

// ---- Training. Every change begins a new turn; what an older turn still gets is thrown away.

let turn = 0;
function drop() {
  const { job } = state;
  $("learning").hidden = true;
  if (job?.state === "running") {
    job.state = "cancelled";
    post("cancel_diffusion", { id: job.id }).catch(() => {});
  }
  return ++turn;
}

/** `same` keeps the network and only lets it lead other walks. */
async function learn({ wait = 0, then, same = false } = {}) {
  const known = same && state.job && state.job.state !== "running" ? state.job.id : null, mine = drop();
  if (then) learn.then = then;
  document.body.setAttribute("aria-busy", "true");
  if (wait) await pause(wait);
  if (mine !== turn) return;
  try {
    const { plan, drawing } = state;
    const kept = known && await get("diffusion_training", { id: known }).catch(() => null);
    if (!kept) {
      // Without a server the answer only comes when the training is over.
      $("learning-text").textContent = "Training";
      $("learned").removeAttribute("value");
      $("cancel").hidden = true;
      $("learning").hidden = false;
    }
    const job = kept || await post("train_diffusion", { ...plan, drawing });
    if (mine !== turn) return void post("cancel_diffusion", { id: job.id }).catch(() => {});
    walks.clear();
    Object.assign(state, { job, loss: job.loss, moment: -1, shown: null, stopped: !!kept });
    remember();
    say("");
    const noise = await post("noise_diffusion", { id: job.id, points: plan.points });
    if (mine !== turn) return;
    state.noise = { ...noise, path: unpack(noise.path), most: plan.noise_steps, count: noise.points };
    const real = state.noise.path.subarray(0, 2 * noise.points);
    sketch.setPlaces(real);
    cloud.setReal(real);
    for (const id of ["stage", "facts", "record"]) $(id).inert = false;
    if (await watch(mine)) await finish(mine);
    else if (mine === turn) document.body.removeAttribute("aria-busy");
  } catch (error) {
    if (mine !== turn) return;
    $("learning").hidden = true;
    document.body.removeAttribute("aria-busy");
    if (!(error instanceof ApiError)) throw error;
    say(error.message);
  }
}

/** Follows a running training and shows what the network can do so far. */
async function watch(mine) {
  // Even a training that was stopped at once still gives the network it began with.
  const going = ({ state: now, moments }) => now === "running" || (now === "cancelled" && !moments.length);
  while (going(state.job)) {
    const { job } = state, newest = job.moments.length - 1;
    $("learning").hidden = $("cancel").hidden = false;
    $("learned").value = job.step / job.steps;
    $("learning-text").textContent = `Step ${job.step.toLocaleString("en")} of ${job.steps.toLocaleString("en")}`;
    if (newest > state.moment) await showMoment(newest, mine, !state.playing);
    else await pause(120);
    if (mine !== turn) return false;
    const next = await get("diffusion_training", { id: job.id, since: state.loss.length });
    if (mine !== turn) return false;
    state.loss = state.loss.concat(next.loss);
    state.job = next;
    if (!$("panel-loss").hidden) drawCharts();
  }
  $("learning").hidden = true;
  // Another page, or this one before it was loaded again, has stopped it.
  if (state.job.state === "cancelled" && !state.stopped) return learn().then(() => false);
  if (state.job.state === "failed") say("The training failed. The backend prints why.");
  if (state.job.state === "diverged") say("The numbers became too large. Try a smaller learning rate.");
  return state.job.moments.length > 0;
}

async function finish(mine) {
  const last = state.job.moments.length - 1;
  await showMoment(last, mine, true);
  if (mine !== turn) return;
  document.body.removeAttribute("aria-busy");
  const { then } = learn;
  learn.then = null;
  then?.();
  if (!calm()) play(true);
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
  const path = unpack(walk.path), most = state.plan.noise_steps;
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
  $("moment-text").textContent = `${walk.step.toLocaleString("en")} steps`;
  if (state.way === "back") {
    cloud.setWalk(walk);
    setFrame(end ? walk.levels.length - 1 : state.frame);
  } else if (cloud.walk !== state.noise) {
    cloud.setWalk(state.noise);
    setFrame(0);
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
    walk.field = { ...field, noise: unpack(field.noise) };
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
  const { floor } = walk, end = walk.distance.at(-1);
  $("scores").replaceChildren(...[[end, "from the points made here"], [floor.mean, "from real points to other real ones"]].map(([value, text]) => element("div", {}, element("strong", {}, value.toFixed(3)), element("span", {}, text))));
  $("say").textContent = verdict(walk, learned);
  const back = way === "back", rows = [
    back ? ["Step of the walk", `${k} of ${now.levels.length - 1}`] : ["Noise added", `${k} of ${now.levels.length - 1} times`],
    ...(back ? [["Distance in this step", short(walk.distance[k], 3)]] : []),
    ["Off the shape, made here", short(walk.off, 2)], ["Off the shape, real", short(walk.floor_off, 2)],
    ["Loss, own points", short(learned.loss_own, 4)], ["Loss, new points", short(learned.loss_new, 4)], ["Lowest possible, own", short(job.lowest_loss, 4)],
    ["Numbers learned", job.numbers.toLocaleString("en")],
  ];
  $("about").replaceChildren(...rows.flatMap(([name, value]) => [element("dt", {}, name), element("dd", {}, value)]));
  const line = (name, color, part) => ({ name, color, points: noise.kept.map((a, t) => [t, Math.sqrt(part(a))]) });
  plot($("mix"), { x: { title: "Noise step t", range: [0, noise.most] }, y: { title: "", range: [0, 1] }, lines: [line("shape", "var(--run-1)", (a) => a), line("noise", "var(--run-2)", (a) => 1 - a)], cursor: now.levels[k], tooltip: true });
  if (!$("panel-distance").hidden) drawCharts();
}

function verdict({ distance, floor, off, floor_off: real }, { step, loss_own: own, loss_new: fresh }) {
  const end = distance.at(-1);
  if (!step) return "This network has learned nothing yet. Its guesses are only held inside the range of the real points.";
  if (fresh > 1.25 * own) return "It has learned its few points by heart instead of the shape.";
  const thick = off > 2 * real ? ` But its points lie ${(off / real).toFixed(1)} times as far off the shape as real ones.` : "";
  if (end <= floor.worst) return `As close to the real points as other real points are.${thick}`;
  return `${(end / floor.mean).toFixed(1)} times as far as real points are from each other.`;
}

function drawCharts() {
  const { job, loss, walk, moment } = state;
  if (!job || !walk) return;
  if (!$("panel-loss").hidden) {
    const at = (name, color, key) => ({ name, color, points: job.moments.map((m) => [m.step, m[key]]) });
    const lines = [at("own points", "var(--run-1)", "loss_own"), at("new points", "var(--run-2)", "loss_new")];
    plot($("loss"), {
      x: { title: "Training step", range: [0, job.steps] }, y: { title: "Mean squared error of the noise", log: true },
      lines: [{ name: "this step", color: "var(--soft)", points: loss.map((value, k) => [k + 1, value]), faded: true }, ...lines],
      dots: lines.map(({ points, color }) => ({ points, color, radius: 3 })),
      references: [{ axis: "y", at: job.lowest_loss, name: "lowest possible" }], cursor: job.moments[moment]?.step, tooltip: true,
    });
  }
  if (!$("panel-distance").hidden) {
    plot($("distance"), {
      x: { title: "Step of the walk", range: [0, walk.levels.length - 1] }, y: { title: "Distance to real points", log: true },
      lines: [{ name: "points made here", color: "var(--run-1)", points: walk.distance.map((value, k) => [k, value]) }],
      references: [{ axis: "y", at: walk.floor.mean, name: "real points" }], cursor: state.way === "back" ? state.frame : undefined, tooltip: true,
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
    strip.replaceChildren(...job.moments.map(({ step }, k) => element("button", { type: "button", onclick: () => { play(false); turnless(k); } }, element("canvas"), element("span", {}, `${step.toLocaleString("en")} steps`), element("small", {}, "\u00a0"))));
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
function play(on, then) {
  state.playing = on;
  cancelAnimationFrame(moving);
  $("play").setAttribute("aria-label", on ? "Pause" : "Play");
  $("play-icon").setAttribute("d", on ? "M7 5h3v14H7zM14 5h3v14h-3z" : "M7 4v16l13-8z");
  if (!on || !played()) return;
  if (state.frame >= played().levels.length - 1) setFrame(0);
  const from = state.frame, begun = performance.now();
  const tick = (now) => {
    const last = played().levels.length - 1, pace = Math.min(Math.max(last / 3.4, 4), 60); // steps per second
    const k = Math.min(from + Math.max(Math.floor(((now - begun) / 1000) * pace), 0), last);
    if (k !== state.frame) setFrame(k);
    if (k < last) return void (moving = requestAnimationFrame(tick));
    play(false);
    then?.();
  };
  moving = requestAnimationFrame(tick);
}

function goTo(frame) {
  play(false);
  setFrame(frame);
}

// ---- Settings

function say(text) {
  $("message").textContent = text;
  $("message").classList.toggle("bad", !!text);
}

function changed({ wait = 250, name } = {}) {
  $("example").value = "";
  $("example-text").textContent = "";
  play(false);
  learn({ wait: name === "text" ? 600 : wait, same: WALK.includes(name) });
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
  const { plan, choices } = state;
  for (const [id, controls] of Object.entries(CONTROLS)) {
    $(id).replaceChildren(...controls.filter((control) => !control.words || plan.shape === "text").map((control) => {
      const { name, label } = control;
      const set = (value) => { plan[name] = value; if (name === "shape") chooseShape(); else changed({ name }); };
      if (control.words) return element("label", { class: "row" }, label, element("input", { type: "text", value: plan.text, maxlength: choices.most_letters, spellcheck: "false", pattern: "[A-Za-z0-9 +.!?\\-]*[A-Za-z0-9+.!?\\-][A-Za-z0-9 +.!?\\-]*", required: true, title: "Letters from A to Z, digits or + - . ! ?", oninput: (event) => { if (event.target.checkValidity()) set(event.target.value.toUpperCase()); }, onchange: (event) => event.target.reportValidity() }));
      if (!control.pick) return slider(control, plan[name], set);
      return element("label", { class: "row" }, label, element("select", { "aria-label": label, onchange: (event) => set(event.target.value) },
        ...choices[name].map((c) => element("option", { value: c.name, selected: c.name === plan[name] }, c.label))));
    }));
  }
  const own = plan.shape === "drawing";
  $("clear").hidden = !own;
  $("pad-hint").textContent = own ? "Every stroke adds to the shape and begins a new training." : "Draw here to use a shape of your own.";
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

function remember() {
  const { plan, drawing } = state, kept = plan.shape === "drawing" ? { ...plan, drawing: strokesToText(drawing) } : plan;
  history.replaceState(null, "", `#${encodeURIComponent(JSON.stringify(kept))}`);
}

function recall() {
  try {
    const kept = JSON.parse(decodeURIComponent(location.hash.slice(1)));
    for (const control of Object.values(CONTROLS).flat()) {
      const value = kept[control.name];
      const fits = control.words ? typeof value === "string" && /^[A-Z0-9 +.!?-]{1,8}$/.test(value) && value.trim()
        : control.pick ? state.choices[control.name].some((c) => c.name === value)
          : Number.isFinite(value) && value >= control.low && value <= control.high && (!control.whole || Number.isInteger(value));
      if (fits) state.plan[control.name] = value;
    }
    state.drawing.push(...strokesFromText(kept.drawing ?? ""));
  } catch {
    // An address from elsewhere, or none.
  }
  if (state.plan.shape === "drawing" && !state.drawing.length) state.plan.shape = USUAL.shape;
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
  setFrame(0);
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
  $("clear").addEventListener("click", emptyPad);
  $("cancel").addEventListener("click", () => { state.stopped = true; post("cancel_diffusion", { id: state.job.id }).catch((error) => say(error.message)); });
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => goTo(0));
  $("time").addEventListener("input", (event) => goTo(event.target.valueAsNumber));
  $("moment").addEventListener("input", (event) => { fill($("moment")); play(false); turnless(event.target.valueAsNumber); });
  for (const radio of document.getElementsByName("way")) radio.addEventListener("change", () => { setWay(radio.value); play(true); });
  for (const radio of document.getElementsByName("look")) radio.addEventListener("change", () => setLook(radio.value));
  for (const name of ["paths", "real"]) $(name).addEventListener("change", () => cloud.show({ [name]: $(name).checked }));
  $("arrows").addEventListener("change", loadArrows);
  $("save-picture").addEventListener("click", () => record.picture(cloud, caption));
  $("save-video").addEventListener("click", saveVideo);
  if (!record.possible) $("save-video").hidden = true;
  const tabs = [...document.querySelectorAll("[role=tab]")];
  tabs.forEach((tab, i) => {
    const open = () => {
      for (const other of tabs) {
        other.setAttribute("aria-selected", other === tab);
        other.tabIndex = other === tab ? 0 : -1;
        $(other.getAttribute("aria-controls")).hidden = other !== tab;
      }
      if (state.job) drawStrip();
      drawCharts();
    };
    tab.addEventListener("click", open);
    tab.addEventListener("keydown", (event) => {
      const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (!move) return;
      event.stopPropagation();
      const next = tabs[(i + move + tabs.length) % tabs.length];
      next.click();
      next.focus();
    });
  });
  document.addEventListener("keydown", (event) => {
    if (event.target.closest("input, select, button") || event.metaKey || event.ctrlKey || event.altKey) return;
    const action = { " ": () => play(!state.playing), ArrowRight: () => goTo(state.frame + 1), ArrowLeft: () => goTo(state.frame - 1), r: () => goTo(0) }[event.key];
    if (!action || !played()) return;
    event.preventDefault();
    action();
  });
  addEventListener("pagehide", () => { if (state.job?.state === "running") drop(); });
  const watcher = new ResizeObserver(redraw);
  for (const id of ["record", "mix"]) watcher.observe($(id));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    for (const walk of walks.values()) walk.colour = colours(walk.path, walk.count);
    sketch.draw();
    redraw();
  });
}

const caption = () => `ML-ViSSim · diffusion · t = ${played().levels[state.frame]} of ${played().most}`;

function saveVideo() {
  $("save-video").disabled = true;
  $("save-video").textContent = "Recording";
  const stop = record.video(cloud, caption, () => {
    $("save-video").disabled = false;
    $("save-video").textContent = "Save as video";
  });
  setFrame(0);
  play(true, () => setTimeout(stop, 900));
}

showPages();
state.choices = await get("diffusion_choices").catch((error) => { say(error.message); throw error; });
if (location.hash.length > 1) recall();
sketch.strokes = state.drawing;
showControls();
connect();
learn();
